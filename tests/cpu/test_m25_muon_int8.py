# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU regression suite for `M2.5` (`MuonWithZipSRAux` `int8_block128` + BF16 SR)."""

from __future__ import annotations

import math
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.kernels.triton_muon_int8 import (
    MUON_INT8_BLOCK_SIZE,
    _muon_bf16_sr_writeback_ref,
    _muon_int8_prepare_ref,
    compute_muon_trunk_bytes_per_param,
    decode_e8m0_to_f32,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _muon_dcp_2to1_worker(rank: int, world_size: int, port: int, dcp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (world_size,))
        # Global shape [16, 130], sharded along dim 0 -> local [8, 130], n_blk = 2.
        torch.manual_seed(100 + rank)
        w_loc = torch.randn((8, 130), dtype=torch.bfloat16, requires_grad=True)
        w_dt = nn.Parameter(DTensor.from_local(w_loc, mesh, [Shard(0)], run_check=False))

        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = w_dt

        m = _M()
        opt = MuonWithZipSRAux(
            m,
            muon_momentum_mode="int8_block128",
            muon_weight_mode="bf16_sr",
            muon_scale_dtype="fp32",
            promote_dtypes=False,
            use_triton=False,
        )
        g_loc = torch.randn((8, 130), dtype=torch.bfloat16)
        w_dt.grad = DTensor.from_local(g_loc, mesh, [Shard(0)], run_check=False)
        opt.step()

        st = opt.muon_state[w_dt]
        assert isinstance(st["m_q"], DTensor)
        assert isinstance(st["m_scale"], DTensor)
        assert st["m_q"].to_local().shape == (8, 130)
        assert st["m_scale"].to_local().shape == (8, 2)
        dcp.save(
            {"m_q": st["m_q"], "m_scale": st["m_scale"]},
            storage_writer=dcp.FileSystemWriter(dcp_dir),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_neg_mm_01_rejects_4bit_muon_momentum() -> None:
    m = nn.Linear(128, 128, bias=False)
    for bad in ("int4", "nf4", "4bit", "dyn4"):
        with pytest.raises(ValueError, match="NEG-MM-01"):
            MuonWithZipSRAux(m, muon_momentum_mode=bad)  # type: ignore[arg-type]


def test_muon_trunk_bytes_per_param_exact() -> None:
    bpp_fp32_sc = compute_muon_trunk_bytes_per_param(
        4096,
        4096,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="fp32",
    )
    bpp_e8m0_sc = compute_muon_trunk_bytes_per_param(
        4096,
        4096,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
    )
    assert math.isclose(bpp_fp32_sc, 3.03125, rel_tol=0.0, abs_tol=1e-9)
    assert bpp_fp32_sc <= 3.04
    assert math.isclose(bpp_e8m0_sc, 3.0078125, rel_tol=0.0, abs_tol=1e-9)


def test_int8_prepare_bit_exact_step1_zero_and_tail_cols() -> None:
    rows, cols = 4, 133  # Tail cols not divisible by 128!
    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    assert n_blk == 2
    g = torch.randn((rows, cols), dtype=torch.bfloat16)
    g[1, :] = 0.0  # amax == 0 row
    g[2, 128:] = 0.0  # amax == 0 tail block

    m_q = torch.full((rows, cols), 7, dtype=torch.int8)
    m_s = torch.full((rows, n_blk), 9.0, dtype=torch.float32)
    out = torch.empty((rows, cols), dtype=torch.bfloat16)

    _muon_int8_prepare_ref(
        g, m_q, m_s, out, beta=0.95, nesterov=True, is_first=True, scale_dtype="fp32"
    )
    # Row 1 (all zeros): s_new == 1.0, q == 0.
    assert float(m_s[1, 0].item()) == 1.0
    assert float(m_s[1, 1].item()) == 1.0
    assert (m_q[1] == 0).all()
    assert (out[1] == 0).all()
    # Row 2 tail block (all zeros): s_new == 1.0, q == 0.
    assert float(m_s[2, 1].item()) == 1.0
    assert (m_q[2, 128:] == 0).all()

    # Exact formula check for row 0 block 0 and tail block 1.
    m_new_0 = 0.05 * g[0].float()
    s0 = max(float(m_new_0[:128].abs().max().item()) / 127.0, 1e-30)
    q0_exp = torch.clamp(
        torch.floor(torch.clamp(m_new_0[:128] / s0, -127.0, 127.0) + 0.5), -127.0, 127.0
    ).to(torch.int8)
    assert math.isclose(float(m_s[0, 0].item()), s0, rel_tol=1e-6, abs_tol=1e-12)
    assert torch.equal(m_q[0, :128], q0_exp)

    s1 = max(float(m_new_0[128:].abs().max().item()) / 127.0, 1e-30)
    q1_exp = torch.clamp(
        torch.floor(torch.clamp(m_new_0[128:] / s1, -127.0, 127.0) + 0.5), -127.0, 127.0
    ).to(torch.int8)
    assert math.isclose(float(m_s[0, 1].item()), s1, rel_tol=1e-6, abs_tol=1e-12)
    assert torch.equal(m_q[0, 128:], q1_exp)

    # E8M0 opt-in knob smoke test.
    m_q_e = torch.zeros((rows, cols), dtype=torch.int8)
    m_s_e = torch.full((rows, n_blk), 127, dtype=torch.uint8)
    out_e = torch.empty((rows, cols), dtype=torch.bfloat16)
    _muon_int8_prepare_ref(
        g, m_q_e, m_s_e, out_e, beta=0.95, nesterov=False, is_first=True, scale_dtype="e8m0"
    )
    decoded = decode_e8m0_to_f32(m_s_e)
    assert torch.isfinite(decoded).all() and (decoded > 0).all()
    assert int(m_s_e[1, 0].item()) == 127  # amax==0 -> 2^0 == 1.0
    assert (m_q_e[1] == 0).all()


def test_philox7_bf16_sr_writeback_unbiasedness() -> None:
    # Repeat tiny update below 0.5 BF16 ULP across 256k elements -> SR mean matches exact FP32 target.
    p = torch.ones((512, 512), dtype=torch.bfloat16)
    ortho = torch.full((512, 512), 1.0, dtype=torch.float32)
    lr = 0.02
    eff_lr = 0.0005  # << 0.5 * ULP_bf16(1.0) = 0.00390625!
    expected = 1.0 - eff_lr
    _muon_bf16_sr_writeback_ref(
        p,
        ortho,
        lr=lr,
        eff_lr=eff_lr,
        weight_decay=0.0,
        base_seed=123456789,
        step_counter=1,
        philox_rounds=7,
    )
    sr_mean = float(p.float().mean().item())
    # Pure RTN would stay stuck at 1.0 (error = 5e-4); SR should be unbiased within ~3e-5.
    assert abs(sr_mean - expected) < 6e-5, f"SR biased: mean={sr_mean}, expected={expected}"


def test_muon_int8_bf16_casting_moonlight_and_meta_mismatch() -> None:
    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 128)
            self.ln = nn.LayerNorm(128)
            self.fc = nn.Linear(128, 256, bias=False)

    m = _Model()
    opt = MuonWithZipSRAux(
        m,
        muon_lr=0.01,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="fp32",
        muon_adjust_lr_mode="moonlight",
        promote_dtypes=True,
        use_triton=False,
    )
    assert m.fc.weight.dtype == torch.bfloat16
    assert m.embed_tokens.weight.dtype == torch.float32
    assert m.ln.weight.dtype == torch.float32
    assert math.isclose(
        opt._compute_eff_lr(0.01, 256, 128), 0.01 * 0.2 * math.sqrt(256.0), rel_tol=1e-9
    )

    ids = torch.randint(0, 32, (2, 8))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = m.fc(m.ln(m.embed_tokens(ids))).pow(2).mean()
    loss.backward()
    opt.step()

    st = opt.muon_state[m.fc.weight]
    assert st["m_q"].dtype == torch.int8
    assert st["m_scale"].dtype == torch.float32
    assert st["m_scale"].shape == (256, 1)

    sd = opt.state_dict()
    assert sd["zipsr_muon_meta"] == {
        "muon_momentum_mode": "int8_block128",
        "muon_weight_mode": "bf16_sr",
        "muon_scale_dtype": "fp32",
        "muon_block_size": 128,
    }
    # Roundtrip load succeeds.
    opt.load_state_dict(sd, strict_meta=True)

    # Mismatched meta fails closed!
    m2 = _Model()
    opt_fp32 = MuonWithZipSRAux(
        m2, muon_momentum_mode="fp32", muon_weight_mode="fp32", use_triton=False
    )
    with pytest.raises(ValueError, match="zipsr_muon_meta mismatch"):
        opt_fp32.load_state_dict(sd, strict_meta=True)


def test_muon_int8_dcp_2to1_resharding(tmp_path: Path) -> None:
    port = _find_free_port()
    dcp_dir = str(tmp_path / "muon_dcp")
    mp.spawn(_muon_dcp_2to1_worker, args=(2, port, dcp_dir), nprocs=2, join=True)

    # Load back into single-rank (world_size=1) full tensors!
    loaded = {
        "m_q": torch.empty((16, 130), dtype=torch.int8),
        "m_scale": torch.empty((16, 2), dtype=torch.float32),
    }
    dcp.load(loaded, storage_reader=dcp.FileSystemReader(dcp_dir), no_dist=True)
    assert loaded["m_q"].shape == (16, 130)
    assert loaded["m_scale"].shape == (16, 2)
    assert (loaded["m_scale"] > 0.0).all()
    assert torch.isfinite(loaded["m_scale"]).all()
