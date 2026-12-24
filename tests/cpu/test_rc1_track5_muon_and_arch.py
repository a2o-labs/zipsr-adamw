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
"""CPU regression tests for `v0.2.0` Track 5 & 6 blockers (`RT20-15`..`RT20-17`, `RT20-19`)."""

from __future__ import annotations

import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import zipsr_adamw
import zipsr_adamw.kernels as zk
from zipsr_adamw.integrations.muon import MuonWithZipSRAux, newton_schulz_5


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _muon_fsdp_parity_worker(
    rank: int,
    world_size: int,
    port: int,
    w_full_init: torch.Tensor,
    g_full_init: torch.Tensor,
    mode: str,
    shard_dim: int,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (world_size,))
        w_shard = w_full_init.chunk(world_size, dim=shard_dim)[rank].clone().requires_grad_(True)
        g_shard = g_full_init.chunk(world_size, dim=shard_dim)[rank].clone()
        w_dt = nn.Parameter(DTensor.from_local(w_shard, mesh, [Shard(shard_dim)], run_check=False))

        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = w_dt

        m = _M()
        opt = MuonWithZipSRAux(
            m,
            muon_lr=0.02,
            muon_momentum_mode=mode,  # type: ignore[arg-type]
            muon_weight_mode="fp32",
            promote_dtypes=False,
            use_triton=False,
        )
        w_dt.grad = DTensor.from_local(g_shard, mesh, [Shard(shard_dim)], run_check=False)
        opt.step()
        w_after = w_dt.full_tensor().detach().cpu()
        if mode == "fp32":
            assert isinstance(opt.muon_state[w_dt]["momentum_buffer"], DTensor)
        if rank == 0:
            torch.save(w_after, out_path)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rt20_15_muon_fsdp2_shard0_parity_and_shard1_no_crash(tmp_path: Path) -> None:
    torch.manual_seed(42)
    w_init = torch.randn(64, 32, dtype=torch.float32)
    g_init = torch.randn(64, 32, dtype=torch.float32)

    # 1-GPU baseline.
    class _M1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Parameter(w_init.clone())

    for mode in ("fp32", "int8_block128"):
        m1 = _M1()
        opt1 = MuonWithZipSRAux(
            m1,
            muon_lr=0.02,
            muon_momentum_mode=mode,  # type: ignore[arg-type]
            muon_weight_mode="fp32",
            promote_dtypes=False,
            use_triton=False,
        )
        m1.fc.grad = g_init.clone()
        opt1.step()

        out_p = str(tmp_path / f"muon_s0_{mode}.pt")
        mp.spawn(
            _muon_fsdp_parity_worker,
            args=(2, _find_free_port(), w_init, g_init, mode, 0, out_p),
            nprocs=2,
            join=True,
        )
        w2 = torch.load(out_p, weights_only=True)
        max_diff = float((m1.fc.detach() - w2).abs().max().item())
        assert max_diff < 1e-6, f"Muon {mode} Shard(0) diverged vs 1-GPU: max_diff={max_diff}"

    # Shard(1) TP smoke test must NOT crash!
    out_tp = str(tmp_path / "muon_s1.pt")
    mp.spawn(
        _muon_fsdp_parity_worker,
        args=(2, _find_free_port(), w_init, g_init, "int8_block128", 1, out_tp),
        nprocs=2,
        join=True,
    )
    w_tp = torch.load(out_tp, weights_only=True)
    assert w_tp.shape == (64, 32) and torch.isfinite(w_tp).all()


def test_rt20_16_17_v013_compat_add_group_nan_guard_state_dup_and_bf16_ns() -> None:
    torch.manual_seed(7)
    # RT20-17: BF16 input runs BF16 GEMMs and outputs contiguous BF16 for tall matrices too!
    g_bf = torch.randn(64, 16, dtype=torch.bfloat16)
    o_bf = newton_schulz_5(g_bf, steps=5)
    assert o_bf.dtype == torch.bfloat16 and o_bf.is_contiguous() and o_bf.shape == (64, 16)
    assert torch.isfinite(o_bf).all()

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(32, 32, bias=False)

    # RT20-16: v0.1.3 checkpoint (no zipsr_muon_meta, "momentum_buffer") auto-converts into int8_block128!
    m_old = _M()
    opt_old = MuonWithZipSRAux(
        m_old, muon_momentum_mode="fp32", muon_weight_mode="fp32", use_triton=False
    )
    m_old.fc.weight.grad = torch.randn_like(m_old.fc.weight)
    opt_old.step()
    legacy_sd = opt_old.state_dict()
    legacy_sd.pop("zipsr_muon_meta", None)

    m_new = _M()
    opt_new = MuonWithZipSRAux(
        m_new,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        promote_dtypes=True,
        use_triton=False,
    )
    opt_new.load_state_dict(legacy_sd, strict_meta=True)
    assert "m_q" in opt_new.muon_state[m_new.fc.weight]
    m_new.fc.weight.grad = torch.randn_like(m_new.fc.weight)
    opt_new.step()

    # RT20-16: add_param_group casts FP32 2D param to BF16 under bf16_sr + promote_dtypes.
    extra = nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    opt_new.add_param_group({"params": [extra], "is_muon": True})
    assert extra.dtype == torch.bfloat16

    # RT20-16: persistent opt.state[p] mutations & zero 2.0x storage duplication in state_dict().
    opt_new.state[m_new.fc.weight]["custom_tag"] = 123
    assert opt_new.state[m_new.fc.weight]["custom_tag"] == 123
    sd_new = opt_new.state_dict()
    unique_ptrs: set[int] = set()
    unified_elems = 0
    for st in sd_new["state"].values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                unique_ptrs.add(v.untyped_storage().data_ptr())
                unified_elems += v.numel()
    muon_ptrs = {
        v.untyped_storage().data_ptr()
        for st in sd_new["muon"]["state"].values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    }
    assert muon_ptrs.issubset(unique_ptrs)
    assert unified_elems > 0

    # RT20-16: lr=0.0, wd=0.0 with NaN grad leaves weights finite & step untouched!
    m_z = _M()
    w0 = m_z.fc.weight.detach().clone()
    opt_z = MuonWithZipSRAux(
        m_z,
        muon_lr=0.0,
        weight_decay=0.0,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        use_triton=False,
    )
    m_z.fc.weight.grad = torch.full_like(m_z.fc.weight, float("nan"))
    opt_z.step()
    assert torch.isfinite(m_z.fc.weight).all()
    assert torch.equal(m_z.fc.weight.detach(), w0.to(m_z.fc.weight.dtype))
    assert m_z.fc.weight not in opt_z.muon_state
    assert math.isclose(opt_z._compute_eff_lr(0.02, 64, 32), 0.02 * math.sqrt(2.0), rel_tol=1e-9)


def test_rt20_19_lazy_imports_and_public_all_exports(tmp_path: Path) -> None:
    # Top-level and kernels exports include M2.1 / M2.3 / M2.5 public symbols.
    assert "ZipSRWeightSync" in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, "ZipSRWeightSync")
    for sym in (
        "DualPagedMoEHandle",
        "ExpertLRUCache",
        "attach_dual_paged_moe_hooks",
        "sr_cast_fp32_to_bf16",
        "default_moe_weight_mapper",
        "FlattenedTensorMetadata",
        "ZipSRFlattenedTensorBucket",
        "compute_muon_trunk_bytes_per_param",
    ):
        assert sym in zipsr_adamw._COMPAT_EXPORTS
        assert hasattr(zipsr_adamw, sym)

    for ksym in (
        "MUON_INT8_BLOCK_SIZE",
        "launch_muon_int8_prepare",
        "launch_muon_bf16_sr_writeback",
        "compute_muon_trunk_bytes_per_param",
    ):
        assert ksym in zk._COMPAT_EXPORTS
        assert ksym not in zk.__all__
        assert hasattr(zk, ksym)

    # Stubbed axolotl & torchao on PYTHONPATH must NOT be loaded by import zipsr_adamw or integrations.axolotl!
    stub_dir = tmp_path / "stubs"
    (stub_dir / "axolotl" / "integrations").mkdir(parents=True)
    (stub_dir / "axolotl" / "__init__.py").write_text(
        "raise AssertionError('axolotl imported eagerly!')\n"
    )
    (stub_dir / "axolotl" / "integrations" / "__init__.py").write_text("")
    (stub_dir / "axolotl" / "integrations" / "base.py").write_text("class BasePlugin: pass\n")
    (stub_dir / "torchao").mkdir()
    (stub_dir / "torchao" / "__init__.py").write_text(
        "raise AssertionError('torchao imported eagerly!')\n"
    )

    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(stub_dir), src_dir])
    code = (
        "import sys; "
        "import zipsr_adamw, zipsr_adamw.integrations, zipsr_adamw.integrations.axolotl; "
        "assert 'axolotl' not in sys.modules; "
        "assert 'torchao' not in sys.modules; "
        "print('LAZY_OK', len(zipsr_adamw.__all__))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip().startswith("LAZY_OK ")
