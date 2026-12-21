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
"""CPU regression tests for DCP `get_state_dict`/`set_state_dict` UX and uneven `constant_pad_nd`."""

from __future__ import annotations

import os
import socket
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from zipsr_adamw import ZipSRAdamW, ZipSRState4Bit, build_zipsr_adamw


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_allow_dcp_stripped_positive_negative_and_shape_checks() -> None:
    torch.manual_seed(0)
    m = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    b = build_zipsr_adamw(m, lr=1e-3, use_triton=False, create_step_controller=False)
    m(torch.randn(2, 64, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    b.optimizer.step()
    sd_full = b.optimizer.state_dict()

    # Tampered zipsr_meta still fails closed even when allow_dcp_stripped=True.
    sd_bad_meta = dict(sd_full)
    sd_bad_meta["zipsr_meta"] = dict(sd_full["zipsr_meta"], philox_rounds=10)
    with pytest.raises(ValueError, match="zipsr_meta mismatch"):
        b.optimizer.load_state_dict(sd_bad_meta, strict_meta=True, allow_dcp_stripped=True)

    # Stripped zipsr_meta rejected when allow_dcp_stripped=False, warned once when True.
    sd_stripped = dict(sd_full)
    sd_stripped.pop("zipsr_meta")
    with pytest.raises(ValueError, match="missing required 'zipsr_meta'"):
        b.optimizer.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b.optimizer.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=True)
        b.optimizer.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=True)
    assert sum("zipsr_meta" in str(w.message) for w in caught) == 1

    # Stripped dict still rejects wrong scale/shape/block_size.
    sd_bad_scale = {
        "state": {k: dict(v) for k, v in sd_stripped["state"].items()},
        "param_groups": sd_stripped["param_groups"],
    }
    first_pid = next(iter(sd_bad_scale["state"]))
    sd_bad_scale["state"][first_pid]["m_scale"] = torch.ones(16, dtype=torch.float32)
    with pytest.raises(ValueError, match="block_size/shape mismatch"):
        b.optimizer.load_state_dict(sd_bad_scale, strict_meta=True, allow_dcp_stripped=True)

    # Subclass wrong shape rejected even without zipsr_meta.
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_sub = ZipSRAdamW([p], lr=1e-3, state_format="subclass", use_triton=False)
    p.grad = torch.randn_like(p)
    opt_sub.step()
    sd_sub = opt_sub.state_dict()
    sd_sub.pop("zipsr_meta")
    sd_sub["state"][0]["exp_avg"] = ZipSRState4Bit.zeros((32, 128), kind="nf4", dtype=torch.float32)
    with pytest.raises(ValueError, match="State shape mismatch"):
        opt_sub.load_state_dict(sd_sub, strict_meta=True, allow_dcp_stripped=True)


def test_torch_dcp_get_set_state_dict_roundtrip_cpu() -> None:
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    torch.manual_seed(11)
    m = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    opt = ZipSRAdamW(m.parameters(), lr=1e-3, use_triton=False)
    m(torch.randn(2, 64, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    opt.step()

    msd, osd = get_state_dict(m, opt)
    assert "zipsr_meta" not in osd  # Confirm DCP stripped top-level custom header

    m2 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    opt2 = ZipSRAdamW(m2.parameters(), lr=1e-3, use_triton=False)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        set_state_dict(m2, opt2, model_state_dict=msd, optim_state_dict=osd)
    assert torch.equal(m.weight, m2.weight)
    assert torch.equal(opt.state[m.weight]["m_q"], opt2.state[m2.weight]["m_q"])
    assert torch.equal(opt.state[m.weight]["v_scale"], opt2.state[m2.weight]["v_scale"])


def test_zipsr_state_4bit_constant_pad_nd_lossless_and_fallback() -> None:
    torch.manual_seed(5)
    for kind, fill_byte in (("nf4", 0x77), ("dyn4", 0x00)):
        src = torch.randn(95, 128, dtype=torch.bfloat16)
        s = ZipSRState4Bit.from_float(src, kind=kind, block_size=128, dtype=torch.float32)
        padded = F.pad(s, (0, 0, 0, 1), mode="constant", value=0.0)
        assert isinstance(padded, ZipSRState4Bit)
        assert tuple(padded.shape) == (96, 128)
        assert torch.all(padded.codes[-64:] == fill_byte)
        assert torch.all(padded.scale[-1:] == 1e-12)
        deq = padded.dequantize()
        assert torch.equal(deq[:95], s.dequantize())
        assert torch.all(deq[95:] == 0.0)

    # Non-zero / non-aligned fallback paths
    s_small = ZipSRState4Bit.from_float(
        torch.randn(8, 64), kind="nf4", block_size=128, dtype=torch.float32
    )
    p_nz = F.pad(s_small, (0, 0, 0, 2), mode="constant", value=1.0)
    assert isinstance(p_nz, ZipSRState4Bit) and tuple(p_nz.shape) == (10, 64)
    p_odd = F.pad(s_small, (0, 1, 0, 0), mode="constant", value=0.0)
    assert type(p_odd) is torch.Tensor and tuple(p_odd.shape) == (8, 65)


def _uneven_full_tensor_worker(rank: int, world_size: int, port: int, q: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        torch.manual_seed(99)
        full_w = torch.randn(191, 128, dtype=torch.float32)
        dt_w = distribute_tensor(full_w, mesh, [Shard(0)])
        local_sub = ZipSRState4Bit.from_float(
            dt_w.to_local(), kind="nf4", block_size=128, dtype=torch.float32
        )
        dt_sub = DTensor.from_local(
            local_sub, mesh, [Shard(0)], run_check=False, shape=dt_w.shape, stride=dt_w.stride()
        )
        gathered = dt_sub.full_tensor()
        g_loc = gathered.to_local() if hasattr(gathered, "to_local") else gathered
        q.put(
            (
                rank,
                tuple(dt_w.to_local().shape),
                tuple(g_loc.shape),
                isinstance(g_loc, ZipSRState4Bit),
            )
        )
    finally:
        dist.destroy_process_group()


def test_uneven_dtensor_zipsr_state_4bit_full_tensor_2rank_gloo() -> None:
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_uneven_full_tensor_worker, args=(2, port, q), nprocs=2, join=True)
    rows = sorted([q.get(timeout=15) for _ in range(2)])
    assert rows == [
        (0, (96, 128), (191, 128), True),
        (1, (95, 128), (191, 128), True),
    ]
