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
"""CPU regression suite for `v0.3.0.dev3` Stage 3 (`M3.2` Async DCP + `N -> N-k` shrink)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.distributed.async_dcp import (
    AsyncZipSRCheckpointAdapter,
    _flat_codes_scale_shapes,
    estimate_checkpoint_compression_vs_fp32,
)
from zipsr_adamw.distributed.state_subclass import ZipSRState4Bit
from zipsr_adamw.ema import HostPolyakEMA
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.optim import ZipSRAdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _walk_values(obj: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_walk_values(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_walk_values(v))
    else:
        out.append(obj)
    return out


def _run_gloo_script(code: str, tmp_path: Path, name: str, port: int) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(port)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    script = tmp_path / name
    script.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-B", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"{name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_h1_h2_h3_double_buffer_cleanup_and_compression(tmp_path: Path) -> None:
    torch.manual_seed(7)

    class _MixedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Parameter(torch.randn(16, 128, dtype=torch.bfloat16))
            self.experts = nn.Parameter(torch.randn(4, 2, 8, 16, dtype=torch.bfloat16))

    m = _MixedModel()
    opt = ZipSRAdamW(
        [
            {"params": [m.dense], "is_moe_grouped": False},
            {"params": [m.experts], "is_moe_grouped": True},
        ],
        lr=2e-2,
        min_numel=128,
        state_format="subclass",
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        philox_rounds=7,
    )
    ema = HostPolyakEMA(
        m, mode="polyak_window", window_size=4, update_every=1, async_cpu_thread=True
    )

    # Step t=1 and t=2 to populate quantized subclass states, MoE expert_steps, and EMA window_bufs.
    for s in range(2):
        m.dense.grad = torch.randn_like(m.dense)
        g_e = torch.randn_like(m.experts)
        if s == 0:
            g_e[2] = 0
        m.experts.grad = g_e
        opt.step()
        ema.update()
    ema.wait()

    # Record exact step-t reference copies.
    ref_dense = m.dense.detach().clone()
    ref_experts = m.experts.detach().clone()
    ref_ea_codes = opt.state[m.dense]["exp_avg"].codes.detach().clone()
    ref_ea_scale = opt.state[m.dense]["exp_avg"].scale.detach().clone()
    ref_es_codes = opt.state[m.dense]["exp_avg_sq"].codes.detach().clone()
    ref_es_scale = opt.state[m.dense]["exp_avg_sq"].scale.detach().clone()
    ref_mq = opt.state[m.experts]["m_q"].detach().clone()
    ref_ms = opt.state[m.experts]["m_scale"].detach().clone()
    ref_vq = opt.state[m.experts]["v_q"].detach().clone()
    ref_vs = opt.state[m.experts]["v_scale"].detach().clone()
    ref_esteps = opt.state[m.experts]["expert_steps"].detach().clone()
    ref_ema_dense = ema._shadows["dense"].detach().clone()
    ref_ema_win_dense = [t.detach().clone() for t in ema._window_bufs["dense"]]

    # Compression ratio vs 12.0 B/p FP32 AdamW baseline.
    z_b, f_b, ratio = estimate_checkpoint_compression_vs_fp32(m, opt)
    assert z_b > 0 and f_b == (m.dense.numel() + m.experts.numel()) * 12
    assert ratio >= 3.5, f"Expected >= 3.5x compression, got {ratio:.3f}x ({z_b} vs {f_b})"

    # H1: snapshot flattens ZipSRState4Bit to plain (codes, scale) + explicit metadata (zero live subclass).
    adapter = AsyncZipSRCheckpointAdapter(
        m, opt, ema=ema, num_experts_global=4, world_size=1, use_pinned_mem=False
    )
    snap, _slot0, telem0 = adapter.snapshot_to_slot()
    assert telem0["flattened_subclass_count"] == 2
    assert telem0["ema_copied"] >= 2
    assert telem0["slot_id"] == 0
    assert not any(isinstance(v, ZipSRState4Bit) for v in _walk_values(snap))
    d_meta = snap["meta"]["dense"]
    assert d_meta["param_shape"] == (16, 128)
    assert d_meta["philox_rounds"] == 7
    assert d_meta["subclasses"]["exp_avg"]["kind"] == "nf4"
    assert d_meta["subclasses"]["exp_avg"]["block_size"] == 128
    assert d_meta["subclasses"]["exp_avg_sq"]["kind"] == "dyn4"
    assert tuple(snap["opt_state"]["dense"]["exp_avg__codes"].shape) == (16, 64)
    assert tuple(snap["opt_state"]["dense"]["exp_avg__scale"].shape) == (16, 1)
    adapter.wait_all()

    # Non-128-multiple width fails loud for lossless Shard(0) resharding.
    with pytest.raises(ValueError, match="block_size=128"):
        _flat_codes_scale_shapes((4, 64), 128, require_row_aligned=True)

    # H2 + H3: launch async_save at step t, immediately run opt.step() (t+1..t+5) and ema.update() (t+1..t+3).
    ckpt1 = tmp_path / "ckpt_slot1"
    ckpt2 = tmp_path / "ckpt_slot0_reuse"
    ckpt3 = tmp_path / "ckpt_slot1_reuse"
    h1 = adapter.async_save(ckpt1)
    assert h1.slot_id == 1
    assert h1.backend in ("dcp_async_save_thread", "thread_pool_dcp_save_fallback")

    for k in range(5):
        m.dense.grad = torch.randn_like(m.dense) * 5.0
        m.experts.grad = torch.randn_like(m.experts) * 5.0
        opt.step()
        if k < 3:
            ema.update()
            ema.wait()

    # Double-buffer slot reuse: 0 (snapshot_to_slot) -> 1 (h1) -> 0 (h2) -> 1 (h3).
    h2 = adapter.async_save(ckpt2)
    h3 = adapter.async_save(ckpt3)
    assert (h1.slot_id, h2.slot_id, h3.slot_id) == (1, 0, 1)
    h1.result()
    h2.result()
    h3.result()

    # Reload ckpt1 into fresh model/opt/ema and verify exact 0.0 diff vs step t!
    m_fresh = _MixedModel()
    opt_fresh = ZipSRAdamW(
        [
            {"params": [m_fresh.dense], "is_moe_grouped": False},
            {"params": [m_fresh.experts], "is_moe_grouped": True},
        ],
        lr=2e-2,
        min_numel=128,
        state_format="subclass",
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
    )
    ema_fresh = HostPolyakEMA(
        m_fresh, mode="polyak_window", window_size=4, update_every=1, async_cpu_thread=True
    )
    loader = AsyncZipSRCheckpointAdapter(
        m_fresh, opt_fresh, ema=ema_fresh, num_experts_global=4, world_size=1, use_pinned_mem=False
    )
    loader.load(ckpt1, no_dist=True)

    assert torch.equal(m_fresh.dense, ref_dense)
    assert torch.equal(m_fresh.experts, ref_experts)
    assert isinstance(opt_fresh.state[m_fresh.dense]["exp_avg"], ZipSRState4Bit)
    assert torch.equal(opt_fresh.state[m_fresh.dense]["exp_avg"].codes, ref_ea_codes)
    assert torch.equal(opt_fresh.state[m_fresh.dense]["exp_avg"].scale, ref_ea_scale)
    assert torch.equal(opt_fresh.state[m_fresh.dense]["exp_avg_sq"].codes, ref_es_codes)
    assert torch.equal(opt_fresh.state[m_fresh.dense]["exp_avg_sq"].scale, ref_es_scale)
    assert torch.equal(opt_fresh.state[m_fresh.experts]["m_q"], ref_mq)
    assert torch.equal(opt_fresh.state[m_fresh.experts]["m_scale"], ref_ms)
    assert torch.equal(opt_fresh.state[m_fresh.experts]["v_q"], ref_vq)
    assert torch.equal(opt_fresh.state[m_fresh.experts]["v_scale"], ref_vs)
    assert torch.equal(opt_fresh.state[m_fresh.experts]["expert_steps"], ref_esteps)
    assert torch.equal(ema_fresh._shadows["dense"], ref_ema_dense)
    assert len(ema_fresh._window_bufs["dense"]) == len(ref_ema_win_dense)
    for got_w, exp_w in zip(ema_fresh._window_bufs["dense"], ref_ema_win_dense, strict=True):
        assert torch.equal(got_w, exp_w)

    # Idempotent wait_all()/close() + post-close guard + executor_mode guard.
    with pytest.raises(ValueError, match="executor_mode"):
        adapter.async_save(tmp_path / "bad_mode", executor_mode="process")
    adapter.wait_all()
    adapter.wait_all()
    adapter.close()
    adapter.close()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.async_save(tmp_path / "after_close")
    loader.close()
    ema.close()
    ema_fresh.close()


def test_gloo_async_save_4rank_and_elastic_shrink_4to2_and_4to3(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "elastic_ckpt"
    ref_pt = tmp_path / "ref_step_t.pt"

    save_code = f"""
import json, os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from zipsr_adamw import AsyncZipSRCheckpointAdapter, HostPolyakEMA, ZipSRAdamW

CKPT = {str(ckpt_dir)!r}
REF_PT = {str(ref_pt)!r}

def _worker(rank, world_size):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_shard",))
        torch.manual_seed(2026)
        dense_full = torch.randn(8, 128, dtype=torch.bfloat16)
        moe_full = torch.randn(8, 2, 16, 16, dtype=torch.bfloat16)

        d_loc = dense_full[rank * 2 : (rank + 1) * 2].clone()
        e_loc = moe_full[rank * 2 : (rank + 1) * 2].clone()

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = nn.Parameter(DTensor.from_local(d_loc, mesh, [Shard(0)]))
                self.experts = nn.Parameter(DTensor.from_local(e_loc, mesh, [Shard(0)]))

        m = _M()
        opt = ZipSRAdamW(
            [
                {{"params": [m.dense], "is_moe_grouped": False}},
                {{"params": [m.experts], "is_moe_grouped": True}},
            ],
            lr=1e-2,
            min_numel=128,
            state_format="subclass",
            expert_chunked_3d=True,
            lazy_expert_step=True,
            use_triton=False,
        )
        ema = HostPolyakEMA(m, mode="ema", decay=0.9, update_every=1, async_cpu_thread=True)

        # Deterministic step so global state has distinct expert_steps [1,2,3,4,5,6,7,8].
        torch.manual_seed(100 + rank)
        m.dense.grad = DTensor.from_local(torch.randn_like(d_loc), mesh, [Shard(0)])
        m.experts.grad = DTensor.from_local(torch.randn_like(e_loc), mesh, [Shard(0)])
        opt.step()
        opt.state[m.experts]["expert_steps"].to_local().copy_(
            torch.tensor([rank * 2 + 1, rank * 2 + 2], dtype=torch.int64)
        )
        ema.update()
        ema.wait()

        # Gather exact global step-t reference tensors before async_save + concurrent step t+1.
        d_all = m.dense.full_tensor().detach().clone()
        e_all = m.experts.full_tensor().detach().clone()
        es_local = opt.state[m.experts]["expert_steps"].to_local().clone()
        es_gather = [torch.empty_like(es_local) for _ in range(world_size)]
        dist.all_gather(es_gather, es_local)
        es_all = torch.cat(es_gather, dim=0)

        ea_c_loc = opt.state[m.dense]["exp_avg"].to_local().codes.view(2, 64).clone()
        ea_s_loc = opt.state[m.dense]["exp_avg"].to_local().scale.view(2, 1).clone()
        es_c_loc = opt.state[m.dense]["exp_avg_sq"].to_local().codes.view(2, 64).clone()
        es_s_loc = opt.state[m.dense]["exp_avg_sq"].to_local().scale.view(2, 1).clone()
        mq_loc = opt.state[m.experts]["m_q"].to_local().clone()
        ms_loc = opt.state[m.experts]["m_scale"].to_local().clone()
        em_loc = ema._shadows["dense"].clone()

        def _gcat(t):
            bufs = [torch.empty_like(t) for _ in range(world_size)]
            dist.all_gather(bufs, t)
            return torch.cat(bufs, dim=0)

        ea_c_all, ea_s_all = _gcat(ea_c_loc), _gcat(ea_s_loc)
        es_c_all, es_s_all = _gcat(es_c_loc), _gcat(es_s_loc)
        mq_all, ms_all = _gcat(mq_loc), _gcat(ms_loc)
        em_all = _gcat(em_loc)

        if rank == 0:
            torch.save({{
                "dense": d_all, "experts": e_all, "expert_steps": es_all,
                "ea_codes": ea_c_all, "ea_scale": ea_s_all,
                "es_codes": es_c_all, "es_scale": es_s_all,
                "mq": mq_all, "ms": ms_all, "ema_dense": em_all,
            }}, REF_PT)

        adapter = AsyncZipSRCheckpointAdapter(m, opt, ema=ema, num_experts_global=8, world_size=world_size, use_pinned_mem=False)
        handle = adapter.async_save(CKPT)

        # Immediately mutate live weights/states on step t+1 concurrently with background save!
        m.dense.grad = DTensor.from_local(torch.randn_like(d_loc) * 10.0, mesh, [Shard(0)])
        m.experts.grad = DTensor.from_local(torch.randn_like(e_loc) * 10.0, mesh, [Shard(0)])
        opt.step()
        ema.update()
        handle.result()
        dist.barrier()
        adapter.close()
        ema.close()
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(_worker, args=(4,), nprocs=4, join=True)
"""
    _run_gloo_script(save_code, tmp_path, "save_4rank.py", _find_free_port())
    assert ckpt_dir.exists() and ref_pt.exists()

    for target_ws in (2, 3):
        out_json = tmp_path / f"shrink_{target_ws}.json"
        load_code = f"""
import json, os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from zipsr_adamw import AsyncZipSRCheckpointAdapter, HostPolyakEMA, ZipSRAdamW

CKPT = {str(ckpt_dir)!r}
REF_PT = {str(ref_pt)!r}
OUT_JSON = {str(out_json)!r}

def _worker(rank, world_size):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_shard",))
        # Even 4->2 => [4, 4]; uneven 4->3 => [3, 3, 2].
        base = 8 // world_size
        rem = 8 % world_size
        n_loc = base + (1 if rank < rem else 0)
        sizes = [base + (1 if r < rem else 0) for r in range(world_size)]
        max_n = max(sizes)

        d_loc = torch.zeros(n_loc, 128, dtype=torch.bfloat16)
        e_loc = torch.zeros(n_loc, 2, 16, 16, dtype=torch.bfloat16)
        g_d_shape = torch.Size((8, 128))
        g_e_shape = torch.Size((8, 2, 16, 16))

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.dense = nn.Parameter(DTensor.from_local(d_loc, mesh, [Shard(0)], run_check=False, shape=g_d_shape, stride=(128, 1)))
                self.experts = nn.Parameter(DTensor.from_local(e_loc, mesh, [Shard(0)], run_check=False, shape=g_e_shape, stride=(512, 256, 16, 1)))

        m = _M()
        opt = ZipSRAdamW(
            [
                {{"params": [m.dense], "is_moe_grouped": False}},
                {{"params": [m.experts], "is_moe_grouped": True}},
            ],
            lr=1e-2,
            min_numel=128,
            state_format="subclass",
            expert_chunked_3d=True,
            lazy_expert_step=True,
            use_triton=False,
        )
        ema = HostPolyakEMA(m, mode="ema", decay=0.9, update_every=1, async_cpu_thread=True)
        loader = AsyncZipSRCheckpointAdapter(m, opt, ema=ema, num_experts_global=8, world_size=world_size, use_pinned_mem=False)
        loader.load(CKPT)

        def _gcat_uneven(t):
            pad_n = max_n - int(t.shape[0])
            t_pad = torch.nn.functional.pad(t, (0, 0) * (t.ndim - 1) + (0, pad_n)) if pad_n > 0 else t
            bufs = [torch.empty_like(t_pad) for _ in range(world_size)]
            dist.all_gather(bufs, t_pad)
            return torch.cat([bufs[r][: sizes[r]] for r in range(world_size)], dim=0)

        d_got = _gcat_uneven(m.dense.to_local().clone())
        e_got = _gcat_uneven(m.experts.to_local().clone())
        es_got = _gcat_uneven(opt.state[m.experts]["expert_steps"].to_local().clone())
        ea_c_got = _gcat_uneven(opt.state[m.dense]["exp_avg"].to_local().codes.view(n_loc, 64).clone())
        ea_s_got = _gcat_uneven(opt.state[m.dense]["exp_avg"].to_local().scale.view(n_loc, 1).clone())
        es_c_got = _gcat_uneven(opt.state[m.dense]["exp_avg_sq"].to_local().codes.view(n_loc, 64).clone())
        es_s_got = _gcat_uneven(opt.state[m.dense]["exp_avg_sq"].to_local().scale.view(n_loc, 1).clone())
        mq_got = _gcat_uneven(opt.state[m.experts]["m_q"].to_local().clone())
        ms_got = _gcat_uneven(opt.state[m.experts]["m_scale"].to_local().clone())
        em_got = _gcat_uneven(ema._shadows["dense"].clone())

        if rank == 0:
            ref = torch.load(REF_PT, weights_only=True)
            diffs = {{
                "dense_max_diff": float((d_got.float() - ref["dense"].float()).abs().max().item()),
                "experts_max_diff": float((e_got.float() - ref["experts"].float()).abs().max().item()),
                "expert_steps_eq": bool(torch.equal(es_got, ref["expert_steps"])),
                "expert_steps": es_got.tolist(),
                "ea_codes_diff": int((ea_c_got != ref["ea_codes"]).sum().item()),
                "ea_scale_max_diff": float((ea_s_got - ref["ea_scale"]).abs().max().item()),
                "es_codes_diff": int((es_c_got != ref["es_codes"]).sum().item()),
                "es_scale_max_diff": float((es_s_got - ref["es_scale"]).abs().max().item()),
                "mq_diff": int((mq_got != ref["mq"]).sum().item()),
                "ms_max_diff": float((ms_got - ref["ms"]).abs().max().item()),
                "ema_max_diff": float((em_got - ref["ema_dense"]).abs().max().item()),
                "sizes": sizes,
            }}
            with open(OUT_JSON, "w", encoding="utf-8") as f:
                json.dump(diffs, f)
        loader.close()
        ema.close()
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    mp.spawn(_worker, args=({target_ws},), nprocs={target_ws}, join=True)
"""
        _run_gloo_script(load_code, tmp_path, f"load_{target_ws}rank.py", _find_free_port())
        diffs = json.loads(out_json.read_text(encoding="utf-8"))
        assert diffs["dense_max_diff"] == 0.0, diffs
        assert diffs["experts_max_diff"] == 0.0, diffs
        assert diffs["expert_steps_eq"] is True and diffs["expert_steps"] == [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
        ], diffs
        assert diffs["ea_codes_diff"] == 0 and diffs["ea_scale_max_diff"] == 0.0, diffs
        assert diffs["es_codes_diff"] == 0 and diffs["es_scale_max_diff"] == 0.0, diffs
        assert diffs["mq_diff"] == 0 and diffs["ms_max_diff"] == 0.0, diffs
        assert diffs["ema_max_diff"] == 0.0, diffs


def test_stage3_invariants_and_lazy_imports() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    optim_lines = sum(1 for _ in (SRC_ROOT / "optim.py").open(encoding="utf-8"))
    triton_lines = sum(1 for _ in (SRC_ROOT / "kernels" / "triton_v3.py").open(encoding="utf-8"))
    # Adjusted for v0.2.2 mechanical `ruff format` (841->1017 and 732->1163, 0 logic growth).
    assert optim_lines < 1050, optim_lines
    assert triton_lines < 1200, triton_lines

    dup_hits = [
        f"{p.name}:{lineno}"
        for p in sorted(SRC_ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"def (_unwrap_local|_is_dtensor|_unwrap_plain_tensor)\b", line)
    ]
    assert not dup_hits, dup_hits

    probe = r"""
import sys, importlib.abc
BLOCKED = {
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes",
    "trl", "verl", "torchao", "infinity", "megatrain",
    "wandb", "opentelemetry", "prometheus_client", "transformer_engine", "torchtitan",
}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked: {fullname}")
        return None
sys.meta_path[:0] = [Blocker()]
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw
assert zipsr_adamw.__version__ == "0.2.8.post1"
bare = [m for m in sys.modules if m == "zipsr_adamw" or m.startswith("zipsr_adamw.")]
assert len(bare) == 1, bare
assert "AsyncZipSRCheckpointAdapter" in zipsr_adamw._COMPAT_EXPORTS
assert hasattr(zipsr_adamw, "AsyncZipSRCheckpointAdapter")
assert "estimate_checkpoint_compression_vs_fp32" in zipsr_adamw._COMPAT_EXPORTS
assert hasattr(zipsr_adamw, "estimate_checkpoint_compression_vs_fp32")
_ = (zipsr_adamw.AsyncZipSRCheckpointAdapter, zipsr_adamw.estimate_checkpoint_compression_vs_fp32)
blocked_loaded = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
assert blocked_loaded == [], blocked_loaded
print("DEV3_LAZY_OK", len(bare), len(zipsr_adamw.__all__))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert f"DEV3_LAZY_OK 1 {len(zipsr_adamw.__all__)}" in proc.stdout

    m_lin = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    with pytest.raises(ValueError):
        MuonWithZipSRAux(
            m_lin,
            muon_lr=1e-3,
            aux_lr=1e-3,
            muon_momentum_mode="4bit",  # type: ignore[arg-type]
            use_triton=False,
        )
    banned = ("polar" + "_express", "cautious" + "_muon", "muon" + "_4bit")
    hits = [
        f"{p.name}:{tok}"
        for p in SRC_ROOT.rglob("*.py")
        if "__pycache__" not in p.parts
        for tok in banned
        if tok in p.read_text(encoding="utf-8").lower()
    ]
    assert not hits, hits
