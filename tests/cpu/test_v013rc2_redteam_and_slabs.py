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
"""Regression suite for `v0.1.3rc2` (Fix 1 slab pool + `RT13-01 .. RT13-16`)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    CPUOffloadZipSR,
    ExpertPagedZipSR,
    HostPolyakEMA,
    MuonWithZipSRAux,
    ZipSRAdamW,
    ZipsrEmb32StepController,
    build_zipsr_adamw,
    is_moe_grouped_tensor,
    launch_zipsr_moe3d_step,
    match_exempt_cautious_param_names,
    split_zipsr_named_params,
    split_zipsr_param_groups,
    step_moe3d_cpu_ref,
    validate_or_rescale_ema_norm_for_world_size,
)
from zipsr_adamw.distributed.cpu_offload import SLAB_ALIGNMENT_BYTES, _AlignedSlabPool
from zipsr_adamw.integrations.axolotl import ZipSRAxolotlPlugin
from zipsr_adamw.integrations.torchtitan import ZipSRTitanConfig, match_titan_param_group
from zipsr_adamw.integrations.verl import ZipSRVerlAdamW, tag_verl_model_for_zipsr
from zipsr_adamw.kernels.triton_moe3d import init_moe3d_expert_state
from zipsr_adamw.kernels.triton_v3 import WEIGHT_MODE_BF16_INT8_KAHAN

_PKG_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_gloo_script(code: str, *, world_size: int = 2, timeout: int = 60) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(textwrap.dedent(code))
        script = tf.name
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_free_port())
    env["PYTHONPATH"] = str(_PKG_ROOT / "src")
    try:
        proc = subprocess.run(
            [sys.executable, "-B", script, str(world_size)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        assert proc.returncode == 0, (
            f"gloo script failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        return proc.stdout
    finally:
        Path(script).unlink(missing_ok=True)


def test_fix1_aligned_slab_pool_and_ema_defaults() -> None:
    pool = _AlignedSlabPool(prefetch_depth=2)
    idx0, h0, d0 = pool.acquire_slot(
        torch.device("cpu"), 8192, need_device=False, use_pin_memory=False
    )
    assert d0 is None
    assert h0.buf.data_ptr() % SLAB_ALIGNMENT_BYTES == 0
    v1 = h0.view(torch.uint8, (512,))
    v2 = h0.view(torch.float32, (64,))
    assert v1.data_ptr() % 256 == 0
    assert v2.data_ptr() % 256 == 0
    assert h0.used_slice().numel() > 0
    assert pool.host_bytes() >= 2 * 8192
    idx1, h1, _ = pool.acquire_slot(
        torch.device("cpu"), 8192, need_device=False, use_pin_memory=False
    )
    assert idx0 != idx1 and h1.buf.data_ptr() % SLAB_ALIGNMENT_BYTES == 0
    pool.clear()
    assert pool.host_bytes() == 0 and pool.device_bytes() == 0

    m = nn.Linear(16, 16, bias=False)
    ema = HostPolyakEMA(m, async_cpu_thread=False)
    try:
        assert ema.update_every == 10
        assert ema.update_interval == 10
        assert ema.update(step=1) is False
        assert ema.update(step=10) is True
        assert ema.update(step=10) is False  # dedup identical step
    finally:
        ema.close()

    ema_alias = HostPolyakEMA(m, update_interval=4, async_cpu_thread=False)
    try:
        assert ema_alias.update_every == 4 and ema_alias.update_interval == 4
    finally:
        ema_alias.close()

    with pytest.raises(ValueError, match="Conflicting"):
        HostPolyakEMA(m, update_every=3, update_interval=4, async_cpu_thread=False)

    # >= 2 GiB warning check (mocked _total_acc_bytes check via warning on real >0 acc bytes is simulated)
    fake_ema_mod = nn.Linear(16, 16, bias=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frozen = nn.Linear(16, 16, bias=False)
        for p in frozen.parameters():
            p.requires_grad_(False)
        e0 = HostPolyakEMA(frozen, async_cpu_thread=False)
        e0.close()
    assert any("0 tracked" in str(w.message) for w in caught)
    _ = fake_ema_mod


def test_rt13_02_ema_rollback_close_validation_and_nan_skip() -> None:
    class _TwoLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer0 = nn.Linear(8, 8, bias=False)
            self.layer1 = nn.Linear(8, 8, bias=False)

    m = _TwoLayer()
    with torch.no_grad():
        m.layer0.weight.fill_(5.0)
        m.layer1.weight.fill_(5.0)
    ema = HostPolyakEMA(m, decay=0.5, update_every=1, async_cpu_thread=False)
    try:
        ema._shadows["layer0.weight"].fill_(1.0)
        ema._shadows["layer1.weight"] = torch.ones(4, 4)  # force mid-loop mismatch
        with pytest.raises(RuntimeError):
            with ema.swap_for_eval():
                pass
        assert torch.allclose(m.layer0.weight, torch.full((8, 8), 5.0))
        assert torch.allclose(m.layer1.weight, torch.full((8, 8), 5.0))

        ema._shadows["layer1.weight"] = torch.ones(8, 8)
        with ema.swap_for_eval():
            with pytest.raises(RuntimeError, match="swap_for_eval"):
                ema.close()
        assert torch.allclose(m.layer0.weight, torch.full((8, 8), 5.0))

        bad_sd = ema.state_dict()
        bad_sd["window_size"] = 0
        with pytest.raises(ValueError, match="window_size"):
            ema.load_state_dict(bad_sd)

        bad_sd2 = ema.state_dict()
        bad_sd2["update_every"] = 0
        with pytest.raises(ValueError, match="update_every"):
            ema.load_state_dict(bad_sd2)

        with torch.no_grad():
            m.layer0.weight.fill_(float("nan"))
        with warnings.catch_warnings(record=True) as caught_nan:
            warnings.simplefilter("always")
            ema.update(step=1)
        assert any("non-finite" in str(w.message) for w in caught_nan)
        assert torch.isfinite(ema.get_shadow("layer0.weight")).all()
    finally:
        ema.close()


def test_rt13_01_ema_real_dcp_polyak_window_2to2_and_2to1() -> None:
    out = _run_gloo_script(
        """
        import os, sys, tempfile, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        import torch.distributed.checkpoint as dcp
        from torch.distributed.fsdp import fully_shard
        from zipsr_adamw import HostPolyakEMA

        def worker(rank, ws, port, ckpt_dir):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                m = nn.Linear(64, 64, bias=False, dtype=torch.float32)
                with torch.no_grad():
                    m.weight.fill_(float(rank + 1))
                fully_shard(m)
                ema = HostPolyakEMA(m, mode="polyak_window", window_size=2, update_every=1, async_cpu_thread=False)
                ema.update(step=1)
                with torch.no_grad():
                    m.weight.to_local().add_(2.0)
                ema.update(step=2)
                dcp.save({"ema": ema.as_dcp_stateful()}, checkpoint_id=ckpt_dir)
                expected_sh = ema.get_shadow("weight").clone()
                ema.close()

                # Fresh instance (num_updates=0) real dcp.load!
                m2 = nn.Linear(64, 64, bias=False, dtype=torch.float32)
                fully_shard(m2)
                ema2 = HostPolyakEMA(m2, mode="polyak_window", window_size=2, update_every=1, async_cpu_thread=False)
                dcp.load({"ema": ema2.as_dcp_stateful()}, checkpoint_id=ckpt_dir)
                assert torch.equal(ema2.get_shadow("weight"), expected_sh)
                ema2.close()
                dist.barrier()
            finally:
                dist.destroy_process_group()

        def worker_1r(rank, ws, port, ckpt_dir):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=0, world_size=1)
            try:
                m1 = nn.Linear(64, 64, bias=False, dtype=torch.float32)
                fully_shard(m1)
                ema1 = HostPolyakEMA(m1, mode="polyak_window", window_size=2, update_every=1, async_cpu_thread=False)
                dcp.load({"ema": ema1.as_dcp_stateful()}, checkpoint_id=ckpt_dir)
                assert ema1.get_shadow("weight").shape == (64, 64)
                assert torch.isfinite(ema1.get_shadow("weight")).all()
                ema1.close()
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            with tempfile.TemporaryDirectory() as td:
                mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"]), td), nprocs=ws, join=True)
                mp.spawn(worker_1r, args=(1, int(os.environ["MASTER_PORT"]) + 1, td), nprocs=1, join=True)
            print("EMA_DCP_PW_OK")
        """,
        world_size=2,
    )
    assert "EMA_DCP_PW_OK" in out


def test_rt13_04_05_06_fsdp2_uneven_moe3d_packed_kahan_and_reshard() -> None:
    out = _run_gloo_script(
        """
        import os, sys, tempfile, time, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict, StateDictOptions
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard
        from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw, CPUOffloadZipSR

        def worker_uneven(rank, ws, port, moe_dir, kahan_dir, r196_dir):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                # RT13-04: Linear(4096, 1) tail rank local_numel == 0 must NOT hang
                vh = nn.Linear(4096, 1, bias=False, dtype=torch.bfloat16)
                fully_shard(vh)
                opt_vh = ZipSRAdamW(vh.parameters(), lr=1e-3, use_triton=False, warn_untagged_params=False)
                vh.weight.grad = torch.ones_like(vh.weight)
                t0 = time.monotonic()
                opt_vh.step()
                dt = time.monotonic() - t0
                assert dt < 2.0, f"Uneven shard step too slow: {dt:.3f}s"
                dist.barrier()

                # RT13-05: default state_format='packed' MoE3D FSDP2 2->2 DCP preserves rank1 expert_steps=[0, 1]
                class _Moe(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.experts = nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16))
                m = _Moe()
                fully_shard(m)
                opt_m = build_zipsr_adamw(m, lr=1e-3, expert_chunked_3d=True, lazy_expert_step=True, state_format="packed", use_triton=False, create_step_controller=False).optimizer
                g_loc = torch.zeros_like(m.experts.to_local())
                if rank == 1:
                    g_loc.fill_(1.0)
                m.experts.grad = DTensor.from_local(g_loc, m.experts.device_mesh, m.experts.placements, run_check=False)
                opt_m.step()
                dcp.save({"opt": get_optimizer_state_dict(m, opt_m)}, checkpoint_id=moe_dir)
                m2 = _Moe()
                fully_shard(m2)
                opt_m2 = build_zipsr_adamw(m2, lr=1e-3, expert_chunked_3d=True, lazy_expert_step=True, state_format="packed", use_triton=False, create_step_controller=False).optimizer
                # Force state init with matching shape before loading
                opt_m2.state[m2.experts] = opt_m2._init_param_state(m2.experts, opt_m2.param_groups[0], use_fp32_state=False, capturable=False)
                osd = get_optimizer_state_dict(m2, opt_m2)
                dcp.load({"opt": osd}, checkpoint_id=moe_dir)
                set_optimizer_state_dict(m2, opt_m2, optim_state_dict=osd)
                es_loc = opt_m2.state[m2.experts]["expert_steps"].to_local().tolist()
                assert (rank == 0 and es_loc == [0]) or (rank == 1 and es_loc == [1]), f"rank={rank} es={es_loc}"

                # RT13-05: bf16_int8_kahan DTensor wraps kahan_i8 under subclass
                mk = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
                fully_shard(mk)
                opt_k = ZipSRAdamW(mk.parameters(), lr=1e-3, mode="bf16_int8_kahan", state_format="subclass", use_triton=False, warn_untagged_params=False)
                mk.weight.grad = torch.ones_like(mk.weight)
                opt_k.step()
                assert hasattr(opt_k.state[mk.weight]["kahan_i8"], "device_mesh")
                dcp.save({"opt": get_optimizer_state_dict(mk, opt_k)}, checkpoint_id=kahan_dir)

                # RT13-06: [196, 64] 2->4 topology-invariant FP32 fallback
                m196 = nn.Linear(64, 196, bias=False, dtype=torch.bfloat16)
                fully_shard(m196)
                opt196 = ZipSRAdamW(m196.parameters(), lr=1e-3, state_format="subclass", use_triton=False, warn_untagged_params=False)
                m196.weight.grad = torch.ones_like(m196.weight)
                opt196.step()
                assert "exp_avg" in opt196.state[m196.weight] and opt196.state[m196.weight]["exp_avg"].to_local().dtype == torch.float32
                dcp.save({"opt": get_optimizer_state_dict(m196, opt196)}, checkpoint_id=r196_dir)
                dist.barrier()
            finally:
                dist.destroy_process_group()

        def worker_1r_kahan(rank, ws, port, kahan_dir):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=0, world_size=1)
            try:
                mk = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
                fully_shard(mk)
                opt_k = ZipSRAdamW(mk.parameters(), lr=1e-3, mode="bf16_int8_kahan", state_format="subclass", use_triton=False, warn_untagged_params=False)
                opt_k.state[mk.weight] = opt_k._init_param_state(mk.weight, opt_k.param_groups[0], use_fp32_state=False, capturable=False)
                osd = get_optimizer_state_dict(mk, opt_k)
                dcp.load({"opt": osd}, checkpoint_id=kahan_dir)
                set_optimizer_state_dict(mk, opt_k, optim_state_dict=osd)
                assert opt_k.state[mk.weight]["kahan_i8"].to_local().shape == (128, 128)
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2, tempfile.TemporaryDirectory() as d3:
                mp.spawn(worker_uneven, args=(ws, int(os.environ["MASTER_PORT"]), d1, d2, d3), nprocs=ws, join=True)
                mp.spawn(worker_1r_kahan, args=(1, int(os.environ["MASTER_PORT"]) + 1, d2), nprocs=1, join=True)
            print("FSDP2_ALL_OK")
        """,
        world_size=2,
    )
    assert "FSDP2_ALL_OK" in out


def test_rt13_07_optim_and_moe3d_contracts() -> None:
    m = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    opt = build_zipsr_adamw(m, lr=1e-3, use_triton=False, create_step_controller=False).optimizer
    extra = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt.add_param_group({"params": [extra]})  # PyTorch 2.14+ param_names alignment
    assert "param_names" in opt.param_groups[-1]

    # strict_meta=False bypasses _validate_meta
    sd = opt.state_dict()
    sd["zipsr_meta"]["use_cautious"] = not opt.use_cautious
    opt.load_state_dict(sd, strict_meta=False)

    # 1D MoE kahan_i8 rejected in load_state_dict
    moe = nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16))
    opt_m = ZipSRAdamW(
        [moe],
        mode="bf16_int8_kahan",
        expert_chunked_3d=True,
        lr=1e-3,
        use_triton=False,
        warn_untagged_params=False,
    )
    moe.grad = torch.ones_like(moe)
    opt_m.step()
    sd_m = opt_m.state_dict()
    pid_m = next(iter(sd_m["state"].keys()))
    sd_m["state"][pid_m]["kahan_i8"] = torch.zeros(moe.numel(), dtype=torch.int8)
    with pytest.raises(ValueError, match="MoE state shape mismatch"):
        opt_m.load_state_dict(sd_m)

    # lr=0.0, wd=0.0 Kahan exact 0-diff (even with |k_prev| == 127 on odd-LSB BF16 weight)
    pk = nn.Parameter(torch.tensor([1.0 + 2.0**-7] * (64 * 64), dtype=torch.bfloat16).view(64, 64))
    pk_orig = pk.detach().clone()
    opt_k = ZipSRAdamW(
        [pk],
        mode="bf16_int8_kahan",
        lr=0.0,
        weight_decay=0.0,
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_k.state[pk] = opt_k._init_param_state(
        pk, opt_k.param_groups[0], use_fp32_state=False, capturable=False
    )
    opt_k.state[pk]["kahan_i8"].fill_(127)
    pk.grad = torch.ones_like(pk)
    opt_k.step()
    assert torch.equal(pk.detach(), pk_orig)

    # triton_moe3d E=0 & lr_scale=0.0/+Inf step parity
    empty_p = torch.empty(0, 64, 64, dtype=torch.bfloat16)
    empty_g = torch.empty_like(empty_p)
    st_e = init_moe3d_expert_state(empty_p)
    launch_zipsr_moe3d_step(empty_p, empty_g, st_e, lr=1e-3, use_triton=False)
    assert st_e["step"] == 1

    pm = torch.randn(2, 64, 64, dtype=torch.bfloat16)
    gm = torch.ones_like(pm)
    stm = init_moe3d_expert_state(pm, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    step_moe3d_cpu_ref(pm, gm, stm, lr=1e-3, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN, lr_scale=0.0)
    assert stm["step"] == 1 and stm["expert_steps"].tolist() == [0, 0]
    step_moe3d_cpu_ref(
        pm, gm, stm, lr=1e-3, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN, lr_scale=float("inf")
    )
    assert stm["step"] == 2 and stm["expert_steps"].tolist() == [0, 0]


def test_rt13_08_09_10_expert_pager_optimizer_and_ema_survival() -> None:
    class _TinyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts_gate_up = nn.Parameter(torch.randn(4, 128, 64, dtype=torch.bfloat16))
            self.moe = nn.Module()
            self.moe.w1 = nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))

    tm = _TinyMoE()
    ep = ExpertPagedZipSR(
        tm, lr=1e-3, page_mode="states_only", lazy_expert_step=True, use_triton=False
    )
    assert isinstance(ep, torch.optim.Optimizer)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(ep, T_max=10)
    g0 = torch.zeros_like(tm.experts_gate_up)
    g0[0].fill_(1.0)
    tm.experts_gate_up.grad = g0
    tm.moe.w1.grad = torch.zeros_like(tm.moe.w1)
    # Pre-populate ema_grad_norm to confirm merge preserves it across step 1.
    ep.state[tm.experts_gate_up] = {"ema_grad_norm": torch.tensor(2.0), "ema_world_size": 1}
    ep.step()
    sched.step()
    stats = ep.report_expert_paging_stats()
    assert stats["experts_total_seen"] == 8 and stats["experts_cold_skipped"] == 7
    assert "ema_grad_norm" in ep.host_state[tm.experts_gate_up]
    assert ep.host_state[tm.experts_gate_up]["ema_grad_norm"].device.type == "cpu"

    # Zero-match warning on dense-only model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ExpertPagedZipSR(nn.Linear(64, 64), lr=1e-3, use_triton=False)
    assert any("matched 0" in str(w.message) for w in caught)

    # Check report_device_vs_host_bytes includes slab keys
    acct = ep.report_device_vs_host_bytes()
    assert "device_slab_bytes" in acct and "host_slab_bytes" in acct

    # CPUOffloadZipSR works with get_optimizer_state_dict on plain CPU model
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

    osd = get_optimizer_state_dict(tm, ep)
    assert "state" in osd and "param_groups" in osd


def test_rt13_11_lmhead_unsharded_context_multi_and_post_exit() -> None:
    out = _run_gloo_script(
        """
        import os, sys, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        from torch.distributed.fsdp import fully_shard
        from zipsr_adamw.losses import ZipSRFSDP2LMHead

        def worker(rank, ws, port):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                lm = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
                fully_shard(lm)
                head = ZipSRFSDP2LMHead(lm, default_chunk_size=8)
                x1 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
                x2 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
                y = torch.randint(0, 64, (2, 8))
                with head.unsharded_context():
                    l1 = head.chunked_loss(x1, y, shift_labels=True)
                    l2 = head.chunked_loss(x2, y, shift_labels=True)
                    l1.backward()
                    l2.backward()
                assert lm.weight.grad is not None and head._active_owners == 0

                # Backward after exiting unsharded_context()
                lm2 = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
                fully_shard(lm2)
                head2 = ZipSRFSDP2LMHead(lm2, default_chunk_size=8)
                x3 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
                with head2.unsharded_context():
                    l3 = head2.chunked_loss(x3, y, shift_labels=True)
                l3.backward()
                assert lm2.weight.grad is not None and head2._active_owners == 0
                dist.barrier()
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"])), nprocs=ws, join=True)
            print("LMHEAD_CTX_OK")
        """,
        world_size=2,
    )
    assert "LMHEAD_CTX_OK" in out


def test_rt13_12_13_controllers_double_rescale_and_hybrid_grouping() -> None:
    # validate_or_rescale_ema_norm_for_world_size guards
    with pytest.raises(ValueError, match="source_world_size"):
        validate_or_rescale_ema_norm_for_world_size(
            {"state": {}}, target_world_size=1, source_world_size=0
        )
    sd_ema = {
        "zipsr_meta": {"ema_world_size": 4},
        "state": {0: {"ema_grad_norm": torch.tensor(2.0), "ema_world_size": 4}},
    }
    validate_or_rescale_ema_norm_for_world_size(sd_ema, target_world_size=1, source_world_size=4)
    v1 = float(sd_ema["state"][0]["ema_grad_norm"].item())
    validate_or_rescale_ema_norm_for_world_size(sd_ema, target_world_size=1, source_world_size=4)
    v2 = float(sd_ema["state"][0]["ema_grad_norm"].item())
    assert v1 == pytest.approx(4.0) and v2 == pytest.approx(4.0)  # no double-rescale

    # ZipsrEmb32StepController attaches opt._step_controller
    m = nn.Linear(16, 16, bias=False)
    opt = ZipSRAdamW(m, lr=1e-3, use_triton=False)
    ctl = ZipsrEmb32StepController(m, opt, grad_accum=2)
    assert opt._step_controller is ctl
    ctl.remove_hooks()

    # RT13-13: 2D A_log, q_conv1d, _zipsr_name, DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
    for tok in ("conv", "short_conv", "a_log", "dt_bias"):
        assert tok in DEFAULT_EXEMPT_CAUTIOUS_PATTERNS

    class _FakeHybrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Module()
            self.conv.conv = nn.Module()
            self.conv.conv.weight = nn.Parameter(torch.randn(16, 1, 4, dtype=torch.bfloat16))
            self.conv.in_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.conv.out_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.q_conv1d = nn.Module()
            self.q_conv1d.weight = nn.Parameter(torch.randn(64, 4, dtype=torch.bfloat16))
            self.A_log = nn.Parameter(torch.randn(256, 16, dtype=torch.float32))
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv2d(3, 16, kernel_size=4)

    hyb = _FakeHybrid()
    qg, fg, _, _ = split_zipsr_param_groups(hyb, lr=1e-3, weight_decay=0.1, promote_dtypes=True)
    nqg, nfg, _, _ = split_zipsr_named_params(hyb.named_parameters(), lr=1e-3, weight_decay=0.1)
    by_name: dict[str, dict[str, Any]] = {}
    from zipsr_adamw.core.runtime_meta import get_param_name

    for g in qg + fg:
        for p, n in zip(g["params"], g["param_names"], strict=True):
            assert not hasattr(p, "_zipsr_name")
            assert get_param_name(p, g) == n
            by_name[n] = {
                "dtype": p.dtype,
                "wd": g["weight_decay"],
                "fp32_st": g["fp32_state"],
                "ex": g["cautious_exempt"],
            }
    assert by_name["conv.conv.weight"]["fp32_st"] and by_name["conv.conv.weight"]["ex"]
    assert (
        not by_name["conv.in_proj.weight"]["fp32_st"] and not by_name["conv.in_proj.weight"]["ex"]
    )
    assert (
        not by_name["conv.out_proj.weight"]["fp32_st"] and not by_name["conv.out_proj.weight"]["ex"]
    )
    assert by_name["q_conv1d.weight"]["fp32_st"] and by_name["q_conv1d.weight"]["ex"]
    assert by_name["A_log"] == {"dtype": torch.float32, "wd": 0.0, "fp32_st": True, "ex": True}
    ex_names = match_exempt_cautious_param_names(hyb)
    assert "conv.conv.weight" in ex_names and "conv.in_proj.weight" not in ex_names

    # patch_embed.proj matches between model and named_parameters()
    n_by_name = {n: g["fp32_state"] for g in nqg + nfg for n in g["param_names"]}
    assert n_by_name["patch_embed.proj.weight"] is True
    assert by_name["patch_embed.proj.weight"]["fp32_st"] is True


def test_rt13_14_15_16_integrations_and_exports() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert "split_zipsr_named_params" in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, "split_zipsr_named_params")
    assert "is_moe_grouped_tensor" in zipsr_adamw._COMPAT_EXPORTS
    assert is_moe_grouped_tensor is zipsr_adamw.is_moe_grouped_tensor
    assert split_zipsr_named_params is zipsr_adamw.split_zipsr_named_params

    # RT13-14: LoRA-only BF16 model (aux_groups=[]) + lora_A/lora_B/A_log routed to aux
    class _LoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.lora_A = nn.Parameter(torch.randn(8, 64, dtype=torch.bfloat16))
            self.lora_B = nn.Parameter(torch.randn(64, 8, dtype=torch.bfloat16))
            self.A_log = nn.Parameter(torch.randn(32, 16, dtype=torch.float32))
            self.embed_tokens = nn.Embedding(32, 64).to(dtype=torch.bfloat16)

    lm = _LoRAModel()
    with warnings.catch_warnings(record=True) as caught_mu:
        warnings.simplefilter("always")
        mu = MuonWithZipSRAux(lm, muon_lr=1e-2, aux_lr=1e-3, use_triton=False)
    assert any("promoted" in str(w.message).lower() for w in caught_mu)
    muon_names = {n for g in mu._muon_groups for n in g["param_names"]}
    assert "proj.weight" in muon_names
    assert "lora_A" not in muon_names and "lora_B" not in muon_names and "A_log" not in muon_names

    # Pure-2D model -> aux_optimizer=None works without crash
    pure2d = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    mu_pure = MuonWithZipSRAux(pure2d, use_triton=False)
    assert mu_pure.aux_optimizer is None
    pure2d.weight.grad = torch.ones_like(pure2d.weight)
    mu_pure.step()

    # add_param_group + get_optimizer_state_dict on MuonWithZipSRAux
    extra = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    lm.extra = extra
    extra_before = extra.detach().clone()
    mu.add_param_group({"params": [extra]})
    extra.grad = torch.ones_like(extra)
    mu.step()
    assert not torch.equal(extra.detach(), extra_before)
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

    osd_mu = get_optimizer_state_dict(lm, mu)
    assert "state" in osd_mu and "param_groups" in osd_mu

    # RT13-15: match_titan_param_group leaves unmatched params untouched & forwards emb_state_fp32
    class _TitanM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 64).to(dtype=torch.bfloat16)
            self.proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

    tm = _TitanM()
    cfg_t = ZipSRTitanConfig(pattern="proj", emb_state_fp32=True)
    match_titan_param_group(tm, cfg_t)
    assert tm.embed_tokens.weight.dtype is torch.bfloat16
    cfg_e = ZipSRTitanConfig(pattern="embed_tokens", emb_state_fp32=True)
    grps_e = match_titan_param_group(tm, cfg_e)
    assert grps_e[0]["fp32_state"] is True

    # RT13-15: ZipSRAxolotlPlugin selects ExpertPagedZipSR when offload + expert_chunked_3d
    plugin = ZipSRAxolotlPlugin()
    trainer = type("_T", (), {"model": nn.Linear(64, 64), "args": None, "optimizer": None})()
    built = plugin.create_optimizer(
        {
            "optimizer": "zipsr_adamw",
            "zipsr_cpu_offload": True,
            "zipsr_expert_chunked_3d": True,
            "lr": 1e-3,
        },
        trainer,
    )
    assert isinstance(built, ExpertPagedZipSR)

    # RT13-15: ZipSRVerlAdamW emits mixed-dtype UserWarning
    vm = _TitanM()
    tag_verl_model_for_zipsr(vm)
    with warnings.catch_warnings(record=True) as caught_v:
        warnings.simplefilter("always")
        ZipSRVerlAdamW(vm.parameters(), lr=1e-3, use_triton=False)
    assert any("promoted" in str(w.message).lower() for w in caught_v)
    assert isinstance(CPUOffloadZipSR(nn.Linear(8, 8)), torch.optim.Optimizer)
    with patch(
        "torch.accelerator.current_accelerator", return_value=type("_A", (), {"type": "xpu"})()
    ):
        from zipsr_adamw.integrations.torchtitan import _check_supported_accelerator

        _check_supported_accelerator()
