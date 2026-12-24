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
"""CPU regression suite closing all 10 `redteam-v021` blockers (`RT021-01..10`)."""

from __future__ import annotations

import gc
import inspect
import os
import pickle
import socket
import subprocess
import sys
import tempfile
import types
import weakref
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import (
    CPUOffloadZipSR,
    ExpertPagedZipSR,
    HostPolyakEMA,
    LayerPagedZipSR,
    ZipSRAdamW,
    ZipSRMonitor,
)
from zipsr_adamw.core import step_dispatch
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.distributed.fsdp2_controller import FSDP2StepInBackwardController
from zipsr_adamw.distributed.moe_weight_hooks import ExpertLRUCache
from zipsr_adamw.distributed.replica_patrol import HSDPReplicaHashPatrol
from zipsr_adamw.integrations.fp8_cache import (
    FP8EpilogueTarget,
    _current_param_step,
    attach_torchao_fp8_epilogue,
    make_precomputed_fp8_weight_cls,
)
from zipsr_adamw.losses import (
    ZipSRFSDP2LMHead,
    chunked_linear_cross_entropy,
    chunked_per_token_logps_and_entropy,
)
from zipsr_adamw.monitor import CallbackSink


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeAO5ArgWeight(torch.Tensor):
    """Top-level picklable mock matching PyTorch 2.6+ 5-arg `fsdp_pre_all_gather` contract."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeAO5ArgWeight:
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=False)

    def fsdp_pre_all_gather(
        self, mesh: Any, orig_size: Any, contiguous_orig_stride: Any, module: Any, mp_policy: Any
    ) -> Any:
        return (self,), ()

    def fsdp_post_all_gather(
        self, all_gather_outputs: Any, metadata: Any, param_dtype: torch.dtype, *, out: Any = None
    ) -> Any:
        if out is not None:
            out.copy_(all_gather_outputs[0])
            return None
        return all_gather_outputs[0], all_gather_outputs


def _fsdp2_5arg_worker(rank: int, ws: int, port: int) -> None:
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import init_device_mesh

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        sub_cls = make_precomputed_fp8_weight_cls(_FakeAO5ArgWeight)
        assert len(inspect.signature(sub_cls.fsdp_pre_all_gather).parameters) == 6
        lin = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
        fully_shard(lin, mesh=mesh)
        lin.weight._local_tensor = sub_cls(lin.weight._local_tensor)  # type: ignore[attr-defined]
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        y = lin(x)
        assert torch.isfinite(y).all()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rt021_01_fsdp2_5arg_pickle_and_assign_true_no_leak() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    assert zipsr_adamw.__version__ == "0.2.8.4"

    # 1. Fresh-process pickle.loads works without pre-calling make_precomputed_fp8_weight_cls.
    sub_cls = make_precomputed_fp8_weight_cls(_FakeAO5ArgWeight)
    w_inst = sub_cls(torch.randn(16, 128, dtype=torch.bfloat16))
    raw_bytes = pickle.dumps(w_inst)
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    test_dir = str(Path(__file__).resolve().parent)
    child_code = f"import pickle; obj = pickle.loads({raw_bytes!r}); assert hasattr(obj, 'fsdp_pre_all_gather'); print('OK')"
    child_env = {
        **os.environ,
        "PYTHONPATH": f"{src_dir}:{test_dir}",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cp = subprocess.run(
        [sys.executable, "-B", "-c", child_code],
        env=child_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert cp.stdout.strip() == "OK"

    # 2. load_state_dict(assign=True) rebinds subclass and leaves zero strong refs to old weight.
    fake_mod = types.ModuleType("torchao.float8.fsdp_utils")
    fake_mod.WeightWithDynamicFloat8CastTensor = _FakeAO5ArgWeight  # type: ignore[attr-defined]
    fake_f8 = types.ModuleType("torchao.float8")
    fake_f8.fsdp_utils = fake_mod  # type: ignore[attr-defined]
    fake_root = types.ModuleType("torchao")
    fake_root.float8 = fake_f8  # type: ignore[attr-defined]
    with mock.patch.dict(
        sys.modules,
        {"torchao": fake_root, "torchao.float8": fake_f8, "torchao.float8.fsdp_utils": fake_mod},
    ):

        class _Mod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(
                    _FakeAO5ArgWeight(torch.randn(64, 128, dtype=torch.bfloat16))
                )

        dm = _Mod()
        old_w_ref = weakref.ref(dm.weight)
        opt = ZipSRAdamW(
            dm.parameters(), lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
        )
        h = attach_torchao_fp8_epilogue(
            dm, opt, mode="fp8_tensorwise", module_predicate=lambda m: m is dm
        )
        new_w = _FakeAO5ArgWeight(torch.randn(64, 128, dtype=torch.bfloat16))
        dm.load_state_dict({"weight": new_w}, assign=True)
        opt.param_groups[0]["params"][0] = dm.weight
        opt._rebuild_param_index_cache()
        for hk in dm._forward_pre_hooks.values():
            hk(dm, (torch.randn(1, 128, dtype=torch.bfloat16),))
        dm.weight.grad = torch.ones_like(dm.weight) * 0.1
        opt.step()
        gc.collect()
        assert isinstance(dm.weight, sub_cls)
        assert getattr(dm.weight, "_precomputed_fp8_data", None) is not None
        assert old_w_ref() is None
        h.detach()

    # 3. Real 2-rank PyTorch FSDP2 fully_shard forward with 5-arg subclass mock.
    mp.spawn(_fsdp2_5arg_worker, args=(2, _free_port()), nprocs=2, join=True)


def _tp_save_worker(
    rank: int, ws: int, port: int, ckpt_dir: str, state_fmt: str, cols: int, expect_fp32: bool
) -> None:
    from torch.distributed.tensor import DTensor, Shard, init_device_mesh

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        w_global = torch.full((128, cols), 0.5, dtype=torch.bfloat16)
        g_global = torch.empty((128, cols), dtype=torch.bfloat16)
        half = cols // 2
        g_global[:, :half] = 1.0
        g_global[:, half:] = -2.0

        class _TPMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                w_loc = w_global.chunk(ws, dim=1)[rank].contiguous()
                self.w = nn.Parameter(DTensor.from_local(w_loc, mesh, [Shard(1)]))

        m = _TPMod()
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-2, min_numel=128, use_triton=False, state_format=state_fmt
        )
        assert opt._should_use_fp32_state(m.w, opt.param_groups[0]) is expect_fp32
        g_loc = g_global.chunk(ws, dim=1)[rank].contiguous()
        m.w.grad = DTensor.from_local(g_loc, mesh, [Shard(1)])
        opt.step()

        ad = AsyncZipSRCheckpointAdapter(m, opt, use_pinned_mem=False)
        try:
            ad.async_save(ckpt_dir).result()
        finally:
            ad.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _tp_load_worker(
    rank: int, ws: int, port: int, ckpt_dir: str, out_file: str, state_fmt: str, cols: int
) -> None:
    from torch.distributed.tensor import DTensor, Shard, init_device_mesh

    from zipsr_adamw.quant import NF4_LEVELS_TUPLE, dequantize_table_block128, make_codebook_tensor

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    try:
        mesh = init_device_mesh("cpu", (ws,))

        class _TPMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                w_loc = torch.zeros((128, cols // ws), dtype=torch.bfloat16)
                self.w = nn.Parameter(DTensor.from_local(w_loc, mesh, [Shard(1)]))

        m = _TPMod()
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-2, min_numel=128, use_triton=False, state_format=state_fmt
        )
        ad = AsyncZipSRCheckpointAdapter(m, opt, use_pinned_mem=False)
        try:
            ad.load(ckpt_dir)
        finally:
            ad.close()
        st = opt.state[m.w]
        if "exp_avg" in st:
            ea = st["exp_avg"].to_local() if hasattr(st["exp_avg"], "to_local") else st["exp_avg"]
            if hasattr(ea, "codes"):
                cb = make_codebook_tensor(NF4_LEVELS_TUPLE, torch.device("cpu"))
                m_deq = dequantize_table_block128(ea.codes, ea.scale, cb, 128 * (cols // ws)).view(
                    128, cols // ws
                )
            else:
                m_deq = ea.float()
        else:
            cb = make_codebook_tensor(NF4_LEVELS_TUPLE, torch.device("cpu"))
            m_deq = dequantize_table_block128(
                st["m_q"], st["m_scale"], cb, 128 * (cols // ws)
            ).view(128, cols // ws)
        torch.save({"m_deq": m_deq}, f"{out_file}.{rank}")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rt021_02_tp_shard1_4bit_and_fail_closed_fp32() -> None:
    from zipsr_adamw.quant import NF4_LEVELS_TUPLE, dequantize_table_block128, make_codebook_tensor

    with tempfile.TemporaryDirectory(prefix="rt021_tp_") as td:
        # 1. Block-aligned TP=4 -> TP=2 on (128, 512) (C_loc=128 -> 256) with 4-bit state.
        for fmt in ("packed", "subclass"):
            ckpt4 = str(Path(td) / f"tp4_{fmt}")
            out2 = str(Path(td) / f"out2_{fmt}.pt")
            mp.spawn(
                _tp_save_worker, args=(4, _free_port(), ckpt4, fmt, 512, False), nprocs=4, join=True
            )
            mp.spawn(
                _tp_load_worker, args=(2, _free_port(), ckpt4, out2, fmt, 512), nprocs=2, join=True
            )
            m_r0 = torch.load(f"{out2}.0", weights_only=False)["m_deq"]
            m_r1 = torch.load(f"{out2}.1", weights_only=False)["m_deq"]
            assert torch.allclose(m_r0, torch.full_like(m_r0, 0.1), atol=0.02)
            assert torch.allclose(m_r1, torch.full_like(m_r1, -0.2), atol=0.02)

        # 2. TP=2 -> ws=1 (no_dist=True) on (128, 256) (C_loc=128 -> 256) for both formats.
        for fmt in ("packed", "subclass"):
            ckpt2 = str(Path(td) / f"tp2_{fmt}")
            mp.spawn(
                _tp_save_worker, args=(2, _free_port(), ckpt2, fmt, 256, False), nprocs=2, join=True
            )
            m1 = nn.Module()
            m1.w = nn.Parameter(torch.zeros((128, 256), dtype=torch.bfloat16))
            o1 = ZipSRAdamW(
                m1.parameters(), lr=1e-2, min_numel=128, use_triton=False, state_format=fmt
            )
            ad1 = AsyncZipSRCheckpointAdapter(m1, o1, use_pinned_mem=False)
            try:
                ad1.load(ckpt2, no_dist=True)
            finally:
                ad1.close()
            st = o1.state[m1.w]
            cb = make_codebook_tensor(NF4_LEVELS_TUPLE, torch.device("cpu"))
            if fmt == "subclass":
                m_deq = dequantize_table_block128(
                    st["exp_avg"].codes, st["exp_avg"].scale, cb, 128 * 256
                ).view(128, 256)
            else:
                m_deq = dequantize_table_block128(st["m_q"], st["m_scale"], cb, 128 * 256).view(
                    128, 256
                )
            assert torch.allclose(m_deq[:, :128], torch.full((128, 128), 0.1), atol=0.02)
            assert torch.allclose(m_deq[:, 128:], torch.full((128, 128), -0.2), atol=0.02)

        # 3. Unaligned C_loc=64 on TP=4 (128, 256) fails closed to 2D FP32 state.
        ckpt_un = str(Path(td) / "tp4_unaligned")
        out_un = str(Path(td) / "out_un.pt")
        mp.spawn(
            _tp_save_worker,
            args=(4, _free_port(), ckpt_un, "subclass", 256, True),
            nprocs=4,
            join=True,
        )
        mp.spawn(
            _tp_load_worker,
            args=(2, _free_port(), ckpt_un, out_un, "subclass", 256),
            nprocs=2,
            join=True,
        )
        m_u0 = torch.load(f"{out_un}.0", weights_only=False)["m_deq"]
        m_u1 = torch.load(f"{out_un}.1", weights_only=False)["m_deq"]
        assert torch.allclose(m_u0, torch.full_like(m_u0, 0.1), atol=1e-4)
        assert torch.allclose(m_u1, torch.full_like(m_u1, -0.2), atol=1e-4)


def test_rt021_03_cold_offload_pager_unstepped_and_lru_evict() -> None:
    # 1. ExpertLRUCache.evict_param unit check.
    lru = ExpertLRUCache(max_experts=8, max_mb=4)
    lru.put((0, 0, 0), torch.ones(4, 4))
    lru.put((0, 0, 1), torch.ones(4, 4))
    lru.put((0, 1, 0), torch.ones(4, 4))
    assert lru.evict_param(0, 0) == 2
    assert lru.get((0, 0, 0)) is None
    assert lru.get((0, 1, 0)) is not None

    with tempfile.TemporaryDirectory(prefix="rt021_dcp_") as td:
        # 2. Cold CPUOffloadZipSR resume restores optimizer state.
        m1 = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
        o1 = CPUOffloadZipSR(m1.parameters(), lr=1e-2, min_numel=128, use_triton=False)
        m1[0].weight.grad = torch.ones_like(m1[0].weight)
        o1.step()
        ck1 = str(Path(td) / "cpu_off")
        ad1 = AsyncZipSRCheckpointAdapter(m1, o1, use_pinned_mem=False)
        try:
            ad1.async_save(ck1).result()
        finally:
            ad1.close()
        m2 = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
        o2 = CPUOffloadZipSR(m2.parameters(), lr=1e-2, min_numel=128, use_triton=False)
        ad2 = AsyncZipSRCheckpointAdapter(m2, o2, use_pinned_mem=False)
        try:
            ad2.load(ck1, no_dist=True)
        finally:
            ad2.close()
        assert len(o2.state) == 1
        assert int(o2.state[m2[0].weight]["step"]) == 1

        # 3. Cold LayerPagedZipSR resume restores host_state / state.
        class _ToyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(128, 128, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        lm1 = nn.Module()
        lm1.layers = nn.ModuleList([_ToyBlock().to(torch.bfloat16)])
        lo1 = LayerPagedZipSR(lm1, lr=1e-2, min_numel=128, use_triton=False, pin_memory=False)
        lm1.layers[0](torch.ones(2, 128, dtype=torch.bfloat16)).sum().backward()
        lo1.step()
        assert len(lo1.host_state) == 1
        ck_lp = str(Path(td) / "lp")
        ad_lp1 = AsyncZipSRCheckpointAdapter(lm1, lo1, use_pinned_mem=False)
        try:
            ad_lp1.async_save(ck_lp).result()
        finally:
            ad_lp1.close()
        lm2 = nn.Module()
        lm2.layers = nn.ModuleList([_ToyBlock().to(torch.bfloat16)])
        lo2 = LayerPagedZipSR(lm2, lr=1e-2, min_numel=128, use_triton=False, pin_memory=False)
        ad_lp2 = AsyncZipSRCheckpointAdapter(lm2, lo2, use_pinned_mem=False)
        try:
            ad_lp2.load(ck_lp, no_dist=True)
        finally:
            ad_lp2.close()
        assert len(lo2.host_state) == 1
        assert len(lo2.state) == 1

        # 4. ExpertPagedZipSR _lru_cache cleared on load().
        class _ToyMoE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.experts = nn.Module()
                self.experts.gate_up_proj = nn.Parameter(
                    torch.ones((2, 128, 128), dtype=torch.bfloat16)
                )
                self.experts.down_proj = nn.Parameter(
                    torch.ones((2, 128, 128), dtype=torch.bfloat16)
                )

        em = _ToyMoE()
        eo = ExpertPagedZipSR(
            em.named_parameters(),
            lr=1e-2,
            min_numel=128,
            use_triton=False,
            page_mode="weights_and_states",
            model=em,
            pin_memory=False,
        )
        eo._lru_cache = ExpertLRUCache(max_experts=4, max_mb=4)
        eo._lru_cache.put((0, 0, 0), torch.full((128, 128), 99.0))
        ck_ep = str(Path(td) / "ep")
        ade = AsyncZipSRCheckpointAdapter(em, eo, use_pinned_mem=False)
        try:
            ade.async_save(ck_ep).result()
            ade.load(ck_ep, no_dist=True)
        finally:
            ade.close()
        assert eo._lru_cache.get((0, 0, 0)) is None

        # 5. Unstepped parameter (p.grad is None) save -> load succeeds cleanly.
        class _PartialMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tok_emb = nn.Parameter(torch.randn(32, 128, dtype=torch.bfloat16))
                self.proj = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))

        pm = _PartialMod()
        po = ZipSRAdamW(
            pm.parameters(), lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
        )
        pm.proj.grad = torch.ones_like(pm.proj) * 0.1
        po.step()
        ck_p = str(Path(td) / "partial")
        adp = AsyncZipSRCheckpointAdapter(pm, po, use_pinned_mem=False)
        try:
            adp.async_save(ck_p).result()
            pm2 = _PartialMod()
            po2 = ZipSRAdamW(
                pm2.parameters(),
                lr=1e-2,
                min_numel=128,
                use_triton=False,
                warn_untagged_params=False,
            )
            adp2 = AsyncZipSRCheckpointAdapter(pm2, po2, use_pinned_mem=False)
            try:
                adp2.load(ck_p, no_dist=True)
            finally:
                adp2.close()
        finally:
            adp.close()
        assert pm2.proj in po2.state and pm2.tok_emb not in po2.state


def test_rt021_04_delayed_scale_scrub_and_host_step_freshness() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt = ZipSRAdamW(
        m.parameters(), lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_torchao_fp8_epilogue(
        m,
        opt,
        mode="fp8_rowwise",
        module_predicate=lambda mod: isinstance(mod, nn.Linear),
        allow_shadow_cache=True,
    )
    tgt = h.targets[0]
    clean_sd = {"m": {k: v.clone() for k, v in m.state_dict().items()}, "o": opt.state_dict()}

    m[0].weight.grad = torch.full_like(m[0].weight, float("nan"))
    opt.step()
    m.load_state_dict(clean_sd["m"])
    opt.load_state_dict(clean_sd["o"])
    m[0].weight.grad = torch.ones_like(m[0].weight) * 0.01
    opt.step()
    assert torch.isfinite(tgt.row_scale).all()
    assert torch.isfinite(tgt.row_data.float()).all()
    h.detach()

    for inv in (False, True):
        for bad_amax in (float("inf"), 0.0, float("nan")):
            t = FP8EpilogueTarget(
                param=m[0].weight,
                mode="fp8_tensorwise",
                scale_is_inv=inv,
                row_data=torch.zeros_like(m[0].weight, dtype=torch.float8_e4m3fn),
                row_scale=torch.ones((1,), dtype=torch.float32),
                amax_buf=torch.tensor([bad_amax], dtype=torch.float32),
                delayed_scale_update=True,
            )
            t.update_delayed_scale_from_amax()
            assert t.row_scale.item() == 1.0

    # Non-CPU Tensor st["step"] freshness hit rate == 100% via _param_step_host.
    m_sib = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    o_sib = ZipSRAdamW(
        m_sib.parameters(), lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    hs = attach_torchao_fp8_epilogue(
        m_sib,
        o_sib,
        mode="fp8_rowwise",
        module_predicate=lambda mod: isinstance(mod, nn.Linear),
        allow_shadow_cache=True,
    )
    p = m_sib[0].weight
    p.grad = torch.ones_like(p) * 0.1
    o_sib.step_single_param(p, lr_scale=None)
    o_sib.state[p]["step"] = torch.tensor(1.0, device="meta")
    with mock.patch(
        "zipsr_adamw.runtime.kernels.triton_fp8_epilogue.launch_zipsr_fp8_epilogue_step",
        return_value=None,
    ):
        step_dispatch.maybe_dispatch_fp8_epilogue(
            o_sib,
            p,
            p.detach(),
            p.grad.detach(),
            o_sib.state[p],
            lr=1e-2,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            wd=0.0,
            base_seed=42,
            capturable=False,
            eff_mode=0,
            use_cautious=True,
            lr_scale=torch.tensor(0.5),
        )
    o_sib._global_step += 1
    assert hs.targets[0].is_fresh(_current_param_step(o_sib, p)) is True
    hs.detach()


def _fsdp2_monitor_worker(rank: int, ws: int, port: int) -> None:
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import init_device_mesh

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    try:
        mesh = init_device_mesh("cpu", (ws,))

        class _Toy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.l1 = nn.Linear(128, 128, bias=False)
                self.l2 = nn.Linear(128, 128, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.l2(self.l1(x))

        m = _Toy().to(torch.bfloat16)
        fully_shard(m.l1, mesh=mesh)
        fully_shard(m.l2, mesh=mesh)
        fully_shard(m, mesh=mesh)
        flushed_rows: list[dict[str, float]] = []
        mon = ZipSRMonitor(
            device="cpu",
            flush_every=1,
            sinks=[CallbackSink(lambda r, step=0: flushed_rows.append(r))],
        )
        opt = ZipSRAdamW(
            m.parameters(),
            lr=1e-2,
            min_numel=128,
            use_triton=False,
            state_format="auto",
            monitor=mon,
            warn_untagged_params=False,
        )
        ctrl = FSDP2StepInBackwardController(m, opt)
        for _step in range(3):
            with ctrl.microstep_context(0):
                loss = m(torch.randn(2, 128, dtype=torch.bfloat16)).float().sum()
                loss.backward()
            ctrl.finish_step()
            assert opt._monitor_step_begun is False
        assert opt._monitor_step_idx == 3
        assert opt._global_step == 3
        assert len({r["step"] for r in flushed_rows}) == 3
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rt021_05_monitor_flush_moe3d_guard_and_add_param_group() -> None:
    # 1. zipsr_moe3d_shell_kernel early-return guard present for non-finite / negative lr_f.
    moe3d_src = (
        Path(__file__).resolve().parents[2] / "src/zipsr_adamw/core/kernels/shells.py"
    ).read_text(encoding="utf-8")
    assert (
        "if not ((lr_f == lr_f) & (tl.abs(lr_f) < flt_max_f) & (lr_f >= 0.0)):\n        return"
        in moe3d_src
    )

    # 2. ZipSRAdamW.add_param_group validates BEFORE mutating param_groups.
    p1 = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p1], lr=1e-3, use_triton=False, warn_untagged_params=False)
    with pytest.raises(ValueError):
        opt.add_param_group({"params": [p2], "lr": -1.0})
    assert len(opt.param_groups) == 1
    opt.add_param_group({"params": [p2], "lr": 1e-4})
    assert len(opt.param_groups) == 2

    # 3. LayerPagedZipSR.add_param_group delegates cleanly & rejects capturable=True.
    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(128, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    lm = nn.Module()
    lm.layers = nn.ModuleList([_ToyBlock().to(torch.bfloat16)])
    lo = LayerPagedZipSR(lm, lr=1e-3, min_numel=128, use_triton=False, pin_memory=False)
    p3 = nn.Parameter(torch.randn(32, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="capturable"):
        lo.add_param_group({"params": [p3], "capturable": True})
    lo.add_param_group({"params": [p3], "lr": 2e-4})
    assert id(p3) in lo.base_optimizer._param_index_cache

    # 4. FSDP2StepInBackwardController flushes monitor across steps & bumps base_opt._global_step.
    mp.spawn(_fsdp2_monitor_worker, args=(2, _free_port()), nprocs=2, join=True)


def test_rt021_06_post_close_guards_and_init_cleanup() -> None:
    with tempfile.TemporaryDirectory(prefix="rt021_close_") as td:
        m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
        opt = ZipSRAdamW(m.parameters(), lr=1e-2, min_numel=128, use_triton=False)
        m[0].weight.grad = torch.ones_like(m[0].weight)
        opt.step()
        ad = AsyncZipSRCheckpointAdapter(m, opt, use_pinned_mem=False)
        ckpt = str(Path(td) / "c")
        ad.async_save(ckpt).result()
        ad.close()
        with pytest.raises(RuntimeError, match="closed"):
            ad.snapshot_to_slot()
        with pytest.raises(RuntimeError, match="closed"):
            ad.load(ckpt, no_dist=True)
        with pytest.raises(RuntimeError, match="closed"):
            ad.async_save(ckpt)

        patrol = HSDPReplicaHashPatrol(dp_replicate_pg=None, patrol_interval=1, use_triton=False)
        patrol.close()
        with pytest.raises(RuntimeError, match="closed"):
            patrol.step_patrol(1, m.parameters(), optimizer=opt)
        with pytest.raises(RuntimeError, match="closed"):
            patrol.flush_pending(m.parameters(), optimizer=opt)

        # __init__ failure cleans up resources via close().
        with mock.patch.object(
            AsyncZipSRCheckpointAdapter, "_collect_named_params", side_effect=RuntimeError("boom")
        ):
            with pytest.raises(RuntimeError, match="boom"):
                AsyncZipSRCheckpointAdapter(m, opt, use_pinned_mem=False)


def test_rt021_07_chunked_ce_sanitization_bias_and_wrapped_lm_head() -> None:
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        h_s = torch.randn(2, 4, 16)
        w_s = torch.randn(32, 16)
        t_s = torch.randint(0, 32, (2, 4))
        with pytest.raises(ValueError):
            chunked_per_token_logps_and_entropy(h_s, w_s, t_s, temperature=bad)
        with pytest.raises(ValueError):
            chunked_per_token_logps_and_entropy(h_s, w_s, t_s, logit_softcapping=bad)
        with pytest.raises(ValueError):
            chunked_linear_cross_entropy(h_s, w_s, t_s, logit_softcapping=bad)

    # Ignored -100 rows with Inf/NaN hidden states must not poison weight/bias/valid hidden grads.
    for fn_kind in ("ce", "logps"):
        h = torch.randn(2, 4, 16, requires_grad=True)
        with torch.no_grad():
            h_data = h.detach().clone()
            h_data[0, 1] = float("inf")
            h_data[1, 2] = float("nan")
        h = h_data.requires_grad_(True)
        lin = nn.Linear(16, 32, bias=True)
        tgt = torch.tensor([[1, -100, 3, 4], [2, 5, -100, 6]], dtype=torch.long)
        if fn_kind == "ce":
            loss = chunked_linear_cross_entropy(h, lin, tgt, chunk_size=2)
        else:
            lp, ent = chunked_per_token_logps_and_entropy(
                h,
                lin,
                tgt,
                logits_to_keep=4,
                shift_inputs=False,
                compute_entropy=True,
                chunk_size=2,
            )
            assert ent is not None
            loss = -(lp.sum() + ent.sum())
        loss.backward()
        assert torch.isfinite(lin.weight.grad).all()
        assert torch.isfinite(lin.bias.grad).all()

    # Explicit bias honored when module.bias is None, and wrapped module lacking .weight works.
    lin_nob = nn.Linear(16, 32, bias=False)
    expl_b = torch.randn(32, requires_grad=True)
    h3 = torch.randn(2, 4, 16)
    t3 = torch.randint(0, 32, (2, 4))
    lp_b, _ = chunked_per_token_logps_and_entropy(
        h3, lin_nob, t3, lm_head_bias=expl_b, logits_to_keep=4, shift_inputs=False
    )
    ce_b = chunked_linear_cross_entropy(h3, lin_nob, t3, bias=expl_b)
    ref_logits = (h3 @ lin_nob.weight.t() + expl_b).float()
    assert torch.allclose(
        lp_b,
        torch.log_softmax(ref_logits, dim=-1).gather(-1, t3.unsqueeze(-1)).squeeze(-1),
        atol=1e-5,
    )
    assert torch.allclose(
        ce_b, nn.functional.cross_entropy(ref_logits.view(-1, 32), t3.view(-1)), atol=1e-5
    )

    class _WrappedNoWeight(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = nn.Linear(16, 32, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x)

    wrap = ZipSRFSDP2LMHead(_WrappedNoWeight())
    lp_w, ent_w = chunked_per_token_logps_and_entropy(
        h3, wrap, t3, shift_inputs=False, compute_entropy=True, chunk_size=2
    )
    assert ent_w is not None and torch.isfinite(lp_w).all() and torch.isfinite(ent_w).all()


def test_rt021_08_ema_restore_row_rms_swap_backup_and_guards() -> None:
    class _EMAMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Parameter(torch.randn(16, 32))
            self.pos_emb = nn.Parameter(torch.randn(8, 32))
            self.fc = nn.Linear(32, 32, bias=False)

    m1 = _EMAMod()
    ema1 = HostPolyakEMA(m1, mode="ema", decay=0.5, update_every=1, restore_row_rms=True)
    ema1.update(step=1)
    assert "tok_emb" in ema1._emb_param_names and "pos_emb" in ema1._emb_param_names

    # 1. restore_row_rms round-trips via state_dict and as_dcp_stateful.
    sd = ema1.state_dict()
    assert sd["restore_row_rms"] is True
    m2 = _EMAMod()
    ema2 = HostPolyakEMA(m2, mode="ema", decay=0.5, update_every=1, restore_row_rms=False)
    ema2.load_state_dict(sd)
    assert ema2.restore_row_rms is True

    dcp_sd = ema1.as_dcp_stateful().state_dict()
    assert dcp_sd["restore_row_rms"] is True
    m3 = _EMAMod()
    ema3 = HostPolyakEMA(m3, mode="ema", decay=0.5, update_every=1, restore_row_rms=False)
    ema3.as_dcp_stateful().load_state_dict(dcp_sd)
    assert ema3.restore_row_rms is True

    # 2. Checkpoint saved inside swap_for_eval() records live training weights, not shadow weights.
    live_fc = m1.fc.weight.detach().clone()
    with torch.no_grad():
        ema1._shadows["fc.weight"].fill_(123.0)
    opt = ZipSRAdamW(
        m1.parameters(), lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    ad = AsyncZipSRCheckpointAdapter(m1, opt, ema=ema1, use_pinned_mem=False)
    try:
        with ema1.swap_for_eval():
            snap, _slot, _tel = ad.snapshot_to_slot()
            saved_fc = snap["params"]["fc.weight"].clone()
        assert torch.allclose(saved_fc, live_fc)
    finally:
        ad.close()

    # 3. Non-finite live_norm and sub-1e-12 avg_norm stay strictly finite without 1e13 blowup.
    with torch.no_grad():
        ema1._shadows["fc.weight"].fill_(1e-13)
    out_small = ema1._eval_shadow_tensor("fc.weight", torch.ones(32, 32))
    assert torch.isfinite(out_small).all() and out_small.abs().max().item() < 1e-10
    bad_live = torch.full((32, 32), float("nan"))
    with torch.no_grad():
        ema1._shadows["fc.weight"].fill_(0.5)
    out_nan = ema1._eval_shadow_tensor("fc.weight", bad_live)
    assert torch.isfinite(out_nan).all() and torch.allclose(out_nan, torch.full((32, 32), 0.5))
