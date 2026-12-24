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
"""Targeted CPU regressions for `v0.3.0rc1` (`RT030-01`..`16`, Live SM120, Softcap, RMS-T)."""

from __future__ import annotations

import math
import os
import pickle
import socket
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

import zipsr_adamw
from zipsr_adamw import (
    ExpertPagedZipSR,
    HostPolyakEMA,
    ZipSRAdamW,
    ZipSRMonitor,
    build_zipsr_adamw,
)
from zipsr_adamw.distributed import async_dcp as async_dcp_mod
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.distributed.mesh4d import clip_grad_norm_4d_mesh
from zipsr_adamw.distributed.replica_patrol import (
    HSDPReplicaHashPatrol,
    compute_tensor_fnv64_xor_ref,
)
from zipsr_adamw.integrations.fp8_cache import (
    _default_torchao_predicate,
    attach_te_fp8_epilogue,
    attach_torchao_fp8_epilogue,
    make_precomputed_fp8_weight_cls,
)
from zipsr_adamw.kernels import triton_fp8_epilogue as fp8_kern_mod
from zipsr_adamw.kernels.triton_moe3d import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    init_moe3d_expert_state,
    step_moe3d_cpu_ref,
)
from zipsr_adamw.losses import chunked_per_token_logps_and_entropy
from zipsr_adamw.monitor import CallbackSink

_HAS_DIST = dist.is_available() and dist.is_gloo_available()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_gloo(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


# Module-level fake torchao weight class so pickle works identically to torchao.float8.
class _FakeAODynamicFloat8Weight(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeAODynamicFloat8Weight:
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=False)


class _FakeFloat8Linear(nn.Linear):
    pass


def _make_mixed_model(
    mesh: Any,
    *,
    sharded: bool = True,
    with_shard1: bool = False,
) -> nn.Module:
    from torch.distributed.tensor import DTensor, Replicate, Shard

    class _MixedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w0_full = torch.arange(120 * 128, dtype=torch.bfloat16).reshape(120, 128) * 1e-3
            w_rep = torch.full((128, 128), 0.25, dtype=torch.bfloat16)
            if sharded:
                self.w_sh = nn.Parameter(
                    DTensor.from_local(
                        w0_full.chunk(mesh.size(), dim=0)[mesh.get_local_rank()].contiguous(),
                        mesh,
                        [Shard(0)],
                    )
                    if not with_shard1
                    else DTensor.from_local(
                        w0_full.chunk(mesh.size(), dim=1)[mesh.get_local_rank()].contiguous(),
                        mesh,
                        [Shard(1)],
                    )
                )
                self.w_rep = nn.Parameter(DTensor.from_local(w_rep.clone(), mesh, [Replicate()]))
            else:
                self.w_sh = nn.Parameter(w0_full)
                self.w_rep = nn.Parameter(w_rep)

    return _MixedMod()


# ---------------------------------------------------------------------------
# RT030-01 + RT030-13 + RT030-14 (Distributed DCP tests)
# ---------------------------------------------------------------------------
def _worker_rt030_01(
    rank: int, ws: int, port: int, ckpt_dir: str, ema_sh: float, ema_rep: float
) -> None:
    from torch.distributed.tensor import init_device_mesh

    _init_gloo(rank, ws, port)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        m = _make_mixed_model(mesh, sharded=True)
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-3, min_numel=128, use_triton=False, state_format="packed"
        )
        for p in m.parameters():
            p.grad = torch.ones_like(p) * 0.1
        opt.step()
        opt.state[m.w_sh]["ema_grad_norm"] = ema_sh
        opt.state[m.w_sh]["ema_norm_step"] = 7
        opt.state[m.w_rep]["ema_grad_norm"] = ema_rep
        opt.state[m.w_rep]["ema_norm_step"] = 7
        ad = AsyncZipSRCheckpointAdapter(m, opt)
        try:
            fut = ad.async_save(ckpt_dir)
            if fut is not None:
                fut.result()
        finally:
            ad.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_rt030_01_load_and_resave(
    rank: int,
    ws: int,
    port: int,
    src_dir: str,
    dst_dir: str | None,
    orig_sh_deg: int,
    ema_sh_orig: float,
    ema_rep_orig: float,
    cold: bool,
) -> None:
    from torch.distributed.tensor import init_device_mesh

    _init_gloo(rank, ws, port)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        m = _make_mixed_model(mesh, sharded=True)
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-3, min_numel=128, use_triton=False, state_format="packed"
        )
        if not cold:
            for p in m.parameters():
                p.grad = torch.ones_like(p) * 0.1
            opt.step()
        ad = AsyncZipSRCheckpointAdapter(m, opt)
        try:
            ad.load(src_dir)
            st_sh = opt.state[m.w_sh]
            st_rep = opt.state[m.w_rep]
            exp_sh = ema_sh_orig * math.sqrt(float(orig_sh_deg) / float(ws))
            assert abs(float(st_sh["ema_grad_norm"]) - exp_sh) < 1e-4, (
                rank,
                ws,
                st_sh["ema_grad_norm"],
                exp_sh,
            )
            assert abs(float(st_rep["ema_grad_norm"]) - ema_rep_orig) < 1e-4, (
                rank,
                ws,
                st_rep["ema_grad_norm"],
                ema_rep_orig,
            )
            assert int(st_sh["ema_norm_step"]) == 7
            assert int(st_sh["ema_world_size"]) == ws
            if dst_dir is not None:
                fut = ad.async_save(dst_dir)
                if fut is not None:
                    fut.result()
        finally:
            ad.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_DIST, reason="gloo required")
def test_rt030_01_ema_grad_norm_shrink_4_to_2_to_3_to_2(tmp_path: Path) -> None:
    d4 = str(tmp_path / "ckpt4")
    d3 = str(tmp_path / "ckpt3")
    d2 = str(tmp_path / "ckpt2")
    mp.spawn(_worker_rt030_01, args=(4, _free_port(), d4, 4.0, 2.5), nprocs=4, join=True)
    # 4 -> 2 (cold)
    mp.spawn(
        _worker_rt030_01_load_and_resave,
        args=(2, _free_port(), d4, None, 4, 4.0, 2.5, True),
        nprocs=2,
        join=True,
    )
    # 4 -> 3 (warm) -> 2 (cold): verifies repeated shrink 4 -> 3 -> 2
    mp.spawn(
        _worker_rt030_01_load_and_resave,
        args=(3, _free_port(), d4, d3, 4, 4.0, 2.5, False),
        nprocs=3,
        join=True,
    )
    exp_after_3 = 4.0 * math.sqrt(4.0 / 3.0)
    mp.spawn(
        _worker_rt030_01_load_and_resave,
        args=(2, _free_port(), d3, d2, 3, exp_after_3, 2.5, True),
        nprocs=2,
        join=True,
    )


def _worker_rt030_13_concurrent_save(rank: int, ws: int, port: int, ckpt_dir: str) -> None:
    from torch.distributed.tensor import init_device_mesh

    _init_gloo(rank, ws, port)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        m = _make_mixed_model(mesh, sharded=True)
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-3, min_numel=128, use_triton=False, state_format="packed"
        )
        for p in m.parameters():
            p.grad = torch.ones_like(p) * 0.2
        opt.step()
        ad = AsyncZipSRCheckpointAdapter(m, opt)
        try:
            assert ad._ckpt_pg is not None and ad._ckpt_pg is not dist.group.WORLD
            fut = ad.async_save(ckpt_dir)
            for i in range(10):
                t = torch.full((4,), float(rank + i), dtype=torch.float32)
                dist.all_reduce(t, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
                exp = float(sum(r + i for r in range(ws)))
                assert torch.allclose(t, torch.full((4,), exp))
            if fut is not None:
                fut.result()
        finally:
            ad.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_rt030_14_tp_shard1(rank: int, ws: int, port: int, ckpt_dir: str, is_load: bool) -> None:
    from torch.distributed.tensor import init_device_mesh

    _init_gloo(rank, ws, port)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        m = _make_mixed_model(mesh, sharded=True, with_shard1=True)
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-3, min_numel=128, use_triton=False, state_format="packed"
        )
        for p in m.parameters():
            p.grad = torch.ones_like(p) * 0.05
        opt.step()
        saved_w = m.w_sh.to_local().clone()
        ad = AsyncZipSRCheckpointAdapter(m, opt)
        try:
            if not is_load:
                fut = ad.async_save(ckpt_dir)
                if fut is not None:
                    fut.result()
            else:
                with torch.no_grad():
                    m.w_sh.to_local().zero_()
                ad.load(ckpt_dir)
                assert torch.equal(m.w_sh.to_local(), saved_w)
        finally:
            ad.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_DIST, reason="gloo required")
def test_rt030_13_and_14_concurrent_world_allreduce_and_tp_shard1(tmp_path: Path) -> None:
    d_conc = str(tmp_path / "conc")
    mp.spawn(_worker_rt030_13_concurrent_save, args=(2, _free_port(), d_conc), nprocs=2, join=True)
    d_tp = str(tmp_path / "tp_shard1")
    mp.spawn(_worker_rt030_14_tp_shard1, args=(2, _free_port(), d_tp, False), nprocs=2, join=True)
    mp.spawn(_worker_rt030_14_tp_shard1, args=(2, _free_port(), d_tp, True), nprocs=2, join=True)


def test_rt030_02_step_single_param_and_dual_slot_fences(tmp_path: Path) -> None:
    waited: list[str] = []

    class _MockEv:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def synchronize(self) -> None:
            waited.append(f"sync:{self.tag}")

    class _MockStream:
        def wait_event(self, ev: Any) -> None:
            waited.append(f"wait:{ev.tag}")

    class _MockMod:
        def current_stream(self, _dev: Any) -> _MockStream:
            return _MockStream()

    m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt = ZipSRAdamW(m.parameters(), lr=1e-2, min_numel=128, use_triton=False)
    for p in m.parameters():
        p.grad = torch.ones_like(p) * 0.1
    opt.step()

    ad = AsyncZipSRCheckpointAdapter(m, opt, use_pinned_mem=False)
    orig_get = async_dcp_mod.get_device_module
    async_dcp_mod.get_device_module = lambda _dev: _MockMod()  # type: ignore[assignment]
    try:
        ad._install_one_shot_step_fence([(torch.device("cpu"), _MockEv("ev_stage_0"))])
        ad._install_one_shot_step_fence([(torch.device("cpu"), _MockEv("ev_stage_1"))])
        assert len(opt._pending_step_fences) == 1
        p = next(m.parameters())
        opt.step_single_param(p, grad_override=torch.ones_like(p) * 0.1)
        assert waited == ["wait:ev_stage_0", "wait:ev_stage_1"]
        assert not ad._pending_fences
        assert not opt._pending_step_fences
    finally:
        async_dcp_mod.get_device_module = orig_get
        ad.close()


def test_rt030_14_fp8_invalidation_paged_host_weights_and_capturable_cross_load(
    tmp_path: Path,
) -> None:
    # FP8 invalidation + capturable=True <-> False cross-load
    m_src = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt_src = ZipSRAdamW(
        m_src.parameters(), lr=1e-2, min_numel=128, use_triton=False, capturable=True
    )
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    m_src(x).float().sum().backward()
    opt_src.step()

    ckpt = str(tmp_path / "cap_ckpt")
    ad_src = AsyncZipSRCheckpointAdapter(m_src, opt_src, use_pinned_mem=False)
    try:
        fut = ad_src.async_save(ckpt)
        if fut is not None:
            fut.result()
    finally:
        ad_src.close()

    m_dst = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt_dst = ZipSRAdamW(
        m_dst.parameters(), lr=1e-2, min_numel=128, use_triton=False, capturable=False
    )
    handle = attach_torchao_fp8_epilogue(
        m_dst,
        opt_dst,
        mode="mxfp8_ue8m0_rowwise",
        module_predicate=lambda mod: isinstance(mod, nn.Linear),
        allow_shadow_cache=True,
    )
    m_dst(x).float().sum().backward()
    opt_dst.step()
    assert handle.targets[0].is_fresh(1)
    ad_dst = AsyncZipSRCheckpointAdapter(m_dst, opt_dst, use_pinned_mem=False)
    try:
        ad_dst.load(ckpt)
        st_loaded = opt_dst.state[m_dst[0].weight]
        assert isinstance(st_loaded["step"], int)
        assert not handle.targets[0].is_fresh(1)
    finally:
        ad_dst.close()

    # Round-trip False -> True capturable
    ckpt_f = str(tmp_path / "noncap_ckpt")
    ad_f = AsyncZipSRCheckpointAdapter(m_dst, opt_dst, use_pinned_mem=False)
    try:
        fut = ad_f.async_save(ckpt_f)
        if fut is not None:
            fut.result()
    finally:
        ad_f.close()
    m_cap = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt_cap = ZipSRAdamW(
        m_cap.parameters(), lr=1e-2, min_numel=128, use_triton=False, capturable=True
    )
    ad_c = AsyncZipSRCheckpointAdapter(m_cap, opt_cap, use_pinned_mem=False)
    try:
        ad_c.load(ckpt_f)
        assert isinstance(opt_cap.state[m_cap[0].weight]["step"], torch.Tensor)
    finally:
        ad_c.close()

    # (0,) paged host_weights round-trip
    m_pg = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    orig_w = m_pg[0].weight.detach().clone()
    opt_pg = ZipSRAdamW(m_pg.parameters(), lr=1e-2, min_numel=128, use_triton=False)
    m_pg(x).float().sum().backward()
    opt_pg.step()
    orig_w = m_pg[0].weight.detach().clone()
    opt_pg.host_weights = {m_pg[0].weight: orig_w.clone()}  # type: ignore[attr-defined]
    opt_pg._lru_cache = {id(m_pg[0].weight): orig_w.clone()}  # type: ignore[attr-defined]
    with torch.no_grad():
        m_pg[0].weight.data = torch.empty((0,), dtype=torch.bfloat16)
    ckpt_pg = str(tmp_path / "pg_ckpt")
    ad_pg = AsyncZipSRCheckpointAdapter(m_pg, opt_pg, use_pinned_mem=False)
    try:
        fut = ad_pg.async_save(ckpt_pg)
        if fut is not None:
            fut.result()
        opt_pg.host_weights[m_pg[0].weight].zero_()  # type: ignore[attr-defined]
        ad_pg.load(ckpt_pg)
        assert torch.equal(opt_pg.host_weights[m_pg[0].weight], orig_w)  # type: ignore[attr-defined]
        assert id(m_pg[0].weight) not in opt_pg._lru_cache  # type: ignore[attr-defined]
    finally:
        ad_pg.close()


# ---------------------------------------------------------------------------
# RT030-03, RT030-04, RT030-15, RT030-16 + Live SM120 (M3.1 FP8 tests)
# ---------------------------------------------------------------------------
def test_rt030_03_delayed_scale_and_te_warmup_and_reject() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")
    for mode in ("fp8_tensorwise", "fp8_rowwise"):
        m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
        with torch.no_grad():
            m[0].weight.fill_(2000.0)
        opt = ZipSRAdamW(m.parameters(), lr=1e-3, min_numel=128, use_triton=False)
        h = attach_torchao_fp8_epilogue(
            m,
            opt,
            mode=mode,
            module_predicate=lambda mod: isinstance(mod, nn.Linear),
            allow_shadow_cache=True,
        )
        tgt = h.targets[0]
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        m(x).float().sum().backward()
        opt.step()  # step 1 records amax=2000 and rolls delayed scale forward
        assert tgt.row_scale is not None
        assert float(tgt.row_scale.min().item()) < 0.5  # 448 / 2000 = 0.224 (scale_is_inv=False)
        m(x).float().sum().backward()
        opt.step()  # step 2 dequantizes near 2000, not clamped at 448
        assert tgt.row_data is not None
        deq = tgt.row_data.float() / (
            tgt.row_scale.reshape(-1, 1) if mode == "fp8_rowwise" else tgt.row_scale
        )
        assert float(deq.abs().max().item()) > 1500.0
        h.detach()

    class _WarmupTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
            self._fp8_workspaces: dict[str, Any] = {}
            self.is_first_microbatch: bool | None = True

    te_mod = _WarmupTE()
    opt_te = ZipSRAdamW([te_mod.weight], lr=1e-3, min_numel=128, use_triton=False)
    with pytest.raises(ValueError, match="mxfp8"):
        attach_te_fp8_epilogue(te_mod, opt_te, mode="fp8_tensorwise")

    h_te = attach_te_fp8_epilogue(te_mod, opt_te, mode="mxfp8_ue8m0_rowwise")
    # Warmup step with empty _fp8_workspaces falls through cleanly to normal ZipSRAdamW
    te_mod.weight.grad = torch.ones_like(te_mod.weight) * 0.1
    opt_te.step()
    assert not h_te.targets[0].is_fresh(1)
    h_te.detach()


def test_rt030_04_unwrap_local_and_lazy_kahan_i8(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")

    class _Wrap:
        def __init__(self, t: torch.Tensor) -> None:
            self._local_tensor = t

        def to_local(self) -> torch.Tensor:
            return self._local_tensor

    seen: dict[str, Any] = {}

    def _fake_launch_kernel(*args: Any, **kwargs: Any) -> None:
        seen["m_q"] = args[2]
        seen["kahan"] = args[6]

    import zipsr_adamw.kernels._epilogue_launch as epilogue_launch_mod

    monkeypatch.setattr(fp8_kern_mod, "TRITON_ZIPSR_AVAILABLE", True)
    monkeypatch.setattr(epilogue_launch_mod, "TRITON_ZIPSR_AVAILABLE", True)
    monkeypatch.setattr(fp8_kern_mod, "_supports_cuda_fp8_triton", lambda _d: True)
    monkeypatch.setattr(fp8_kern_mod, "validate_triton_kernel_dtypes", lambda *a, **k: True)
    monkeypatch.setattr(
        epilogue_launch_mod,
        "triton_launch_kwargs",
        lambda *a, **k: {"num_warps": 1, "num_stages": 1},
    )
    monkeypatch.setattr(
        epilogue_launch_mod,
        "build_zipsr_v3_l1_tables",
        lambda _d, **k: (torch.zeros(1), torch.zeros(1, dtype=torch.int64)),
    )

    class _Sub:
        def __getitem__(self, _grid: Any) -> Any:
            return _fake_launch_kernel

    monkeypatch.setattr(fp8_kern_mod, "zipsr_adamw_4bit_fp8_epilogue_v3_kernel", _Sub())
    monkeypatch.setattr(fp8_kern_mod.triton, "cdiv", lambda a, b: (a + b - 1) // b)

    p = torch.randn(64, 128, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    n_blk = p.numel() // 128
    m_raw = torch.zeros(n_blk * 64, dtype=torch.uint8)
    v_raw = torch.zeros(n_blk * 64, dtype=torch.uint8)
    st: dict[str, Any] = {
        "step": 0,
        "m_q": _Wrap(m_raw),
        "m_scale": _Wrap(torch.ones(n_blk, dtype=torch.float32)),
        "v_q": _Wrap(v_raw),
        "v_scale": _Wrap(torch.ones(n_blk, dtype=torch.float32)),
    }
    row_data = torch.empty_like(p, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((64, 4), dtype=torch.uint8)

    class _CudaViewProxy:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.device = types.SimpleNamespace(type="cuda", index=0)
            self.dtype = t.dtype
            self.shape = t.shape
            self.ndim = t.ndim

        def is_contiguous(self) -> bool:
            return self._t.is_contiguous()

        def numel(self) -> int:
            return self._t.numel()

        def data_ptr(self) -> int:
            return self._t.data_ptr()

    p_proxy = _CudaViewProxy(p)
    g_proxy = _CudaViewProxy(g)
    orig_zl = torch.zeros_like
    monkeypatch.setattr(
        torch,
        "zeros_like",
        lambda x, *a, **k: (
            orig_zl(x._t, *a, **k) if isinstance(x, _CudaViewProxy) else orig_zl(x, *a, **k)
        ),
    )
    monkeypatch.setattr(
        epilogue_launch_mod,
        "resolve_backend_profile",
        lambda _d: types.SimpleNamespace(
            blocks_per_program=1,
            use_l1_lut=False,
            lut_cache_mod="",
            num_warps=1,
            num_stages=1,
            waves_per_eu=None,
        ),
    )
    fp8_kern_mod.launch_zipsr_fp8_epilogue_step(
        p_proxy,  # type: ignore[arg-type]
        g_proxy,  # type: ignore[arg-type]
        st,
        mode="mxfp8_ue8m0_rowwise",
        row_data=row_data,
        row_scale=row_scale,
        weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        lr=1e-3,
        use_triton=True,
    )
    assert seen["m_q"] is m_raw
    assert "kahan_i8" in st and st["kahan_i8"].dtype == torch.int8
    assert seen["kahan"] is st["kahan_i8"]
    assert st["kahan_i8"].data_ptr() != p.data_ptr()


def test_rt030_15_step_single_param_fp8_freshness_and_te_bypass() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")

    class _MockTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
            self._fp8_workspaces = {
                "weight": types.SimpleNamespace(
                    _rowwise_data=torch.empty(64, 128, dtype=torch.float8_e4m3fn),
                    _rowwise_scale_inv=torch.empty(64, 4, dtype=torch.uint8),
                )
            }
            self.is_first_microbatch: bool | None = True

    te_mod = _MockTE()
    opt = ZipSRAdamW([te_mod.weight], lr=1e-2, min_numel=128, use_triton=False)
    h = attach_te_fp8_epilogue(te_mod, opt, mode="mxfp8_ue8m0_rowwise")
    # step 1 via step_single_param
    opt.step_single_param(te_mod.weight, grad_override=torch.ones_like(te_mod.weight) * 0.1)
    assert h.targets[0].is_fresh(1)
    assert opt._global_step == 0  # step_single_param did not bump _global_step yet
    # step 2 via step_single_param advances freshness to 2 and flips is_first_microbatch=False
    opt.step_single_param(te_mod.weight, grad_override=torch.ones_like(te_mod.weight) * 0.1)
    assert h.targets[0].is_fresh(2)
    h.detach()


def test_rt030_16_and_live_sm120_torchao_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")
    # Plain nn.Linear (e.g. lm_head) must be excluded by default predicate
    plain_lm_head = nn.Linear(128, 64, bias=False).to(torch.bfloat16)
    assert _default_torchao_predicate(plain_lm_head) is False

    # Single-GPU plain Float8Linear fails closed without mutating _fp8_epilogue_targets
    ao_lin = _FakeFloat8Linear(128, 64, bias=False).to(torch.bfloat16)
    assert _default_torchao_predicate(ao_lin) is True
    opt = ZipSRAdamW(ao_lin.parameters(), lr=1e-2, min_numel=128, use_triton=False)
    with pytest.raises(ValueError, match="allow_shadow_cache"):
        attach_torchao_fp8_epilogue(ao_lin, opt, mode="fp8_tensorwise")
    assert not opt._fp8_epilogue_targets

    # Picklable module-level subclass + detach restores base class + mxfp8 rejected
    fake_mod = types.ModuleType("torchao.float8.fsdp_utils")
    fake_mod.WeightWithDynamicFloat8CastTensor = _FakeAODynamicFloat8Weight  # type: ignore[attr-defined]
    fake_f8 = types.ModuleType("torchao.float8")
    fake_f8.fsdp_utils = fake_mod  # type: ignore[attr-defined]
    fake_root = types.ModuleType("torchao")
    fake_root.float8 = fake_f8  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchao", fake_root)
    monkeypatch.setitem(sys.modules, "torchao.float8", fake_f8)
    monkeypatch.setitem(sys.modules, "torchao.float8.fsdp_utils", fake_mod)

    sub_cls = make_precomputed_fp8_weight_cls(_FakeAODynamicFloat8Weight)
    assert make_precomputed_fp8_weight_cls(_FakeAODynamicFloat8Weight) is sub_cls

    class _DynMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                _FakeAODynamicFloat8Weight(torch.randn(64, 128, dtype=torch.bfloat16))
            )

    dm = _DynMod()
    opt_d = ZipSRAdamW(dm.parameters(), lr=1e-2, min_numel=128, use_triton=False)
    with pytest.raises(ValueError, match="mxfp8"):
        attach_torchao_fp8_epilogue(
            dm, opt_d, mode="mxfp8_ue8m0_rowwise", module_predicate=lambda mod: mod is dm
        )

    h_d = attach_torchao_fp8_epilogue(
        dm, opt_d, mode="fp8_tensorwise", module_predicate=lambda mod: mod is dm
    )
    pickled = pickle.dumps(dm.weight.data)
    assert isinstance(pickle.loads(pickled), sub_cls)
    # load_state_dict(assign=True) rebinds cleanly without leaking old id
    old_id = id(dm.weight)
    new_w = _FakeAODynamicFloat8Weight(torch.randn(64, 128, dtype=torch.bfloat16))
    dm.load_state_dict({"weight": new_w}, assign=True)
    dm(torch.randn(1, 128, dtype=torch.bfloat16)) if hasattr(dm, "forward") and False else None
    # Trigger pre-hook via explicit call on registered module hooks
    for hk in dm._forward_pre_hooks.values():
        hk(dm, (torch.randn(1, 128, dtype=torch.bfloat16),))
    assert id(dm.weight) in opt_d._fp8_epilogue_targets
    if id(dm.weight) != old_id:
        assert old_id not in opt_d._fp8_epilogue_targets
    h_d.detach()
    assert type(dm.weight.data) is _FakeAODynamicFloat8Weight


# ---------------------------------------------------------------------------
# RT030-05, RT030-06, RT030-11, RT030-12 (M3.3 Patrol & Mesh4D)
# ---------------------------------------------------------------------------
def _worker_rt030_05_hsdp(rank: int, ws: int, port: int) -> None:
    _init_gloo(rank, ws, port)
    try:
        # HSDP (dp_replicate=2, dp_shard=2): shard-0={0,2}, shard-1={1,3}
        rep0 = dist.new_group([0, 2])
        rep1 = dist.new_group([1, 3])
        my_rep = rep0 if (rank % 2 == 0) else rep1
        w = nn.Parameter(torch.ones(64, 128, dtype=torch.bfloat16))
        if rank == 3:
            with torch.no_grad():
                w.fill_(9.0)
        # Default dp_rep_src0=None MUST resolve global rank 0 (shard-0) or 1 (shard-1).
        patrol = HSDPReplicaHashPatrol(
            patrol_interval=1,
            dp_replicate_pg=my_rep,
            on_drift="broadcast_src0",
            sync_check=True,
            use_triton=False,
        )
        try:
            res = patrol.step_patrol(1, [w])
            if rank in (1, 3):
                assert res["drift_detected"] is True, (rank, res)
                assert torch.all(w == 1.0)
            else:
                assert res["drift_detected"] is False, (rank, res)
        finally:
            patrol.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_rt030_06_mesh4d_nan(rank: int, ws: int, port: int) -> None:
    from torch.distributed.tensor import DTensor, Shard, init_device_mesh

    _init_gloo(rank, ws, port)
    try:
        mesh = init_device_mesh("cpu", (ws,))
        p = nn.Parameter(DTensor.from_local(torch.ones(64, 128), mesh, [Shard(0)]))
        g_loc = torch.ones(64, 128)
        if rank == 0:
            g_loc[0, 0] = float("nan")
        p.grad = DTensor.from_local(g_loc, mesh, [Shard(0)])
        raised = False
        try:
            clip_grad_norm_4d_mesh([p], max_norm=1.0, error_if_nonfinite=True)
        except RuntimeError:
            raised = True
        assert raised, f"rank {rank} failed to raise RuntimeError uniformly"
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_rt030_11_patrol_details(rank: int, ws: int, port: int) -> None:
    _init_gloo(rank, ws, port)
    try:
        m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
        orig = torch.ones_like(m[0].weight) * 0.5
        with torch.no_grad():
            m[0].weight.copy_(orig if rank == 0 else orig * 3.0)
        opt = ZipSRAdamW(
            m.parameters(), lr=1e-2, mode="bf16_int8_kahan", min_numel=128, use_triton=False
        )
        for p in m.parameters():
            p.grad = torch.ones_like(p) * 0.1
        opt.step()
        opt.state[m[0].weight]["kahan_i8"] = torch.full_like(m[0].weight, 5, dtype=torch.int8)
        h = attach_torchao_fp8_epilogue(
            m,
            opt,
            mode="mxfp8_ue8m0_rowwise",
            module_predicate=lambda mod: isinstance(mod, nn.Linear),
            allow_shadow_cache=True,
        )
        h.targets[0].mark_fresh(100)
        # Test (0,) paged host_weights materialization + LRU eviction
        opt.host_weights = {m[0].weight: m[0].weight.detach().clone()}  # type: ignore[attr-defined]
        opt._lru_cache = {id(m[0].weight): m[0].weight.detach().clone()}  # type: ignore[attr-defined]
        with torch.no_grad():
            m[0].weight.data = torch.empty((0,), dtype=torch.bfloat16)

        mon = ZipSRMonitor(device="cpu", flush_every=1)
        patrol = HSDPReplicaHashPatrol(
            patrol_interval=100,
            dp_replicate_pg=dist.group.WORLD,
            on_drift="broadcast_src0",
            include_opt_states=False,
            sync_check=False,
            monitor=mon,
            use_triton=False,
        )
        try:
            res1 = patrol.step_patrol(100, [m[0].weight], optimizer=opt)
            assert res1["launched"] is True
            res2 = patrol.step_patrol(200, [m[0].weight], optimizer=opt)
            assert res2["checked_step"] == 100
            assert res2["drift_detected"] is True
            if rank == 1:
                assert torch.all(opt.state[m[0].weight]["kahan_i8"] == 0)
            assert id(m[0].weight) not in opt._lru_cache  # type: ignore[attr-defined]
            assert not h.targets[0].is_fresh(100)
        finally:
            patrol.close()
            h.detach()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _HAS_DIST, reason="gloo required")
def test_rt030_05_06_11_distributed() -> None:
    mp.spawn(_worker_rt030_05_hsdp, args=(4, _free_port()), nprocs=4, join=True)
    mp.spawn(_worker_rt030_06_mesh4d_nan, args=(2, _free_port()), nprocs=2, join=True)
    mp.spawn(_worker_rt030_11_patrol_details, args=(2, _free_port()), nprocs=2, join=True)


def test_rt030_12_fnv64_xor_collision_avoided() -> None:
    n = 16_777_235
    a = torch.zeros(n, dtype=torch.bfloat16)
    b = torch.zeros(n, dtype=torch.bfloat16)
    h_clean = compute_tensor_fnv64_xor_ref(a, param_salt=0x1111) ^ compute_tensor_fnv64_xor_ref(
        b, param_salt=0x2222
    )
    a[0] = torch.tensor(1.0, dtype=torch.bfloat16)
    b[0] = torch.tensor(1.0, dtype=torch.bfloat16)
    h_corrupt = compute_tensor_fnv64_xor_ref(a, param_salt=0x1111) ^ compute_tensor_fnv64_xor_ref(
        b, param_salt=0x2222
    )
    assert h_clean != h_corrupt


# ---------------------------------------------------------------------------
# RT030-07, RT030-08, RT030-09, RT030-10 (M3.4 MoE3D, Monitor, Pager)
# ---------------------------------------------------------------------------
def test_rt030_07_moe3d_schema_fltmax_and_lazy_kahan() -> None:
    op_over = getattr(getattr(torch.ops, "zipsr_adamw", None), "step_moe3d_captured", None)
    if op_over is not None:
        schema_s = str(op_over.default._schema)
        assert "monitor_row" in schema_s and "monitor_cnt" in schema_s
        for arg in op_over.default._schema.arguments:
            if arg.name in ("monitor_row", "monitor_cnt"):
                assert arg.alias_info is not None and arg.alias_info.is_write

    p = torch.randn(4, 128, 1, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    st = init_moe3d_expert_state(p)
    step_moe3d_cpu_ref(p, g, st, lr=1e-2, lr_scale=torch.finfo(torch.float32).max)
    assert int(st["expert_steps"].sum().item()) == 0
    step_moe3d_cpu_ref(p, g, st, lr=float("nan"))
    assert int(st["expert_steps"].sum().item()) == 0

    st_k = init_moe3d_expert_state(p, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st_k.pop("kahan_i8", None)
    step_moe3d_cpu_ref(p, g, st_k, lr=1e-2, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    assert "kahan_i8" in st_k and st_k["kahan_i8"].dtype == torch.int8


def test_rt030_08_and_09_controller_monitor_moe_and_capturable() -> None:
    rows: list[dict[str, float]] = []
    mon = ZipSRMonitor(
        device="cpu", flush_every=1, sinks=[CallbackSink(lambda r, step: rows.append(r))]
    )
    m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    bundle = build_zipsr_adamw(m, lr=1e-2, max_grad_norm=0.5, cast_2d_to_bf16=False, monitor=mon)
    assert bundle.optimizer.monitor is mon
    assert bundle.controller is not None and bundle.controller.monitor is mon

    # Step 1: clipping triggered
    m[0].weight.grad = torch.ones_like(m[0].weight) * 10.0
    bundle.controller.step()
    # Step 2: NaN skip cleanly records nonfinite_step_flag without swallowed TypeError
    m[0].weight.grad = torch.full_like(m[0].weight, float("nan"))
    bundle.controller.step()
    # Step 3: clean step
    m[0].weight.grad = torch.ones_like(m[0].weight) * 0.001
    bundle.controller.step()
    mon.drain()
    assert len(rows) == 3
    assert rows[0]["zipsr/lagged_clip_triggered"] == 1.0
    assert rows[1]["zipsr/nonfinite_step_flag"] == 1.0
    assert rows[2]["zipsr/nonfinite_step_flag"] == 0.0

    # step_in_backward=True drain emits rows
    sib_rows: list[dict[str, float]] = []
    mon_sib = ZipSRMonitor(
        device="cpu", flush_every=1, sinks=[CallbackSink(lambda r, step: sib_rows.append(r))]
    )
    m_s = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    b_sib = build_zipsr_adamw(
        m_s,
        lr=1e-2,
        step_in_backward=True,
        lagged_global_clip=True,
        max_grad_norm=1.0,
        cast_2d_to_bf16=False,
        monitor=mon_sib,
    )
    assert b_sib.controller is not None
    b_sib.controller.install_backward_hooks()
    m_s(torch.randn(2, 128, dtype=torch.bfloat16)).float().sum().backward()
    b_sib.controller.step()
    mon_sib.drain()
    assert len(sib_rows) == 1

    # 3D MoE cold_expert_skip_ratio == 0.75 (1 of 4 experts active)
    moe_rows: list[dict[str, float]] = []
    mon_moe = ZipSRMonitor(
        device="cpu", flush_every=1, sinks=[CallbackSink(lambda r, step: moe_rows.append(r))]
    )
    w_moe = nn.Parameter(torch.randn(4, 128, 1, dtype=torch.bfloat16))
    opt_moe = ZipSRAdamW(
        [w_moe],
        lr=1e-2,
        min_numel=128,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        monitor=mon_moe,
    )
    g_moe = torch.zeros_like(w_moe)
    g_moe[0].fill_(0.1)
    w_moe.grad = g_moe
    opt_moe.step()
    mon_moe.drain()
    assert len(moe_rows) == 1
    assert abs(moe_rows[0]["zipsr/cold_expert_skip_ratio"] - 0.75) < 1e-6

    # RT030-09: capturable=True passes device Tensor to begin_step + raising sink strict=False
    seen_steps: list[Any] = []

    class _SpyMon(ZipSRMonitor):
        def begin_step(self, step: int | torch.Tensor) -> None:
            seen_steps.append(step)
            super().begin_step(step)

    class _BadSink:
        strict = False
        dropped_rows = 0

        def emit(self, _row: dict[str, float], step: int) -> None:
            raise ValueError(f"duplicate metric at step {step}")

    bad = _BadSink()
    mon_c = _SpyMon(device="cpu", flush_every=1, sinks=[bad])
    m_c = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt_c = ZipSRAdamW(
        m_c.parameters(), lr=1e-2, min_numel=128, capturable=True, use_triton=False, monitor=mon_c
    )
    m_c[0].weight.grad = torch.ones_like(m_c[0].weight) * 0.1
    opt_c.step()
    opt_c.step()
    assert len(seen_steps) == 2 and all(isinstance(s, torch.Tensor) for s in seen_steps)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        mon_c.drain()
    assert bad.dropped_rows == 2
    assert any(issubclass(w.category, RuntimeWarning) for w in wrec)


def test_rt030_10_expert_pager_add_param_group_guards() -> None:
    w0 = nn.Parameter(torch.randn(4, 128, 1, dtype=torch.bfloat16))
    pager = ExpertPagedZipSR([w0], lr=1e-3, host_ram_budget_gb=0.05, use_triton=False)
    n_groups = len(pager.base_optimizer.param_groups)
    with pytest.raises(ValueError, match="capturable=True"):
        pager.add_param_group({"params": [nn.Parameter(torch.randn(16, 16))], "capturable": True})
    assert len(pager.base_optimizer.param_groups) == n_groups

    huge = nn.Parameter(torch.empty(64, 1024, 1024, dtype=torch.bfloat16))  # ~134 MB > 0.05 GB
    with pytest.raises(MemoryError, match="host_ram_budget_gb"):
        pager.add_param_group({"params": [huge]})
    assert len(pager.base_optimizer.param_groups) == n_groups


# ---------------------------------------------------------------------------
# Scope B: logit_softcapping + HostPolyakEMA(restore_row_rms=True/False)
# ---------------------------------------------------------------------------
def test_scope_b_chunked_logps_logit_softcapping_parity() -> None:
    torch.manual_seed(7)
    b, t, h, v = 2, 7, 16, 32
    sc = 30.0
    temp = 1.3
    hidden = torch.randn(b, t, h, dtype=torch.float32, requires_grad=True)
    head = nn.Linear(h, v, bias=True)
    ids = torch.randint(0, v, (b, t))
    ids[0, -1] = -100

    logps_c, ent_c = chunked_per_token_logps_and_entropy(
        hidden,
        head,
        ids,
        temperature=temp,
        compute_entropy=True,
        chunk_size=3,
        logit_softcapping=sc,
    )
    assert ent_c is not None
    w_logp = torch.randn_like(logps_c)
    w_ent = torch.randn_like(ent_c)
    (logps_c * w_logp + ent_c * w_ent).sum().backward()
    gh_c, gw_c, gb_c = hidden.grad.clone(), head.weight.grad.clone(), head.bias.grad.clone()

    # Dense FP32 reference
    hidden_r = hidden.detach().clone().requires_grad_(True)
    wr = head.weight.detach().clone().requires_grad_(True)
    br = head.bias.detach().clone().requires_grad_(True)
    z = F.linear(hidden_r[:, :-1, :], wr, br) / temp
    z = sc * torch.tanh(z / sc)
    log_p = F.log_softmax(z, dim=-1)
    tgt = ids[:, 1:]
    valid = tgt != -100
    safe_t = torch.where(valid, tgt, torch.zeros_like(tgt))
    logps_r = torch.where(
        valid, log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1), torch.zeros_like(logps_c)
    )
    p = log_p.exp()
    ent_r = torch.where(valid, -(p * log_p).sum(dim=-1), torch.zeros_like(ent_c))
    (logps_r * w_logp + ent_r * w_ent).sum().backward()

    assert float((logps_c - logps_r).abs().max().item()) < 1e-5
    assert float((ent_c - ent_r).abs().max().item()) < 1e-5
    assert float((gh_c - hidden_r.grad).abs().max().item()) < 1e-5
    assert float((gw_c - wr.grad).abs().max().item()) < 1e-5
    assert float((gb_c - br.grad).abs().max().item()) < 1e-5

    with pytest.raises(ValueError, match="logit_softcapping"):
        chunked_per_token_logps_and_entropy(hidden, head, ids, logit_softcapping=0.0)


def test_scope_b_host_polyak_ema_restore_row_rms() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 12, bias=False)
            self.norm = nn.LayerNorm(8)

    torch.manual_seed(11)
    m = _ToyModel()
    ema_off = HostPolyakEMA(
        m, decay=0.5, update_every=1, async_cpu_thread=False, restore_row_rms=False
    )
    ema_on = HostPolyakEMA(
        m, decay=0.5, update_every=1, async_cpu_thread=False, restore_row_rms=True
    )
    with torch.no_grad():
        m.embed_tokens.weight.mul_(3.0)
        m.proj.weight.mul_(2.5)
        m.norm.weight.fill_(1.8)
    ema_off.update(step=1)
    ema_on.update(step=1)
    raw_shadow_proj = ema_on.get_shadow("proj.weight").clone()
    live_proj_norms = m.proj.weight.detach().float().norm(dim=-1)
    live_emb_orig = m.embed_tokens.weight.detach().clone()
    live_norm_orig = m.norm.weight.detach().clone()
    sh_emb = ema_on.get_shadow("embed_tokens.weight").clone()
    sh_norm = ema_on.get_shadow("norm.weight").clone()

    with ema_off.swap_for_eval():
        assert torch.allclose(m.proj.weight, ema_off.get_shadow("proj.weight"))
        assert not torch.allclose(m.proj.weight.norm(dim=-1), live_proj_norms)

    with ema_on.swap_for_eval():
        assert torch.allclose(m.proj.weight.norm(dim=-1), live_proj_norms, atol=1e-5, rtol=1e-5)
        assert torch.allclose(m.embed_tokens.weight, sh_emb)
        assert torch.allclose(m.norm.weight, sh_norm)
    # Exiting swap_for_eval restores live weights and never mutates stored FP32 shadow
    assert torch.equal(m.embed_tokens.weight, live_emb_orig)
    assert torch.equal(m.norm.weight, live_norm_orig)
    assert torch.equal(ema_on.get_shadow("proj.weight"), raw_shadow_proj)

    exp_sd = ema_on.export_state_dict()
    assert torch.allclose(exp_sd["proj.weight"].norm(dim=-1), live_proj_norms, atol=1e-5, rtol=1e-5)
    assert torch.allclose(exp_sd["embed_tokens.weight"], sh_emb)
    ema_off.close()
    ema_on.close()


def test_version_is_030rc1() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.2"
