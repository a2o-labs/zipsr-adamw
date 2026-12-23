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
"""CPU regression tests for v0.2.8.1 plugin wiring, MT EPILOGUE=4 slab, ARM64 FDP, and adapter."""

from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw._dtensor import _import_dtensor, has_non_dim0_shard, is_shard_placement
from zipsr_adamw.core.kernels.shells import zipsr_moe3d_shell_kernel
from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.core.step_cpu import init_moe3d_expert_state
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.distributed.iouring_fdp import (
    AlignedBuffer,
    FDPStreamClass,
    IoUringCqe,
    IoUringSqe,
    LibUringRing,
    get_system_page_alignment,
    open_io_uring_ring,
    open_stream_file,
    probe_iouring_fdp_capabilities,
    read_aligned_buffer,
    resolve_odirect_flag,
    write_aligned_buffer,
)
from zipsr_adamw.kernels.backend import (
    advance_step_and_validate_lr,
    prepare_triton_launch_env,
)
from zipsr_adamw.kernels.plugin_api import (
    ENV_KERNEL_BACKEND,
    ZipSRMultiTensorKernelBackend,
    adapt_kw_multitensor_backend,
    filter_opt_kwargs,
    register_kernel_backend,
    reset_kernel_backend_discovery,
    unregister_kernel_backend,
)
from zipsr_adamw.kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    MultiTensorDeltaBuffers,
    _check_mt_delta_buffers,
    allocate_multitensor_delta_buffers,
    launch_zipsr_multitensor_delta_epilogue_step,
)
from zipsr_adamw.kernels.triton_moe3d import launch_zipsr_moe3d_step
from zipsr_adamw.optim import ZipSRAdamW


class _RecordingSingleBackend:
    name = "rec_single"
    priority = 50
    supports_negative_lr_skip = True

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def supports(
        self,
        *,
        device: object,
        cc: object,
        weight_mode: int,
        epilogue: int,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        m_codebook: str = "nf4",
    ) -> bool:
        del device, cc, weight_mode, epilogue
        return (
            param_dtype == torch.bfloat16 and grad_dtype == torch.bfloat16 and m_codebook == "nf4"
        )

    def step_single(
        self,
        *,
        param: torch.Tensor,
        grad: torch.Tensor,
        m_q: torch.Tensor,
        v_q: torch.Tensor,
        m_scale: torch.Tensor,
        v_scale: torch.Tensor,
        kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: torch.Tensor,
        param_id: int,
        weight_mode: int,
        epilogue: int,
        epilogue_buffers: object,
        stream: object,
    ) -> None:
        del m_q, v_q, m_scale, v_scale, kahan_i8, beta1, beta2, eps, seed_u64
        del weight_mode, epilogue, epilogue_buffers, stream
        self.calls.append(
            {
                "lr": float(lr_t.item()),
                "inv_bc1": float(inv_bc1_t.item()),
                "inv_bc2": float(inv_bc2_t.item()),
                "step_pre": float(step_t.item()),
                "wd": wd,
                "param_id": int(param_id),
                "ndim_scalars": (lr_t.ndim, inv_bc1_t.ndim, inv_bc2_t.ndim, step_t.ndim),
            }
        )
        if float(lr_t.item()) >= 0.0:
            param.add_(grad, alpha=-0.01)


class _MockSleekKwBackend:
    """Matches real `ologan-sleek>=0.2.1` `SleekZipSRBackend` 5 required kw-only args."""

    name = "sleek_mock"
    priority = 100
    supports_negative_lr_skip = True

    def __init__(self) -> None:
        self.prepare_calls: list[tuple[list[int], tuple[int, ...]]] = []
        self.step_calls: list[dict[str, object]] = []

    def supports(
        self,
        *,
        device: object,
        cc: object,
        weight_mode: int,
        epilogue: int,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        m_codebook: str = "nf4",
        use_cautious: bool = True,
    ) -> bool:
        del device, cc
        return (
            not use_cautious
            and weight_mode == 1
            and epilogue == 0
            and param_dtype == torch.bfloat16
            and grad_dtype == torch.bfloat16
            and m_codebook == "nf4"
        )

    def step_single(self, **kw: object) -> None:
        del kw

    def prepare_multi(
        self,
        *,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        m_qs: list[torch.Tensor],
        v_qs: list[torch.Tensor],
        m_scales: list[torch.Tensor],
        v_scales: list[torch.Tensor],
        param_ids: list[int],
    ) -> dict[str, object]:
        assert len(params) == len(grads) == len(m_qs) == len(v_qs) == len(m_scales) == len(v_scales)
        g_ptrs = tuple(int(g.data_ptr()) for g in grads)
        self.prepare_calls.append((list(param_ids), g_ptrs))
        return {"pids": list(param_ids), "grad_ptrs": g_ptrs}

    def step_multi(
        self,
        *,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        m_qs: list[torch.Tensor],
        v_qs: list[torch.Tensor],
        m_scales: list[torch.Tensor],
        v_scales: list[torch.Tensor],
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        step_t: torch.Tensor,
        weight_mode: int,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        seed_u64: int,
        param_ids: list[int],
        plan: dict[str, object],
        kahan_i8s: list[torch.Tensor | None] | None = None,
        stream: object = None,
    ) -> None:
        del inv_bc1_t, inv_bc2_t, step_t, weight_mode, beta1, beta2, eps, kahan_i8s, stream
        assert len(params) == len(grads) == len(m_qs) == len(v_qs) == len(m_scales) == len(v_scales)
        assert plan["pids"] == param_ids
        actual_g_ptrs = tuple(int(g.data_ptr()) for g in grads)
        assert plan["grad_ptrs"] == actual_g_ptrs
        self.step_calls.append(
            {
                "wd": float(wd),
                "n": len(grads),
                "seed": int(seed_u64),
                "param_ids": list(param_ids),
                "lr_ptr": int(lr_t.data_ptr()),
                "lr": float(lr_t.item()),
            }
        )
        if float(lr_t.item()) >= 0.0:
            for p, g in zip(params, grads, strict=True):
                p.add_(g, alpha=-0.001)


def test_kernel_backend_optin_priorities_fastpath_and_none_guard() -> None:
    reset_kernel_backend_discovery()
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)

    # Default (env unset): never scans entry points and zero resolve_kernel_backend calls.
    with patch.dict("os.environ", {}, clear=False):
        os.environ.pop(ENV_KERNEL_BACKEND, None)
        with (
            patch("zipsr_adamw.core.step_dispatch.has_external_kernel_backends") as mock_ext,
            patch("zipsr_adamw.core.step_dispatch.discover_kernel_backends") as mock_disc,
        ):
            opt_fast = ZipSRAdamW([p], lr=1e-3, warn_untagged_params=False)
            mock_ext.assert_not_called()
            mock_disc.assert_not_called()
    assert opt_fast._plugin_backend_active is False
    with patch("zipsr_adamw.core.step_dispatch.resolve_kernel_backend") as mock_res:
        opt_fast.step()
        mock_res.assert_not_called()

    # use_triton=False disables auto-discovered external plugins.
    rec_auto = _RecordingSingleBackend()
    register_kernel_backend(rec_auto)
    try:
        with patch.dict("os.environ", {ENV_KERNEL_BACKEND: "auto"}):
            opt_cpu = ZipSRAdamW([p], lr=1e-3, use_triton=False, warn_untagged_params=False)
            assert opt_cpu._plugin_backend_active is False
            opt_cpu.step()
            assert len(rec_auto.calls) == 0
    finally:
        unregister_kernel_backend("rec_single")
        reset_kernel_backend_discovery()

    # kernel_backend="none" disables both plugin and Triton across all specialized paths.
    opt_none = ZipSRAdamW([p], kernel_backend="none", warn_untagged_params=False)
    assert opt_none._plugin_backend_active is False
    assert opt_none._plugin_mode == "none"
    assert opt_none.use_triton is False

    # Explicit unknown plugin string -> LookupError at __init__.
    with pytest.raises(LookupError, match="no_such_backend"):
        ZipSRAdamW([p], kernel_backend="no_such_backend", warn_untagged_params=False)

    # P1 instance uses 0-D scalars, 0-based pre-step, and deterministic global_idx (not id(p)).
    rec = _RecordingSingleBackend()
    assert filter_opt_kwargs(
        rec, "step_single", {"wd": 0.1, "use_cautious": True, "m_nf4_sr": False}
    ) == {"wd": 0.1}
    opt_p1 = ZipSRAdamW(
        [p], lr=1e-3, use_cautious=True, kernel_backend=rec, warn_untagged_params=False
    )
    opt_p1.step()
    opt_p1.step()
    assert len(rec.calls) == 2
    assert rec.calls[0]["step_pre"] == 0.0 and rec.calls[1]["step_pre"] == 1.0
    assert rec.calls[0]["ndim_scalars"] == (0, 0, 0, 0)
    assert rec.calls[0]["param_id"] == 0 and rec.calls[0]["param_id"] != id(p)

    # capturable=True rejects plugins without supports_negative_lr_skip=True.
    class _NoNegSkip(_RecordingSingleBackend):
        supports_negative_lr_skip = False

    opt_bad = ZipSRAdamW(
        [p],
        lr=torch.tensor(float("nan")),
        capturable=True,
        use_cautious=True,
        kernel_backend=_NoNegSkip(),
        warn_untagged_params=False,
    )
    with pytest.raises(RuntimeError, match="supports_negative_lr_skip"):
        opt_bad.step()

    # capturable=True with invalid lr writes -1.0 sentinel and freezes step at 0.0.
    rec_nan = _RecordingSingleBackend()
    p_nan = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p_nan.grad = torch.randn_like(p_nan)
    opt_nan = ZipSRAdamW(
        [p_nan],
        lr=torch.tensor(float("nan")),
        capturable=True,
        use_cautious=True,
        kernel_backend=rec_nan,
        warn_untagged_params=False,
    )
    opt_nan.step()
    assert rec_nan.calls[0]["lr"] == -1.0
    assert float(opt_nan.state[p_nan]["step"].item()) == 0.0

    # P2 string beats P3 env var; P3 explicit env var works when kernel_backend=None.
    rec2 = _RecordingSingleBackend()
    register_kernel_backend(rec2)
    try:
        with patch.dict("os.environ", {ENV_KERNEL_BACKEND: "rec_single"}):
            opt_env = ZipSRAdamW([p], lr=1e-3, kernel_backend=None, warn_untagged_params=False)
            assert opt_env._plugin_backend_active is True
            opt_env.step()
            assert len(rec2.calls) == 1
            opt_override = ZipSRAdamW(
                [p], lr=1e-3, kernel_backend="triton", warn_untagged_params=False
            )
            assert opt_override._plugin_backend_active is False
    finally:
        unregister_kernel_backend("rec_single")
        reset_kernel_backend_discovery()


def test_kw_multitensor_bridge_sleek_sig_grad_ptrs_seeds_and_slot_isolation() -> None:
    raw = _MockSleekKwBackend()
    bridged = adapt_kw_multitensor_backend(raw)
    assert isinstance(bridged, ZipSRMultiTensorKernelBackend)
    assert bridged.min_mt == 1

    p1 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p3 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    for pp in (p1, p2, p3):
        pp.grad = torch.randn_like(pp)

    groups = [
        {"params": [p1, p2], "weight_decay": 0.01},
        {"params": [p3], "weight_decay": 0.0},
    ]
    opt = ZipSRAdamW(
        groups, lr=1e-3, use_cautious=False, kernel_backend=raw, warn_untagged_params=False
    )
    opt.step()
    assert len(raw.prepare_calls) == 3  # distinct (wd, seed_u64) per param -> no seed truncation
    assert {c["wd"] for c in raw.step_calls} == {0.01, 0.0}
    assert len({c["seed"] for c in raw.step_calls}) == 3
    for pids, _gp in raw.prepare_calls:
        assert all(pid < 100 for pid in pids)  # deterministic global_idx, never heap address

    # Step 2 with identical grad buffers reuses cached plan.
    opt.step()
    assert len(raw.prepare_calls) == 3

    # zero_grad(set_to_none=True) + fresh grad allocation refreshes plan with new grad ptrs.
    old_g_keep = [p1.grad, p2.grad, p3.grad]  # prevent allocator reuse of same addresses
    opt.zero_grad(set_to_none=True)
    for pp in (p1, p2, p3):
        pp.grad = torch.randn_like(pp)
    opt.step()
    assert len(raw.prepare_calls) == 6
    del old_g_keep

    # Two distinct MT buckets from same param_group get distinct scalar buffer pointers.
    raw2 = _MockSleekKwBackend()
    pa = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    pb = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    pa.grad = torch.randn_like(pa)
    pb.grad = torch.randn_like(pb)
    opt_iso = ZipSRAdamW(
        [pa, pb],
        lr=1e-3,
        use_cautious=False,
        kernel_backend=raw2,
        warn_untagged_params=False,
    )
    opt_iso.step()
    raw2.step_calls.clear()
    opt_iso.state[pb]["step"] = 5
    opt_iso.state[pa]["step"] = 1
    opt_iso.step()
    assert len(raw2.step_calls) == 2
    assert raw2.step_calls[0]["lr_ptr"] != raw2.step_calls[1]["lr_ptr"]

    # add_param_group() and load_state_dict() clear both _plugin_mt_handles and _plugin_scalar_bufs.
    assert opt._plugin_mt_handles and opt._plugin_scalar_bufs
    p4 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p4.grad = torch.randn_like(p4)
    opt.add_param_group({"params": [p4], "weight_decay": 0.02})
    assert not opt._plugin_mt_handles and not opt._plugin_scalar_bufs
    opt.step()
    opt.load_state_dict(opt.state_dict())
    assert not opt._plugin_mt_handles and not opt._plugin_scalar_bufs

    with patch("zipsr_adamw.core.step_dispatch._is_cuda_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            opt.step()


def test_backend_advance_step_strict_and_normalize_and_l1_codebook() -> None:
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="0-D float32"):
        advance_step_and_validate_lr(
            {"step": 0},
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            dev=cpu,
            capturable=True,
            step_t=None,
            strict_step_t=True,
        )
    st = {"step": torch.tensor([3], dtype=torch.int64)}
    adv = advance_step_and_validate_lr(
        st, lr=1e-3, beta1=0.9, beta2=0.999, dev=cpu, capturable=True, strict_step_t=False
    )
    assert (
        adv.step_dev is not None and adv.step_dev.ndim == 0 and adv.step_dev.dtype == torch.float32
    )
    assert st["step"].ndim == 0 and st["step"].dtype == torch.float32

    seen_cb: list[str] = []

    def _custom_l1(dev: object, m_codebook: str = "nf4") -> tuple[torch.Tensor, torch.Tensor]:
        del dev
        seen_cb.append(m_codebook)
        return torch.zeros(32), torch.zeros(16, dtype=torch.int64)

    prepare_triton_launch_env(
        cpu,
        kernel_fn=lambda: None,
        m_codebook="dyn_signed",
        l1_tables_fn=_custom_l1,
    )
    assert seen_cb == ["dyn_signed"]
    with pytest.raises(TypeError, match="m_codebook"):
        prepare_triton_launch_env(
            cpu,
            kernel_fn=lambda: None,
            m_codebook="dyn_signed",
            l1_tables_fn=lambda _d: (torch.zeros(32), torch.zeros(16, dtype=torch.int64)),
        )


def test_multitensor_delta_epilogue_slab_no_tolist_overlap_and_moe3d_fail_closed() -> None:
    def _mk_entry(seed: int, n_el: int = 256) -> dict[str, object]:
        torch.manual_seed(seed)
        p = torch.randn(n_el, dtype=torch.bfloat16)
        g = torch.randn(n_el, dtype=torch.bfloat16) * 0.5
        return {
            "p": p,
            "g": g,
            "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8),
            "m_scale": torch.full((n_el // 128,), 1e-6, dtype=torch.float32),
            "v_q": torch.zeros(n_el // 2, dtype=torch.uint8),
            "v_scale": torch.full((n_el // 128,), 1e-6, dtype=torch.float32),
            "kahan": None,
            "wd": 0.01,
            "seed": seed,
        }

    # Overlapping slab rejected at construction time.
    with pytest.raises(ValueError, match="Overlapping slab slices"):
        MultiTensorDeltaBuffers(
            idx_slab_i32=torch.empty(128, dtype=torch.int32),
            val_slab_u16=torch.empty(128, dtype=torch.uint16),
            slab_offsets_i64=torch.tensor([0, 0], dtype=torch.int64),
            caps_i64=torch.tensor([64, 64], dtype=torch.int64),
            cursors_i32=torch.zeros(2, dtype=torch.int32),
            overflows_i32=torch.zeros(2, dtype=torch.int32),
            max_entries_per_tensor=(64, 64),
        )

    bufs = allocate_multitensor_delta_buffers([256, 4], "cpu")
    assert bufs.counters_i32 is not None and bufs.counters_i32.shape == (2, 2)
    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("tolist forbidden")):
        _check_mt_delta_buffers(bufs, torch.device("cpu"), 2)

    e0, e1 = _mk_entry(11, 256), _mk_entry(22, 256)
    w0_before, w1_before = e0["p"].clone(), e1["p"].clone()  # type: ignore[union-attr]
    backend = launch_zipsr_multitensor_delta_epilogue_step(
        {"entries": [e0, e1], "device": torch.device("cpu")},
        bufs,
        lr=1e-2,
        step_counter=1,
        is_first_step=True,
        delta_mode=DELTA_MODE_XOR_U16,
        use_triton=False,
    )
    assert backend == "cpu_ref"
    cnts, ovfs = bufs.read_counts_and_overflows()
    assert ovfs[0] is False and ovfs[1] is True
    idx0, val0, ovf0 = bufs.slice_tensor_delta(0)
    assert ovf0 is False and idx0.numel() == cnts[0] > 0
    recon0 = w0_before.view(torch.int16).clone()
    recon0[idx0.long()] ^= val0.view(torch.int16)
    assert torch.equal(recon0.view(torch.bfloat16), e0["p"])  # type: ignore[arg-type]
    assert not torch.equal(w1_before, e1["p"])  # type: ignore[arg-type]

    # cpu_ref honors is_first_step=True even when step_counter=2 (ignores stale m_q=0xFF).
    ea, eb = _mk_entry(77, 128), _mk_entry(77, 128)
    ea["m_q"] = torch.full((64,), 0xFF, dtype=torch.uint8)
    eb["m_q"] = torch.full((64,), 0x77, dtype=torch.uint8)
    launch_zipsr_multitensor_delta_epilogue_step(
        {"entries": [ea], "device": torch.device("cpu")},
        allocate_multitensor_delta_buffers([128], "cpu"),
        lr=1e-2,
        step_counter=2,
        is_first_step=True,
        use_triton=False,
    )
    launch_zipsr_multitensor_delta_epilogue_step(
        {"entries": [eb], "device": torch.device("cpu")},
        allocate_multitensor_delta_buffers([128], "cpu"),
        lr=1e-2,
        step_counter=2,
        is_first_step=True,
        use_triton=False,
    )
    assert torch.equal(ea["p"], eb["p"])  # type: ignore[arg-type]

    # Overwrite mode + validation checks.
    e2 = _mk_entry(33, 128)
    w2_before = e2["p"].clone()  # type: ignore[union-attr]
    buf2 = allocate_multitensor_delta_buffers([128], "cpu")
    launch_zipsr_multitensor_delta_epilogue_step(
        {"entries": [e2], "device": torch.device("cpu")},
        buf2,
        lr=1e-2,
        step_counter=1,
        is_first_step=True,
        delta_mode=DELTA_MODE_OVERWRITE_U16,
        use_triton=False,
    )
    idx2, val2, ovf2 = buf2.slice_tensor_delta(0)
    assert not ovf2
    recon2 = w2_before.view(torch.int16).clone()
    recon2[idx2.long()] = val2.view(torch.int16)
    assert torch.equal(recon2.view(torch.bfloat16), e2["p"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max="):
        bad = _mk_entry(44, 130)
        launch_zipsr_multitensor_delta_epilogue_step(
            {"entries": [bad], "device": torch.device("cpu")},
            allocate_multitensor_delta_buffers([128], "cpu"),
            lr=1e-2,
            use_triton=False,
        )

    assert zipsr_moe3d_shell_kernel is not None
    p_m = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="DIRTY_XOR_DELTA"):
        launch_zipsr_moe3d_step(p_m, p_m.clone(), init_moe3d_expert_state(p_m), lr=1e-3, epilogue=4)


def test_dtensor_import_fallback_strided_shard_and_state_splits() -> None:
    cls = _import_dtensor()
    assert cls.__name__ == "DTensor"

    class _StridedShard:
        dim = 1

    class _Shard0:
        dim = 0

    assert is_shard_placement(_StridedShard()) is True
    assert has_non_dim0_shard([_Shard0(), _StridedShard()]) is True
    assert has_non_dim0_shard([_Shard0()]) is False

    x = ZipSRState4Bit.zeros((128, 128), kind="nf4", device="cpu")
    parts = torch.split(x, [64, 64], dim=0)
    assert len(parts) == 2 and parts[0].shape == (64, 128) and parts[1].shape == (64, 128)

    empty_x = ZipSRState4Bit.zeros((0, 128), kind="nf4", device="cpu")
    empty_parts = torch.split(empty_x, 64, dim=0)
    assert len(empty_parts) == 1 and empty_parts[0].shape == (0, 128)

    with patch.object(ZipSRState4Bit, "dequantize", wraps=x.dequantize) as mock_dq:
        col_parts = torch.split(x, 64, dim=1)
        assert len(col_parts) == 2 and mock_dq.call_count == 1


def test_aarch64_odirect_64k_page_liburing_errors_and_tier2_tier3(tmp_path: Path) -> None:
    empty_os = SimpleNamespace()
    assert resolve_odirect_flag(machine="aarch64", os_mod=empty_os) == 0x10000
    assert resolve_odirect_flag(machine="arm64", os_mod=empty_os) == 0x10000
    assert resolve_odirect_flag(machine="x86_64", os_mod=empty_os) == 0x4000
    assert resolve_odirect_flag(machine="aarch64", os_mod=empty_os) != 0x4000
    assert resolve_odirect_flag(machine="riscv64", os_mod=empty_os) is None

    # 64 KiB page alignment + 4096 B O_DIRECT file offset/len round-trip (R-P0-1).
    with patch("os.sysconf", return_value=65536):
        assert get_system_page_alignment() == 65536
        with AlignedBuffer(100) as ab:
            assert ab.alignment == 65536 and ab.size == 65536
            with pytest.raises(ValueError, match="out of bounds"):
                write_aligned_buffer(
                    -1,
                    ab,
                    0,
                    ab.size + 4096,
                    stream_class=FDPStreamClass.HOT_WEIGHTS,
                    ring=None,
                    use_odirect=False,
                )
            with pytest.raises(ValueError, match="out of bounds"):
                read_aligned_buffer(-1, ab, 0, ab.size + 4096, ring=None, use_odirect=False)
            caps = probe_iouring_fdp_capabilities(tmp_path, read_only=False)
            if caps.odirect_ok:
                fpath = tmp_path / "odirect_64k.bin"
                fd, used_od, _ = open_stream_file(
                    fpath,
                    for_write=True,
                    stream_class=FDPStreamClass.HOT_WEIGHTS,
                    prefer_odirect=True,
                )
                try:
                    assert used_od is True
                    payload = b"Z" * 8192
                    ab.write_bytes(0, payload)
                    assert (
                        write_aligned_buffer(
                            fd,
                            ab,
                            0,
                            8192,
                            stream_class=FDPStreamClass.HOT_WEIGHTS,
                            ring=None,
                            use_odirect=True,
                        )
                        == 8192
                    )
                finally:
                    os.close(fd)
                rfd, used_rod, _ = open_stream_file(
                    fpath,
                    for_write=False,
                    stream_class=FDPStreamClass.HOT_WEIGHTS,
                    prefer_odirect=True,
                )
                try:
                    assert used_rod is True
                    ab.zero_range(0, 8192)
                    assert (
                        read_aligned_buffer(rfd, ab, 4096, 4096, ring=None, use_odirect=True)
                        == 4096
                    )
                    assert ab.read_bytes(0, 4096) == b"Z" * 4096
                finally:
                    os.close(rfd)

    # pwrite ENOSPC must NOT be masked by BufferError from unreleased memoryview (R-P1-3).
    with AlignedBuffer(8192) as ab_err:
        with patch("os.pwrite", side_effect=OSError(errno.ENOSPC, "disk full")):
            with pytest.raises(OSError) as ei_sp:
                write_aligned_buffer(
                    -1,
                    ab_err,
                    0,
                    4096,
                    stream_class=FDPStreamClass.HOT_WEIGHTS,
                    ring=None,
                    use_odirect=False,
                )
            assert ei_sp.value.errno == errno.ENOSPC

    # O_DIRECT read fallback must use aligned os.preadv(memoryview) (never unaligned os.pread)
    # and propagate EIO cleanly without BufferError on AlignedBuffer.__exit__.
    if hasattr(os, "preadv"):
        seen_bufs: list[object] = []

        def _fake_preadv(_fd: int, buffers: list[memoryview], _offset: int) -> int:
            seen_bufs.extend(buffers)
            raise OSError(errno.EIO, "io error")

        with AlignedBuffer(8192) as ab_rd:
            with (
                patch("os.pread", side_effect=AssertionError("os.pread must not be called")),
                patch("os.preadv", side_effect=_fake_preadv),
            ):
                with pytest.raises(OSError) as ei_rd:
                    read_aligned_buffer(-1, ab_rd, 0, 4096, ring=None, use_odirect=True)
                assert ei_rd.value.errno == errno.EIO
        assert len(seen_bufs) == 1 and isinstance(seen_bufs[0], memoryview)

    # Big-endian rejected unconditionally + write_stream offset 44.
    with pytest.raises(OSError) as ei:
        open_io_uring_ring(entries=8, _machine="aarch64", _byteorder="big")
    assert ei.value.errno == errno.ENOSYS
    assert IoUringSqe.write_stream.offset == 44

    class _CFn:
        def __init__(self, fn: object) -> None:
            self._fn = fn
            self.argtypes: object = None
            self.restype: object = None

        def __call__(self, *a: object, **kw: object) -> object:
            return self._fn(*a, **kw)  # type: ignore[operator]

    def _make_fake_lib(
        *,
        minor: int = 4,
        init_rc: int = 0,
        sqe_buf: ctypes.Array[ctypes.c_char] | None = None,
        submit_seq: list[int] | None = None,
        cqe_seq: list[tuple[int, int]] | None = None,
        eintr_once: bool = False,
        null_sqe: bool = False,
    ) -> tuple[SimpleNamespace, dict[str, int]]:
        counters = {"exit": 0, "submit": 0, "wait_cqe": 0}
        cqe_mem = IoUringCqe()
        cqe_idx = {"i": 0}
        sub_idx = {"i": 0}
        did_eintr = {"done": False}
        sqe_mem = (
            ctypes.create_string_buffer(ctypes.sizeof(IoUringSqe)) if sqe_buf is None else sqe_buf
        )

        def _init_params(entries: int, _ring: object, params: object) -> int:
            if init_rc < 0:
                return init_rc
            ctypes.cast(params, ctypes.POINTER(ctypes.c_uint32))[0] = entries
            return 0

        def _exit(_r: object) -> None:
            counters["exit"] += 1

        def _get_sqe(_r: object) -> int:
            return 0 if null_sqe else ctypes.addressof(sqe_mem)

        def _submit(_r: object, _n: int) -> int:
            counters["submit"] += 1
            if submit_seq is not None and sub_idx["i"] < len(submit_seq):
                val = submit_seq[sub_idx["i"]]
                sub_idx["i"] += 1
                return val
            return int(_n)

        def _wait_cqe(_r: object, out_ptr: object) -> int:
            counters["wait_cqe"] += 1
            if eintr_once and not did_eintr["done"]:
                did_eintr["done"] = True
                return -errno.EINTR
            assert cqe_seq is not None
            ud, res = cqe_seq[cqe_idx["i"]]
            cqe_idx["i"] += 1
            cqe_mem.user_data = ud
            cqe_mem.res = res
            ptr_arr = ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_void_p))
            ptr_arr[0] = ctypes.addressof(cqe_mem)
            return 0

        return (
            SimpleNamespace(
                io_uring_major_version=_CFn(lambda: 2),
                io_uring_minor_version=_CFn(lambda: minor),
                io_uring_queue_init_params=_CFn(_init_params),
                io_uring_queue_exit=_CFn(_exit),
                io_uring_get_sqe=_CFn(_get_sqe),
                io_uring_prep_read=_CFn(lambda *_a: None),
                io_uring_prep_write=_CFn(lambda *_a: None),
                io_uring_prep_fsync=_CFn(lambda *_a: None),
                io_uring_sqe_set_data64=_CFn(lambda *_a: None),
                io_uring_submit_and_wait=_CFn(_submit),
                io_uring_wait_cqe=_CFn(_wait_cqe),
                io_uring_peek_cqe=_CFn(lambda *_a: 0),
                io_uring_cqe_seen=_CFn(lambda *_a: None),
            ),
            counters,
        )

    def _fail_loader(name: str) -> None:
        raise OSError(errno.ENOENT, f"missing {name}")

    # R-P1-1: init failure must NOT invoke io_uring_queue_exit.
    bad_lib, bad_cnt = _make_fake_lib(init_rc=-errno.ENOMEM)
    with pytest.raises(OSError):
        r_bad = LibUringRing(entries=8, _lib=bad_lib)
        del r_bad
    import gc

    gc.collect()
    assert bad_cnt["exit"] == 0

    # R-P1-2 + R-P1-7: partial submit retry, EINTR, write_stream 6.16 gating, error branches.
    sqe_buf = ctypes.create_string_buffer(ctypes.sizeof(IoUringSqe))
    ok_lib, ok_cnt = _make_fake_lib(
        sqe_buf=sqe_buf,
        submit_seq=[1, 1],
        cqe_seq=[(0, 2048), (1, 4096), (0, 2048)],
        eintr_once=True,
    )
    with patch("platform.release", return_value="6.18.0-test"):
        r_ok = LibUringRing(entries=8, allow_sqe_write_stream=True, _lib=ok_lib)
        res = r_ok.submit_batch_rw([(23, 3, 0, 0x1000, 4096, 2), (23, 3, 4096, 0x2000, 4096, 2)])
        assert res == [4096, 4096]
        assert ok_cnt["submit"] == 3  # partial wave (1+1) + short-transfer resubmit (1)
        assert IoUringSqe.from_buffer(sqe_buf).write_stream == 2
        r_ok.close()

    sqe_old = ctypes.create_string_buffer(ctypes.sizeof(IoUringSqe))
    old_k_lib, _ = _make_fake_lib(sqe_buf=sqe_old, cqe_seq=[(0, 4096)])
    with patch("platform.release", return_value="6.12.0-test"):
        r_old_k = LibUringRing(entries=8, allow_sqe_write_stream=True, _lib=old_k_lib)
        r_old_k.submit_batch_rw([(23, 3, 0, 0x1000, 4096, 2)])
        assert IoUringSqe.from_buffer(sqe_old).write_stream == 0
        r_old_k.close()

    for kw, match_s in (
        ({"null_sqe": True}, "NULL"),
        ({"submit_seq": [-errno.EIO]}, "submit_and_wait"),
        ({"submit_seq": [0]}, "stalled"),
        ({"cqe_seq": [(0, -errno.EIO)]}, "op=23"),
        ({"cqe_seq": [(0, 0)]}, "0-byte"),
    ):
        elib, _ = _make_fake_lib(**kw)  # type: ignore[arg-type]
        re_ring = LibUringRing(entries=8, _lib=elib)
        with pytest.raises(OSError, match=match_s):
            re_ring.submit_batch_rw([(23, 3, 0, 0x1000, 4096, 0)])
        re_ring.close()

    # R-P1-4: without liburing-ffi AND without libatomic, aarch64 fails closed (no pthread_mutex).
    old_lib, _ = _make_fake_lib(minor=3)
    with patch("platform.system", return_value="Linux"):
        with pytest.raises(OSError, match="aarch64_requires_liburing_ffi_or_libatomic"):
            open_io_uring_ring(
                entries=8,
                _machine="aarch64",
                _byteorder="little",
                _liburing_loader=lambda _n: old_lib,
                _libatomic_loader=_fail_loader,
            )
        good_lib, _ = _make_fake_lib(minor=4)
        ring = open_io_uring_ring(
            entries=8,
            _machine="aarch64",
            _byteorder="little",
            _liburing_loader=lambda _n: good_lib,
        )
        assert isinstance(ring, LibUringRing) and ring.barrier_kind == "liburing_ffi"
        ring.close()

    # Tier-2 libatomic end-to-end via open_io_uring_ring(_machine="aarch64").
    ops_log: list[tuple[str, int]] = []
    cell = ctypes.c_uint32(0)

    def _ld(ptr: object, order: int) -> int:
        del ptr
        ops_log.append(("ld", order))
        return cell.value

    def _st(ptr: object, val: object, order: int) -> None:
        del ptr
        ops_log.append(("st", order))
        cell.value = int(val.value) if hasattr(val, "value") else int(val)  # type: ignore[arg-type]

    fake_liba = SimpleNamespace(__atomic_load_4=_CFn(_ld), __atomic_store_4=_CFn(_st))
    with patch("platform.system", return_value="Linux"):
        try:
            t2_ring = open_io_uring_ring(
                entries=8,
                _machine="aarch64",
                _byteorder="little",
                _liburing_loader=_fail_loader,
                _libatomic_loader=lambda _n: fake_liba,
            )
        except OSError:
            t2_ring = None
        if t2_ring is not None:
            assert t2_ring.barrier_kind == "libatomic"
            t2_ring._fill_sqe(opcode=23, fd=3, offset=0, addr=0, length=0, user_data=0)
            assert any(k == "st" and ord_ == 3 for k, ord_ in ops_log)
            t2_ring.close()


def test_async_dcp_adapter_iouring_fdp_filters_keys_validates_and_closes(tmp_path: Path) -> None:
    model = nn.Sequential(nn.Linear(128, 128, bias=False).to(torch.bfloat16))
    opt = ZipSRAdamW(model, lr=1e-3, use_triton=False)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()

    with pytest.raises(ValueError, match="storage_backend"):
        AsyncZipSRCheckpointAdapter(model, opt, storage_backend="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown fdp_kwargs"):
        AsyncZipSRCheckpointAdapter(
            model, opt, storage_backend="iouring_fdp", fdp_kwargs={"bogus": 1}
        )
    with pytest.raises(ValueError, match="power-of-2"):
        AsyncZipSRCheckpointAdapter(
            model, opt, storage_backend="iouring_fdp", fdp_kwargs={"ring_entries": 12}
        )

    created_readers: list[int] = []
    closed_writers: list[int] = []
    closed_readers: list[int] = []
    seen_reader_kw: dict[str, object] = {}

    from zipsr_adamw.distributed import dcp_fdp_writer as dfw

    orig_w_close = dfw.ZipSRIOUringFDPStorageWriter.close
    orig_r_init = dfw.ZipSRIOUringFDPStorageReader.__init__
    orig_r_close = dfw.ZipSRIOUringFDPStorageReader.close

    def _w_close(self: object) -> None:
        closed_writers.append(id(self))
        orig_w_close(self)  # type: ignore[arg-type]

    def _r_init(self: object, path: object, **kw: object) -> None:
        created_readers.append(id(self))
        seen_reader_kw.update(kw)
        orig_r_init(self, path, **kw)  # type: ignore[arg-type]

    def _r_close(self: object) -> None:
        closed_readers.append(id(self))
        orig_r_close(self)  # type: ignore[arg-type]

    fdp_kw = {
        "prefer_iouring": False,
        "prefer_odirect": False,
        "chunk_bytes": 65536,
        "ring_entries": 16,
        "staging_buffer_bytes": 131072,
    }
    ckpt = tmp_path / "fdp_ckpt"
    with (
        patch.object(dfw.ZipSRIOUringFDPStorageWriter, "close", _w_close),
        patch.object(dfw.ZipSRIOUringFDPStorageReader, "__init__", _r_init),
        patch.object(dfw.ZipSRIOUringFDPStorageReader, "close", _r_close),
    ):
        with AsyncZipSRCheckpointAdapter(
            model, opt, use_pinned_mem=False, storage_backend="iouring_fdp", fdp_kwargs=fdp_kw
        ) as ad:
            h = ad.async_save(ckpt)
            assert h.telemetry["storage_backend"] == "iouring_fdp"
            h.result()
            assert h.telemetry["fdp_stats"].bytes_submitted > 0  # R-P2-1 live stats after reset()
            ad.load(ckpt, no_dist=True)
            # Load failure path must still close reader (R-P1-7).
            from torch.distributed.checkpoint.api import CheckpointException

            with pytest.raises((FileNotFoundError, CheckpointException)):
                ad.load(tmp_path / "missing_ckpt", no_dist=True)

    assert "staging_buffer_bytes" not in seen_reader_kw
    assert set(seen_reader_kw.keys()) == {
        "prefer_iouring",
        "prefer_odirect",
        "chunk_bytes",
        "ring_entries",
    }
    assert len(set(closed_writers)) == 1
    assert len(created_readers) == 2 and set(created_readers) == set(closed_readers)
