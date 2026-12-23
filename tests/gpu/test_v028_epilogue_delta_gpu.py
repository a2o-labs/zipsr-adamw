"""GPU tests for `EPILOGUE_DIRTY_XOR_DELTA = 4` (round-trip, overflow, no-sync, 0 spills)."""

from __future__ import annotations

import shutil
from unittest.mock import patch

import pytest
import torch

from zipsr_adamw.core.kernels.shells import zipsr_single_shell_kernel
from zipsr_adamw.kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    iter_triton_compiled_kernels,
    scan_kernel_spills,
)
from zipsr_adamw.kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    allocate_delta_buffers,
    launch_zipsr_delta_epilogue_step,
)
from zipsr_adamw.runtime.delta_sync import (
    SparseTensorDelta,
    apply_xor_delta_inplace,
    compress_delta_zstd1,
    decompress_delta_zstd1,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def _init_gpu_state(n_el: int) -> dict[str, torch.Tensor]:
    return {
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8, device="cuda"),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device="cuda"),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device="cuda"),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device="cuda"),
    }


@pytest.mark.parametrize(
    "weight_mode",
    (WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_BF16_RTN_ECO050),
)
@pytest.mark.parametrize("delta_mode", (DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16))
def test_delta_epilogue_zero_diff_roundtrip_and_zero_spills(
    weight_mode: int, delta_mode: int
) -> None:
    torch.manual_seed(17)
    n_el = 32768
    w0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)
    g0 = (torch.randn(n_el) * 0.01).to(device="cuda", dtype=torch.bfloat16)
    w_train = w0.clone()
    st = _init_gpu_state(n_el)
    buf = allocate_delta_buffers(n_el, "cuda")

    # Verify zero .item() host sync inside launch path (CUDAGraph capture safe).
    with patch.object(
        torch.Tensor, "item", side_effect=AssertionError("unexpected .item() host sync")
    ):
        bk = launch_zipsr_delta_epilogue_step(
            w_train,
            g0,
            st,
            buf,
            lr=1e-2,
            weight_mode=weight_mode,
            delta_mode=delta_mode,
            use_triton=True,
        )
    assert bk == "triton"
    torch.cuda.synchronize()
    cnt, ovf = buf.read_count_and_overflow()
    assert not ovf and 0 < cnt <= n_el

    patch_t = SparseTensorDelta("w", buf.idx_i32[:cnt], buf.val_u16[:cnt], delta_mode)
    w_worker = w0.clone()
    apply_xor_delta_inplace(w_worker, patch_t)
    assert torch.equal(w_worker, w_train)
    assert float((w_worker.float() - w_train.float()).abs().max().item()) == 0.0

    # Check live Triton register spills == 0.
    for entry in iter_triton_compiled_kernels(zipsr_single_shell_kernel):
        spills, _ = scan_kernel_spills(entry[-1] if isinstance(entry, tuple) else entry)
        assert int(spills) == 0, f"Register spill ({spills}) in zipsr_single_shell_kernel"


def test_delta_epilogue_overflow_flag_and_zstd1_ratio() -> None:
    torch.manual_seed(29)
    n_el = 16384
    w0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)
    g0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)

    # Forced overflow via tiny max_entries=16.
    buf_tiny = allocate_delta_buffers(16, "cuda")
    launch_zipsr_delta_epilogue_step(
        w0.clone(),
        g0,
        _init_gpu_state(n_el),
        buf_tiny,
        lr=2e-2,
        delta_mode=DELTA_MODE_XOR_U16,
        use_triton=True,
    )
    torch.cuda.synchronize()
    cnt_o, ovf = buf_tiny.read_count_and_overflow()
    assert ovf is True and cnt_o > 16

    # Optional zstd-1 ratio comparison on real sparse XOR stream vs overwrite stream.
    if shutil.which("zstd") is not None:
        buf_ov = allocate_delta_buffers(n_el, "cuda")
        buf_xr = allocate_delta_buffers(n_el, "cuda")
        launch_zipsr_delta_epilogue_step(
            w0.clone(),
            g0,
            _init_gpu_state(n_el),
            buf_ov,
            lr=1e-3,
            delta_mode=DELTA_MODE_OVERWRITE_U16,
            use_triton=True,
        )
        launch_zipsr_delta_epilogue_step(
            w0.clone(),
            g0,
            _init_gpu_state(n_el),
            buf_xr,
            lr=1e-3,
            delta_mode=DELTA_MODE_XOR_U16,
            use_triton=True,
        )
        torch.cuda.synchronize()
        c_ov, _ = buf_ov.read_count_and_overflow()
        c_xr, _ = buf_xr.read_count_and_overflow()
        assert c_ov == c_xr and c_xr > 0
        raw_ov = buf_ov.val_u16[:c_ov].cpu().numpy().tobytes()
        raw_xr = buf_xr.val_u16[:c_xr].cpu().numpy().tobytes()
        z_ov = compress_delta_zstd1(raw_ov)
        z_xr = compress_delta_zstd1(raw_xr)
        assert decompress_delta_zstd1(z_xr) == raw_xr
        assert len(z_xr) > 0 and len(z_ov) > 0
