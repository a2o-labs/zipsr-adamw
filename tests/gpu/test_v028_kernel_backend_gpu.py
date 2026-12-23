"""GPU conformance tests for `ZipSRKernelBackend` built-in Triton backend (`v0.2.8 Task B3`)."""

from __future__ import annotations

import pytest
import torch

from zipsr_adamw.core.kernels.step_device import EPILOGUE_DIRTY_XOR_DELTA, EPILOGUE_NONE
from zipsr_adamw.kernels.backend import TRITON_ZIPSR_AVAILABLE, WEIGHT_MODE_BF16_SR_NOECO
from zipsr_adamw.kernels.plugin_api import (
    TritonZipSRKernelBackend,
    make_step_scalars_0d,
    resolve_kernel_backend,
)
from zipsr_adamw.kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    allocate_delta_buffers,
    launch_zipsr_delta_epilogue_step,
)
from zipsr_adamw.runtime.delta_sync import SparseTensorDelta, apply_xor_delta_inplace
from zipsr_adamw.testing.backend_conformance import verify_backend_conformance

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def test_triton_backend_gpu_conformance_and_resolver() -> None:
    bk = resolve_kernel_backend(
        device="cuda",
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        epilogue=EPILOGUE_NONE,
        requested="triton",
        strict=True,
    )
    assert isinstance(bk, TritonZipSRKernelBackend)
    report = verify_backend_conformance(
        bk,
        device="cuda",
        seed=2026,
        n_elements=4096,
        n_steps=4,
        n_trials=16,
        check_zero_sync=True,
    )
    assert report.passed, f"GPU conformance failed: {report.failures} checks={report.checks}"
    assert report.checks.get("epilogue_delta_roundtrip") is True
    assert report.checks.get("zero_host_sync") is True


def test_delta_epilogue_cudagraph_capture_and_replay() -> None:
    torch.manual_seed(41)
    n_el = 8192
    w0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)
    g = (torch.randn(n_el) * 0.02).to(device="cuda", dtype=torch.bfloat16)
    p = w0.clone()
    st = {
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8, device="cuda"),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device="cuda"),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device="cuda"),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device="cuda"),
    }
    buf = allocate_delta_buffers(n_el, "cuda")
    lr_t, _ib1, _ib2, step_t = make_step_scalars_0d("cuda", lr=1e-2, step=1, beta1=0.9, beta2=0.95)
    # Warmup outside capture.
    p_warm = w0.clone()
    st_warm = {k: v.clone() for k, v in st.items()}
    launch_zipsr_delta_epilogue_step(
        p_warm,
        g,
        st_warm,
        buf,
        lr=lr_t,
        step_t=step_t.clone(),
        delta_mode=DELTA_MODE_OVERWRITE_U16,
        capturable=True,
        use_triton=True,
    )
    torch.cuda.synchronize()
    buf.reset()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        launch_zipsr_delta_epilogue_step(
            p,
            g,
            st,
            buf,
            lr=lr_t,
            step_t=step_t,
            delta_mode=DELTA_MODE_OVERWRITE_U16,
            capturable=True,
            reset_buffers=True,
            use_triton=True,
        )
    # RTB1-P0-4: replay >= 2 times confirming async reset_buffers prevents accumulation/overflow.
    for _rep in range(3):
        w_before = p.clone()
        cg.replay()
        torch.cuda.synchronize()
        cnt, ovf = buf.read_count_and_overflow()
        assert not ovf and 0 < cnt <= n_el
        w_rec = w_before.clone()
        apply_xor_delta_inplace(
            w_rec,
            SparseTensorDelta("p", buf.idx_i32[:cnt], buf.val_u16[:cnt], DELTA_MODE_OVERWRITE_U16),
        )
        assert torch.equal(w_rec, p)

    # Confirm built-in supports() declines FP32_MASTER with EPILOGUE=4.
    bk = TritonZipSRKernelBackend()
    assert not bk.supports(
        device="cuda",
        cc=None,
        weight_mode=0,
        epilogue=EPILOGUE_DIRTY_XOR_DELTA,
        param_dtype=torch.bfloat16,
        grad_dtype=torch.bfloat16,
    )
