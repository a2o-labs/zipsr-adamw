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
"""Companion GPU parity & kernel-elimination benchmark for `M3.1` FP8/MXFP8 epilogue.

Run on CUDA SM89 / SM90 / SM100 / SM120 (NOT executed in CPU-only build sessions):
    python benchmarks/verify_m31_fp8_mxfp8_epilogue.py
"""

from __future__ import annotations

import time

import torch

from zipsr_adamw.kernels.triton_fp8_epilogue import (
    SUPPORTED_FP8_EPILOGUE_MODES,
    launch_zipsr_fp8_epilogue_step,
    quantize_fp8_rowwise_ref,
    quantize_fp8_tensorwise_ref,
    quantize_mxfp8_ue8m0_dual_ref,
    quantize_mxfp8_ue8m0_rowwise_ref,
)
from zipsr_adamw.kernels.triton_v3 import launch_zipsr_single_step


def _init_packed_state(p: torch.Tensor) -> dict[str, object]:
    n = p.numel()
    nb = n // 128
    return {
        "step": 0,
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8, device=p.device),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8, device=p.device),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
    }


def _check_parity_mode(mode: str, shape: tuple[int, int] = (256, 512)) -> None:
    torch.manual_seed(42)
    r, c = shape
    p_gpu = torch.randn(r, c, dtype=torch.bfloat16, device="cuda")
    g_gpu = torch.randn(r, c, dtype=torch.bfloat16, device="cuda")
    st = _init_packed_state(p_gpu)
    r_data = torch.empty((r, c), dtype=torch.float8_e4m3fn, device="cuda")
    c_data = (
        torch.empty((c, r), dtype=torch.float8_e4m3fn, device="cuda")
        if mode == "mxfp8_ue8m0_dual"
        else None
    )
    c_scale = (
        torch.empty((c, r // 32), dtype=torch.uint8, device="cuda")
        if mode == "mxfp8_ue8m0_dual"
        else None
    )
    if mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        r_scale = torch.full((r, c // 32), 127, dtype=torch.uint8, device="cuda")
        amax_buf = None
    elif mode == "fp8_rowwise":
        r_scale = torch.ones((r,), dtype=torch.float32, device="cuda")
        amax_buf = torch.zeros((r,), dtype=torch.float32, device="cuda")
    else:
        r_scale = torch.ones((1,), dtype=torch.float32, device="cuda")
        amax_buf = torch.zeros((1,), dtype=torch.float32, device="cuda")

    backend = launch_zipsr_fp8_epilogue_step(
        p_gpu,
        g_gpu,
        st,
        mode=mode,
        row_data=r_data,
        row_scale=r_scale,
        col_data=c_data,
        col_scale=c_scale,
        amax_buf=amax_buf,
        lr=1e-3,
        weight_mode=1,
        base_seed=7,
    )
    torch.cuda.synchronize()

    if mode == "mxfp8_ue8m0_rowwise":
        ref_d, ref_s = quantize_mxfp8_ue8m0_rowwise_ref(p_gpu)
        assert int((r_data.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
        assert int((r_scale != ref_s).sum().item()) == 0
        try:
            from torchao.prototype.mx_formats.mx_tensor import (
                to_mx,  # type: ignore[import-not-found]
            )

            ao_s, ao_d = to_mx(p_gpu.float(), elem_dtype=torch.float8_e4m3fn, block_size=32)
            assert int((r_scale.view(-1) != ao_s.view(torch.uint8).view(-1)).sum().item()) == 0
            assert int((r_data.view(torch.uint8) != ao_d.view(torch.uint8)).sum().item()) == 0
        except ImportError:
            pass
    elif mode == "mxfp8_ue8m0_dual":
        ref_rd, ref_rs, ref_cd, ref_cs = quantize_mxfp8_ue8m0_dual_ref(p_gpu)
        assert int((r_data.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
        assert int((r_scale != ref_rs).sum().item()) == 0
        assert c_data is not None and c_scale is not None
        assert int((c_data.view(torch.uint8) != ref_cd.view(torch.uint8)).sum().item()) == 0
        assert int((c_scale != ref_cs).sum().item()) == 0
    elif mode == "fp8_rowwise":
        ref_d, ref_a = quantize_fp8_rowwise_ref(p_gpu, r_scale)
        assert int((r_data.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
        assert amax_buf is not None and float((amax_buf - ref_a).abs().max().item()) == 0.0
    else:
        ref_d, ref_a = quantize_fp8_tensorwise_ref(p_gpu, r_scale)
        assert int((r_data.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
        assert amax_buf is not None and float((amax_buf - ref_a).abs().max().item()) == 0.0
    print(f"PARITY_OK mode={mode} backend={backend} shape={shape}")


def _bench_shape(shape: tuple[int, int], iters: int = 20) -> None:
    r, c = shape
    p = torch.randn(r, c, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(r, c, dtype=torch.bfloat16, device="cuda")
    st_f = _init_packed_state(p)
    st_2 = _init_packed_state(p.clone())
    p2 = p.clone()
    r_data = torch.empty((r, c), dtype=torch.float8_e4m3fn, device="cuda")
    r_scale = torch.full((r, c // 32), 127, dtype=torch.uint8, device="cuda")

    for _ in range(5):
        launch_zipsr_fp8_epilogue_step(
            p, g, st_f, mode="mxfp8_ue8m0_rowwise", row_data=r_data, row_scale=r_scale
        )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        launch_zipsr_fp8_epilogue_step(
            p, g, st_f, mode="mxfp8_ue8m0_rowwise", row_data=r_data, row_scale=r_scale
        )
    torch.cuda.synchronize()
    fused_ms = (time.perf_counter() - t0) * 1000.0 / iters

    for _ in range(5):
        launch_zipsr_single_step(
            p2,
            g,
            st_2["m_q"],
            st_2["m_scale"],
            st_2["v_q"],
            st_2["v_scale"],
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=1e-8,
            weight_decay=0.01,
            eco_ef_gain=0.5,
            eco_ef_cap=0.25,
            base_seed=7,
            step_counter=1,
            blocks_per_program=8,
        )
        quantize_mxfp8_ue8m0_rowwise_ref(p2)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(iters):
        launch_zipsr_single_step(
            p2,
            g,
            st_2["m_q"],
            st_2["m_scale"],
            st_2["v_q"],
            st_2["v_scale"],
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=1e-8,
            weight_decay=0.01,
            eco_ef_gain=0.5,
            eco_ef_cap=0.25,
            base_seed=7,
            step_counter=1,
            blocks_per_program=8,
        )
        quantize_mxfp8_ue8m0_rowwise_ref(p2)
    torch.cuda.synchronize()
    twopass_ms = (time.perf_counter() - t1) * 1000.0 / iters
    print(
        f"BENCH shape={shape} fused_ms={fused_ms:.4f} twopass_ms={twopass_ms:.4f} speedup={twopass_ms / max(fused_ms, 1e-9):.3f}x"
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for verify_m31_fp8_mxfp8_epilogue.py")
    for m in SUPPORTED_FP8_EPILOGUE_MODES:
        _check_parity_mode(m)
    for sh in ((4096, 4096), (11008, 4096)):
        _bench_shape(sh)


if __name__ == "__main__":
    main()
