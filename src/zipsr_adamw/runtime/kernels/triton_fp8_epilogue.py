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
"""Single-pass BF16-SR + FP8 / MXFP8 epilogue launcher over the unified Triton core (`R1`).

All GPU step math delegates to `core/kernels/shells.py` (`zipsr_single_shell_kernel` with
`EPILOGUE=EPILOGUE_FP8_MXFP8` and `zipsr_mxfp8_dual_shell_kernel`).
"""

from __future__ import annotations

import warnings
from typing import Any

import torch

from ...core.kernels.shells import (
    check_epilogue_supported,
)
from ...core.kernels.shells import (
    zipsr_mxfp8_dual_shell_kernel as zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)
from ...core.kernels.shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
)
from ...core.kernels.step_device import (
    EPILOGUE_FP8_MXFP8,
    FP8_SUBMODE_FP8_ROWWISE,
    FP8_SUBMODE_FP8_TENSORWISE,
    FP8_SUBMODE_MXFP8_ROWWISE,
    _f32_to_e8m0_rceil_triton,
)
from ...core.plugin import register_fp8_epilogue_launcher
from ...core.step_cpu import step_quant_cpu_or_eager
from ...kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    extract_and_validate_4bit_state,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from ...quant import ADAMW4BIT_BLOCK_SIZE
from ...seed import to_signed_i64

SUPPORTED_FP8_EPILOGUE_MODES: tuple[str, ...] = (
    "mxfp8_ue8m0_rowwise",
    "mxfp8_ue8m0_dual",
    "fp8_rowwise",
    "fp8_tensorwise",
)

FP8_E4M3FN_MAX: float = 448.0
MXFP8_BLOCK_SIZE: int = 32
E8M0_BIAS: int = 127
E8M0_MAX_BIASED_EXP: int = 254

_MODE_TO_EPILOGUE_INT: dict[str, int] = {
    "mxfp8_ue8m0_rowwise": FP8_SUBMODE_MXFP8_ROWWISE,
    "fp8_rowwise": FP8_SUBMODE_FP8_ROWWISE,
    "fp8_tensorwise": FP8_SUBMODE_FP8_TENSORWISE,
}

_WARNED_FP8_FALLBACK_KEYS: set[str] = set()
_FP8_E4M3FN_DTYPE = getattr(torch, "float8_e4m3fn", None)


def _require_fp8_e4m3fn() -> torch.dtype:
    if _FP8_E4M3FN_DTYPE is None:
        raise RuntimeError("This PyTorch build does not expose torch.float8_e4m3fn.")
    return _FP8_E4M3FN_DTYPE


def _e8m0_u8_to_rcp_fp32_ref(e8m0_u8: torch.Tensor) -> torch.Tensor:
    """Return exact IEEE-754 float32 reciprocal `2^(127 - e8m0)` for `e8m0 in [0, 254]`."""
    e_i32 = e8m0_u8.to(dtype=torch.int32)
    rcp_bits = torch.where(
        e_i32 == E8M0_MAX_BIASED_EXP,
        torch.full_like(e_i32, 0x00400000),
        (E8M0_MAX_BIASED_EXP - e_i32) << 23,
    )
    return rcp_bits.view(torch.float32)


def f32_to_e8m0_rceil_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert non-negative FP32 `amax` to round-up UE8M0 `(e8m0_u8, rcp_fp32)`."""
    a = amax.to(dtype=torch.float32)
    is_special_zero = torch.isnan(a) | (a <= 0.0)
    is_pos_inf = torch.isposinf(a)
    ratio = torch.where(is_special_zero | is_pos_inf, torch.ones_like(a), a / FP8_E4M3FN_MAX)
    u = ratio.view(torch.int32)
    exp_bits = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    normal_e = exp_bits + (mant != 0).to(dtype=torch.int32)
    sub_e = (u > 0x00400000).to(dtype=torch.int32)
    raw_e = torch.where(exp_bits == 0, sub_e, normal_e)
    raw_e = torch.clamp(raw_e, min=0, max=E8M0_MAX_BIASED_EXP)
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, E8M0_MAX_BIASED_EXP), raw_e)
    raw_e = torch.where(is_special_zero, torch.full_like(raw_e, E8M0_BIAS), raw_e)
    e8m0_u8 = raw_e.to(dtype=torch.uint8)
    return e8m0_u8, _e8m0_u8_to_rcp_fp32_ref(e8m0_u8)


def validate_fp8_epilogue_shape(mode: str, shape: tuple[int, ...]) -> None:
    """Validate parameter shape against epilogue mode alignment rules (fail-closed)."""
    if mode not in SUPPORTED_FP8_EPILOGUE_MODES:
        raise ValueError(
            f"Unsupported fp8 epilogue mode {mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}"
        )
    if mode == "fp8_tensorwise":
        if len(shape) == 0 or any(d <= 0 for d in shape):
            raise ValueError(f"fp8_tensorwise requires non-empty tensor shape, got {shape}")
        return
    if len(shape) != 2:
        raise ValueError(f"EPILOGUE mode={mode!r} requires a 2D tensor [R, C], got shape={shape}")
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"EPILOGUE mode={mode!r} requires positive [R, C], got shape={shape}")
    if mode in ("mxfp8_ue8m0_rowwise", "fp8_rowwise"):
        if cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(f"{mode} requires C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}")
    elif mode == "mxfp8_ue8m0_dual":
        if rows % MXFP8_BLOCK_SIZE != 0 or cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(
                f"mxfp8_ue8m0_dual requires R % {MXFP8_BLOCK_SIZE} == 0 and "
                f"C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}"
            )


def quantize_mxfp8_ue8m0_rowwise_ref(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., C]` (`C % 32 == 0`) BF16/FP32 tensor to MXFP8 `(float8_e4m3fn, uint8)`."""
    fp8_dt = _require_fp8_e4m3fn()
    if w_bf16.ndim < 1 or w_bf16.shape[-1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"quantize_mxfp8_ue8m0_rowwise_ref requires last dim % {MXFP8_BLOCK_SIZE} == 0, "
            f"got shape={tuple(w_bf16.shape)}"
        )
    w_f32 = w_bf16.to(dtype=torch.float32)
    orig_shape = w_f32.shape
    w_blk = w_f32.reshape(*orig_shape[:-1], orig_shape[-1] // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
    e8m0_u8, rcp_fp32 = f32_to_e8m0_rceil_ref(w_blk.abs().amax(dim=-1))
    q_f32 = torch.clamp(w_blk * rcp_fp32.unsqueeze(-1), min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.reshape(orig_shape).to(dtype=fp8_dt).contiguous(), e8m0_u8.contiguous()


def _validate_fp8_buffer_dtype(name: str, buf: torch.Tensor | None, fp8_dt: torch.dtype) -> None:
    if buf is not None and buf.dtype != fp8_dt:
        raise TypeError(
            f"{name} must have dtype {fp8_dt}, got {buf.dtype} "
            f"(reinterpret raw uint8 buffers with .view({fp8_dt}) before dispatch)."
        )


def quantize_mxfp8_ue8m0_dual_ref(
    w_bf16: torch.Tensor,
    *,
    col_transposed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` (`R % 32 == 0`, `C % 128 == 0`) to rowwise & colwise MXFP8."""
    validate_fp8_epilogue_shape("mxfp8_ue8m0_dual", tuple(int(d) for d in w_bf16.shape))
    row_data, row_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16)
    col_data, col_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16.transpose(0, 1).contiguous())
    if not col_transposed:
        return (
            row_data,
            row_scale,
            col_data.transpose(0, 1).contiguous(),
            col_scale.transpose(0, 1).contiguous(),
        )
    return row_data, row_scale, col_data, col_scale


def quantize_fp8_rowwise_ref(
    w_bf16: torch.Tensor, scale: torch.Tensor, *, scale_is_inv: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` using per-row `scale[R]` (delayed-scale); return `(qdata, row_amax)`."""
    fp8_dt = _require_fp8_e4m3fn()
    if w_bf16.ndim != 2:
        raise ValueError(f"quantize_fp8_rowwise_ref requires 2D tensor, got {tuple(w_bf16.shape)}")
    sc = scale.to(device=w_bf16.device, dtype=torch.float32).reshape(int(w_bf16.shape[0]))
    mul = (1.0 / torch.clamp(sc, min=1e-30)) if scale_is_inv else sc
    w_f32 = w_bf16.to(dtype=torch.float32)
    q_f32 = torch.clamp(w_f32 * mul.unsqueeze(1), min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.to(dtype=fp8_dt).contiguous(), w_f32.abs().amax(dim=1).contiguous()


def quantize_fp8_tensorwise_ref(
    w_bf16: torch.Tensor, scale: torch.Tensor, *, scale_is_inv: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor using scalar `scale[1]` (delayed-scale); return `(qdata, tensor_amax[1])`."""
    fp8_dt = _require_fp8_e4m3fn()
    sc = scale.to(device=w_bf16.device, dtype=torch.float32).reshape(1)
    mul = (1.0 / torch.clamp(sc, min=1e-30)) if scale_is_inv else sc
    w_f32 = w_bf16.to(dtype=torch.float32)
    q_f32 = torch.clamp(w_f32 * mul, min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.to(dtype=fp8_dt).contiguous(), w_f32.abs().amax().reshape(1).contiguous()


def _mxfp8_swizzled_numel(rows: int, cols: int) -> int:
    return ((rows + 127) // 128) * ((cols + 3) // 4) * 512


def swizzle_mxfp8_scales_32_4_4_ref(scales: torch.Tensor) -> torch.Tensor:
    """Pack logical 2D `[M, K_s]` UE8M0 scales into cuBLAS/TE `(NRB*128, NCB*4)` `SWIZZLE_32_4_4`."""
    if scales.ndim != 2 or scales.dtype != torch.uint8 or scales.shape[0] <= 0 or scales.shape[1] <= 0:  # fmt: skip
        raise ValueError(f"Expected non-empty 2D uint8 scales, got shape={tuple(scales.shape)} dtype={scales.dtype}")  # fmt: skip
    m, ks = int(scales.shape[0]), int(scales.shape[1])
    nrb, ncb = (m + 127) // 128, (ks + 3) // 4
    pad = torch.zeros((nrb * 128, ncb * 4), dtype=torch.uint8, device=scales.device)
    pad[:m, :ks].copy_(scales)
    return pad.view(nrb, 4, 32, ncb, 4).permute(0, 3, 2, 1, 4).contiguous().view(nrb * 128, ncb * 4)  # fmt: skip


def unswizzle_mxfp8_scales_32_4_4_ref(swizzled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Unpack cuBLAS/TE `SWIZZLE_32_4_4` uint8 buffer back to logical 2D `[rows, cols]` scales."""
    r, c = int(rows), int(cols)
    if r <= 0 or c <= 0 or swizzled.dtype != torch.uint8:
        raise ValueError(f"Invalid unswizzle args: shape=({r}, {c}) dtype={swizzled.dtype}")
    nrb, ncb = (r + 127) // 128, (c + 3) // 4
    if swizzled.numel() != nrb * ncb * 512:
        raise ValueError(f"Expected numel={nrb * ncb * 512} for ({r}, {c}), got {swizzled.numel()}")  # fmt: skip
    return swizzled.contiguous().view(nrb, ncb, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(nrb * 128, ncb * 4)[:r, :c].contiguous()  # fmt: skip


def _write_mxfp8_scale(dst: torch.Tensor | None, src: torch.Tensor, swizzle: bool) -> None:
    if dst is not None:
        dst.fill_(0).view(-1).copy_(swizzle_mxfp8_scales_32_4_4_ref(src).reshape(-1)) if swizzle else dst.copy_(src)  # fmt: skip


def _validate_swizzled_scales(
    mode: str, shape: tuple[int, ...], r_s: torch.Tensor | None, c_s: torch.Tensor | None
) -> None:  # fmt: skip
    if mode not in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        raise ValueError(f"swizzle_32_4_4=True unsupported for mode={mode!r}; requires MXFP8.")
    r, c = int(shape[0]), int(shape[1])
    for name, buf, bm, bk in (("row_scale", r_s, r, c // MXFP8_BLOCK_SIZE), ("col_scale", c_s if mode == "mxfp8_ue8m0_dual" else None, c, r // MXFP8_BLOCK_SIZE)):  # fmt: skip
        if buf is None:
            continue
        exp = _mxfp8_swizzled_numel(bm, bk)
        if buf.dtype != torch.uint8 or not buf.is_contiguous() or buf.numel() != exp:
            raise ValueError(f"{name} must be contiguous uint8 with numel={exp}, got dtype={buf.dtype} numel={buf.numel()} contig={buf.is_contiguous()}")  # fmt: skip


def _emit_fp8_epilogue_from_bf16(
    p_local: torch.Tensor, *, mode: str, scale_is_inv: bool, row_data: torch.Tensor | None,
    row_scale: torch.Tensor | None, col_data: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None, amax_buf: torch.Tensor | None = None,
    col_transposed: bool = True, swizzle_32_4_4: bool = False,
) -> None:  # fmt: skip
    if row_data is not None or (mode == "mxfp8_ue8m0_dual" and col_data is not None):
        fp8_dt = _require_fp8_e4m3fn()
        _validate_fp8_buffer_dtype("row_data", row_data, fp8_dt)
        if mode == "mxfp8_ue8m0_dual":
            _validate_fp8_buffer_dtype("col_data", col_data, fp8_dt)
    if swizzle_32_4_4:
        _validate_swizzled_scales(mode, tuple(p_local.shape), row_scale, col_scale)
    if mode == "mxfp8_ue8m0_rowwise":
        q_r, s_r = quantize_mxfp8_ue8m0_rowwise_ref(p_local)
        if row_data is not None:
            row_data.copy_(q_r)
        _write_mxfp8_scale(row_scale, s_r, swizzle_32_4_4)
    elif mode == "mxfp8_ue8m0_dual":
        q_r, s_r, q_c, s_c = quantize_mxfp8_ue8m0_dual_ref(p_local, col_transposed=col_transposed)
        if row_data is not None:
            row_data.copy_(q_r)
        _write_mxfp8_scale(row_scale, s_r, swizzle_32_4_4)
        if col_data is not None:
            col_data.copy_(q_c)
        _write_mxfp8_scale(col_scale, s_c if (col_transposed or not swizzle_32_4_4) else s_c.t().contiguous(), swizzle_32_4_4)  # fmt: skip
    elif mode == "fp8_rowwise":
        if row_scale is None:
            raise ValueError("fp8_rowwise requires row_scale buffer")
        q_r, r_amax = quantize_fp8_rowwise_ref(p_local, row_scale, scale_is_inv=scale_is_inv)
        if row_data is not None:
            row_data.copy_(q_r)
        if amax_buf is not None:
            amax_buf.copy_(r_amax)
    elif mode == "fp8_tensorwise":
        if row_scale is None:
            raise ValueError("fp8_tensorwise requires row_scale scalar buffer")
        q_r, t_amax = quantize_fp8_tensorwise_ref(p_local, row_scale, scale_is_inv=scale_is_inv)
        if row_data is not None:
            row_data.copy_(q_r)
        if amax_buf is not None:
            amax_buf.copy_(t_amax)
    else:
        raise ValueError(f"Unsupported fp8 epilogue mode: {mode!r}")


def step_fp8_epilogue_cpu_ref(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    mode: str,
    row_data: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    col_data: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    amax_buf: torch.Tensor | None = None,
    scale_is_inv: bool = False,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    lr_scale: torch.Tensor | None = None,
    col_transposed: bool = True,
    swizzle_32_4_4: bool = False,
) -> None:
    """Reference CPU/eager ZipSR step + post-SR FP8/MXFP8 epilogue buffer update.

    Note: FP8 dtype validation runs upfront in `launch_zipsr_fp8_epilogue_step` and
    before `.copy_()` in `_emit_fp8_epilogue_from_bf16` (not duplicated here so
    `lr_scale=0` early-return callers like `test_redteam_v025_regressions` remain
    compatible; direct callers passing raw `uint8` with valid `lr > 0` should
    pre-validate or wrap with `.view(torch.float8_e4m3fn)`).
    """
    validate_fp8_epilogue_shape(mode, tuple(int(d) for d in p_local.shape))
    if swizzle_32_4_4:
        _validate_swizzled_scales(mode, tuple(p_local.shape), row_scale, col_scale)
    prev_step_raw = st.get("step", 0)
    prev_step_val = (
        float(prev_step_raw.item())
        if isinstance(prev_step_raw, torch.Tensor)
        else float(prev_step_raw)
    )
    step_quant_cpu_or_eager(
        p_local, g_local, st, lr=lr, b1=float(beta1), b2=float(beta2), eps=float(eps),
        wd=float(weight_decay), base_seed=int(base_seed), capturable=bool(capturable),
        use_cautious=bool(use_cautious), eff_mode=int(weight_mode),
        state_format=str(state_format), block_size=int(block_size),
        philox_rounds=int(philox_rounds), m_nf4_sr=bool(m_nf4_sr),
        eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap), lr_scale=lr_scale,
    )  # fmt: skip
    new_step_raw = st.get("step", 0)
    new_step_val = (
        float(new_step_raw.item())
        if isinstance(new_step_raw, torch.Tensor)
        else float(new_step_raw)
    )
    if new_step_val == prev_step_val:
        return
    _emit_fp8_epilogue_from_bf16(
        p_local, mode=mode, scale_is_inv=bool(scale_is_inv),
        row_data=row_data, row_scale=row_scale,
        col_data=col_data, col_scale=col_scale, amax_buf=amax_buf,
        col_transposed=bool(col_transposed), swizzle_32_4_4=bool(swizzle_32_4_4),
    )  # fmt: skip


def _supports_cuda_fp8_triton(device: torch.device) -> bool:
    if not TRITON_ZIPSR_AVAILABLE or _FP8_E4M3FN_DTYPE is None:
        return False
    if device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return (major, minor) >= (8, 9)
    except Exception:
        return False


def launch_zipsr_fp8_epilogue_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    mode: str,
    row_data: torch.Tensor | None = None,
    row_scale: torch.Tensor | None = None,
    col_data: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    amax_buf: torch.Tensor | None = None,
    scale_is_inv: bool = False,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    use_l1_lut: bool = True,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    blocks_per_program: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    use_triton: bool = True,
    lr_scale: torch.Tensor | None = None,
    col_transposed: bool = True,
    swizzle_32_4_4: bool = False,
) -> str:
    """Launch fused single-pass FP8/MXFP8 epilogue shell (or CPU/eager fallback).

    When `swizzle_32_4_4=True`, Triton scatters active `[M, K_s]` scales into cuBLASLt/TE
    `(NRB*128, NCB*4)` layout; callers/binders must zero-pad unused slots if `M % 128 != 0`
    or `K_s % 4 != 0`.
    """
    check_epilogue_supported(EPILOGUE_FP8_MXFP8)
    validate_fp8_epilogue_shape(mode, tuple(int(d) for d in p_local.shape))
    if swizzle_32_4_4:
        _validate_swizzled_scales(mode, tuple(p_local.shape), row_scale, col_scale)
    if row_data is not None or (mode == "mxfp8_ue8m0_dual" and col_data is not None):
        fp8_dt = _require_fp8_e4m3fn()
        _validate_fp8_buffer_dtype("row_data", row_data, fp8_dt)
        if mode == "mxfp8_ue8m0_dual":
            _validate_fp8_buffer_dtype("col_data", col_data, fp8_dt)
    dev = p_local.device
    lr_scale_ok = lr_scale is None or (
        isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
    )
    can_triton = (
        bool(use_triton)
        and _supports_cuda_fp8_triton(dev)
        and not capturable
        and lr_scale_ok
        and not isinstance(lr, torch.Tensor)
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
        and row_data is not None
        and row_scale is not None
    )
    if mode == "mxfp8_ue8m0_dual":
        can_triton = can_triton and col_data is not None and col_scale is not None

    if not can_triton:
        if dev.type == "cuda" and bool(use_triton):
            tag = f"{dev.type}:{getattr(torch.version, 'hip', None)}:{mode}"
            if tag not in _WARNED_FP8_FALLBACK_KEYS:
                _WARNED_FP8_FALLBACK_KEYS.add(tag)
                warnings.warn(
                    f"FP8/MXFP8 epilogue mode={mode!r} falling back to reference path on {dev} "
                    "(requires CUDA SM89+ with Triton float8e4nv).",
                    UserWarning,
                    stacklevel=2,
                )
        step_fp8_epilogue_cpu_ref(
            p_local, g_local, st, mode=mode, row_data=row_data, row_scale=row_scale,
            col_data=col_data, col_scale=col_scale, amax_buf=amax_buf,
            scale_is_inv=scale_is_inv, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
            weight_decay=weight_decay, base_seed=base_seed, capturable=capturable,
            use_cautious=use_cautious, weight_mode=weight_mode, state_format=state_format,
            block_size=block_size, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr,
            eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale,
            col_transposed=bool(col_transposed), swizzle_32_4_4=bool(swizzle_32_4_4),
        )  # fmt: skip
        return "cpu_ref_fp8_epilogue"

    m_q, m_scale, v_q, v_scale, k_raw = extract_and_validate_4bit_state(
        st, state_format, p_local, weight_mode=weight_mode, alloc_kahan_shape=tuple(p_local.shape)
    )
    kahan_ptr = k_raw if k_raw is not None else p_local
    has_lr_scale = lr_scale is not None
    sa = advance_step_and_validate_lr(
        st, lr=lr, beta1=beta1, beta2=beta2, dev=dev, lr_scale=lr_scale, capturable=False
    )
    if not sa.ok:
        return "skipped_invalid_lr"
    lr_val_f = sa.lr_f if not sa.use_cap else float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)  # fmt: skip
    valid_step_dev = sa.valid_step_dev if has_lr_scale else None
    step_next, inv_bc1, bc1, inv_sqrt_bc2 = (1, 1.0, 1.0, 1.0) if sa.use_cap else (sa.step_int, sa.inv_bc1, sa.bc1, sa.inv_sqrt_bc2)  # fmt: skip
    is_first_step, step_ptr, captured_step = (False, sa.step_dev, True) if sa.use_cap else (sa.is_first, p_local, False)  # fmt: skip
    prof, bpp, eff_l1, _cm, tbl_f32, tbl_u64, lk, _cb = prepare_triton_launch_env(
        dev,
        kernel_fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel if mode == "mxfp8_ue8m0_dual" else zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
        blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut,
        num_warps=(4 if (mode == "mxfp8_ue8m0_dual" and num_warps is None) else num_warps),
        num_stages=num_stages, available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    n_rows = int(p_local.shape[0]) if p_local.ndim >= 2 else 1
    n_cols = int(p_local.shape[1]) if p_local.ndim >= 2 else int(p_local.numel())
    lr_scale_ptr = lr_scale if has_lr_scale else p_local

    if mode == "mxfp8_ue8m0_dual":
        zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel[(n_rows // 32, n_cols // 128)](
            p_local, g_local, m_q, m_scale, v_q, v_scale, kahan_ptr,
            row_data, row_scale, col_data, col_scale, tbl_f32, tbl_u64,
            n_rows, n_cols, lr_val_f, step_next, float(beta1), float(beta2),
            inv_bc1, bc1, inv_sqrt_bc2, float(eps), float(weight_decay),
            float(eco_ef_gain), float(eco_ef_cap), to_signed_i64(base_seed),
            IS_FIRST_STEP=is_first_step, WEIGHT_MODE=int(weight_mode),
            USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr),
            USE_L1_LUT=eff_l1, PHILOX_ROUNDS=int(philox_rounds),
            LUT_CACHE_MOD=prof.lut_cache_mod, lr_scale_ptr=lr_scale_ptr,
            HAS_LR_SCALE=has_lr_scale, step_ptr=step_ptr, CAPTURED_STEP=captured_step,
            COL_TRANSPOSED=bool(col_transposed), SWIZZLE_32_4_4=bool(swizzle_32_4_4),
            **lk,
        )  # fmt: skip
        return "triton_fp8_epilogue"

    has_amax = amax_buf is not None and mode in ("fp8_rowwise", "fp8_tensorwise")
    tmp_amax: torch.Tensor | None = None
    if amax_buf is not None and has_amax:
        if valid_step_dev is not None:
            tmp_amax = torch.zeros_like(amax_buf)
            amax_i32_view = tmp_amax.view(torch.int32)
        else:
            amax_buf.zero_()
            amax_i32_view = amax_buf.view(torch.int32)
    else:
        amax_i32_view = p_local

    zipsr_adamw_4bit_fp8_epilogue_v3_kernel[(triton.cdiv(p_local.numel() // 128, bpp),)](
        p_local, g_local, m_q, m_scale, v_q, v_scale, kahan_ptr,
        tbl_f32, tbl_u64, p_local.numel(), lr_val_f, p_local, step_ptr, lr_scale_ptr,
        step_next, float(beta1), float(beta2), inv_bc1, bc1, inv_sqrt_bc2,
        float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap),
        to_signed_i64(base_seed),
        fp8_row_data_ptr=row_data, fp8_row_scale_ptr=row_scale, amax_out_ptr=amax_i32_view,
        n_cols=n_cols, tgt_ptr=p_local, tgt_kahan_ptr=kahan_ptr, tau=0.0, tau_ptr=m_scale,
        monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale,
        BLOCKS_PER_PROGRAM=bpp, IS_FIRST_STEP=is_first_step, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr), USE_L1_LUT=eff_l1,
        PHILOX_ROUNDS=int(philox_rounds), CAPTURED_TENSORS=False, HAS_LR_PTR=False,
        HAS_LR_SCALE=has_lr_scale, CAPTURED_STEP=captured_step,
        LUT_CACHE_MOD=prof.lut_cache_mod, EPILOGUE=EPILOGUE_FP8_MXFP8,
        FP8_SUBMODE=_MODE_TO_EPILOGUE_INT[mode], SCALE_IS_INV=bool(scale_is_inv),
        HAS_AMAX_OUT=bool(has_amax), SWIZZLE_32_4_4=bool(swizzle_32_4_4), **lk,
    )  # fmt: skip
    if tmp_amax is not None and amax_buf is not None and valid_step_dev is not None:
        amax_buf.copy_(torch.where(valid_step_dev, tmp_amax, amax_buf))
    return "triton_fp8_epilogue"


def _dispatch_fp8_epilogue(*args: Any, **kwargs: Any) -> str:
    return launch_zipsr_fp8_epilogue_step(*args, **kwargs)


register_fp8_epilogue_launcher(_dispatch_fp8_epilogue)

__all__ = [
    "E8M0_BIAS",
    "E8M0_MAX_BIASED_EXP",
    "FP8_E4M3FN_MAX",
    "MXFP8_BLOCK_SIZE",
    "SUPPORTED_FP8_EPILOGUE_MODES",
    "_f32_to_e8m0_rceil_triton",
    "f32_to_e8m0_rceil_ref",
    "launch_zipsr_fp8_epilogue_step",
    "quantize_fp8_rowwise_ref",
    "quantize_fp8_tensorwise_ref",
    "quantize_mxfp8_ue8m0_dual_ref",
    "quantize_mxfp8_ue8m0_rowwise_ref",
    "step_fp8_epilogue_cpu_ref",
    "swizzle_mxfp8_scales_32_4_4_ref",
    "unswizzle_mxfp8_scales_32_4_4_ref",
    "validate_fp8_epilogue_shape",
    "zipsr_adamw_4bit_fp8_epilogue_v3_kernel",
    "zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel",
]
