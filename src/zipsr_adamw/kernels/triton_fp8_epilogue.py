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

import math
import warnings
from typing import Any

import torch

from ..core.kernels.shells import (
    check_epilogue_supported,
)
from ..core.kernels.shells import (
    zipsr_mxfp8_dual_shell_kernel as zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)
from ..core.kernels.shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
)
from ..core.kernels.step_device import (
    EPILOGUE_FP8_MXFP8,
    FP8_SUBMODE_FP8_ROWWISE,
    FP8_SUBMODE_FP8_TENSORWISE,
    FP8_SUBMODE_MXFP8_ROWWISE,
    _f32_to_e8m0_rceil_triton,
)
from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import ADAMW4BIT_BLOCK_SIZE, FP32_MAX
from ..seed import to_signed_i64
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    build_zipsr_v3_l1_tables,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)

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


def quantize_mxfp8_ue8m0_dual_ref(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` (`R % 32 == 0`, `C % 128 == 0`) to rowwise & transposed colwise MXFP8."""
    validate_fp8_epilogue_shape("mxfp8_ue8m0_dual", tuple(int(d) for d in w_bf16.shape))
    row_data, row_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16)
    col_data, col_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16.transpose(0, 1).contiguous())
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


def _emit_fp8_epilogue_from_bf16(
    p_local: torch.Tensor,
    *,
    mode: str,
    scale_is_inv: bool,
    row_data: torch.Tensor | None,
    row_scale: torch.Tensor | None,
    col_data: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None,
    amax_buf: torch.Tensor | None = None,
) -> None:
    if mode == "mxfp8_ue8m0_rowwise":
        q_r, s_r = quantize_mxfp8_ue8m0_rowwise_ref(p_local)
        if row_data is not None:
            row_data.copy_(q_r)
        if row_scale is not None:
            row_scale.copy_(s_r)
    elif mode == "mxfp8_ue8m0_dual":
        q_r, s_r, q_c, s_c = quantize_mxfp8_ue8m0_dual_ref(p_local)
        if row_data is not None:
            row_data.copy_(q_r)
        if row_scale is not None:
            row_scale.copy_(s_r)
        if col_data is not None:
            col_data.copy_(q_c)
        if col_scale is not None:
            col_scale.copy_(s_c)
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
) -> None:
    """Reference CPU/eager ZipSR step + post-SR FP8/MXFP8 epilogue buffer update."""
    validate_fp8_epilogue_shape(mode, tuple(int(d) for d in p_local.shape))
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
) -> str:
    """Launch fused single-pass FP8/MXFP8 epilogue shell (or CPU/eager fallback)."""
    check_epilogue_supported(EPILOGUE_FP8_MXFP8)
    validate_fp8_epilogue_shape(mode, tuple(int(d) for d in p_local.shape))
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
        )  # fmt: skip
        return "cpu_ref_fp8_epilogue"

    from .._dtensor import unwrap_local

    if state_format == "subclass":
        from ..core.step_dispatch import is_zipsr_state_4bit

        m_obj = unwrap_local(st["exp_avg"])
        v_obj = unwrap_local(st["exp_avg_sq"])
        if not is_zipsr_state_4bit(m_obj) or not is_zipsr_state_4bit(v_obj):
            raise TypeError(
                "state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq"
            )
        m_q, m_scale, v_q, v_scale = m_obj.codes, m_obj.scale, v_obj.codes, v_obj.scale
    else:
        m_q, m_scale = unwrap_local(st["m_q"]), unwrap_local(st["m_scale"])
        v_q, v_scale = unwrap_local(st["v_q"]), unwrap_local(st["v_scale"])
    kahan_raw = st.get("kahan_i8")
    if int(weight_mode) == 2 and kahan_raw is None:
        kahan_raw = torch.zeros_like(p_local, dtype=torch.int8)
        st["kahan_i8"] = kahan_raw
    kahan_ptr = unwrap_local(kahan_raw) if kahan_raw is not None else p_local

    has_lr_scale = lr_scale is not None
    lr_val_f = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
    if not (math.isfinite(lr_val_f) and 0.0 <= lr_val_f < FP32_MAX):
        return "skipped_invalid_lr"
    valid_step_dev: torch.Tensor | None = None
    if has_lr_scale:
        assert lr_scale is not None
        prev_raw = st["step"]
        step_t = (
            prev_raw.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(prev_raw, torch.Tensor)
            else torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        )
        st["step"] = step_t
        ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
        lr_prod = ls_f * lr_val_f
        valid_step_dev = (
            torch.isfinite(ls_f) & (ls_f > 0.0) & (ls_f < FP32_MAX)
            & torch.isfinite(lr_prod) & (lr_prod >= 0.0) & (lr_prod.abs() < FP32_MAX)
        )  # fmt: skip
        step_t.add_(valid_step_dev.to(dtype=torch.float32))
        step_next, inv_bc1, bc1, inv_sqrt_bc2 = 1, 1.0, 1.0, 1.0
        is_first_step, step_ptr, captured_step = False, step_t, True
    else:
        prev_step = (
            int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        )
        step_next = prev_step + 1
        st["step"] = step_next
        bc1 = 1.0 - (float(beta1) ** step_next)
        bc2 = 1.0 - (float(beta2) ** step_next)
        inv_bc1 = 1.0 / max(bc1, 1e-30)
        inv_sqrt_bc2 = 1.0 / (max(bc2, 1e-30) ** 0.5)
        is_first_step, step_ptr, captured_step = prev_step == 0, p_local, False

    prof = resolve_backend_profile(dev)
    bpp = prof.blocks_per_program if blocks_per_program is None else max(1, int(blocks_per_program))
    eff_l1 = bool(use_l1_lut and prof.use_l1_lut)
    tbl_f32, tbl_u64 = build_zipsr_v3_l1_tables(dev)
    n_rows = int(p_local.shape[0]) if p_local.ndim >= 2 else 1
    n_cols = int(p_local.shape[1]) if p_local.ndim >= 2 else int(p_local.numel())
    lr_scale_ptr = lr_scale if has_lr_scale else p_local

    if mode == "mxfp8_ue8m0_dual":
        lk = triton_launch_kwargs(
            dev,
            num_warps=4 if num_warps is None else num_warps,
            num_stages=num_stages,
            kernel_fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
        )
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

    lk = triton_launch_kwargs(
        dev,
        num_warps=num_warps,
        num_stages=num_stages,
        kernel_fn=zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
    )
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
        HAS_AMAX_OUT=bool(has_amax), **lk,
    )  # fmt: skip
    if tmp_amax is not None and amax_buf is not None and valid_step_dev is not None:
        amax_buf.copy_(torch.where(valid_step_dev, tmp_amax, amax_buf))
    return "triton_fp8_epilogue"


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
    "validate_fp8_epilogue_shape",
    "zipsr_adamw_4bit_fp8_epilogue_v3_kernel",
    "zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel",
]
