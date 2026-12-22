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
"""Single-pass BF16-SR + FP8 / MXFP8 epilogue fused writeback (`M3.1`).

Key invariant: `theta_bf16` is the single source of truth. Every FP8 / MXFP8 output
buffer is computed directly from the post-SR quantized BF16 value
`w_new_f32 = w_new_bf16.to(float32)` while still live in registers — zero extra HBM
weight reads and zero cumulative FP8 drift.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import torch

from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import ADAMW4BIT_BLOCK_SIZE, FP32_MAX
from ..seed import to_signed_i64
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    build_zipsr_v3_l1_tables,
    resolve_backend_profile,
    tl,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from .philox_sr import (
    _bf16_half_ulp_f32,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
)
from .quant_device import (
    _dequant_dyn4_reg,
    _dequant_nf4_reg,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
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
    "mxfp8_ue8m0_rowwise": 0,
    "fp8_rowwise": 1,
    "fp8_tensorwise": 2,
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
        torch.full_like(e_i32, 0x00400000),  # subnormal 2^-127
        (E8M0_MAX_BIASED_EXP - e_i32) << 23,
    )
    return rcp_bits.view(torch.float32)


def f32_to_e8m0_rceil_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert non-negative FP32 `amax` to round-up UE8M0 `(e8m0_u8, rcp_fp32)`.

    Matches `torchao` `_f32_to_e8m0_rceil` (`float8_e4m3fn` max `448.0`):
    - `ceil(log2(amax / 448.0)) + 127`, clamped to `[0, 254]`.
    - `amax == 0.0` (or `NaN` / negative) -> `e8m0 = 127`, `rcp = 1.0`.
    - `+Inf` -> `e8m0 = 254`, `rcp = 2^-127`.
    - Tiny positive subnormals with `amax / 448.0 <= 2^-127` -> `e8m0 = 0`, `rcp = 2^127`.
    """
    a = amax.to(dtype=torch.float32)
    is_special_zero = torch.isnan(a) | (a <= 0.0)
    is_pos_inf = torch.isposinf(a)
    ratio = torch.where(is_special_zero | is_pos_inf, torch.ones_like(a), a / FP8_E4M3FN_MAX)
    u = ratio.view(torch.int32)
    exp_bits = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    # Normal ratio: ceil(log2(ratio)) + 127 == exp_bits + (1 if mant != 0 else 0).
    normal_e = exp_bits + (mant != 0).to(dtype=torch.int32)
    # Subnormal ratio: <= 2^-127 maps to 0; (2^-127, 2^-126) maps to 1.
    sub_e = (u > 0x00400000).to(dtype=torch.int32)
    raw_e = torch.where(exp_bits == 0, sub_e, normal_e)
    raw_e = torch.clamp(raw_e, min=0, max=E8M0_MAX_BIASED_EXP)
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, E8M0_MAX_BIASED_EXP), raw_e)
    raw_e = torch.where(is_special_zero, torch.full_like(raw_e, E8M0_BIAS), raw_e)
    e8m0_u8 = raw_e.to(dtype=torch.uint8)
    rcp_fp32 = _e8m0_u8_to_rcp_fp32_ref(e8m0_u8)
    return e8m0_u8, rcp_fp32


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
    if mode == "mxfp8_ue8m0_rowwise":
        if cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(
                f"mxfp8_ue8m0_rowwise requires C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}"
            )
    elif mode == "mxfp8_ue8m0_dual":
        if rows % MXFP8_BLOCK_SIZE != 0 or cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(
                f"mxfp8_ue8m0_dual requires R % {MXFP8_BLOCK_SIZE} == 0 and "
                f"C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}"
            )
    elif mode == "fp8_rowwise":
        if cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(
                f"fp8_rowwise fused epilogue requires C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}"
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
    amax = w_blk.abs().amax(dim=-1)
    e8m0_u8, rcp_fp32 = f32_to_e8m0_rceil_ref(amax)
    q_f32 = torch.clamp(w_blk * rcp_fp32.unsqueeze(-1), min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    qdata = q_f32.reshape(orig_shape).to(dtype=fp8_dt).contiguous()
    return qdata, e8m0_u8.contiguous()


def quantize_mxfp8_ue8m0_dual_ref(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` (`R % 32 == 0`, `C % 128 == 0`) to rowwise & transposed colwise MXFP8."""
    validate_fp8_epilogue_shape("mxfp8_ue8m0_dual", tuple(int(d) for d in w_bf16.shape))
    row_data, row_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16)
    col_data, col_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16.transpose(0, 1).contiguous())
    return row_data, row_scale, col_data, col_scale


def quantize_fp8_rowwise_ref(
    w_bf16: torch.Tensor,
    scale: torch.Tensor,
    *,
    scale_is_inv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` using per-row `scale[R]` (delayed-scale); return `(qdata, row_amax)`."""
    fp8_dt = _require_fp8_e4m3fn()
    if w_bf16.ndim != 2:
        raise ValueError(f"quantize_fp8_rowwise_ref requires 2D tensor, got {tuple(w_bf16.shape)}")
    rows = int(w_bf16.shape[0])
    sc = scale.to(device=w_bf16.device, dtype=torch.float32).reshape(rows)
    mul = (1.0 / torch.clamp(sc, min=1e-30)) if scale_is_inv else sc
    w_f32 = w_bf16.to(dtype=torch.float32)
    row_amax = w_f32.abs().amax(dim=1).contiguous()
    q_f32 = torch.clamp(w_f32 * mul.unsqueeze(1), min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.to(dtype=fp8_dt).contiguous(), row_amax


def quantize_fp8_tensorwise_ref(
    w_bf16: torch.Tensor,
    scale: torch.Tensor,
    *,
    scale_is_inv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor using scalar `scale[1]` (delayed-scale); return `(qdata, tensor_amax[1])`."""
    fp8_dt = _require_fp8_e4m3fn()
    sc = scale.to(device=w_bf16.device, dtype=torch.float32).reshape(1)
    mul = (1.0 / torch.clamp(sc, min=1e-30)) if scale_is_inv else sc
    w_f32 = w_bf16.to(dtype=torch.float32)
    t_amax = w_f32.abs().amax().reshape(1).contiguous()
    q_f32 = torch.clamp(w_f32 * mul, min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.to(dtype=fp8_dt).contiguous(), t_amax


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
        p_local,
        g_local,
        st,
        lr=lr,
        b1=float(beta1),
        b2=float(beta2),
        eps=float(eps),
        wd=float(weight_decay),
        base_seed=int(base_seed),
        capturable=bool(capturable),
        use_cautious=bool(use_cautious),
        eff_mode=int(weight_mode),
        state_format=str(state_format),
        block_size=int(block_size),
        philox_rounds=int(philox_rounds),
        m_nf4_sr=bool(m_nf4_sr),
        eco_ef_gain=float(eco_ef_gain),
        eco_ef_cap=float(eco_ef_cap),
        lr_scale=lr_scale,
    )
    new_step_raw = st.get("step", 0)
    new_step_val = (
        float(new_step_raw.item())
        if isinstance(new_step_raw, torch.Tensor)
        else float(new_step_raw)
    )
    if new_step_val == prev_step_val:
        return
    _emit_fp8_epilogue_from_bf16(
        p_local,
        mode=mode,
        scale_is_inv=bool(scale_is_inv),
        row_data=row_data,
        row_scale=row_scale,
        col_data=col_data,
        col_scale=col_scale,
        amax_buf=amax_buf,
    )


# ---------------------------------------------------------------------------
# Triton Device Helpers & Single-Pass Fused Epilogue Kernels
# ---------------------------------------------------------------------------


@_triton_jit
def _f32_to_e8m0_rceil_triton(amax):
    """Exact bit-level round-up UE8M0 conversion matching `f32_to_e8m0_rceil_ref`."""
    is_special_zero = (amax != amax) | (amax <= 0.0)
    is_pos_inf = amax == float("inf")
    ratio = tl.where(is_special_zero | is_pos_inf, 1.0, amax / 448.0)
    u = ratio.to(tl.uint32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    normal_e = exp_bits.to(tl.int32) + tl.where(mant != 0, 1, 0)
    sub_e = tl.where(u > 0x00400000, 1, 0)
    raw_e = tl.where(exp_bits == 0, sub_e, normal_e)
    raw_e = tl.minimum(tl.maximum(raw_e, 0), 254)
    raw_e = tl.where(is_pos_inf, 254, raw_e)
    raw_e = tl.where(is_special_zero, 127, raw_e)
    rcp_bits = tl.where(raw_e == 254, 0x00400000, (254 - raw_e) << 23).to(tl.uint32)
    rcp_f32 = rcp_bits.to(tl.float32, bitcast=True)
    return raw_e.to(tl.uint8), rcp_f32


@_triton_jit
def zipsr_adamw_4bit_fp8_epilogue_v3_kernel(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    fp8_row_data_ptr,
    fp8_row_scale_ptr,
    amax_out_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_elements,
    n_cols,
    lr,
    step_counter,
    beta1,
    beta2,
    inv_bc1,
    bc1,
    inv_sqrt_bc2,
    eps,
    weight_decay,
    eco_ef_gain,
    eco_ef_cap,
    base_seed,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    EPILOGUE_MODE: tl.constexpr,  # 0: mxfp8_ue8m0_rowwise, 1: fp8_rowwise, 2: fp8_tensorwise
    SCALE_IS_INV: tl.constexpr,
    HAS_AMAX_OUT: tl.constexpr,
    lr_scale_ptr=None,
    HAS_LR_SCALE: tl.constexpr = False,
    step_ptr=None,
    CAPTURED_STEP: tl.constexpr = False,
):
    """Single-pass ZipSR 4-bit AdamW + fused post-SR FP8/MXFP8 rowwise/tensorwise epilogue."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
    else:
        lr_sc_f = tl.full((), 1.0, dtype=tl.float32)
    lr_base_f = lr.to(tl.float32)
    lr_f = lr_base_f * lr_sc_f
    if not (
        (lr_sc_f == lr_sc_f)
        & (lr_sc_f > 0.0)
        & (lr_sc_f < flt_max_f)
        & (lr_base_f == lr_base_f)
        & (lr_base_f >= 0.0)
        & (tl.abs(lr_base_f) < flt_max_f)
        & (lr_f == lr_f)
        & (tl.abs(lr_f) < flt_max_f)
        & (lr_f >= 0.0)
    ):
        return

    pid = tl.program_id(0)
    blk0_64 = (pid * BLOCKS_PER_PROGRAM).to(tl.int64)
    n_blk_64 = (n_elements // 128).to(tl.int64)

    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    one_m_b1 = 1.0 - b1_f
    one_m_b2 = 1.0 - b2_f
    if CAPTURED_STEP:
        step_f = tl.load(step_ptr).to(tl.float32)
        b1_pow = tl.where(b1_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
        b2_pow = tl.where(b2_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
        bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
        inv_bc1_f = 1.0 / bc1_f
        inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
        step_u64 = step_f.to(tl.uint64)
        is_first_rt = step_f <= 1.5
    else:
        inv_bc1_f = inv_bc1.to(tl.float32)
        bc1_f = bc1.to(tl.float32)
        inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
        step_u64 = tl.full((), step_counter, dtype=tl.int64).to(tl.uint64)
        is_first_rt = IS_FIRST_STEP
    nonzero_lr = (lr_f == lr_f) & (lr_f != 0.0)
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)

    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)
    offs_4 = tl.arange(0, 4)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_u64 = tl.full((), base_seed, dtype=tl.int64).to(tl.uint64)
    n_cols_64 = tl.zeros((), dtype=tl.int64) + n_cols

    if EPILOGUE_MODE == 2:
        t_sc = tl.load(fp8_row_scale_ptr).to(tl.float32)
        t_mul = (1.0 / tl.maximum(t_sc, 1e-30)) if SCALE_IS_INV else t_sc
        cta_amax = tl.full((), 0.0, dtype=tl.float32)
    else:
        t_mul = tl.full((), 1.0, dtype=tl.float32)
        cta_amax = tl.full((), 0.0, dtype=tl.float32)

    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0_64 + b_iter
        if blk_id_64 < n_blk_64:
            elem_base = blk_id_64 * 128
            byte_base = blk_id_64 * 64
            p_blk = p_ptr + elem_base
            g_blk = g_ptr + elem_base
            mq_blk = m_q_ptr + byte_base
            vq_blk = v_q_ptr + byte_base

            w = tl.load(p_blk + offs_128).to(tl.float32)
            g = tl.load(g_blk + offs_128).to(tl.float32)

            if is_first_rt:
                m_prev = tl.zeros([128], dtype=tl.float32)
                v_prev = tl.zeros([128], dtype=tl.float32)
            else:
                ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
                vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
                mb_prev = tl.load(mq_blk + offs_64)
                vb_prev = tl.load(vq_blk + offs_64)
                mc_128 = tl.reshape(
                    tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                    (128,),
                )
                vc_128 = tl.reshape(
                    tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                    (128,),
                )
                if USE_L1_LUT:
                    m_prev = (
                        tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                    )
                    v_prev = (
                        tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD)
                        * vs_prev
                    )
                else:
                    m_prev = _dequant_nf4_reg(mc_128) * ms_prev
                    v_prev = _dequant_dyn4_reg(vc_128) * vs_prev

            m_new = b1_f * m_prev + one_m_b1 * g
            v_new = b2_f * v_prev + one_m_b2 * (g * g)
            v_pos = tl.maximum(v_new, 0.0)
            sqrt_v_bc2 = tl.sqrt(v_pos) * inv_sbc2_f
            den = sqrt_v_bc2 + eps_f
            inv_den = 1.0 / den
            upd = (m_new * inv_bc1_f) * inv_den

            if USE_CAUTIOUS:
                cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
                act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
                upd = upd * cm * (128.0 / act_c)

            c0_vec = (byte_base & 0xFFFFFFFF).to(tl.uint32) + offs_64.to(tl.uint32)
            c1_scalar = ((byte_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32_scalar_hi(
                seed_u64, c0_vec, c1_scalar, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
            )
            u0 = r0.to(tl.uint32, bitcast=True)
            u1 = r1.to(tl.uint32, bitcast=True)
            u2 = r2.to(tl.uint32, bitcast=True)

            if WEIGHT_MODE == 0:
                w_dec = w * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                w_new_out = w_ideal.to(p_ptr.dtype.element_ty)
                tl.store(p_blk + offs_128, w_new_out)
                w_post_f32 = w_new_out.to(tl.float32)
                m_store = m_new
            elif WEIGHT_MODE == 1:
                w_dec = w * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
                w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
                tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                w_post_f32 = w_new.to(tl.float32)
                m_store = m_new
            elif WEIGHT_MODE == 2:
                k_blk = kahan_ptr + elem_base
                k_prev_i8 = tl.load(k_blk + offs_128)
                k_prev = k_prev_i8.to(tl.float32)
                w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
                w_dec = w_eff * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                w_new = w_ideal.to(tl.bfloat16)
                w_new_f32 = w_new.to(tl.float32)
                k_new = _pack_kahan_i8_rtn_triton(
                    w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32)
                )
                skip_kahan = (lr_f == 0.0) & (decay_f == 1.0)
                w_store = tl.where(skip_kahan, w.to(tl.bfloat16), w_new)
                k_store = tl.where(skip_kahan, k_prev_i8, k_new)
                w_post_f32 = w_store.to(tl.float32)
                tl.store(p_blk + offs_128, w_store.to(p_ptr.dtype.element_ty))
                tl.store(k_blk + offs_128, k_store)
                m_store = m_new
            else:
                w_dec = w * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                w_new = w_ideal.to(tl.bfloat16)
                tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                w_post_f32 = w_new.to(tl.float32)
                fb_raw = eco_gain_f * (w_post_f32 - w_ideal) * den * bc1_f * inv_lr_f
                fb = tl.where(nonzero_lr, fb_raw, 0.0)
                cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
                m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)

            # Single-pass FP8 / MXFP8 epilogue directly from live post-SR registers.
            if EPILOGUE_MODE == 0:
                w_4x32 = tl.reshape(w_post_f32, (4, 32))
                amax_4 = tl.max(tl.abs(w_4x32), axis=1)
                e8m0_4, rcp_4 = _f32_to_e8m0_rceil_triton(amax_4)
                q_4x32 = tl.minimum(tl.maximum(w_4x32 * rcp_4[:, None], -448.0), 448.0).to(
                    tl.float8e4nv
                )
                tl.store(fp8_row_data_ptr + elem_base + offs_128, tl.reshape(q_4x32, (128,)))
                tl.store(fp8_row_scale_ptr + blk_id_64 * 4 + offs_4, e8m0_4)
            elif EPILOGUE_MODE == 1:
                row_id = elem_base // n_cols_64
                r_sc = tl.load(fp8_row_scale_ptr + row_id).to(tl.float32)
                r_mul = (1.0 / tl.maximum(r_sc, 1e-30)) if SCALE_IS_INV else r_sc
                q_128 = tl.minimum(tl.maximum(w_post_f32 * r_mul, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
                if HAS_AMAX_OUT:
                    blk_amax = tl.max(tl.abs(w_post_f32), axis=0)
                    blk_ord = blk_amax.to(tl.int32, bitcast=True)
                    tl.atomic_max(amax_out_ptr + row_id, blk_ord)
            else:
                q_128 = tl.minimum(tl.maximum(w_post_f32 * t_mul, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
                if HAS_AMAX_OUT:
                    cta_amax = tl.maximum(cta_amax, tl.max(tl.abs(w_post_f32), axis=0))

            m_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f)
            v_sc_new = tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
            inv_m_sc = 1.0 / m_sc_new
            inv_v_sc = 1.0 / v_sc_new
            scale_sqrt_bc2 = tl.sqrt(v_sc_new) * inv_sbc2_f
            inv_scale_sqrt_bc2 = 1.0 / tl.maximum(scale_sqrt_bc2, 1e-30)

            if M_STOCHASTIC:
                u3 = r3.to(tl.uint32, bitcast=True)
                um_128 = tl.reshape(
                    tl.join(
                        (u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                        ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                    ),
                    (128,),
                )
                if USE_L1_LUT:
                    q_m = _quant_nf4_sr_l1_mul(
                        m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD
                    )
                else:
                    q_m = _quant_nf4_sr_reg_mul(m_store, inv_m_sc, um_128)
            else:
                q_m = _quant_nf4_rtn_reg_mul(m_store, inv_m_sc)

            uv_128 = tl.reshape(
                tl.join(
                    (u1 >> 8).to(tl.float32) * 5.960464477539063e-08,
                    (u2 >> 8).to(tl.float32) * 5.960464477539063e-08,
                ),
                (128,),
            )
            if USE_L1_LUT:
                q_v = _quant_zipsr_dyn4_l1_nodiv(
                    v_pos,
                    sqrt_v_bc2,
                    inv_den,
                    inv_v_sc,
                    v_sc_new,
                    scale_sqrt_bc2,
                    inv_scale_sqrt_bc2,
                    eps_f,
                    uv_128,
                    packed_tbl_ptr,
                    sqrt_pair_u64_ptr,
                    LUT_CACHE_MOD=LUT_CACHE_MOD,
                )
            else:
                q_v = _quant_zipsr_dyn4_reg_nodiv(
                    v_pos,
                    sqrt_v_bc2,
                    inv_den,
                    inv_v_sc,
                    v_sc_new,
                    scale_sqrt_bc2,
                    inv_scale_sqrt_bc2,
                    eps_f,
                    uv_128,
                )

            qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
            qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
            tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
            tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
            tl.store(m_scale_ptr + blk_id_64, m_sc_new)
            tl.store(v_scale_ptr + blk_id_64, v_sc_new)

    if EPILOGUE_MODE == 2 and HAS_AMAX_OUT:
        tl.atomic_max(amax_out_ptr, cta_amax.to(tl.int32, bitcast=True))


@_triton_jit
def zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    row_data_ptr,
    row_scale_ptr,
    col_data_ptr,
    col_scale_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_rows,
    n_cols,
    lr,
    step_counter,
    beta1,
    beta2,
    inv_bc1,
    bc1,
    inv_sqrt_bc2,
    eps,
    weight_decay,
    eco_ef_gain,
    eco_ef_cap,
    base_seed,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    lr_scale_ptr=None,
    HAS_LR_SCALE: tl.constexpr = False,
    step_ptr=None,
    CAPTURED_STEP: tl.constexpr = False,
):
    """2D `[32, 128]` single-pass ZipSR + dual rowwise & transposed colwise MXFP8 epilogue."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
    else:
        lr_sc_f = tl.full((), 1.0, dtype=tl.float32)
    lr_base_f = lr.to(tl.float32)
    lr_f = lr_base_f * lr_sc_f
    if not (
        (lr_sc_f == lr_sc_f)
        & (lr_sc_f > 0.0)
        & (lr_sc_f < flt_max_f)
        & (lr_base_f == lr_base_f)
        & (lr_base_f >= 0.0)
        & (tl.abs(lr_base_f) < flt_max_f)
        & (lr_f == lr_f)
        & (tl.abs(lr_f) < flt_max_f)
        & (lr_f >= 0.0)
    ):
        return

    pid_r = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    r0 = pid_r * 32
    c0 = pid_c * 128
    n_rows_64 = tl.zeros((), dtype=tl.int64) + n_rows
    n_cols_64 = tl.zeros((), dtype=tl.int64) + n_cols
    n_blk_per_row = n_cols_64 // 128

    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    one_m_b1 = 1.0 - b1_f
    one_m_b2 = 1.0 - b2_f
    if CAPTURED_STEP:
        step_f = tl.load(step_ptr).to(tl.float32)
        b1_pow = tl.where(b1_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
        b2_pow = tl.where(b2_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
        bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
        inv_bc1_f = 1.0 / bc1_f
        inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
        step_u64 = step_f.to(tl.uint64)
        is_first_rt = step_f <= 1.5
    else:
        inv_bc1_f = inv_bc1.to(tl.float32)
        bc1_f = bc1.to(tl.float32)
        inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
        step_u64 = tl.full((), step_counter, dtype=tl.int64).to(tl.uint64)
        is_first_rt = IS_FIRST_STEP
    nonzero_lr = (lr_f == lr_f) & (lr_f != 0.0)
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)

    offs_32 = tl.arange(0, 32)
    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)
    offs_4 = tl.arange(0, 4)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_u64 = tl.full((), base_seed, dtype=tl.int64).to(tl.uint64)

    # Update 32 rows of `[128]` sequentially so 4-bit state math stays strictly 1D-register-clean.
    for ri in range(32):
        row = r0 + ri
        blk_id_64 = row * n_blk_per_row + pid_c
        elem_base = row * n_cols_64 + c0
        byte_base = blk_id_64 * 64
        p_blk = p_ptr + elem_base
        g_blk = g_ptr + elem_base
        mq_blk = m_q_ptr + byte_base
        vq_blk = v_q_ptr + byte_base

        w = tl.load(p_blk + offs_128).to(tl.float32)
        g = tl.load(g_blk + offs_128).to(tl.float32)
        if is_first_rt:
            m_prev = tl.zeros([128], dtype=tl.float32)
            v_prev = tl.zeros([128], dtype=tl.float32)
        else:
            ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
            vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
            mb_prev = tl.load(mq_blk + offs_64)
            vb_prev = tl.load(vq_blk + offs_64)
            mc_128 = tl.reshape(
                tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                (128,),
            )
            vc_128 = tl.reshape(
                tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                (128,),
            )
            if USE_L1_LUT:
                m_prev = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                v_prev = (
                    tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
                )
            else:
                m_prev = _dequant_nf4_reg(mc_128) * ms_prev
                v_prev = _dequant_dyn4_reg(vc_128) * vs_prev

        m_new = b1_f * m_prev + one_m_b1 * g
        v_new = b2_f * v_prev + one_m_b2 * (g * g)
        v_pos = tl.maximum(v_new, 0.0)
        sqrt_v_bc2 = tl.sqrt(v_pos) * inv_sbc2_f
        den = sqrt_v_bc2 + eps_f
        inv_den = 1.0 / den
        upd = (m_new * inv_bc1_f) * inv_den
        if USE_CAUTIOUS:
            cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
            act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
            upd = upd * cm * (128.0 / act_c)

        c0_vec = (byte_base & 0xFFFFFFFF).to(tl.uint32) + offs_64.to(tl.uint32)
        c1_scalar = ((byte_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
        r0_p, r1_p, r2_p, r3_p = _philox4x32_scalar_hi(
            seed_u64, c0_vec, c1_scalar, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
        )
        u0 = r0_p.to(tl.uint32, bitcast=True)
        u1 = r1_p.to(tl.uint32, bitcast=True)
        u2 = r2_p.to(tl.uint32, bitcast=True)

        if WEIGHT_MODE == 0:
            w_dec = w * decay_f
            w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
            w_new_out = w_ideal.to(p_ptr.dtype.element_ty)
            tl.store(p_blk + offs_128, w_new_out)
            w_post_f32 = w_new_out.to(tl.float32)
            m_store = m_new
        elif WEIGHT_MODE == 1:
            w_dec = w * decay_f
            w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
            r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
            w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
            tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
            w_post_f32 = w_new.to(tl.float32)
            m_store = m_new
        elif WEIGHT_MODE == 2:
            k_blk = kahan_ptr + elem_base
            k_prev_i8 = tl.load(k_blk + offs_128)
            k_prev = k_prev_i8.to(tl.float32)
            w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
            w_dec = w_eff * decay_f
            w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
            w_new = w_ideal.to(tl.bfloat16)
            w_new_f32 = w_new.to(tl.float32)
            k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32))
            skip_kahan = (lr_f == 0.0) & (decay_f == 1.0)
            w_store = tl.where(skip_kahan, w.to(tl.bfloat16), w_new)
            k_store = tl.where(skip_kahan, k_prev_i8, k_new)
            w_post_f32 = w_store.to(tl.float32)
            tl.store(p_blk + offs_128, w_store.to(p_ptr.dtype.element_ty))
            tl.store(k_blk + offs_128, k_store)
            m_store = m_new
        else:
            w_dec = w * decay_f
            w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
            w_new = w_ideal.to(tl.bfloat16)
            tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
            w_post_f32 = w_new.to(tl.float32)
            fb_raw = eco_gain_f * (w_post_f32 - w_ideal) * den * bc1_f * inv_lr_f
            fb = tl.where(nonzero_lr, fb_raw, 0.0)
            cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
            m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)

        # Rowwise MXFP8 output from live post-SR registers.
        w_4x32 = tl.reshape(w_post_f32, (4, 32))
        amax_4 = tl.max(tl.abs(w_4x32), axis=1)
        e8m0_4, rcp_4 = _f32_to_e8m0_rceil_triton(amax_4)
        q_4x32 = tl.minimum(tl.maximum(w_4x32 * rcp_4[:, None], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(row_data_ptr + elem_base + offs_128, tl.reshape(q_4x32, (128,)))
        tl.store(row_scale_ptr + blk_id_64 * 4 + offs_4, e8m0_4)

        m_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f)
        v_sc_new = tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
        inv_m_sc = 1.0 / m_sc_new
        inv_v_sc = 1.0 / v_sc_new
        scale_sqrt_bc2 = tl.sqrt(v_sc_new) * inv_sbc2_f
        inv_scale_sqrt_bc2 = 1.0 / tl.maximum(scale_sqrt_bc2, 1e-30)

        if M_STOCHASTIC:
            u3 = r3_p.to(tl.uint32, bitcast=True)
            um_128 = tl.reshape(
                tl.join(
                    (u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                    ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                ),
                (128,),
            )
            if USE_L1_LUT:
                q_m = _quant_nf4_sr_l1_mul(
                    m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD
                )
            else:
                q_m = _quant_nf4_sr_reg_mul(m_store, inv_m_sc, um_128)
        else:
            q_m = _quant_nf4_rtn_reg_mul(m_store, inv_m_sc)

        uv_128 = tl.reshape(
            tl.join(
                (u1 >> 8).to(tl.float32) * 5.960464477539063e-08,
                (u2 >> 8).to(tl.float32) * 5.960464477539063e-08,
            ),
            (128,),
        )
        if USE_L1_LUT:
            q_v = _quant_zipsr_dyn4_l1_nodiv(
                v_pos,
                sqrt_v_bc2,
                inv_den,
                inv_v_sc,
                v_sc_new,
                scale_sqrt_bc2,
                inv_scale_sqrt_bc2,
                eps_f,
                uv_128,
                packed_tbl_ptr,
                sqrt_pair_u64_ptr,
                LUT_CACHE_MOD=LUT_CACHE_MOD,
            )
        else:
            q_v = _quant_zipsr_dyn4_reg_nodiv(
                v_pos,
                sqrt_v_bc2,
                inv_den,
                inv_v_sc,
                v_sc_new,
                scale_sqrt_bc2,
                inv_scale_sqrt_bc2,
                eps_f,
                uv_128,
            )

        qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
        qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
        tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
        tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
        tl.store(m_scale_ptr + blk_id_64, m_sc_new)
        tl.store(v_scale_ptr + blk_id_64, v_sc_new)

    # Synchronize intra-CTA stores before reading back the L1/L2 tile for transposed colwise MXFP8.
    tl.debug_barrier()
    tile_r = r0 + offs_32
    tile_c = c0 + offs_128
    w_tile = tl.load(p_ptr + tile_r[:, None] * n_cols_64 + tile_c[None, :]).to(tl.float32)
    w_t = tl.trans(w_tile)  # [128, 32]
    amax_c = tl.max(tl.abs(w_t), axis=1)
    e8m0_c, rcp_c = _f32_to_e8m0_rceil_triton(amax_c)
    q_c = tl.minimum(tl.maximum(w_t * rcp_c[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(col_data_ptr + tile_c[:, None] * n_rows_64 + tile_r[None, :], q_c)
    tl.store(col_scale_ptr + tile_c * (n_rows_64 // 32) + pid_r, e8m0_c)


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
    """Launch fused single-pass FP8/MXFP8 epilogue kernel (or CPU/eager fallback).

    Returns backend string: `"triton_fp8_epilogue"` or `"cpu_ref_fp8_epilogue"`.
    """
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
            p_local,
            g_local,
            st,
            mode=mode,
            row_data=row_data,
            row_scale=row_scale,
            col_data=col_data,
            col_scale=col_scale,
            amax_buf=amax_buf,
            scale_is_inv=scale_is_inv,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            base_seed=base_seed,
            capturable=capturable,
            use_cautious=use_cautious,
            weight_mode=weight_mode,
            state_format=state_format,
            block_size=block_size,
            philox_rounds=philox_rounds,
            m_nf4_sr=m_nf4_sr,
            eco_ef_gain=eco_ef_gain,
            eco_ef_cap=eco_ef_cap,
            lr_scale=lr_scale,
        )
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
        m_q = unwrap_local(st["m_q"])
        m_scale = unwrap_local(st["m_scale"])
        v_q = unwrap_local(st["v_q"])
        v_scale = unwrap_local(st["v_scale"])
    # RT030-04: unwrap DTensor kahan_i8 and lazy-allocate when weight_mode == 2 (never alias p_local).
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
        if isinstance(prev_raw, torch.Tensor):
            step_t = prev_raw.to(device=dev, dtype=torch.float32).reshape(())
        else:
            step_t = torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        st["step"] = step_t
        ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
        lr_prod = ls_f * lr_val_f
        valid_step_dev = (
            torch.isfinite(ls_f)
            & (ls_f > 0.0)
            & (ls_f < FP32_MAX)
            & torch.isfinite(lr_prod)
            & (lr_prod >= 0.0)
            & (lr_prod.abs() < FP32_MAX)
        )
        step_t.add_(valid_step_dev.to(dtype=torch.float32))
        step_next = 1
        inv_bc1 = 1.0
        bc1 = 1.0
        inv_sqrt_bc2 = 1.0
        is_first_step = False
        step_ptr = step_t
        captured_step = True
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
        is_first_step = prev_step == 0
        step_ptr = p_local
        captured_step = False

    prof = resolve_backend_profile(dev)
    bpp = prof.blocks_per_program if blocks_per_program is None else max(1, int(blocks_per_program))
    eff_l1 = bool(use_l1_lut and prof.use_l1_lut)
    tbl_f32, tbl_u64 = build_zipsr_v3_l1_tables(dev)
    n_rows = int(p_local.shape[0]) if p_local.ndim >= 2 else 1
    n_cols = int(p_local.shape[1]) if p_local.ndim >= 2 else int(p_local.numel())

    lr_scale_ptr = lr_scale if has_lr_scale else p_local
    if mode == "mxfp8_ue8m0_dual":
        grid = (n_rows // 32, n_cols // 128)
        lk = triton_launch_kwargs(
            dev,
            num_warps=4 if num_warps is None else num_warps,
            num_stages=num_stages,
            kernel_fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
        )
        zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel[grid](
            p_local,
            g_local,
            m_q,
            m_scale,
            v_q,
            v_scale,
            kahan_ptr,
            row_data,
            row_scale,
            col_data,
            col_scale,
            tbl_f32,
            tbl_u64,
            n_rows,
            n_cols,
            lr_val_f,
            step_next,
            float(beta1),
            float(beta2),
            inv_bc1,
            bc1,
            inv_sqrt_bc2,
            float(eps),
            float(weight_decay),
            float(eco_ef_gain),
            float(eco_ef_cap),
            to_signed_i64(base_seed),
            IS_FIRST_STEP=is_first_step,
            WEIGHT_MODE=int(weight_mode),
            USE_CAUTIOUS=bool(use_cautious),
            M_STOCHASTIC=bool(m_nf4_sr),
            USE_L1_LUT=eff_l1,
            PHILOX_ROUNDS=int(philox_rounds),
            LUT_CACHE_MOD=prof.lut_cache_mod,
            lr_scale_ptr=lr_scale_ptr,
            HAS_LR_SCALE=has_lr_scale,
            step_ptr=step_ptr,
            CAPTURED_STEP=captured_step,
            **lk,
        )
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

    n_blk = p_local.numel() // 128
    grid_1d = (triton.cdiv(n_blk, bpp),)
    lk = triton_launch_kwargs(
        dev,
        num_warps=num_warps,
        num_stages=num_stages,
        kernel_fn=zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
    )
    zipsr_adamw_4bit_fp8_epilogue_v3_kernel[grid_1d](
        p_local,
        g_local,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan_ptr,
        row_data,
        row_scale,
        amax_i32_view,
        tbl_f32,
        tbl_u64,
        p_local.numel(),
        n_cols,
        lr_val_f,
        step_next,
        float(beta1),
        float(beta2),
        inv_bc1,
        bc1,
        inv_sqrt_bc2,
        float(eps),
        float(weight_decay),
        float(eco_ef_gain),
        float(eco_ef_cap),
        to_signed_i64(base_seed),
        BLOCKS_PER_PROGRAM=bpp,
        IS_FIRST_STEP=is_first_step,
        WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_nf4_sr),
        USE_L1_LUT=eff_l1,
        PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=prof.lut_cache_mod,
        EPILOGUE_MODE=_MODE_TO_EPILOGUE_INT[mode],
        SCALE_IS_INV=bool(scale_is_inv),
        HAS_AMAX_OUT=bool(has_amax),
        lr_scale_ptr=lr_scale_ptr,
        HAS_LR_SCALE=has_lr_scale,
        step_ptr=step_ptr,
        CAPTURED_STEP=captured_step,
        **lk,
    )
    if tmp_amax is not None and amax_buf is not None and valid_step_dev is not None:
        amax_buf.copy_(torch.where(valid_step_dev, tmp_amax, amax_buf))
    return "triton_fp8_epilogue"


__all__ = [
    "E8M0_BIAS",
    "E8M0_MAX_BIASED_EXP",
    "FP8_E4M3FN_MAX",
    "MXFP8_BLOCK_SIZE",
    "SUPPORTED_FP8_EPILOGUE_MODES",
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
