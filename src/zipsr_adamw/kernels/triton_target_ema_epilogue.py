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
"""Single-pass fused Triton GPU Target-Encoder EMA epilogue (`V-JEPA` / `DINO-WM` / `TD-MPC2`).

Updates Student weights (4-bit ZipSR-AdamW + BF16-SR / Kahan-i8 / ECO) AND Target-Encoder EMA
weights (`bf16_sr` default with `0 B/p` extra VRAM, or opt-in `bf16_kahan_sr` with `+1 B/p`
INT8 Kahan residual) in one HBM pass without re-reading Student weights.

Key invariants:
  - When `M_STOCHASTIC == False` (default), reuses the otherwise unused `u3` output from the
    existing `_philox4x32_scalar_hi` call (`0` extra Philox instructions, `0 B/p` extra VRAM).
  - When `M_STOCHASTIC == True`, runs a domain-separated Philox-4x32 draw using
    `base_seed ^ 0x517CC1B727220A95` and `c1_scalar ^ 1` after `q_m`/`q_v` stores.
  - Negative or non-finite `lr`, or non-finite/non-positive `lr_scale`, exits before touching Student, states, or Target.
  - Non-finite or out-of-range `tau` (`not (0.0 <= tau <= 1.0)`) leaves Target untouched.
  - Uses `tl.zeros((), dtype=tl.int64) + x` for scalar 64-bit promotion (Triton 3.5 safe).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import torch

from .._device import is_triton_device
from .._dtensor import unwrap_local
from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    bf16_half_ulp_f32,
    fp32_to_bf16_sr_u16,
    philox4x32,
)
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

SUPPORTED_TARGET_EMA_MODES: tuple[str, ...] = ("bf16_sr", "bf16_kahan_sr")
_TARGET_MODE_TO_INT: dict[str, int] = {
    "bf16_sr": 0,
    "bf16_kahan_sr": 1,
}
_TARGET_EMA_SEED_XOR: int = 0x517CC1B727220A95
_TARGET_EMA_OFF_XOR: int = 1 << 32
_FLT_MAX_F32: float = 3.4028234663852886e38
_WARNED_TARGET_EMA_FALLBACK: set[str] = set()


def validate_target_ema_mode(target_mode: str) -> int:
    if target_mode not in _TARGET_MODE_TO_INT:
        raise ValueError(
            f"Unsupported target_mode={target_mode!r}; expected one of {SUPPORTED_TARGET_EMA_MODES}."
        )
    return _TARGET_MODE_TO_INT[target_mode]


def pack_kahan_i8_sr(
    res_f32: torch.Tensor, half_ulp: torch.Tensor, r16_int: torch.Tensor
) -> torch.Tensor:
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = torch.where(valid, half_ulp, torch.ones_like(half_ulp))
    q_raw = torch.where(valid, (res_f32 / safe_hu) * 127.0, torch.zeros_like(res_f32))
    q_raw = torch.clamp(q_raw, -127.0, 127.0)
    u_f = (r16_int.reshape(res_f32.shape).to(device=res_f32.device, dtype=torch.int64) & 0xFFFF).to(
        dtype=torch.float32
    ) * 1.52587890625e-05
    q_fl = torch.floor(q_raw)
    q_sr = torch.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl)
    return torch.clamp(q_sr, -127.0, 127.0).to(dtype=torch.int8)


def _step_valid_mask_cpu(
    lr: float | torch.Tensor,
    lr_scale: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    lr_t = (
        lr.to(device=device, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=device)
    )
    ok = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t.abs() < _FLT_MAX_F32)
    if lr_scale is not None:
        ls = lr_scale.to(device=device, dtype=torch.float32).reshape(())
        prod = lr_t * ls
        ok = (
            ok
            & torch.isfinite(ls)
            & (ls > 0.0)
            & (ls < _FLT_MAX_F32)
            & torch.isfinite(prod)
            & (prod >= 0.0)
            & (prod.abs() < _FLT_MAX_F32)
        )
    return ok


def step_target_ema_eager(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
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
) -> torch.Tensor | None:
    """Exact CPU/eager reference for Student ZipSR step + Target-Encoder EMA epilogue.

    Returns the `tgt_kahan` buffer (newly allocated if `target_mode == "bf16_kahan_sr"` and
    `tgt_kahan is None`), or `None` for `target_mode == "bf16_sr"`.
    """
    validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    step_ok = _step_valid_mask_cpu(lr, lr_scale, dev)
    if not capturable and lr_scale is None and not bool(step_ok.item()):
        return tgt_kahan
    if lr_scale is not None and not capturable:
        if not bool(step_ok.item()):
            return tgt_kahan
    if capturable and not bool(step_ok.item()) and not isinstance(lr, torch.Tensor):
        if lr_scale is None:
            return tgt_kahan

    prev_step_val = st["step"]
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)

    # Snapshot valid step mask on device for capturable tensor-LR / tensor-lr_scale paths.
    eff_lr_scale = lr_scale
    if capturable and (isinstance(lr, torch.Tensor) or lr_scale is not None):
        if eff_lr_scale is None:
            eff_lr_scale = torch.where(
                step_ok,
                torch.ones((), dtype=torch.float32, device=dev),
                torch.zeros((), dtype=torch.float32, device=dev),
            )
    elif not bool(step_ok.item()):
        return tgt_kahan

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
        lr_scale=eff_lr_scale,
    )

    tau_t = (
        tau.to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(tau, torch.Tensor)
        else torch.tensor(float(tau), dtype=torch.float32, device=dev)
    )
    valid_tau = torch.isfinite(tau_t) & (tau_t >= 0.0) & (tau_t <= 1.0)
    do_tgt = step_ok & valid_tau

    step_after = st["step"]
    if isinstance(step_after, torch.Tensor):
        step_counter: int | torch.Tensor = step_after.to(device=dev, dtype=torch.int64).reshape(())
    else:
        step_counter = int(step_after)
    if not capturable and prev_step_val == step_after:
        return tgt_kahan

    n_el = int(p_local.numel())
    w_post_f32 = p_local.detach().reshape(-1).to(dtype=torch.float32)
    t_flat = tgt_local.reshape(-1)
    t_prev_f32 = t_flat.detach().to(dtype=torch.float32)

    if tgt_local.dtype == torch.bfloat16:
        pair_offs = torch.arange((n_el + 1) // 2, device=dev, dtype=torch.int64)
        if m_nf4_sr:
            s_tgt = int(base_seed) ^ _TARGET_EMA_SEED_XOR
            offs_tgt = pair_offs ^ _TARGET_EMA_OFF_XOR
            r0_t, _r1_t, _r2_t, _r3_t = philox4x32(
                s_tgt, offs_tgt, step_counter=step_counter, n_rounds=int(philox_rounds)
            )
            r_word = r0_t
        else:
            _r0, _r1, _r2, r3 = philox4x32(
                int(base_seed), pair_offs, step_counter=step_counter, n_rounds=int(philox_rounds)
            )
            r_word = r3
        r16 = torch.stack((r_word & 0xFFFF, (r_word >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        if target_mode == "bf16_kahan_sr":
            assert tgt_kahan is not None
            tk_flat = tgt_kahan.reshape(-1)
            tk_prev = tk_flat.detach().to(dtype=torch.float32)
            t_eff = t_prev_f32 + (tk_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(t_prev_f32)
            t_ideal = tau_t * t_eff + (1.0 - tau_t) * w_post_f32
            t_new_bf16 = t_ideal.to(dtype=torch.bfloat16)
            t_new_f32 = t_new_bf16.to(dtype=torch.float32)
            tk_new = pack_kahan_i8_sr(t_ideal - t_new_f32, bf16_half_ulp_f32(t_new_f32), r16)
            t_flat.copy_(torch.where(do_tgt, t_new_bf16, t_flat))
            tk_flat.copy_(torch.where(do_tgt, tk_new, tk_flat))
        else:
            t_ideal = tau_t * t_prev_f32 + (1.0 - tau_t) * w_post_f32
            t_new_bf16 = fp32_to_bf16_sr_u16(t_ideal, r16)
            t_flat.copy_(torch.where(do_tgt, t_new_bf16, t_flat))
    else:
        t_ideal = tau_t * t_prev_f32 + (1.0 - tau_t) * w_post_f32
        t_out = t_ideal.to(dtype=tgt_local.dtype)
        t_flat.copy_(torch.where(do_tgt, t_out, t_flat))
    return tgt_kahan


# ---------------------------------------------------------------------------
# Triton Device Helper & Single-Pass Fused Target-EMA Kernel
# ---------------------------------------------------------------------------


@_triton_jit
def _pack_kahan_i8_sr_triton(res_f32, half_ulp, r16_u32):
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, (res_f32 / safe_hu) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    u_f = r16_u32.to(tl.float32) * 1.52587890625e-05
    q_fl = tl.floor(q_raw)
    q_sr = tl.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl)
    return tl.minimum(tl.maximum(q_sr, -127.0), 127.0).to(tl.int8)


@_triton_jit
def zipsr_adamw_4bit_target_ema_v3_kernel(
    p_ptr,
    g_ptr,
    tgt_ptr,
    tgt_kahan_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_elements,
    lr,
    tau,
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
    TARGET_MODE: tl.constexpr,  # 0: bf16_sr, 1: bf16_kahan_sr
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    lr_ptr=None,
    HAS_LR_PTR: tl.constexpr = False,
    lr_scale_ptr=None,
    HAS_LR_SCALE: tl.constexpr = False,
    step_ptr=None,
    tau_ptr=None,
    CAPTURED_TENSORS: tl.constexpr = False,
):
    """Single-pass 4-bit ZipSR-AdamW + register-resident Target-Encoder EMA epilogue."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    lr_base_f = tl.load(lr_ptr).to(tl.float32) if HAS_LR_PTR else lr.to(tl.float32)
    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
    else:
        lr_sc_f = tl.full((), 1.0, dtype=tl.float32)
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

    if CAPTURED_TENSORS:
        tau_f = tl.load(tau_ptr).to(tl.float32)
        step_f = tl.load(step_ptr).to(tl.float32)
        b1_f = beta1.to(tl.float32)
        b2_f = beta2.to(tl.float32)
        b1_pow = tl.where(b1_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
        b2_pow = tl.where(b2_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
        bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
        inv_bc1_f = 1.0 / bc1_f
        inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
        step_u64 = step_f.to(tl.uint64)
        is_first_rt = step_f <= 1.5
    else:
        tau_f = tau.to(tl.float32)
        b1_f = beta1.to(tl.float32)
        b2_f = beta2.to(tl.float32)
        inv_bc1_f = inv_bc1.to(tl.float32)
        bc1_f = bc1.to(tl.float32)
        inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
        step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)
        is_first_rt = IS_FIRST_STEP

    valid_tau = (tau_f >= 0.0) & (tau_f <= 1.0) & (tau_f == tau_f)
    one_m_tau_f = 1.0 - tau_f

    pid = tl.program_id(0)
    blk0_64 = tl.zeros((), dtype=tl.int64) + (pid * BLOCKS_PER_PROGRAM)
    n_blk_64 = tl.zeros((), dtype=tl.int64) + (n_elements // 128)

    one_m_b1 = 1.0 - b1_f
    one_m_b2 = 1.0 - b2_f
    nonzero_lr = (lr_f == lr_f) & (lr_f != 0.0)
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)

    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64)
    tgt_seed_xor: tl.constexpr = 0x517CC1B727220A95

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
            u3 = r3.to(tl.uint32, bitcast=True)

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

            # Fast zero-extra-Philox path: reuse unused u3 before releasing w_post_f32.
            if not M_STOCHASTIC:
                if valid_tau:
                    tgt_blk = tgt_ptr + elem_base
                    t_prev = tl.load(tgt_blk + offs_128).to(tl.float32)
                    r16_tgt = tl.reshape(tl.join(u3 & 0xFFFF, (u3 >> 16) & 0xFFFF), (128,))
                    if TARGET_MODE == 1:
                        tk_blk = tgt_kahan_ptr + elem_base
                        tk_prev = tl.load(tk_blk + offs_128).to(tl.float32)
                        t_eff = t_prev + (tk_prev * 0.007874015718698502) * _bf16_half_ulp_f32(
                            t_prev
                        )
                        t_ideal = tau_f * t_eff + one_m_tau_f * w_post_f32
                        t_new = t_ideal.to(tl.bfloat16)
                        t_new_f32 = t_new.to(tl.float32)
                        tk_new = _pack_kahan_i8_sr_triton(
                            t_ideal - t_new_f32, _bf16_half_ulp_f32(t_new_f32), r16_tgt
                        )
                        tl.store(tgt_blk + offs_128, t_new.to(tgt_ptr.dtype.element_ty))
                        tl.store(tk_blk + offs_128, tk_new)
                    else:
                        t_ideal = tau_f * t_prev + one_m_tau_f * w_post_f32
                        t_new = _fp32_to_bf16_sr_u16_triton(t_ideal, r16_tgt)
                        tl.store(tgt_blk + offs_128, t_new.to(tgt_ptr.dtype.element_ty))

            m_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f)
            v_sc_new = tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
            inv_m_sc = 1.0 / m_sc_new
            inv_v_sc = 1.0 / v_sc_new
            scale_sqrt_bc2 = tl.sqrt(v_sc_new) * inv_sbc2_f
            inv_scale_sqrt_bc2 = 1.0 / tl.maximum(scale_sqrt_bc2, 1e-30)

            if M_STOCHASTIC:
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

            # Domain-separated Philox call after q_m/q_v stores to reuse VGPR slots.
            if M_STOCHASTIC:
                if valid_tau:
                    tgt_seed = seed_u64 ^ tl.full((), tgt_seed_xor, dtype=tl.uint64)
                    c1_tgt = c1_scalar ^ tl.full((), 1, dtype=tl.uint32)
                    rt0, _rt1, _rt2, _rt3 = _philox4x32_scalar_hi(
                        tgt_seed, c0_vec, c1_tgt, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
                    )
                    ut0 = rt0.to(tl.uint32, bitcast=True)
                    r16_tgt = tl.reshape(tl.join(ut0 & 0xFFFF, (ut0 >> 16) & 0xFFFF), (128,))
                    tgt_blk = tgt_ptr + elem_base
                    t_prev = tl.load(tgt_blk + offs_128).to(tl.float32)
                    if TARGET_MODE == 1:
                        tk_blk = tgt_kahan_ptr + elem_base
                        tk_prev = tl.load(tk_blk + offs_128).to(tl.float32)
                        t_eff = t_prev + (tk_prev * 0.007874015718698502) * _bf16_half_ulp_f32(
                            t_prev
                        )
                        t_ideal = tau_f * t_eff + one_m_tau_f * w_post_f32
                        t_new = t_ideal.to(tl.bfloat16)
                        t_new_f32 = t_new.to(tl.float32)
                        tk_new = _pack_kahan_i8_sr_triton(
                            t_ideal - t_new_f32, _bf16_half_ulp_f32(t_new_f32), r16_tgt
                        )
                        tl.store(tgt_blk + offs_128, t_new.to(tgt_ptr.dtype.element_ty))
                        tl.store(tk_blk + offs_128, tk_new)
                    else:
                        t_ideal = tau_f * t_prev + one_m_tau_f * w_post_f32
                        t_new = _fp32_to_bf16_sr_u16_triton(t_ideal, r16_tgt)
                        tl.store(tgt_blk + offs_128, t_new.to(tgt_ptr.dtype.element_ty))


def launch_zipsr_target_ema_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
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
) -> tuple[str, torch.Tensor | None]:
    """Launch fused single-pass Target-EMA epilogue kernel (or CPU/eager reference fallback)."""
    t_mode_int = validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)

    lr_scale_ok = lr_scale is None or (
        isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
    )
    tau_is_tensor = isinstance(tau, torch.Tensor)
    tau_ok = (not isinstance(tau, torch.Tensor)) or (tau.ndim == 0 and tau.device == dev)
    can_triton = (
        bool(use_triton)
        and TRITON_ZIPSR_AVAILABLE
        and is_triton_device(dev)
        and lr_scale_ok
        and tau_ok
        and p_local.dtype == torch.bfloat16
        and tgt_local.dtype == torch.bfloat16
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and tgt_local.is_contiguous()
        and p_local.numel() >= block_size
        and (p_local.numel() % block_size == 0)
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
    )
    if not can_triton:
        if is_triton_device(dev) and bool(use_triton):
            tag = f"{dev.type}:{target_mode}:{p_local.dtype}"
            if tag not in _WARNED_TARGET_EMA_FALLBACK:
                _WARNED_TARGET_EMA_FALLBACK.add(tag)
                warnings.warn(
                    f"Target EMA epilogue falling back to eager reference on {dev} "
                    f"(dtype={p_local.dtype}, numel={p_local.numel()}).",
                    UserWarning,
                    stacklevel=2,
                )
        tk_out = step_target_ema_eager(
            p_local,
            g_local,
            tgt_local,
            st,
            tau=tau,
            target_mode=target_mode,
            tgt_kahan=tgt_kahan,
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
        return "cpu_ref_target_ema", tk_out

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

    kahan_raw = st.get("kahan_i8")
    if int(weight_mode) == 2 and kahan_raw is None:
        kahan_raw = torch.zeros_like(p_local, dtype=torch.int8)
        st["kahan_i8"] = kahan_raw
    kahan_ptr = unwrap_local(kahan_raw) if kahan_raw is not None else p_local
    tk_ptr = tgt_kahan if tgt_kahan is not None else p_local

    has_lr_scale = lr_scale is not None
    has_lr_ptr = isinstance(lr, torch.Tensor)
    if not has_lr_ptr:
        lr_host_val = float(lr)
        if not (math.isfinite(lr_host_val) and 0.0 <= lr_host_val < _FLT_MAX_F32):
            return "skipped_invalid_lr", tgt_kahan
    use_captured = bool(capturable or has_lr_scale or has_lr_ptr or tau_is_tensor)
    if use_captured:
        prev_raw = st["step"]
        if isinstance(prev_raw, torch.Tensor):
            step_t = prev_raw.to(device=dev, dtype=torch.float32).reshape(())
        else:
            step_t = torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        st["step"] = step_t
        if has_lr_scale:
            assert lr_scale is not None
            ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
            valid_inc = torch.isfinite(ls_f) & (ls_f > 0.0) & (ls_f < _FLT_MAX_F32)
            if has_lr_ptr:
                assert isinstance(lr, torch.Tensor)
                lr_f_t = lr.to(device=dev, dtype=torch.float32).reshape(())
                lr_prod = lr_f_t * ls_f
                valid_inc = (
                    valid_inc
                    & torch.isfinite(lr_f_t)
                    & (lr_f_t >= 0.0)
                    & (lr_f_t.abs() < _FLT_MAX_F32)
                    & torch.isfinite(lr_prod)
                    & (lr_prod >= 0.0)
                    & (lr_prod.abs() < _FLT_MAX_F32)
                )
            else:
                lr_prod = float(lr) * ls_f
                valid_inc = (
                    valid_inc
                    & torch.isfinite(lr_prod)
                    & (lr_prod >= 0.0)
                    & (lr_prod.abs() < _FLT_MAX_F32)
                )
            step_t.add_(valid_inc.to(dtype=torch.float32))
        elif has_lr_ptr:
            assert isinstance(lr, torch.Tensor)
            lr_f_t = lr.to(device=dev, dtype=torch.float32).reshape(())
            step_t.add_(
                (torch.isfinite(lr_f_t) & (lr_f_t >= 0.0) & (lr_f_t.abs() < _FLT_MAX_F32)).to(
                    dtype=torch.float32
                )
            )
        else:
            step_t.add_(1.0)
        tau_t = (
            tau.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(tau, torch.Tensor)
            else torch.tensor(float(tau), dtype=torch.float32, device=dev)
        )
        lr_val = 0.0 if has_lr_ptr else float(lr)
        lr_ptr_arg = (
            lr.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(lr, torch.Tensor)
            else p_local
        )
        step_next = 1
        inv_bc1 = 1.0
        bc1 = 1.0
        inv_sqrt_bc2 = 1.0
        is_first_step = False
        tau_val = 0.0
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
        step_t = p_local
        tau_t = p_local
        lr_val = float(lr)
        lr_ptr_arg = p_local
        tau_val = float(tau)

    prof = resolve_backend_profile(dev)
    bpp = prof.blocks_per_program if blocks_per_program is None else max(1, int(blocks_per_program))
    eff_l1 = bool(use_l1_lut and prof.use_l1_lut)
    tbl_f32, tbl_u64 = build_zipsr_v3_l1_tables(dev)
    n_blk = p_local.numel() // block_size
    grid = (triton.cdiv(n_blk, bpp),)
    lk = triton_launch_kwargs(
        dev,
        num_warps=num_warps,
        num_stages=num_stages,
        kernel_fn=zipsr_adamw_4bit_target_ema_v3_kernel,
    )
    lr_scale_ptr = lr_scale if has_lr_scale else p_local
    zipsr_adamw_4bit_target_ema_v3_kernel[grid](
        p_local,
        g_local,
        tgt_local,
        tk_ptr,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan_ptr,
        tbl_f32,
        tbl_u64,
        p_local.numel(),
        lr_val,
        tau_val,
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
        TARGET_MODE=t_mode_int,
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_nf4_sr),
        USE_L1_LUT=eff_l1,
        PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=prof.lut_cache_mod,
        lr_ptr=lr_ptr_arg,
        HAS_LR_PTR=has_lr_ptr,
        lr_scale_ptr=lr_scale_ptr,
        HAS_LR_SCALE=has_lr_scale,
        step_ptr=step_t,
        tau_ptr=tau_t,
        CAPTURED_TENSORS=use_captured,
        **lk,
    )
    return "triton_target_ema", tgt_kahan


__all__ = [
    "SUPPORTED_TARGET_EMA_MODES",
    "launch_zipsr_target_ema_step",
    "pack_kahan_i8_sr",
    "step_target_ema_eager",
    "validate_target_ema_mode",
    "zipsr_adamw_4bit_target_ema_v3_kernel",
]
