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
"""Cross-platform Triton v3 single-tensor and multi-tensor kernels for ZipSR-AdamW.

Backend probing lives in `kernels/backend.py`, Philox-4x32/BF16-SR/Kahan helpers in
`kernels/philox_sr.py`, and NF4/Dyn4 device math in `kernels/quant_device.py`. All
previously exported symbols remain re-exported here for backward compatibility.
"""

from __future__ import annotations

from typing import Any

import torch

from .._dtensor import unwrap_local as _unwrap_plain_tensor
from ..quant import ADAMW4BIT_BLOCK_SIZE
from ..seed import to_signed_i64
from . import backend as _backend
from .backend import (
    _ALLOWED_GRAD_DTYPES,
    _ALLOWED_PARAM_DTYPES,
    _BACKEND_PROFILE_CACHE,
    _L1_TABLE_CACHE,
    _WARNED_MAXNREG_DEVICES,
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    BackendProfile,
    _detect_hip_family,
    _is_compiling,
    _triton_jit,
    build_zipsr_v3_l1_tables,
    resolve_backend_profile,
    tl,
    tl_random,
    triton,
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
    _dequant_inv_dsqrt_dyn4_reg,
    _dequant_nf4_reg,
    _dequant_sqrt_dyn4_reg,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
)

__all__ = [
    "BackendProfile",
    "DEFAULT_BLOCKS_PER_PROGRAM",
    "TRITON_ZIPSR_AVAILABLE",
    "WEIGHT_MODE_BF16_INT8_KAHAN",
    "WEIGHT_MODE_BF16_RTN_ECO050",
    "WEIGHT_MODE_BF16_SR_NOECO",
    "WEIGHT_MODE_FP32_MASTER",
    "_ALLOWED_GRAD_DTYPES",
    "_ALLOWED_PARAM_DTYPES",
    "_BACKEND_PROFILE_CACHE",
    "_L1_TABLE_CACHE",
    "_WARNED_MAXNREG_DEVICES",
    "_bf16_half_ulp_f32",
    "_dequant_dyn4_reg",
    "_dequant_inv_dsqrt_dyn4_reg",
    "_dequant_nf4_reg",
    "_dequant_sqrt_dyn4_reg",
    "_detect_hip_family",
    "_fp32_to_bf16_sr_u16_triton",
    "_is_compiling",
    "_pack_kahan_i8_rtn_triton",
    "_philox4x32_scalar_hi",
    "_quant_nf4_rtn_reg_mul",
    "_quant_nf4_sr_l1_mul",
    "_quant_nf4_sr_reg_mul",
    "_quant_zipsr_dyn4_l1_nodiv",
    "_quant_zipsr_dyn4_reg_nodiv",
    "_supports_hip_launch_kwarg",
    "_supports_maxnreg",
    "_triton_jit",
    "_unwrap_plain_tensor",
    "_zipsr_v3_tile_update",
    "build_zipsr_v3_l1_tables",
    "launch_zipsr_multitensor_step",
    "launch_zipsr_single_step",
    "resolve_backend_profile",
    "tl",
    "tl_random",
    "triton",
    "triton_launch_kwargs",
    "validate_triton_kernel_dtypes",
    "zipsr_adamw_4bit_multitensor_v3_kernel",
    "zipsr_adamw_4bit_single_v3_kernel",
]


def _supports_hip_launch_kwarg(kernel_fn: Any, name: str) -> bool:
    return _backend._supports_hip_launch_kwarg(kernel_fn, name, available=TRITON_ZIPSR_AVAILABLE)


def _supports_maxnreg(kernel_fn: Any) -> bool:
    return _backend._supports_maxnreg(kernel_fn, available=TRITON_ZIPSR_AVAILABLE)


def triton_launch_kwargs(
    device: torch.device | str,
    *,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    kernel_fn: Any = None,
) -> dict[str, Any]:
    return _backend.triton_launch_kwargs(
        device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=kernel_fn,
        available=TRITON_ZIPSR_AVAILABLE,
    )


@_triton_jit
def _zipsr_v3_tile_update(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    blk0,
    n_blk,
    lr,
    lr_ptr,
    step_ptr,
    lr_scale_ptr,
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
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    CAPTURED_TENSORS: tl.constexpr,
    HAS_LR_SCALE: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    HAS_MONITOR: tl.constexpr = False,
):
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if HAS_LR_SCALE:
        ls_f = tl.load(lr_scale_ptr).to(tl.float32)
        ls_ok = (ls_f == ls_f) & (ls_f > 0.0) & (ls_f < flt_max_f)
    else:
        ls_f = tl.full((), 1.0, dtype=tl.float32)
        ls_ok = True
    if CAPTURED_TENSORS:
        lr_f = tl.load(lr_ptr).to(tl.float32)
    else:
        lr_f = lr.to(tl.float32)
    eff_lr_f = lr_f * ls_f
    do_step = (
        ls_ok
        & (lr_f == lr_f)
        & (lr_f >= 0.0)
        & (tl.abs(lr_f) < flt_max_f)
        & (eff_lr_f == eff_lr_f)
        & (eff_lr_f >= 0.0)
        & (tl.abs(eff_lr_f) < flt_max_f)
    )

    if do_step:
        b1_f = beta1.to(tl.float32)
        b2_f = beta2.to(tl.float32)
        one_m_b1 = 1.0 - b1_f
        one_m_b2 = 1.0 - b2_f
        if CAPTURED_TENSORS:
            step_f = tl.load(step_ptr).to(tl.float32)
            b1_pow = tl.where(b1_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
            b2_pow = tl.where(b2_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
            bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
            inv_bc1_f = 1.0 / bc1_f
            inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
            is_first_rt = step_f <= 1.5
            step_u64 = step_f.to(tl.uint64)
        else:
            inv_bc1_f = inv_bc1.to(tl.float32)
            bc1_f = bc1.to(tl.float32)
            inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
            is_first_rt = IS_FIRST_STEP
            step_u64 = tl.full((), step_counter, dtype=tl.int64).to(tl.uint64)

        nonzero_lr = eff_lr_f != 0.0
        eps_f = eps.to(tl.float32)
        decay_f = 1.0 - eff_lr_f * weight_decay.to(tl.float32)
        eco_gain_f = eco_ef_gain.to(tl.float32)
        eco_cap_f = eco_ef_cap.to(tl.float32)
        inv_lr_f = 1.0 / tl.maximum(eff_lr_f, 1e-8)

        offs_128 = tl.arange(0, 128)
        offs_64 = tl.arange(0, 64)
        blk0_64 = blk0.to(tl.int64)
        n_blk_64 = n_blk.to(tl.int64)
        c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
        c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        seed_u64 = tl.full((), base_seed, dtype=tl.int64).to(tl.uint64)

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

                if CAPTURED_TENSORS:
                    ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
                    vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
                    mb_prev = tl.load(mq_blk + offs_64)
                    vb_prev = tl.load(vq_blk + offs_64)
                    mc_128 = tl.reshape(
                        tl.join(
                            (mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)
                        ),
                        (128,),
                    )
                    vc_128 = tl.reshape(
                        tl.join(
                            (vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)
                        ),
                        (128,),
                    )
                    if USE_L1_LUT:
                        m_dec = (
                            tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                        )
                        v_dec = (
                            tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD)
                            * vs_prev
                        )
                    else:
                        m_dec = _dequant_nf4_reg(mc_128) * ms_prev
                        v_dec = _dequant_dyn4_reg(vc_128) * vs_prev
                    z_128 = tl.zeros([128], dtype=tl.float32)
                    m_prev = tl.where(is_first_rt, z_128, m_dec)
                    v_prev = tl.where(is_first_rt, z_128, v_dec)
                elif IS_FIRST_STEP:
                    m_prev = tl.zeros([128], dtype=tl.float32)
                    v_prev = tl.zeros([128], dtype=tl.float32)
                else:
                    ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
                    vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
                    mb_prev = tl.load(mq_blk + offs_64)
                    vb_prev = tl.load(vq_blk + offs_64)
                    mc_128 = tl.reshape(
                        tl.join(
                            (mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)
                        ),
                        (128,),
                    )
                    vc_128 = tl.reshape(
                        tl.join(
                            (vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)
                        ),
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
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    tl.store(p_blk + offs_128, w_ideal.to(p_ptr.dtype.element_ty))
                    m_store = m_new
                elif WEIGHT_MODE == 1:
                    w_dec = w * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
                    w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
                    tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                    m_store = m_new
                elif WEIGHT_MODE == 2:
                    k_blk = kahan_ptr + elem_base
                    k_prev_i8 = tl.load(k_blk + offs_128)
                    k_prev = k_prev_i8.to(tl.float32)
                    w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
                    w_dec = w_eff * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    w_new = w_ideal.to(tl.bfloat16)
                    w_new_f32 = w_new.to(tl.float32)
                    k_new = _pack_kahan_i8_rtn_triton(
                        w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32)
                    )
                    skip_kahan = (eff_lr_f == 0.0) & (decay_f == 1.0)
                    w_store = tl.where(skip_kahan, w.to(tl.bfloat16), w_new)
                    k_store = tl.where(skip_kahan, k_prev_i8, k_new)
                    tl.store(p_blk + offs_128, w_store.to(p_ptr.dtype.element_ty))
                    tl.store(k_blk + offs_128, k_store)
                    m_store = m_new
                else:
                    w_dec = w * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    w_new = w_ideal.to(tl.bfloat16)
                    tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                    fb_raw = eco_gain_f * (w_new.to(tl.float32) - w_ideal) * den * bc1_f * inv_lr_f
                    fb = tl.where(nonzero_lr, fb_raw, 0.0)
                    cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
                    m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)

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


@_triton_jit
def zipsr_adamw_4bit_single_v3_kernel(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_elements,
    lr,
    lr_ptr,
    step_ptr,
    lr_scale_ptr,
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
    CAPTURED_TENSORS: tl.constexpr,
    HAS_LR_SCALE: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    HAS_MONITOR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    n_blk = n_elements.to(tl.int64) // 128
    blk0 = pid * BLOCKS_PER_PROGRAM
    _zipsr_v3_tile_update(
        p_ptr,
        g_ptr,
        m_q_ptr,
        m_scale_ptr,
        v_q_ptr,
        v_scale_ptr,
        kahan_ptr,
        blk0,
        n_blk,
        lr,
        lr_ptr,
        step_ptr,
        lr_scale_ptr,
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
        packed_tbl_ptr,
        sqrt_pair_u64_ptr,
        BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
        IS_FIRST_STEP=IS_FIRST_STEP,
        WEIGHT_MODE=WEIGHT_MODE,
        USE_CAUTIOUS=USE_CAUTIOUS,
        M_STOCHASTIC=M_STOCHASTIC,
        USE_L1_LUT=USE_L1_LUT,
        PHILOX_ROUNDS=PHILOX_ROUNDS,
        CAPTURED_TENSORS=CAPTURED_TENSORS,
        HAS_LR_SCALE=HAS_LR_SCALE,
        LUT_CACHE_MOD=LUT_CACHE_MOD,
        HAS_MONITOR=HAS_MONITOR,
    )


@_triton_jit
def zipsr_adamw_4bit_multitensor_v3_kernel(
    p_ptrs_ptr,
    g_ptrs_ptr,
    mq_ptrs_ptr,
    ms_ptrs_ptr,
    vq_ptrs_ptr,
    vs_ptrs_ptr,
    kahan_ptrs_ptr,
    cta_starts_ptr,
    n_blks_ptr,
    seeds_ptr,
    wds_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_tensors,
    lr,
    step_counter,
    beta1,
    beta2,
    inv_bc1,
    bc1,
    inv_sqrt_bc2,
    eps,
    eco_ef_gain,
    eco_ef_cap,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    LOG2_T: tl.constexpr,
    P_IS_BF16: tl.constexpr,
    G_IS_BF16: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    HAS_MONITOR: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    t_lo = 0
    t_hi = n_tensors
    for _ in tl.static_range(LOG2_T):
        t_mid = (t_lo + t_hi) >> 1
        c_mid = tl.load(cta_starts_ptr + t_mid)
        go_r = pid >= c_mid
        t_lo = tl.where(go_r, t_mid, t_lo)
        t_hi = tl.where(go_r, t_hi, t_mid)
    t_idx = t_lo

    cta_start = tl.load(cta_starts_ptr + t_idx)
    n_blk = tl.load(n_blks_ptr + t_idx).to(tl.int64)
    blk0 = (pid - cta_start).to(tl.int64) * BLOCKS_PER_PROGRAM

    p_ptr = tl.load(p_ptrs_ptr + t_idx).to(
        tl.pointer_type(tl.bfloat16 if P_IS_BF16 else tl.float32)
    )
    g_ptr = tl.load(g_ptrs_ptr + t_idx).to(
        tl.pointer_type(tl.bfloat16 if G_IS_BF16 else tl.float32)
    )
    m_q_ptr = tl.load(mq_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint8))
    m_scale_ptr = tl.load(ms_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
    v_q_ptr = tl.load(vq_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint8))
    v_scale_ptr = tl.load(vs_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
    kahan_ptr = tl.load(kahan_ptrs_ptr + t_idx).to(tl.pointer_type(tl.int8))
    base_seed = tl.load(seeds_ptr + t_idx).to(tl.int64)
    weight_decay = tl.load(wds_ptr + t_idx)

    _zipsr_v3_tile_update(
        p_ptr,
        g_ptr,
        m_q_ptr,
        m_scale_ptr,
        v_q_ptr,
        v_scale_ptr,
        kahan_ptr,
        blk0,
        n_blk,
        lr,
        p_ptr,
        p_ptr,
        p_ptr,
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
        packed_tbl_ptr,
        sqrt_pair_u64_ptr,
        BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
        IS_FIRST_STEP=IS_FIRST_STEP,
        WEIGHT_MODE=WEIGHT_MODE,
        USE_CAUTIOUS=USE_CAUTIOUS,
        M_STOCHASTIC=M_STOCHASTIC,
        USE_L1_LUT=USE_L1_LUT,
        PHILOX_ROUNDS=PHILOX_ROUNDS,
        CAPTURED_TENSORS=False,
        HAS_LR_SCALE=False,
        LUT_CACHE_MOD=LUT_CACHE_MOD,
        HAS_MONITOR=HAS_MONITOR,
    )


_HAS_TRITON_OP = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")
_TRITON_OP_MODE = "none"


def _step_single_impl(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor,
    lr_scale_t: torch.Tensor,
    packed_tbl: torch.Tensor,
    sqrt_pair_u64: torch.Tensor,
    lr: float,
    step_counter: int,
    beta1: float,
    beta2: float,
    inv_bc1: float,
    bc1: float,
    inv_sqrt_bc2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    blocks_per_program: int,
    is_first_step: bool,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    use_l1_lut: bool,
    philox_rounds: int,
    has_lr_scale: bool,
    num_warps: int,
    num_stages: int,
    maxnreg: int,
    lut_cache_mod: str = ".ca",
    waves_per_eu: int = -1,
) -> None:
    n_elements = p.numel()
    grid = (triton.cdiv(n_elements // ADAMW4BIT_BLOCK_SIZE, blocks_per_program),)
    launch_fn = (
        torch.library.wrap_triton(zipsr_adamw_4bit_single_v3_kernel)
        if _HAS_TRITON_OP
        else zipsr_adamw_4bit_single_v3_kernel
    )
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    launch_fn[grid](
        p,
        g,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan,
        packed_tbl,
        sqrt_pair_u64,
        n_elements,
        lr,
        p,
        p,
        lr_scale_t,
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
        BLOCKS_PER_PROGRAM=blocks_per_program,
        IS_FIRST_STEP=is_first_step,
        WEIGHT_MODE=weight_mode,
        USE_CAUTIOUS=use_cautious,
        M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut,
        PHILOX_ROUNDS=philox_rounds,
        CAPTURED_TENSORS=False,
        HAS_LR_SCALE=has_lr_scale,
        LUT_CACHE_MOD=lut_cache_mod,
        **extra_kw,
    )


def _step_single_captured_impl(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor,
    lr_scale_t: torch.Tensor,
    packed_tbl: torch.Tensor,
    sqrt_pair_u64: torch.Tensor,
    lr_t: torch.Tensor,
    step_t: torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    blocks_per_program: int,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    use_l1_lut: bool,
    philox_rounds: int,
    has_lr_scale: bool,
    num_warps: int,
    num_stages: int,
    maxnreg: int,
    lut_cache_mod: str = ".ca",
    waves_per_eu: int = -1,
) -> None:
    """Device-resident capturable op reading `lr_t`, `step_t`, and optional `lr_scale_t` on-device."""
    n_elements = p.numel()
    grid = (triton.cdiv(n_elements // ADAMW4BIT_BLOCK_SIZE, blocks_per_program),)
    launch_fn = (
        torch.library.wrap_triton(zipsr_adamw_4bit_single_v3_kernel)
        if _HAS_TRITON_OP
        else zipsr_adamw_4bit_single_v3_kernel
    )
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    launch_fn[grid](
        p,
        g,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan,
        packed_tbl,
        sqrt_pair_u64,
        n_elements,
        0.0,
        lr_t,
        step_t,
        lr_scale_t,
        0,
        beta1,
        beta2,
        1.0,
        1.0,
        1.0,
        eps,
        weight_decay,
        eco_ef_gain,
        eco_ef_cap,
        base_seed,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        IS_FIRST_STEP=False,
        WEIGHT_MODE=weight_mode,
        USE_CAUTIOUS=use_cautious,
        M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut,
        PHILOX_ROUNDS=philox_rounds,
        CAPTURED_TENSORS=True,
        HAS_LR_SCALE=has_lr_scale,
        LUT_CACHE_MOD=lut_cache_mod,
        **extra_kw,
    )


def _register_single_op() -> str:
    mutates = ("p", "m_q", "m_scale", "v_q", "v_scale", "kahan")
    if _HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE:
        try:
            torch.library.triton_op(
                "zipsr_adamw::step_single", _step_single_impl, mutates_args=mutates
            )
            torch.library.triton_op(
                "zipsr_adamw::step_single_captured",
                _step_single_captured_impl,
                mutates_args=mutates,
            )
            return "triton_op"
        except Exception:
            pass
    if _HAS_CUSTOM_OP:
        try:
            op = torch.library.custom_op(
                "zipsr_adamw::step_single", _step_single_impl, mutates_args=mutates
            )
            op.register_fake(
                lambda p, g, m_q, m_scale, v_q, v_scale, kahan, lr_scale_t, packed_tbl, sqrt_pair_u64, lr, step_counter, beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program, is_first_step, weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds, has_lr_scale, num_warps, num_stages, maxnreg, lut_cache_mod=".ca", waves_per_eu=-1: (
                    None
                )
            )
            op_cap = torch.library.custom_op(
                "zipsr_adamw::step_single_captured",
                _step_single_captured_impl,
                mutates_args=mutates,
            )
            op_cap.register_fake(
                lambda p, g, m_q, m_scale, v_q, v_scale, kahan, lr_scale_t, packed_tbl, sqrt_pair_u64, lr_t, step_t, beta1, beta2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program, weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds, has_lr_scale, num_warps, num_stages, maxnreg, lut_cache_mod=".ca", waves_per_eu=-1: (
                    None
                )
            )
            return "custom_op"
        except Exception:
            pass
    return "eager"


_TRITON_OP_MODE = _register_single_op()


def launch_zipsr_single_step(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor | None,
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    step_t: torch.Tensor | None = None,
    step_counter: int = 0,
    blocks_per_program: int | None = None,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    lr_scale: torch.Tensor | None = None,
) -> None:
    """Launch the single-tensor Triton v3 kernel with strict shape validation and backend guards."""
    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    p_plain = _unwrap_plain_tensor(p)
    g_plain = _unwrap_plain_tensor(g)
    m_q_plain = _unwrap_plain_tensor(m_q)
    m_sc_plain = _unwrap_plain_tensor(m_scale)
    v_q_plain = _unwrap_plain_tensor(v_q)
    v_sc_plain = _unwrap_plain_tensor(v_scale)
    validate_triton_kernel_dtypes(p_plain, g_plain, strict=True)

    n_el = p_plain.numel()
    if n_el == 0 or (n_el % ADAMW4BIT_BLOCK_SIZE) != 0:
        raise ValueError(
            f"launch_zipsr_single_step requires non-empty numel divisible by {ADAMW4BIT_BLOCK_SIZE}, got {n_el}."
        )
    exp_q, exp_sc = n_el // 2, n_el // ADAMW4BIT_BLOCK_SIZE
    if g_plain.numel() != n_el:
        raise ValueError(f"Gradient numel mismatch: expected {n_el}, got {g_plain.numel()}.")
    if m_q_plain.numel() != exp_q or v_q_plain.numel() != exp_q:
        raise ValueError(
            f"Quantized code buffer numel mismatch: expected {exp_q}, got m_q={m_q_plain.numel()}, v_q={v_q_plain.numel()}."
        )
    if m_sc_plain.numel() != exp_sc or v_sc_plain.numel() != exp_sc:
        raise ValueError(
            f"Scale buffer numel mismatch: expected {exp_sc}, got m_scale={m_sc_plain.numel()}, v_scale={v_sc_plain.numel()}."
        )
    k_plain = (
        torch.empty(0, dtype=torch.int8, device=p_plain.device)
        if kahan is None
        else _unwrap_plain_tensor(kahan)
    )
    if kahan is not None and k_plain.numel() != n_el:
        raise ValueError(f"Kahan buffer numel mismatch: expected {n_el}, got {k_plain.numel()}.")

    has_lr_scale = lr_scale is not None
    lr_scale_t = (
        lr_scale.to(device=p_plain.device, dtype=torch.float32).reshape(())
        if lr_scale is not None
        else torch.empty(0, dtype=torch.float32, device=p_plain.device)
    )
    profile = resolve_backend_profile(p_plain.device)
    eff_bpp = profile.blocks_per_program if blocks_per_program is None else int(blocks_per_program)
    eff_cache_mod = profile.lut_cache_mod or ".ca"
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(p_plain.device)
    lkwargs = triton_launch_kwargs(
        p_plain.device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=zipsr_adamw_4bit_single_v3_kernel,
    )
    eff_maxnreg = int(lkwargs["maxnreg"]) if "maxnreg" in lkwargs else -1
    eff_wpe = int(lkwargs["waves_per_eu"]) if "waves_per_eu" in lkwargs else -1
    is_captured = any(isinstance(x, torch.Tensor) for x in (lr, step_t, inv_bc1, bc1, inv_sqrt_bc2))
    if is_captured:
        if step_t is None:
            raise ValueError(
                "Capturable Triton launch with Tensor lr/bias-correction requires 0-D Tensor step_t "
                "(avoids float(0-D Tensor) host synchronization)."
            )
        lr_t = (
            lr.to(device=p_plain.device, dtype=torch.float32).reshape(())
            if isinstance(lr, torch.Tensor)
            else torch.full((), float(lr), dtype=torch.float32, device=p_plain.device)
        )
        step_dev = step_t.to(device=p_plain.device, dtype=torch.float32).reshape(())
        cap_fn = (
            torch.ops.zipsr_adamw.step_single_captured
            if _TRITON_OP_MODE in ("triton_op", "custom_op")
            else _step_single_captured_impl
        )
        cap_fn(
            p_plain,
            g_plain,
            m_q_plain,
            m_sc_plain,
            v_q_plain,
            v_sc_plain,
            k_plain,
            lr_scale_t,
            packed_tbl,
            sqrt_pair_u64,
            lr_t,
            step_dev,
            float(beta1),
            float(beta2),
            float(eps),
            float(weight_decay),
            float(eco_ef_gain),
            float(eco_ef_cap),
            to_signed_i64(int(base_seed)),
            eff_bpp,
            int(weight_mode),
            bool(use_cautious),
            bool(m_stochastic),
            bool(use_l1_lut),
            int(philox_rounds),
            has_lr_scale,
            int(lkwargs["num_warps"]),
            int(lkwargs["num_stages"]),
            eff_maxnreg,
            eff_cache_mod,
            eff_wpe,
        )
        return

    run_fn = (
        torch.ops.zipsr_adamw.step_single
        if _TRITON_OP_MODE in ("triton_op", "custom_op")
        else _step_single_impl
    )
    run_fn(
        p_plain,
        g_plain,
        m_q_plain,
        m_sc_plain,
        v_q_plain,
        v_sc_plain,
        k_plain,
        lr_scale_t,
        packed_tbl,
        sqrt_pair_u64,
        float(lr),
        int(step_counter),
        float(beta1),
        float(beta2),
        float(inv_bc1),
        float(bc1),
        float(inv_sqrt_bc2),
        float(eps),
        float(weight_decay),
        float(eco_ef_gain),
        float(eco_ef_cap),
        to_signed_i64(int(base_seed)),
        eff_bpp,
        bool(is_first_step),
        int(weight_mode),
        bool(use_cautious),
        bool(m_stochastic),
        bool(use_l1_lut),
        int(philox_rounds),
        has_lr_scale,
        int(lkwargs["num_warps"]),
        int(lkwargs["num_stages"]),
        eff_maxnreg,
        eff_cache_mod,
        eff_wpe,
    )


def launch_zipsr_multitensor_step(
    bucket: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    eps: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    step_counter: int = 0,
    blocks_per_program: int | None = None,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
) -> None:
    """Launch batched multi-tensor kernel in eager mode, or single-tensor `triton_op` if compiling."""
    if _is_compiling():
        for entry in bucket["entries"]:
            launch_zipsr_single_step(
                entry["p"],
                entry["g"],
                entry["m_q"],
                entry["m_scale"],
                entry["v_q"],
                entry["v_scale"],
                entry.get("kahan"),
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=eps,
                weight_decay=entry["wd"],
                eco_ef_gain=eco_ef_gain,
                eco_ef_cap=eco_ef_cap,
                base_seed=entry["seed"],
                step_counter=step_counter,
                blocks_per_program=blocks_per_program,
                is_first_step=is_first_step,
                weight_mode=weight_mode,
                use_cautious=use_cautious,
                m_stochastic=m_stochastic,
                use_l1_lut=use_l1_lut,
                philox_rounds=philox_rounds,
                num_warps=num_warps,
                num_stages=num_stages,
                maxnreg=maxnreg,
                waves_per_eu=waves_per_eu,
            )
        return

    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    if any(isinstance(x, torch.Tensor) for x in (lr, inv_bc1, bc1, inv_sqrt_bc2)):
        raise ValueError(
            "launch_zipsr_multitensor_step requires scalar float hyperparameters; use capturable single-tensor path for Tensor lr/step."
        )

    device = bucket["device"]
    profile = resolve_backend_profile(device)
    eff_bpp = (
        profile.blocks_per_program_mt if blocks_per_program is None else int(blocks_per_program)
    )
    eff_cache_mod = profile.lut_cache_mod or ".ca"
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(device)
    lkwargs = triton_launch_kwargs(
        device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=zipsr_adamw_4bit_multitensor_v3_kernel,
    )
    total_ctas = int(bucket["total_ctas"])
    n_tensors = int(bucket["n_tensors"])
    log2_t = max(1, (n_tensors).bit_length())
    zipsr_adamw_4bit_multitensor_v3_kernel[(total_ctas,)](
        bucket["p_ptrs"],
        bucket["g_ptrs"],
        bucket["mq_ptrs"],
        bucket["ms_ptrs"],
        bucket["vq_ptrs"],
        bucket["vs_ptrs"],
        bucket["kahan_ptrs"],
        bucket["cta_starts"],
        bucket["n_blks"],
        bucket["seeds"],
        bucket["wds"],
        packed_tbl,
        sqrt_pair_u64,
        n_tensors,
        float(lr),
        int(step_counter),
        float(beta1),
        float(beta2),
        float(inv_bc1),
        float(bc1),
        float(inv_sqrt_bc2),
        float(eps),
        float(eco_ef_gain),
        float(eco_ef_cap),
        BLOCKS_PER_PROGRAM=eff_bpp,
        LOG2_T=log2_t,
        P_IS_BF16=bool(bucket["p_is_bf16"]),
        G_IS_BF16=bool(bucket["g_is_bf16"]),
        IS_FIRST_STEP=bool(is_first_step),
        WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_stochastic),
        USE_L1_LUT=bool(use_l1_lut),
        PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=eff_cache_mod,
        **lkwargs,
    )
