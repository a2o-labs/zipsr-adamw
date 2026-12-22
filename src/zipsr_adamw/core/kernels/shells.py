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
"""Three addressing shells (`Single`, `MultiTensor`, `MoE3D` + `MXFP8Dual`) over the single core.

All shells call `step_device._zipsr_adamw_block_step_device` with `tl.constexpr EPILOGUE`.
`EPILOGUE_DIRTY_XOR_DELTA = 4` is reserved and raises `NotImplementedError` in launchers.
"""

from __future__ import annotations

from typing import Any

import torch

from ...kernels.backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, tl, triton
from ...quant import ADAMW4BIT_BLOCK_SIZE
from .step_device import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_FP8_MXFP8,
    EPILOGUE_MONITOR,
    EPILOGUE_NONE,
    EPILOGUE_TARGET_EMA,
    _f32_to_e8m0_rceil_triton,
    _zipsr_adamw_block_step_device,
)

_VALID_EPILOGUES: frozenset[int] = frozenset(
    {EPILOGUE_NONE, EPILOGUE_FP8_MXFP8, EPILOGUE_TARGET_EMA, EPILOGUE_MONITOR}
)


def check_epilogue_supported(epilogue: int) -> None:
    """Validate `epilogue` constant; fail closed on reserved `DIRTY_XOR_DELTA = 4`."""
    ep = int(epilogue)
    if ep == EPILOGUE_DIRTY_XOR_DELTA:
        raise NotImplementedError(
            "EPILOGUE_DIRTY_XOR_DELTA (4) is reserved for a future experimental item and is not implemented."
        )
    if ep not in _VALID_EPILOGUES:
        raise ValueError(f"Unsupported EPILOGUE={ep}; expected one of {sorted(_VALID_EPILOGUES)}.")


@_triton_jit
def zipsr_single_shell_kernel(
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
    fp8_row_data_ptr=None,
    fp8_row_scale_ptr=None,
    amax_out_ptr=None,
    n_cols=1,
    tgt_ptr=None,
    tgt_kahan_ptr=None,
    tau=0.0,
    tau_ptr=None,
    monitor_row_ptr=None,
    monitor_cnt_ptr=None,
    BLOCKS_PER_PROGRAM: tl.constexpr = 8,
    IS_FIRST_STEP: tl.constexpr = False,
    WEIGHT_MODE: tl.constexpr = 1,
    USE_CAUTIOUS: tl.constexpr = True,
    M_STOCHASTIC: tl.constexpr = False,
    USE_L1_LUT: tl.constexpr = True,
    PHILOX_ROUNDS: tl.constexpr = 7,
    CAPTURED_TENSORS: tl.constexpr = False,
    HAS_LR_PTR: tl.constexpr = False,
    HAS_LR_SCALE: tl.constexpr = False,
    CAPTURED_STEP: tl.constexpr = False,
    LUT_CACHE_MOD: tl.constexpr = None,
    EPILOGUE: tl.constexpr = 0,
    FP8_SUBMODE: tl.constexpr = 0,
    SCALE_IS_INV: tl.constexpr = False,
    HAS_AMAX_OUT: tl.constexpr = False,
    TARGET_MODE: tl.constexpr = 0,
):
    """1D contiguous addressing shell supporting `EPILOGUE` in `{0: NONE, 1: FP8, 2: TARGET_EMA, 3: MONITOR}`."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if HAS_LR_SCALE:
        ls_f = tl.load(lr_scale_ptr).to(tl.float32)
        ls_ok = (ls_f == ls_f) & (ls_f > 0.0) & (ls_f < flt_max_f)
    else:
        ls_f = tl.full((), 1.0, dtype=tl.float32)
        ls_ok = True
    if HAS_LR_PTR:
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
    if not do_step:
        return

    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    one_m_b1 = 1.0 - b1_f
    one_m_b2 = 1.0 - b2_f
    use_cap_step = CAPTURED_TENSORS or CAPTURED_STEP
    if use_cap_step:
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
        step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)

    if EPILOGUE == 2:
        tau_f = tl.load(tau_ptr).to(tl.float32) if CAPTURED_TENSORS else tau.to(tl.float32)
        valid_tau = (tau_f >= 0.0) & (tau_f <= 1.0) & (tau_f == tau_f)
        one_m_tau_f = 1.0 - tau_f
    else:
        tau_f = tl.full((), 0.0, dtype=tl.float32)
        valid_tau = False
        one_m_tau_f = tl.full((), 1.0, dtype=tl.float32)

    nonzero_lr = eff_lr_f != 0.0
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - eff_lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(eff_lr_f, 1e-8)

    pid = tl.program_id(axis=0)
    blk0_64 = (tl.zeros((), dtype=tl.int64) + pid) * BLOCKS_PER_PROGRAM
    n_blk_64 = (tl.zeros((), dtype=tl.int64) + n_elements) // 128
    n_cols_64 = (
        (tl.zeros((), dtype=tl.int64) + n_cols)
        if (EPILOGUE == 1 and FP8_SUBMODE == 1)
        else tl.full((), 1, dtype=tl.int64)
    )
    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64)

    if EPILOGUE == 1 and FP8_SUBMODE == 2:
        t_sc = tl.load(fp8_row_scale_ptr).to(tl.float32)
        t_mul = (1.0 / tl.maximum(t_sc, 1e-30)) if SCALE_IS_INV else t_sc
    else:
        t_mul = tl.full((), 1.0, dtype=tl.float32)
    cta_amax = tl.full((), 0.0, dtype=tl.float32)
    mon_sub_sum = 0.0
    mon_caut_sum = 0.0
    mon_flip_sum = 0.0
    mon_valid_sum = 0.0
    dummy_mask = offs_128 >= 0
    dummy_vf = tl.full([128], 1.0, dtype=tl.float32)

    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0_64 + b_iter
        if blk_id_64 < n_blk_64:
            elem_base = blk_id_64 * 128
            byte_base = blk_id_64 * 64
            cta_amax, m_sub, m_caut, m_flip, m_val = _zipsr_adamw_block_step_device(
                p_ptr + elem_base,
                g_ptr + elem_base,
                m_q_ptr + byte_base,
                v_q_ptr + byte_base,
                m_scale_ptr + blk_id_64,
                v_scale_ptr + blk_id_64,
                kahan_ptr + elem_base,
                packed_tbl_ptr,
                sqrt_pair_u64_ptr,
                elem_base,
                byte_base,
                blk_id_64,
                eff_lr_f,
                b1_f,
                one_m_b1,
                b2_f,
                one_m_b2,
                inv_bc1_f,
                bc1_f,
                inv_sbc2_f,
                eps_f,
                decay_f,
                eco_gain_f,
                eco_cap_f,
                inv_lr_f,
                nonzero_lr,
                is_first_rt,
                seed_u64,
                c2_scalar,
                c3_scalar,
                offs_128,
                offs_64,
                dummy_mask,
                dummy_vf,
                fp8_row_data_ptr,
                fp8_row_scale_ptr,
                amax_out_ptr,
                n_cols_64,
                t_mul,
                cta_amax,
                tgt_ptr + elem_base if EPILOGUE == 2 else p_ptr,
                tgt_kahan_ptr + elem_base if (EPILOGUE == 2 and TARGET_MODE == 1) else kahan_ptr,
                tau_f,
                one_m_tau_f,
                valid_tau,
                WEIGHT_MODE=WEIGHT_MODE,
                USE_CAUTIOUS=USE_CAUTIOUS,
                M_STOCHASTIC=M_STOCHASTIC,
                USE_L1_LUT=USE_L1_LUT,
                PHILOX_ROUNDS=PHILOX_ROUNDS,
                LUT_CACHE_MOD=LUT_CACHE_MOD,
                HAS_MASK=False,
                EPILOGUE=EPILOGUE,
                FP8_SUBMODE=FP8_SUBMODE,
                SCALE_IS_INV=SCALE_IS_INV,
                HAS_AMAX_OUT=HAS_AMAX_OUT,
                TARGET_MODE=TARGET_MODE,
                IS_FIRST_STATIC=IS_FIRST_STEP,
                CAPTURED_TENSORS=use_cap_step,
                ALWAYS_RT_FIRST=False,
            )
            if EPILOGUE == 3:
                mon_sub_sum += m_sub
                mon_caut_sum += m_caut
                mon_flip_sum += m_flip
                mon_valid_sum += m_val

    if EPILOGUE == 1 and FP8_SUBMODE == 2 and HAS_AMAX_OUT:
        tl.atomic_max(amax_out_ptr, cta_amax.to(tl.int32, bitcast=True))
    if EPILOGUE == 3:
        if mon_valid_sum > 0.0:
            tl.atomic_add(monitor_row_ptr + 0, mon_sub_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 0, 1.0)
            tl.atomic_add(monitor_row_ptr + 1, mon_caut_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 1, 1.0)
            tl.atomic_add(monitor_row_ptr + 8, mon_flip_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 8, 1.0)


@_triton_jit
def zipsr_multitensor_shell_kernel(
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
    monitor_row_ptr=None,
    monitor_cnt_ptr=None,
    BLOCKS_PER_PROGRAM: tl.constexpr = 8,
    LOG2_T: tl.constexpr = 4,
    P_IS_BF16: tl.constexpr = True,
    G_IS_BF16: tl.constexpr = True,
    IS_FIRST_STEP: tl.constexpr = False,
    WEIGHT_MODE: tl.constexpr = 1,
    USE_CAUTIOUS: tl.constexpr = True,
    M_STOCHASTIC: tl.constexpr = False,
    USE_L1_LUT: tl.constexpr = True,
    PHILOX_ROUNDS: tl.constexpr = 7,
    LUT_CACHE_MOD: tl.constexpr = None,
    EPILOGUE: tl.constexpr = 0,
):
    """Pointer-table multi-tensor addressing shell over the single device core."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    lr_f = lr.to(tl.float32)
    if not ((lr_f == lr_f) & (lr_f >= 0.0) & (tl.abs(lr_f) < flt_max_f)):
        return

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
    n_blk_64 = tl.load(n_blks_ptr + t_idx).to(tl.int64)
    blk0_64 = (pid - cta_start).to(tl.int64) * BLOCKS_PER_PROGRAM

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
    seed_u64 = tl.load(seeds_ptr + t_idx).to(tl.int64).to(tl.uint64)
    weight_decay = tl.load(wds_ptr + t_idx)

    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    one_m_b1 = 1.0 - b1_f
    one_m_b2 = 1.0 - b2_f
    inv_bc1_f = inv_bc1.to(tl.float32)
    bc1_f = bc1.to(tl.float32)
    inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
    nonzero_lr = lr_f != 0.0
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)

    step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)
    dummy_mask = offs_128 >= 0
    dummy_vf = tl.full([128], 1.0, dtype=tl.float32)
    dummy_zero = tl.full((), 0.0, dtype=tl.float32)
    dummy_one = tl.full((), 1.0, dtype=tl.float32)
    mon_sub_sum = 0.0
    mon_caut_sum = 0.0
    mon_flip_sum = 0.0
    mon_valid_sum = 0.0

    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0_64 + b_iter
        if blk_id_64 < n_blk_64:
            elem_base = blk_id_64 * 128
            byte_base = blk_id_64 * 64
            _amax, m_sub, m_caut, m_flip, m_val = _zipsr_adamw_block_step_device(
                p_ptr + elem_base,
                g_ptr + elem_base,
                m_q_ptr + byte_base,
                v_q_ptr + byte_base,
                m_scale_ptr + blk_id_64,
                v_scale_ptr + blk_id_64,
                kahan_ptr + elem_base,
                packed_tbl_ptr,
                sqrt_pair_u64_ptr,
                elem_base,
                byte_base,
                blk_id_64,
                lr_f,
                b1_f,
                one_m_b1,
                b2_f,
                one_m_b2,
                inv_bc1_f,
                bc1_f,
                inv_sbc2_f,
                eps_f,
                decay_f,
                eco_gain_f,
                eco_cap_f,
                inv_lr_f,
                nonzero_lr,
                IS_FIRST_STEP,
                seed_u64,
                c2_scalar,
                c3_scalar,
                offs_128,
                offs_64,
                dummy_mask,
                dummy_vf,
                p_ptr,
                m_scale_ptr,
                m_scale_ptr,
                n_blk_64,
                dummy_one,
                dummy_zero,
                p_ptr,
                kahan_ptr,
                dummy_zero,
                dummy_one,
                False,
                WEIGHT_MODE=WEIGHT_MODE,
                USE_CAUTIOUS=USE_CAUTIOUS,
                M_STOCHASTIC=M_STOCHASTIC,
                USE_L1_LUT=USE_L1_LUT,
                PHILOX_ROUNDS=PHILOX_ROUNDS,
                LUT_CACHE_MOD=LUT_CACHE_MOD,
                HAS_MASK=False,
                EPILOGUE=EPILOGUE,
                IS_FIRST_STATIC=IS_FIRST_STEP,
                CAPTURED_TENSORS=False,
                ALWAYS_RT_FIRST=False,
            )
            if EPILOGUE == 3:
                mon_sub_sum += m_sub
                mon_caut_sum += m_caut
                mon_flip_sum += m_flip
                mon_valid_sum += m_val

    if EPILOGUE == 3:
        if mon_valid_sum > 0.0:
            tl.atomic_add(monitor_row_ptr + 0, mon_sub_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 0, 1.0)
            tl.atomic_add(monitor_row_ptr + 1, mon_caut_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 1, 1.0)
            tl.atomic_add(monitor_row_ptr + 8, mon_flip_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 8, 1.0)


@_triton_jit
def zipsr_moe3d_shell_kernel(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    active_expert_mask_ptr,
    expert_steps_ptr,
    expert_id_map_ptr,
    lr_scale_ptr,
    expert_numel,
    blocks_per_expert,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    eco_ef_gain,
    eco_ef_cap,
    base_seed_u64,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    HAS_EXPERT_ID_MAP: tl.constexpr,
    HAS_LR_SCALE: tl.constexpr,
    SPARSE_PG_INDEXING: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
    lr_ptr=None,
    monitor_row_ptr=None,
    monitor_cnt_ptr=None,
    CAPTURED_TENSORS: tl.constexpr = False,
    EPILOGUE: tl.constexpr = 0,
):
    """2D-grid `(E, cdiv(B_e, BPP))` grouped-expert MoE3D/4D shell with `Lazy-Step`."""
    e_id = tl.program_id(axis=0).to(tl.int64)
    if HAS_ACTIVE_MASK:
        if tl.load(active_expert_mask_ptr + e_id) == 0:
            return

    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
        if not ((lr_sc_f > 0.0) & (lr_sc_f < flt_max_f)):
            return
    else:
        lr_sc_f = 1.0

    t_e_i64 = tl.load(expert_steps_ptr + e_id)
    if t_e_i64 <= 0:
        return
    t_e_f = t_e_i64.to(tl.float32)
    is_first_e = t_e_i64 == 1
    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    one_m_b1 = 1.0 - b1_f
    one_m_b2 = 1.0 - b2_f
    b1_pow = tl.where(b1_f > 0.0, tl.exp(t_e_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
    b2_pow = tl.where(b2_f > 0.0, tl.exp(t_e_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
    bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
    inv_bc1_f = 1.0 / bc1_f
    inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
    lr_val = tl.load(lr_ptr).to(tl.float32) if CAPTURED_TENSORS else lr.to(tl.float32)
    lr_f = lr_val * lr_sc_f
    if not ((lr_f == lr_f) & (tl.abs(lr_f) < flt_max_f) & (lr_f >= 0.0)):
        return
    nonzero_lr = (lr_f == lr_f) & (tl.abs(lr_f) < flt_max_f) & (lr_f != 0.0)
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)

    orig_e_id = tl.load(expert_id_map_ptr + e_id).to(tl.int64) if HAS_EXPERT_ID_MAP else e_id
    pg_e_id = orig_e_id if (SPARSE_PG_INDEXING and HAS_EXPERT_ID_MAP) else e_id
    expert_seed_u64 = base_seed_u64.to(tl.uint64) ^ (orig_e_id.to(tl.uint64) * 0x9E3779B97F4A7C15)
    step_u64 = t_e_i64.to(tl.uint64)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)

    e_numel = expert_numel.to(tl.int64)
    b_per_e = blocks_per_expert.to(tl.int64)
    p_e_ptr = p_ptr + pg_e_id * e_numel
    g_e_ptr = g_ptr + pg_e_id * e_numel
    mq_e_ptr = m_q_ptr + e_id * b_per_e * 64
    vq_e_ptr = v_q_ptr + e_id * b_per_e * 64
    ms_e_ptr = m_scale_ptr + e_id * b_per_e
    vs_e_ptr = v_scale_ptr + e_id * b_per_e
    k_e_ptr = kahan_ptr + e_id * e_numel

    blk0 = tl.program_id(axis=1).to(tl.int64) * BLOCKS_PER_PROGRAM
    offs_128 = tl.arange(0, 128)
    offs_64 = tl.arange(0, 64)
    dummy_zero = tl.full((), 0.0, dtype=tl.float32)
    dummy_one = tl.full((), 1.0, dtype=tl.float32)
    mon_sub_sum = 0.0
    mon_caut_sum = 0.0
    mon_flip_sum = 0.0
    mon_valid_sum = 0.0

    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0 + b_iter
        if blk_id_64 < b_per_e:
            elem_base = blk_id_64 * 128
            byte_base = blk_id_64 * 64
            idx_128 = elem_base + offs_128.to(tl.int64)
            mask_128 = idx_128 < e_numel
            valid_f = mask_128.to(tl.float32)
            _amax, m_sub, m_caut, m_flip, m_val = _zipsr_adamw_block_step_device(
                p_e_ptr + elem_base,
                g_e_ptr + elem_base,
                mq_e_ptr + byte_base,
                vq_e_ptr + byte_base,
                ms_e_ptr + blk_id_64,
                vs_e_ptr + blk_id_64,
                k_e_ptr + elem_base,
                packed_tbl_ptr,
                sqrt_pair_u64_ptr,
                elem_base,
                byte_base,
                blk_id_64,
                lr_f,
                b1_f,
                one_m_b1,
                b2_f,
                one_m_b2,
                inv_bc1_f,
                bc1_f,
                inv_sbc2_f,
                eps_f,
                decay_f,
                eco_gain_f,
                eco_cap_f,
                inv_lr_f,
                nonzero_lr,
                is_first_e,
                expert_seed_u64,
                c2_scalar,
                c3_scalar,
                offs_128,
                offs_64,
                mask_128,
                valid_f,
                p_e_ptr,
                ms_e_ptr,
                ms_e_ptr,
                e_numel,
                dummy_one,
                dummy_zero,
                p_e_ptr,
                k_e_ptr,
                dummy_zero,
                dummy_one,
                False,
                WEIGHT_MODE=WEIGHT_MODE,
                USE_CAUTIOUS=USE_CAUTIOUS,
                M_STOCHASTIC=M_STOCHASTIC,
                USE_L1_LUT=USE_L1_LUT,
                PHILOX_ROUNDS=PHILOX_ROUNDS,
                LUT_CACHE_MOD=LUT_CACHE_MOD,
                HAS_MASK=True,
                EPILOGUE=EPILOGUE,
                IS_FIRST_STATIC=False,
                CAPTURED_TENSORS=False,
                ALWAYS_RT_FIRST=True,
            )
            if EPILOGUE == 3:
                mon_sub_sum += m_sub
                mon_caut_sum += m_caut
                mon_flip_sum += m_flip
                mon_valid_sum += m_val

    if EPILOGUE == 3:
        if mon_valid_sum > 0.0:
            tl.atomic_add(monitor_row_ptr + 0, mon_sub_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 0, 1.0)
            tl.atomic_add(monitor_row_ptr + 1, mon_caut_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 1, 1.0)
            tl.atomic_add(monitor_row_ptr + 8, mon_flip_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 8, 1.0)


@_triton_jit
def zipsr_mxfp8_dual_shell_kernel(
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
    """2D `[32, 128]` dual rowwise & transposed colwise MXFP8 shell over the single device core."""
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
        step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)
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
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64)
    dummy_mask = offs_128 >= 0
    dummy_vf = tl.full([128], 1.0, dtype=tl.float32)
    dummy_zero = tl.full((), 0.0, dtype=tl.float32)
    dummy_one = tl.full((), 1.0, dtype=tl.float32)

    for ri in range(32):
        row = r0 + ri
        blk_id_64 = row * n_blk_per_row + pid_c
        elem_base = row * n_cols_64 + c0
        byte_base = blk_id_64 * 64
        _zipsr_adamw_block_step_device(
            p_ptr + elem_base,
            g_ptr + elem_base,
            m_q_ptr + byte_base,
            v_q_ptr + byte_base,
            m_scale_ptr + blk_id_64,
            v_scale_ptr + blk_id_64,
            kahan_ptr + elem_base,
            packed_tbl_ptr,
            sqrt_pair_u64_ptr,
            elem_base,
            byte_base,
            blk_id_64,
            lr_f,
            b1_f,
            one_m_b1,
            b2_f,
            one_m_b2,
            inv_bc1_f,
            bc1_f,
            inv_sbc2_f,
            eps_f,
            decay_f,
            eco_gain_f,
            eco_cap_f,
            inv_lr_f,
            nonzero_lr,
            is_first_rt,
            seed_u64,
            c2_scalar,
            c3_scalar,
            offs_128,
            offs_64,
            dummy_mask,
            dummy_vf,
            row_data_ptr,
            row_scale_ptr,
            m_scale_ptr,
            n_cols_64,
            dummy_one,
            dummy_zero,
            p_ptr,
            kahan_ptr,
            dummy_zero,
            dummy_one,
            False,
            WEIGHT_MODE=WEIGHT_MODE,
            USE_CAUTIOUS=USE_CAUTIOUS,
            M_STOCHASTIC=M_STOCHASTIC,
            USE_L1_LUT=USE_L1_LUT,
            PHILOX_ROUNDS=PHILOX_ROUNDS,
            LUT_CACHE_MOD=LUT_CACHE_MOD,
            HAS_MASK=False,
            EPILOGUE=1,
            FP8_SUBMODE=3,
            IS_FIRST_STATIC=IS_FIRST_STEP,
            CAPTURED_TENSORS=CAPTURED_STEP,
            ALWAYS_RT_FIRST=False,
        )

    tl.debug_barrier()
    tile_r = r0 + offs_32
    tile_c = c0 + offs_128
    w_tile = tl.load(p_ptr + tile_r[:, None] * n_cols_64 + tile_c[None, :]).to(tl.float32)
    w_t = tl.trans(w_tile)
    amax_c = tl.max(tl.abs(w_t), axis=1)
    e8m0_c, rcp_c = _f32_to_e8m0_rceil_triton(amax_c)
    q_c = tl.minimum(tl.maximum(w_t * rcp_c[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(col_data_ptr + tile_c[:, None] * n_rows_64 + tile_r[None, :], q_c)
    tl.store(col_scale_ptr + tile_c * (n_rows_64 // 32) + pid_r, e8m0_c)


_HAS_TRITON_OP = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")


def _wrap_launch(kernel_fn: Any) -> Any:
    return torch.library.wrap_triton(kernel_fn) if _HAS_TRITON_OP else kernel_fn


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
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    _wrap_launch(zipsr_single_shell_kernel)[grid](
        p, g, m_q, m_scale, v_q, v_scale, kahan, packed_tbl, sqrt_pair_u64,
        n_elements, lr, p, p, lr_scale_t, step_counter,
        beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay,
        eco_ef_gain, eco_ef_cap, base_seed,
        fp8_row_data_ptr=p, fp8_row_scale_ptr=m_scale, amax_out_ptr=m_scale, n_cols=1,
        tgt_ptr=p, tgt_kahan_ptr=kahan, tau=0.0, tau_ptr=m_scale,
        monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale,
        BLOCKS_PER_PROGRAM=blocks_per_program, IS_FIRST_STEP=is_first_step,
        WEIGHT_MODE=weight_mode, USE_CAUTIOUS=use_cautious, M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut, PHILOX_ROUNDS=philox_rounds, CAPTURED_TENSORS=False,
        HAS_LR_SCALE=has_lr_scale, LUT_CACHE_MOD=lut_cache_mod, EPILOGUE=EPILOGUE_NONE,
        **extra_kw,
    )  # fmt: skip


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
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    _wrap_launch(zipsr_single_shell_kernel)[grid](
        p, g, m_q, m_scale, v_q, v_scale, kahan, packed_tbl, sqrt_pair_u64,
        n_elements, 0.0, lr_t, step_t, lr_scale_t, 0,
        beta1, beta2, 1.0, 1.0, 1.0, eps, weight_decay,
        eco_ef_gain, eco_ef_cap, base_seed,
        fp8_row_data_ptr=p, fp8_row_scale_ptr=m_scale, amax_out_ptr=m_scale, n_cols=1,
        tgt_ptr=p, tgt_kahan_ptr=kahan, tau=0.0, tau_ptr=m_scale,
        monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale,
        BLOCKS_PER_PROGRAM=blocks_per_program, IS_FIRST_STEP=False,
        WEIGHT_MODE=weight_mode, USE_CAUTIOUS=use_cautious, M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut, PHILOX_ROUNDS=philox_rounds, CAPTURED_TENSORS=True,
        HAS_LR_PTR=True, HAS_LR_SCALE=has_lr_scale, LUT_CACHE_MOD=lut_cache_mod,
        EPILOGUE=EPILOGUE_NONE,
        **extra_kw,
    )  # fmt: skip


def _step_moe3d_captured_impl(
    p_2d: torch.Tensor,
    g_2d: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan_arg: torch.Tensor,
    active_mask: torch.Tensor,
    expert_steps: torch.Tensor,
    id_map_arg: torch.Tensor,
    lr_scale_t: torch.Tensor,
    lr_t: torch.Tensor,
    packed_tbl: torch.Tensor,
    sqrt_pair_u64: torch.Tensor,
    monitor_row: torch.Tensor,
    monitor_cnt: torch.Tensor,
    expert_numel: int,
    blocks_per_expert: int,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed_i64: int,
    blocks_per_program: int,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    use_l1_lut: bool,
    has_active_mask: bool,
    has_lr_scale: bool,
    has_monitor: bool,
    philox_rounds: int,
    lut_cache_mod: str,
    num_warps: int,
    num_stages: int,
    maxnreg: int = -1,
    waves_per_eu: int = -1,
) -> None:
    """Device-resident static-grid MoE3D launch compatible with `torch.compile` and CUDAGraph."""
    grid = (p_2d.shape[0], triton.cdiv(blocks_per_expert, blocks_per_program))
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    epilogue_id = EPILOGUE_MONITOR if has_monitor else EPILOGUE_NONE
    _wrap_launch(zipsr_moe3d_shell_kernel)[grid](
        p_2d, g_2d, m_q, m_scale, v_q, v_scale, kahan_arg,
        active_mask, expert_steps, id_map_arg, lr_scale_t,
        expert_numel, blocks_per_expert, 0.0,
        beta1, beta2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed_i64,
        packed_tbl, sqrt_pair_u64,
        BLOCKS_PER_PROGRAM=blocks_per_program, WEIGHT_MODE=weight_mode,
        USE_CAUTIOUS=use_cautious, M_STOCHASTIC=m_stochastic, USE_L1_LUT=use_l1_lut,
        HAS_ACTIVE_MASK=has_active_mask, HAS_EXPERT_ID_MAP=False, HAS_LR_SCALE=has_lr_scale,
        SPARSE_PG_INDEXING=False, PHILOX_ROUNDS=philox_rounds, LUT_CACHE_MOD=lut_cache_mod,
        lr_ptr=lr_t, monitor_row_ptr=monitor_row, monitor_cnt_ptr=monitor_cnt,
        CAPTURED_TENSORS=True, EPILOGUE=epilogue_id,
        **extra_kw,
    )  # fmt: skip


def _register_single_ops() -> str:
    if hasattr(getattr(torch.ops, "zipsr_adamw", None), "step_single"):
        return "triton_op" if (_HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE) else "custom_op"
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


def _register_moe3d_op() -> str:
    if hasattr(getattr(torch.ops, "zipsr_adamw", None), "step_moe3d_captured"):
        return "triton_op" if (_HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE) else "custom_op"
    mutates = (
        "p_2d",
        "m_q",
        "m_scale",
        "v_q",
        "v_scale",
        "kahan_arg",
        "monitor_row",
        "monitor_cnt",
    )
    if _HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE:
        try:
            torch.library.triton_op(
                "zipsr_adamw::step_moe3d_captured",
                _step_moe3d_captured_impl,
                mutates_args=mutates,
            )
            return "triton_op"
        except Exception:
            pass
    if _HAS_CUSTOM_OP:
        try:
            op_cap = torch.library.custom_op(
                "zipsr_adamw::step_moe3d_captured",
                _step_moe3d_captured_impl,
                mutates_args=mutates,
            )
            op_cap.register_fake(
                lambda p_2d, g_2d, m_q, m_scale, v_q, v_scale, kahan_arg, active_mask, expert_steps, id_map_arg, lr_scale_t, lr_t, packed_tbl, sqrt_pair_u64, monitor_row, monitor_cnt, expert_numel, blocks_per_expert, beta1, beta2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed_i64, blocks_per_program, weight_mode, use_cautious, m_stochastic, use_l1_lut, has_active_mask, has_lr_scale, has_monitor, philox_rounds, lut_cache_mod, num_warps, num_stages, maxnreg=-1, waves_per_eu=-1: (
                    None
                )
            )
            return "custom_op"
        except Exception:
            pass
    return "eager"


_TRITON_OP_MODE: str = _register_single_ops()
_MOE3D_CUSTOM_OP_MODE: str = _register_moe3d_op()

__all__ = [
    "_MOE3D_CUSTOM_OP_MODE",
    "_TRITON_OP_MODE",
    "_step_moe3d_captured_impl",
    "_step_single_captured_impl",
    "_step_single_impl",
    "check_epilogue_supported",
    "zipsr_moe3d_shell_kernel",
    "zipsr_multitensor_shell_kernel",
    "zipsr_mxfp8_dual_shell_kernel",
    "zipsr_single_shell_kernel",
]
