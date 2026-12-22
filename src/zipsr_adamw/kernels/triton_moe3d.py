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
"""3D/4D grouped-expert ZipSR-AdamW Triton kernel & exact CPU reference (`Lazy-Step`).

Supports:
  - 3D `[E, O, I]` (`transformers` `Qwen3Moe`/`DeepseekV3`/`Mixtral` unified experts)
  - 4D `[E, 2, F, D]` (`TorchTitan` `RoutedExperts` / `GroupedLinear`)
  - Strict per-expert block-128 scale isolation (`[E, blocks_per_expert, 64]` packed codes
    and `[E, blocks_per_expert]` FP32 scales) with tail masking when `expert_numel % 128 != 0`
  - 2D Triton grid `(E, cdiv(blocks_per_expert, BLOCKS_PER_PROGRAM))` with zero-drift
    `active_expert_mask[e] == 0` early-exit `Lazy-Step`, per-expert `expert_steps[E]` bias
    correction (`bc1_e`/`bc2_e`), and deterministic per-expert Philox RNG stream isolation.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, cast

import torch

from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DEFAULT_PHILOX_ROUNDS,
    DYN4_LEVELS_TUPLE,
    FP32_MAX,
    GUARDED_ABSMAX_EPS,
    NF4_LEVELS_TUPLE,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    dyn4_sr_prob_and_quant_nodiv,
    fp32_to_bf16_sr_u16,
    make_codebook_tensor,
    pack_kahan_i8_rtn,
    pack_uint4,
    philox4x32,
    quantize_nf4_rtn_codes,
    quantize_nf4_sr_codes,
)
from ..seed import to_signed_i64
from .backend import (
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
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

_EXPERT_SEED_MIX_U64: int = 0x9E3779B97F4A7C15


def view_moe_experts_2d(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Strict zero-copy view of a 3D `[E, O, I]` or 4D `[E, 2, F, D]` MoE tensor as `[E, expert_numel]`."""
    if tensor.ndim < 3:
        raise ValueError(
            f"Grouped MoE tensor must have ndim >= 3 (e.g. [E, O, I] or [E, 2, F, D]), got {tuple(tensor.shape)}"
        )
    num_experts = int(tensor.shape[0])
    expert_numel = int(tensor.numel() // max(1, num_experts))
    try:
        v = tensor.view(num_experts, expert_numel)
    except RuntimeError as exc:
        raise ValueError(
            f"MoE parameter with shape={tuple(tensor.shape)} and stride={tuple(tensor.stride())} "
            "is not viewable as a zero-copy 2D [E, expert_numel] tensor; make parameter contiguous "
            "before constructing ZipSRAdamW."
        ) from exc
    return v, num_experts, expert_numel


def moe_expert_state_geometry(shape: tuple[int, ...] | torch.Size) -> tuple[int, int, int]:
    """Return `(num_experts, expert_numel, blocks_per_expert)` for a 3D/4D MoE weight shape."""
    if len(shape) < 3:
        raise ValueError(f"Expected ndim >= 3 MoE shape, got {tuple(shape)}")
    num_experts = int(shape[0])
    expert_numel = 1
    for dim in shape[1:]:
        expert_numel *= int(dim)
    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    return num_experts, expert_numel, blocks_per_expert


def derive_expert_seed(base_seed_u64: int, expert_id: int) -> int:
    """Deterministic per-expert 64-bit Philox key matching the Triton kernel bit-for-bit."""
    mask = 0xFFFFFFFFFFFFFFFF
    return ((int(base_seed_u64) & mask) ^ ((int(expert_id) * _EXPERT_SEED_MIX_U64) & mask)) & mask


def detect_active_expert_mask(grad: torch.Tensor) -> torch.Tensor:
    """Zero-host-sync per-expert active mask `[E]` (`uint8`), catching non-zero, Inf, and NaN grads."""
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, _e, _ne = view_moe_experts_2d(g_src)
    if g_2d.shape[1] == 0:
        return torch.zeros(g_2d.shape[0], dtype=torch.uint8, device=grad.device)
    return ((g_2d != 0).any(dim=1) | torch.isnan(g_2d).any(dim=1)).to(dtype=torch.uint8)


def init_moe3d_expert_state(
    param: torch.Tensor,
    *,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Allocate per-expert block-128 isolated 4-bit state tensors for a 3D/4D MoE parameter."""
    num_experts, expert_numel, blocks_per_expert = moe_expert_state_geometry(param.shape)
    dev = param.device if device is None else device
    st: dict[str, Any] = {
        "m_q": torch.full(
            (num_experts, blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
            0x77,
            dtype=torch.uint8,
            device=dev,
        ),
        "m_scale": torch.full(
            (num_experts, blocks_per_expert),
            GUARDED_ABSMAX_EPS,
            dtype=torch.float32,
            device=dev,
        ),
        "v_q": torch.zeros(
            (num_experts, blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
            dtype=torch.uint8,
            device=dev,
        ),
        "v_scale": torch.full(
            (num_experts, blocks_per_expert),
            GUARDED_ABSMAX_EPS,
            dtype=torch.float32,
            device=dev,
        ),
        "expert_steps": torch.zeros(num_experts, dtype=torch.int64, device=dev),
        "step": 0,
    }
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and param.dtype == torch.bfloat16:
        st["kahan_i8"] = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
    return st


@_triton_jit
def zipsr_adamw_4bit_moe3d_v3_kernel(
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
    HAS_MONITOR: tl.constexpr = False,
):
    """2D-grid `(E, cdiv(B_e, BPP))` coalesced-128 grouped-expert ZipSR kernel with `Lazy-Step`."""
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
    if CAPTURED_TENSORS:
        lr_val = tl.load(lr_ptr).to(tl.float32)
    else:
        lr_val = lr.to(tl.float32)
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
    if HAS_MONITOR:
        mon_sub_ulp_sum = 0.0
        mon_caut_sum = 0.0
        mon_valid_sum = 0.0

    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0 + b_iter
        if blk_id_64 < b_per_e:
            elem_base = blk_id_64 * 128
            byte_base = blk_id_64 * 64
            p_blk = p_e_ptr + elem_base
            g_blk = g_e_ptr + elem_base
            mq_blk = mq_e_ptr + byte_base
            vq_blk = vq_e_ptr + byte_base
            idx_128 = elem_base + offs_128.to(tl.int64)
            mask_128 = idx_128 < e_numel
            valid_f = mask_128.to(tl.float32)

            w = tl.load(p_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32)
            g = tl.load(g_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32)

            if is_first_e:
                m_prev = tl.zeros([128], dtype=tl.float32)
                v_prev = tl.zeros([128], dtype=tl.float32)
            else:
                ms_prev = tl.load(ms_e_ptr + blk_id_64).to(tl.float32)
                vs_prev = tl.load(vs_e_ptr + blk_id_64).to(tl.float32)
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

            m_new = (b1_f * m_prev + one_m_b1 * g) * valid_f
            v_pos = tl.maximum(b2_f * v_prev + one_m_b2 * (g * g), 0.0) * valid_f
            sqrt_v_bc2 = tl.sqrt(v_pos) * inv_sbc2_f
            den = sqrt_v_bc2 + eps_f
            inv_den = 1.0 / den
            upd = (m_new * inv_bc1_f) * inv_den

            if USE_CAUTIOUS:
                cm = ((m_new * g) > 0.0).to(tl.float32) * valid_f
                act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
                valid_cnt = tl.maximum(tl.sum(valid_f, axis=0), 1.0)
                upd = upd * cm * (valid_cnt / act_c)
            if HAS_MONITOR:
                _mon_hu = _bf16_half_ulp_f32(w)
                _mon_sub = ((tl.abs(lr_f * upd) < _mon_hu).to(tl.float32)) * valid_f
                mon_sub_ulp_sum += tl.sum(_mon_sub, axis=0)
                if USE_CAUTIOUS:
                    mon_caut_sum += tl.sum(cm, axis=0)
                else:
                    mon_caut_sum += tl.sum(valid_f, axis=0)
                mon_valid_sum += tl.sum(valid_f, axis=0)

            c0_vec = (byte_base & 0xFFFFFFFF).to(tl.uint32) + offs_64.to(tl.uint32)
            c1_scalar = ((byte_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
            r0, r1, r2, r3 = _philox4x32_scalar_hi(
                expert_seed_u64, c0_vec, c1_scalar, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
            )
            u0 = r0.to(tl.uint32, bitcast=True)
            u1 = r1.to(tl.uint32, bitcast=True)
            u2 = r2.to(tl.uint32, bitcast=True)

            if WEIGHT_MODE == 0:  # FP32 master
                w_dec = w * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                tl.store(p_blk + offs_128, w_ideal.to(p_ptr.dtype.element_ty), mask=mask_128)
                m_store = m_new
            elif WEIGHT_MODE == 1:  # BF16 SR no-ECO
                w_dec = w * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
                w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
                tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty), mask=mask_128)
                m_store = m_new
            elif WEIGHT_MODE == 2:  # BF16 INT8 Kahan
                k_blk = k_e_ptr + elem_base
                k_prev_i8 = tl.load(k_blk + offs_128, mask=mask_128, other=0)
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
                tl.store(p_blk + offs_128, w_store.to(p_ptr.dtype.element_ty), mask=mask_128)
                tl.store(k_blk + offs_128, k_store, mask=mask_128)
                m_store = m_new
            else:  # WEIGHT_MODE == 3: BF16 RTN bounded ECO
                w_dec = w * decay_f
                w_ideal = tl.where(nonzero_lr, w_dec - lr_f * upd, w_dec)
                w_new = w_ideal.to(tl.bfloat16)
                tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty), mask=mask_128)
                fb_raw = eco_gain_f * (w_new.to(tl.float32) - w_ideal) * den * bc1_f * inv_lr_f
                fb = tl.where(nonzero_lr, fb_raw, 0.0)
                cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
                m_store = (m_new + tl.minimum(tl.maximum(fb, -cap), cap)) * valid_f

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

            # Force invalid tail lanes to NF4 zero code 7 (0x77 packed) and Dyn4 zero code 0 (0x00 packed).
            q_m = tl.where(mask_128, q_m, tl.full([128], 7, dtype=tl.uint8))
            q_v = tl.where(mask_128, q_v, tl.zeros([128], dtype=tl.uint8))
            qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
            qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
            tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
            tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
            tl.store(ms_e_ptr + blk_id_64, m_sc_new)
            tl.store(vs_e_ptr + blk_id_64, v_sc_new)

    if HAS_MONITOR:
        if mon_valid_sum > 0.0:
            tl.atomic_add(monitor_row_ptr + 0, mon_sub_ulp_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 0, 1.0)
            tl.atomic_add(monitor_row_ptr + 1, mon_caut_sum / mon_valid_sum)
            tl.atomic_add(monitor_cnt_ptr + 1, 1.0)


@torch.no_grad()
def _step_moe3d_cpu_ref_capturable(
    p_2d: torch.Tensor,
    g_src: torch.Tensor,
    g_2d: torch.Tensor,
    state: dict[str, Any],
    *,
    num_experts: int,
    expert_numel: int,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    lazy_expert_step: bool,
    active_expert_mask: torch.Tensor | None,
    lr_scale: torch.Tensor | float | None,
    philox_rounds: int,
) -> torch.Tensor:
    """Zero-`.item()` pure-tensor reference matching `CAPTURED_TENSORS=True` MoE3D semantics."""
    dev = p_2d.device
    if isinstance(lr, torch.Tensor):
        lr_t = lr.detach().to(device=dev, dtype=torch.float32).reshape(())
    else:
        lr_t = torch.tensor(float(lr), dtype=torch.float32, device=dev)
    if isinstance(lr_scale, torch.Tensor):
        lr_sc_t = lr_scale.detach().to(device=dev, dtype=torch.float32).reshape(())
    elif lr_scale is not None:
        lr_sc_t = torch.tensor(float(lr_scale), dtype=torch.float32, device=dev)
    else:
        lr_sc_t = torch.ones((), dtype=torch.float32, device=dev)

    flt_max_f = 3.4028234663852886e38
    sc_active = (lr_sc_t.abs() < flt_max_f) & (lr_sc_t > 0.0) & torch.isfinite(lr_t)
    safe_lr_sc = torch.where(sc_active, lr_sc_t, torch.zeros_like(lr_sc_t))
    lr_f = lr_t * safe_lr_sc
    decay_f = 1.0 - lr_f * float(weight_decay)
    nz_lr = torch.isfinite(lr_f) & (lr_f.abs() < flt_max_f) & (lr_f != 0.0)

    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    padded_numel = blocks_per_expert * ADAMW4BIT_BLOCK_SIZE
    pad_len = padded_numel - expert_numel

    m_q = state["m_q"]
    m_scale = state["m_scale"]
    v_q = state["v_q"]
    v_scale = state["v_scale"]
    expert_steps = state["expert_steps"]
    kahan_buf = state.get("kahan_i8")

    if active_expert_mask is None:
        eff_mask = (
            detect_active_expert_mask(g_src)
            if lazy_expert_step
            else torch.ones(num_experts, dtype=torch.uint8, device=dev)
        )
    else:
        eff_mask = active_expert_mask.to(device=dev, dtype=torch.uint8).reshape(num_experts)

    active_and_sc = (eff_mask > 0) & sc_active
    expert_steps.add_(active_and_sc.to(dtype=expert_steps.dtype))

    nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, dev)
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
    pair_offs = torch.arange(padded_numel // 2, device=dev, dtype=torch.int64)
    zeros_pad = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
    if pad_len > 0:
        valid_1d = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
        valid_1d[:expert_numel] = 1.0
    else:
        valid_1d = torch.ones(padded_numel, dtype=torch.float32, device=dev)
    valid_u8 = valid_1d.to(dtype=torch.uint8)
    valid_bool = valid_u8 > 0

    for e_id in range(num_experts):
        upd_e = active_and_sc[e_id]
        t_e_t = expert_steps[e_id]
        t_e_safe = torch.clamp(t_e_t, min=1)
        is_first_e = t_e_t <= 1
        bc1 = torch.clamp(1.0 - (float(beta1) ** t_e_safe.to(dtype=torch.float32)), min=1e-30)
        bc2 = torch.clamp(1.0 - (float(beta2) ** t_e_safe.to(dtype=torch.float32)), min=1e-30)
        inv_bc1 = 1.0 / bc1
        inv_sqrt_bc2 = torch.rsqrt(bc2)
        e_seed = to_signed_i64(derive_expert_seed(base_seed, e_id))

        w_raw = p_2d[e_id].to(dtype=torch.float32)
        g_raw = g_2d[e_id].to(dtype=torch.float32)
        w_pad = torch.nn.functional.pad(w_raw, (0, pad_len)) if pad_len > 0 else w_raw
        g_pad = torch.nn.functional.pad(g_raw, (0, pad_len)) if pad_len > 0 else g_raw

        m_dec = dequantize_table_block128(
            m_q[e_id].reshape(-1),
            m_scale[e_id],
            nf4_tbl,
            padded_numel,
            block_size=ADAMW4BIT_BLOCK_SIZE,
        )
        v_dec = dequantize_table_block128(
            v_q[e_id].reshape(-1),
            v_scale[e_id],
            dyn4_tbl,
            padded_numel,
            block_size=ADAMW4BIT_BLOCK_SIZE,
        )
        m_prev = torch.where(is_first_e, zeros_pad, m_dec)
        v_prev = torch.where(is_first_e, zeros_pad, v_dec)

        m_new = (float(beta1) * m_prev + (1.0 - float(beta1)) * g_pad) * valid_1d
        v_new = (
            torch.clamp(float(beta2) * v_prev + (1.0 - float(beta2)) * (g_pad * g_pad), min=0.0)
            * valid_1d
        )
        sqrt_v_bc2 = torch.sqrt(v_new) * inv_sqrt_bc2
        den = sqrt_v_bc2 + float(eps)
        inv_den = 1.0 / den
        upd = (m_new * inv_bc1) * inv_den

        if use_cautious:
            m_b = m_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            g_b = g_pad.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            v_b = valid_1d.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            cm = ((m_b * g_b) > 0.0).to(dtype=torch.float32) * v_b
            act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
            v_cnt = torch.clamp(v_b.sum(dim=1, keepdim=True), min=1.0)
            upd = (upd.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE) * cm * (v_cnt / act)).reshape(
                -1
            )

        r0, r1, r2, r3 = philox4x32(
            e_seed, pair_offs, step_counter=t_e_safe, n_rounds=philox_rounds
        )

        if weight_mode == WEIGHT_MODE_FP32_MASTER:
            w_dec = w_pad * decay_f
            w_ideal = torch.where(nz_lr, w_dec - lr_f * upd, w_dec)
            w_out = w_ideal[:expert_numel].to(dtype=p_2d.dtype)
            m_store = m_new
        elif weight_mode == WEIGHT_MODE_BF16_SR_NOECO:
            w_dec = w_pad * decay_f
            w_ideal = torch.where(nz_lr, w_dec - lr_f * upd, w_dec)
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
            w_out = fp32_to_bf16_sr_u16(w_ideal, r16)[:expert_numel].to(dtype=p_2d.dtype)
            m_store = m_new
        elif weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
            if kahan_buf is None:
                kahan_buf = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
                state["kahan_i8"] = kahan_buf
            k_prev = torch.nn.functional.pad(kahan_buf[e_id].to(dtype=torch.float32), (0, pad_len))
            w_eff = w_pad + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_pad)
            w_dec = w_eff * decay_f
            w_ideal = torch.where(nz_lr, w_dec - lr_f * upd, w_dec)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_bf16_f32 = w_bf16.to(dtype=torch.float32)
            k_new = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))
            skip_kahan = (lr_f == 0.0) & (decay_f == 1.0)
            do_kahan = upd_e & (~skip_kahan)
            kahan_buf[e_id].copy_(torch.where(do_kahan, k_new[:expert_numel], kahan_buf[e_id]))
            w_out = torch.where(skip_kahan, p_2d[e_id], w_bf16[:expert_numel].to(dtype=p_2d.dtype))
            m_store = m_new
        else:  # WEIGHT_MODE_BF16_RTN_ECO050
            w_dec = w_pad * decay_f
            w_ideal = torch.where(nz_lr, w_dec - lr_f * upd, w_dec)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_out = w_bf16[:expert_numel].to(dtype=p_2d.dtype)
            inv_lr = 1.0 / torch.clamp(lr_f, min=1e-8)
            fb_raw = (
                float(eco_ef_gain) * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr
            )
            fb = torch.where(nz_lr, fb_raw, torch.zeros_like(fb_raw))
            cap = torch.maximum(m_new.abs(), g_pad.abs()) * float(eco_ef_cap)
            m_store = (m_new + torch.clamp(fb, min=-cap, max=cap)) * valid_1d

        p_2d[e_id].copy_(torch.where(upd_e, w_out, p_2d[e_id]))

        m_2d = m_store.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        v_2d = v_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        m_sc_new = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
        v_sc_new = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
        inv_m_sc = (1.0 / m_sc_new).view(blocks_per_expert, 1)
        inv_v_sc = (1.0 / v_sc_new).view(blocks_per_expert, 1)
        scale_sqrt_bc2 = (torch.sqrt(v_sc_new) * inv_sqrt_bc2).view(blocks_per_expert, 1)
        inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)

        if m_stochastic:
            um = (
                torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1)
                .reshape(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
                .to(dtype=torch.float32)
                * 1.52587890625e-05
            )
            q_m = quantize_nf4_sr_codes(m_2d, inv_m_sc, um)
        else:
            q_m = quantize_nf4_rtn_codes(m_2d, inv_m_sc)

        uv = (
            torch.stack(((r1 >> 8) & 0xFFFFFF, (r2 >> 8) & 0xFFFFFF), dim=1)
            .reshape(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            .to(dtype=torch.float32)
            * 5.960464477539063e-08
        )
        q_v, _ = dyn4_sr_prob_and_quant_nodiv(
            v_2d,
            sqrt_v_bc2.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE),
            inv_den.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE),
            inv_v_sc,
            scale_sqrt_bc2,
            inv_scale_sqrt_bc2,
            float(eps),
            uv,
            v_sc=v_sc_new.view(blocks_per_expert, 1),
        )
        q_m = torch.where(valid_bool, q_m.reshape(-1), torch.full_like(valid_u8, 7))
        q_v = torch.where(valid_bool, q_v.reshape(-1), torch.zeros_like(valid_u8))
        m_q_new = pack_uint4(q_m).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2)
        v_q_new = pack_uint4(q_v).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2)
        m_q[e_id].copy_(torch.where(upd_e, m_q_new, m_q[e_id]))
        v_q[e_id].copy_(torch.where(upd_e, v_q_new, v_q[e_id]))
        m_scale[e_id].copy_(torch.where(upd_e, m_sc_new, m_scale[e_id]))
        v_scale[e_id].copy_(torch.where(upd_e, v_sc_new, v_scale[e_id]))

    step_cur = state.get("step")
    if isinstance(step_cur, torch.Tensor):
        step_cur.add_(1)
    else:
        state["step"] = torch.tensor(float(step_cur or 0) + 1.0, dtype=torch.float32, device=dev)
    return active_and_sc.sum()


@torch.no_grad()
def step_moe3d_cpu_ref(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    eco_ef_gain: float = 0.0,
    eco_ef_cap: float = 0.15,
    base_seed: int = 0,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    lazy_expert_step: bool = True,
    active_expert_mask: torch.Tensor | None = None,
    expert_id_map: torch.Tensor | None = None,
    lr_scale: torch.Tensor | float | None = None,
    sparse_pg_indexing: bool = False,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    capturable: bool = False,
) -> int | torch.Tensor:
    """Exact CPU reference matching `zipsr_adamw_4bit_moe3d_v3_kernel` (`0` drift on cold experts).

    When `capturable=True` (or `lr`/`state['step']` is a `torch.Tensor`), executes strictly via
    zero-`.item()` tensor ops and returns a 0-D `int64` updated-expert count tensor.
    """
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(
            f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}"
        )
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")

    use_capturable = bool(
        capturable or isinstance(lr, torch.Tensor) or isinstance(state.get("step"), torch.Tensor)
    )
    if use_capturable:
        if sparse_pg_indexing or expert_id_map is not None:
            raise ValueError(
                "capturable=True on MoE3D does not support sparse_pg_indexing=True or "
                "expert_id_map (host scatter/gather cannot execute inside CUDA Graph capture)."
            )
        return _step_moe3d_cpu_ref_capturable(
            p_2d,
            g_src,
            g_2d,
            state,
            num_experts=num_experts,
            expert_numel=expert_numel,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            eco_ef_gain=eco_ef_gain,
            eco_ef_cap=eco_ef_cap,
            base_seed=base_seed,
            weight_mode=weight_mode,
            use_cautious=use_cautious,
            m_stochastic=m_stochastic,
            lazy_expert_step=lazy_expert_step,
            active_expert_mask=active_expert_mask,
            lr_scale=lr_scale,
            philox_rounds=philox_rounds,
        )

    if isinstance(lr_scale, torch.Tensor):
        sc_f = float(cast(float, lr_scale.detach().reshape(()).tolist()))
    elif lr_scale is not None:
        sc_f = float(lr_scale)
    else:
        sc_f = 1.0
    if (
        not math.isfinite(sc_f)
        or sc_f <= 0.0
        or sc_f >= 3.4028234663852886e38
        or not math.isfinite(float(lr))
    ):
        state["step"] = int(state.get("step", 0)) + 1
        return 0

    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    padded_numel = blocks_per_expert * ADAMW4BIT_BLOCK_SIZE
    dev = param.device

    m_q = state["m_q"]
    m_scale = state["m_scale"]
    v_q = state["v_q"]
    v_scale = state["v_scale"]
    expert_steps = state["expert_steps"]
    kahan_buf = state.get("kahan_i8")
    n_slots = int(m_q.shape[0]) if sparse_pg_indexing else num_experts

    if active_expert_mask is None:
        eff_mask = (
            detect_active_expert_mask(g_src)
            if (lazy_expert_step and not sparse_pg_indexing)
            else torch.ones(n_slots, dtype=torch.uint8, device=dev)
        )
    else:
        eff_mask = active_expert_mask.to(device=dev, dtype=torch.uint8).reshape(n_slots)

    nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, dev)
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
    pad_len = padded_numel - expert_numel
    updated = 0
    lr_f = float(lr) * sc_f
    decay_f = 1.0 - lr_f * float(weight_decay)

    for e_id in range(n_slots):
        if int(eff_mask[e_id].item()) == 0:
            continue
        t_e = int(expert_steps[e_id].item()) + 1
        expert_steps[e_id] = t_e
        is_first_e = t_e == 1
        bc1 = max(1.0 - (float(beta1) ** t_e), 1e-30)
        bc2 = max(1.0 - (float(beta2) ** t_e), 1e-30)
        inv_bc1 = 1.0 / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        orig_e_id = int(expert_id_map[e_id].item()) if expert_id_map is not None else e_id
        pg_e_id = orig_e_id if (sparse_pg_indexing and expert_id_map is not None) else e_id
        e_seed = to_signed_i64(derive_expert_seed(base_seed, orig_e_id))

        w_raw = p_2d[pg_e_id].to(dtype=torch.float32)
        g_raw = g_2d[pg_e_id].to(dtype=torch.float32)
        if pad_len > 0:
            w_pad = torch.nn.functional.pad(w_raw, (0, pad_len))
            g_pad = torch.nn.functional.pad(g_raw, (0, pad_len))
            valid_1d = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
            valid_1d[:expert_numel] = 1.0
        else:
            w_pad = w_raw
            g_pad = g_raw
            valid_1d = torch.ones(padded_numel, dtype=torch.float32, device=dev)

        if is_first_e:
            m_prev = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
            v_prev = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
        else:
            m_prev = dequantize_table_block128(
                m_q[e_id].reshape(-1),
                m_scale[e_id],
                nf4_tbl,
                padded_numel,
                block_size=ADAMW4BIT_BLOCK_SIZE,
            )
            v_prev = dequantize_table_block128(
                v_q[e_id].reshape(-1),
                v_scale[e_id],
                dyn4_tbl,
                padded_numel,
                block_size=ADAMW4BIT_BLOCK_SIZE,
            )

        m_new = (float(beta1) * m_prev + (1.0 - float(beta1)) * g_pad) * valid_1d
        v_new = (
            torch.clamp(float(beta2) * v_prev + (1.0 - float(beta2)) * (g_pad * g_pad), min=0.0)
            * valid_1d
        )
        sqrt_v_bc2 = torch.sqrt(v_new) * inv_sqrt_bc2
        den = sqrt_v_bc2 + float(eps)
        inv_den = 1.0 / den
        upd = (m_new * inv_bc1) * inv_den

        if use_cautious:
            m_b = m_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            g_b = g_pad.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            v_b = valid_1d.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            cm = ((m_b * g_b) > 0.0).to(dtype=torch.float32) * v_b
            act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
            v_cnt = torch.clamp(v_b.sum(dim=1, keepdim=True), min=1.0)
            upd = (upd.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE) * cm * (v_cnt / act)).reshape(
                -1
            )

        pair_offs = torch.arange(padded_numel // 2, device=dev, dtype=torch.int64)
        r0, r1, r2, r3 = philox4x32(e_seed, pair_offs, step_counter=t_e, n_rounds=philox_rounds)

        if weight_mode == WEIGHT_MODE_FP32_MASTER:
            w_ideal = (w_pad * decay_f - lr_f * upd) if lr_f != 0.0 else (w_pad * decay_f)
            w_out = w_ideal[:expert_numel].to(dtype=p_2d.dtype)
            m_store = m_new
        elif weight_mode == WEIGHT_MODE_BF16_SR_NOECO:
            w_ideal = (w_pad * decay_f - lr_f * upd) if lr_f != 0.0 else (w_pad * decay_f)
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
            w_out = fp32_to_bf16_sr_u16(w_ideal, r16)[:expert_numel].to(dtype=p_2d.dtype)
            m_store = m_new
        elif weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
            if kahan_buf is None:
                kahan_buf = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
                state["kahan_i8"] = kahan_buf
            if lr_f == 0.0 and float(weight_decay) == 0.0:
                w_out = p_2d[e_id].clone()
            else:
                k_prev = torch.nn.functional.pad(
                    kahan_buf[e_id].to(dtype=torch.float32), (0, pad_len)
                )
                w_eff = w_pad + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_pad)
                w_ideal = (w_eff * decay_f - lr_f * upd) if lr_f != 0.0 else (w_eff * decay_f)
                w_bf16 = w_ideal.to(dtype=torch.bfloat16)
                w_bf16_f32 = w_bf16.to(dtype=torch.float32)
                k_new = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))
                kahan_buf[e_id].copy_(k_new[:expert_numel])
                w_out = w_bf16[:expert_numel].to(dtype=p_2d.dtype)
            m_store = m_new
        else:  # WEIGHT_MODE_BF16_RTN_ECO050
            w_ideal = (w_pad * decay_f - lr_f * upd) if lr_f != 0.0 else (w_pad * decay_f)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_out = w_bf16[:expert_numel].to(dtype=p_2d.dtype)
            if lr_f != 0.0:
                fb = (
                    float(eco_ef_gain)
                    * (w_bf16.to(dtype=torch.float32) - w_ideal)
                    * den
                    * bc1
                    * (1.0 / max(lr_f, 1e-8))
                )
                cap = torch.maximum(m_new.abs(), g_pad.abs()) * float(eco_ef_cap)
                m_store = (m_new + torch.clamp(fb, min=-cap, max=cap)) * valid_1d
            else:
                m_store = m_new

        p_2d[pg_e_id].copy_(w_out)

        m_2d = m_store.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        v_2d = v_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        m_sc_new = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
        v_sc_new = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
        inv_m_sc = (1.0 / m_sc_new).view(blocks_per_expert, 1)
        inv_v_sc = (1.0 / v_sc_new).view(blocks_per_expert, 1)
        scale_sqrt_bc2 = (torch.sqrt(v_sc_new) * inv_sqrt_bc2).view(blocks_per_expert, 1)
        inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)

        if m_stochastic:
            um = (
                torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1)
                .reshape(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
                .to(dtype=torch.float32)
                * 1.52587890625e-05
            )
            q_m = quantize_nf4_sr_codes(m_2d, inv_m_sc, um)
        else:
            q_m = quantize_nf4_rtn_codes(m_2d, inv_m_sc)

        uv = (
            torch.stack(((r1 >> 8) & 0xFFFFFF, (r2 >> 8) & 0xFFFFFF), dim=1)
            .reshape(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
            .to(dtype=torch.float32)
            * 5.960464477539063e-08
        )
        q_v, _ = dyn4_sr_prob_and_quant_nodiv(
            v_2d,
            sqrt_v_bc2.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE),
            inv_den.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE),
            inv_v_sc,
            scale_sqrt_bc2,
            inv_scale_sqrt_bc2,
            float(eps),
            uv,
            v_sc=v_sc_new.view(blocks_per_expert, 1),
        )
        valid_u8 = valid_1d.to(dtype=torch.uint8)
        q_m = torch.where(valid_u8 > 0, q_m.reshape(-1), torch.full_like(valid_u8, 7))
        q_v = torch.where(valid_u8 > 0, q_v.reshape(-1), torch.zeros_like(valid_u8))
        m_q[e_id].copy_(pack_uint4(q_m).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2))
        v_q[e_id].copy_(pack_uint4(q_v).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2))
        m_scale[e_id].copy_(m_sc_new)
        v_scale[e_id].copy_(v_sc_new)
        updated += 1

    state["step"] = int(state.get("step", 0)) + 1
    return updated


_WARNED_MOE3D_CPU_FALLBACK: bool = False
_MOE3D_DUMMY_CACHE: dict[tuple[str, int | None], dict[str, torch.Tensor]] = {}
_MOE3D_LR_SCALAR_CACHE: dict[tuple[str, int | None, float], torch.Tensor] = {}
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")
_HAS_TRITON_OP = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")


def _get_moe3d_dummy_tensors(device: torch.device) -> dict[str, torch.Tensor]:
    """Return cached per-device dummy tensors so captured launches perform zero allocations."""
    key = (device.type, device.index)
    cached = _MOE3D_DUMMY_CACHE.get(key)
    if cached is not None:
        return cached
    cached = {
        "lr_scale_one": torch.ones((), dtype=torch.float32, device=device),
        "one_f32": torch.ones((), dtype=torch.float32, device=device),
        "one_i64": torch.ones((), dtype=torch.int64, device=device),
        "dummy_f32": torch.empty((1,), dtype=torch.float32, device=device),
        "dummy_u64": torch.empty((1,), dtype=torch.uint64, device=device),
        "dummy_i64": torch.empty((1,), dtype=torch.int64, device=device),
        "dummy_u8": torch.ones((1,), dtype=torch.uint8, device=device),
        "dummy_i8": torch.empty((1,), dtype=torch.int8, device=device),
    }
    _MOE3D_DUMMY_CACHE[key] = cached
    return cached


def _get_moe3d_lr_tensor(device: torch.device, lr: float | torch.Tensor) -> torch.Tensor:
    """Return a 0-D FP32 device tensor for `lr` without allocating on repeated captured calls."""
    if isinstance(lr, torch.Tensor):
        if lr.device == device and lr.dtype is torch.float32 and lr.ndim == 0:
            return lr
        return lr.to(device=device, dtype=torch.float32).reshape(())
    lr_f = float(lr)
    key = (device.type, device.index, lr_f)
    cached = _MOE3D_LR_SCALAR_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_MOE3D_LR_SCALAR_CACHE) >= 64:
        _MOE3D_LR_SCALAR_CACHE.pop(next(iter(_MOE3D_LR_SCALAR_CACHE)))
    t = torch.full((), lr_f, dtype=torch.float32, device=device)
    _MOE3D_LR_SCALAR_CACHE[key] = t
    return t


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
    e_max = p_2d.shape[0]
    grid = (e_max, triton.cdiv(blocks_per_expert, blocks_per_program))
    launch_fn = (
        torch.library.wrap_triton(zipsr_adamw_4bit_moe3d_v3_kernel)
        if _HAS_TRITON_OP
        else zipsr_adamw_4bit_moe3d_v3_kernel
    )
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    launch_fn[grid](
        p_2d,
        g_2d,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan_arg,
        active_mask,
        expert_steps,
        id_map_arg,
        lr_scale_t,
        expert_numel,
        blocks_per_expert,
        0.0,
        beta1,
        beta2,
        eps,
        weight_decay,
        eco_ef_gain,
        eco_ef_cap,
        base_seed_i64,
        packed_tbl,
        sqrt_pair_u64,
        lr_ptr=lr_t,
        monitor_row_ptr=monitor_row,
        monitor_cnt_ptr=monitor_cnt,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        WEIGHT_MODE=weight_mode,
        USE_CAUTIOUS=use_cautious,
        M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut,
        HAS_ACTIVE_MASK=has_active_mask,
        HAS_EXPERT_ID_MAP=False,
        HAS_LR_SCALE=has_lr_scale,
        SPARSE_PG_INDEXING=False,
        PHILOX_ROUNDS=philox_rounds,
        LUT_CACHE_MOD=lut_cache_mod,
        CAPTURED_TENSORS=True,
        HAS_MONITOR=has_monitor,
        **extra_kw,
    )


def _register_moe3d_op() -> str:
    if not _HAS_CUSTOM_OP:
        return "eager"
    if hasattr(getattr(torch.ops, "zipsr_adamw", None), "step_moe3d_captured"):
        return "custom_op"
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
        return "eager"


_MOE3D_CUSTOM_OP_MODE: str = _register_moe3d_op()


def launch_zipsr_moe3d_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    eco_ef_gain: float = 0.0,
    eco_ef_cap: float = 0.15,
    base_seed: int = 0,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    lazy_expert_step: bool = True,
    active_expert_mask: torch.Tensor | None = None,
    expert_id_map: torch.Tensor | None = None,
    lr_scale: torch.Tensor | float | None = None,
    sparse_pg_indexing: bool = False,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    blocks_per_program: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    use_triton: bool = True,
    capturable: bool = False,
    monitor_row: torch.Tensor | None = None,
    monitor_cnt: torch.Tensor | None = None,
) -> None:
    """Dispatch grouped-expert MoE 3D/4D update to Triton v3 on accelerators or CPU reference."""
    use_captured = bool(
        capturable or isinstance(state.get("step"), torch.Tensor) or isinstance(lr, torch.Tensor)
    )
    if use_captured and (sparse_pg_indexing or expert_id_map is not None):
        raise ValueError(
            "capturable=True / Tensor lr on grouped 3D/4D MoE kernels does not support "
            "sparse_pg_indexing=True or expert_id_map (host scatter/gather cannot execute "
            "inside CUDA Graph capture)."
        )
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(
            f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}"
        )
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")
    if num_experts == 0 or expert_numel == 0:
        if isinstance(state.get("step"), torch.Tensor):
            state["step"].add_(1)
        elif use_captured:
            state["step"] = torch.tensor(
                float(state.get("step", 0)) + 1.0, dtype=torch.float32, device=param.device
            )
        else:
            state["step"] = int(state.get("step", 0)) + 1
        return

    dev = param.device
    can_triton = (
        use_triton
        and TRITON_ZIPSR_AVAILABLE
        and dev.type in ("cuda", "xpu")
        and p_2d.is_contiguous()
        and g_2d.is_contiguous()
        and validate_triton_kernel_dtypes(p_2d, g_2d, strict=False)
    )
    if not can_triton:
        global _WARNED_MOE3D_CPU_FALLBACK
        if use_triton and dev.type in ("cuda", "xpu") and not _WARNED_MOE3D_CPU_FALLBACK:
            _WARNED_MOE3D_CPU_FALLBACK = True
            warnings.warn(
                f"launch_zipsr_moe3d_step falling back to step_moe3d_cpu_ref on device={dev} "
                f"(dtype={p_2d.dtype}, p_contig={p_2d.is_contiguous()}, "
                f"g_contig={g_2d.is_contiguous()}, triton_avail={TRITON_ZIPSR_AVAILABLE}).",
                UserWarning,
                stacklevel=2,
            )
        step_moe3d_cpu_ref(
            param,
            g_src,
            state,
            lr=lr if use_captured else float(lr),
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            eco_ef_gain=eco_ef_gain,
            eco_ef_cap=eco_ef_cap,
            base_seed=base_seed,
            weight_mode=weight_mode,
            use_cautious=use_cautious,
            m_stochastic=m_stochastic,
            lazy_expert_step=lazy_expert_step,
            active_expert_mask=active_expert_mask,
            expert_id_map=expert_id_map,
            lr_scale=lr_scale,
            sparse_pg_indexing=sparse_pg_indexing,
            philox_rounds=philox_rounds,
            capturable=use_captured,
        )
        return

    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    prof = resolve_backend_profile(dev)
    bpp = int(blocks_per_program if blocks_per_program is not None else prof.blocks_per_program)
    eff_lut = bool(use_l1_lut and prof.use_l1_lut)
    lut_mod = prof.lut_cache_mod if eff_lut else ""
    dummies = _get_moe3d_dummy_tensors(dev)
    packed_tbl, sqrt_pair_u64 = (
        build_zipsr_v3_l1_tables(dev) if eff_lut else (dummies["dummy_f32"], dummies["dummy_u64"])
    )
    n_slots = (
        num_experts
        if use_captured
        else (int(state["m_q"].shape[0]) if sparse_pg_indexing else num_experts)
    )
    if active_expert_mask is None:
        eff_mask = (
            detect_active_expert_mask(g_src)
            if (lazy_expert_step and not sparse_pg_indexing)
            else torch.ones(n_slots, dtype=torch.uint8, device=dev)
        )
    else:
        eff_mask = active_expert_mask.to(device=dev, dtype=torch.uint8).reshape(n_slots)

    has_lr_scale = (lr_scale is not None) or use_captured
    if isinstance(lr_scale, torch.Tensor):
        lr_sc_t = (
            lr_scale
            if (lr_scale.device == dev and lr_scale.dtype is torch.float32 and lr_scale.ndim == 0)
            else lr_scale.to(device=dev, dtype=torch.float32).reshape(())
        )
    elif lr_scale is not None:
        lr_sc_t = torch.tensor(float(lr_scale), dtype=torch.float32, device=dev)
    else:
        lr_sc_t = dummies["lr_scale_one"]

    lr_t = _get_moe3d_lr_tensor(dev, lr) if use_captured else None
    expert_steps = state["expert_steps"]
    flt_max_f = 3.4028234663852886e38
    if has_lr_scale:
        sc_active = ((lr_sc_t.abs() < flt_max_f) & (lr_sc_t > 0.0)).to(dtype=torch.int64)
        if lr_t is not None:
            sc_active = sc_active * torch.isfinite(lr_t).to(dtype=torch.int64)
        elif not math.isfinite(float(lr)):
            sc_active = sc_active * 0
        expert_steps.add_(eff_mask.to(dtype=torch.int64) * sc_active)
    elif math.isfinite(float(lr)):
        expert_steps.add_(eff_mask.to(dtype=torch.int64))
    kahan_buf = state.get("kahan_i8")
    if kahan_buf is None and int(weight_mode) == WEIGHT_MODE_BF16_INT8_KAHAN:
        kahan_buf = torch.zeros_like(p_2d, dtype=torch.int8)
        state["kahan_i8"] = kahan_buf
    kahan_arg = (
        kahan_buf if kahan_buf is not None else dummies["dummy_i8"] if use_captured else p_2d
    )
    has_id_map = expert_id_map is not None
    id_map_arg = (
        expert_id_map.to(device=dev, dtype=torch.int64).contiguous()
        if expert_id_map is not None
        else (dummies["dummy_i64"] if use_captured else p_2d)
    )
    if monitor_row is not None and monitor_cnt is not None:
        has_monitor = True
        mon_row_arg = monitor_row
        mon_cnt_arg = monitor_cnt
    else:
        has_monitor = False
        mon_row_arg = dummies["dummy_f32"]
        mon_cnt_arg = dummies["dummy_f32"]

    lkwargs = triton_launch_kwargs(
        dev,
        num_warps=prof.num_warps if num_warps is None else num_warps,
        num_stages=prof.num_stages if num_stages is None else num_stages,
        maxnreg=maxnreg,
        waves_per_eu=prof.waves_per_eu if waves_per_eu is None else waves_per_eu,
        kernel_fn=zipsr_adamw_4bit_moe3d_v3_kernel,
    )
    if use_captured:
        assert lr_t is not None
        eff_maxnreg = int(lkwargs["maxnreg"]) if "maxnreg" in lkwargs else -1
        eff_wpe = int(lkwargs["waves_per_eu"]) if "waves_per_eu" in lkwargs else -1
        cap_fn = (
            torch.ops.zipsr_adamw.step_moe3d_captured
            if _MOE3D_CUSTOM_OP_MODE == "custom_op"
            else _step_moe3d_captured_impl
        )
        cap_fn(
            p_2d,
            g_2d,
            state["m_q"],
            state["m_scale"],
            state["v_q"],
            state["v_scale"],
            kahan_arg,
            eff_mask,
            expert_steps,
            id_map_arg,
            lr_sc_t,
            lr_t,
            packed_tbl,
            sqrt_pair_u64,
            mon_row_arg,
            mon_cnt_arg,
            int(expert_numel),
            int(blocks_per_expert),
            float(beta1),
            float(beta2),
            float(eps),
            float(weight_decay),
            float(eco_ef_gain),
            float(eco_ef_cap),
            int(to_signed_i64(base_seed)),
            int(bpp),
            int(weight_mode),
            bool(use_cautious),
            bool(m_stochastic),
            eff_lut,
            bool(lazy_expert_step or active_expert_mask is not None),
            True,
            has_monitor,
            int(philox_rounds),
            lut_mod,
            int(lkwargs["num_warps"]),
            int(lkwargs["num_stages"]),
            eff_maxnreg,
            eff_wpe,
        )
        step_cur = state.get("step")
        if isinstance(step_cur, torch.Tensor):
            step_cur.add_(1)
        else:
            state["step"] = torch.tensor(
                float(step_cur or 0) + 1.0, dtype=torch.float32, device=dev
            )
        return

    grid = (n_slots, triton.cdiv(blocks_per_expert, bpp))
    zipsr_adamw_4bit_moe3d_v3_kernel[grid](
        p_2d,
        g_2d,
        state["m_q"],
        state["m_scale"],
        state["v_q"],
        state["v_scale"],
        kahan_arg,
        eff_mask,
        expert_steps,
        id_map_arg,
        lr_sc_t,
        expert_numel,
        blocks_per_expert,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        float(eco_ef_gain),
        float(eco_ef_cap),
        int(to_signed_i64(base_seed)),
        packed_tbl,
        sqrt_pair_u64,
        lr_ptr=dummies["lr_scale_one"],
        monitor_row_ptr=mon_row_arg,
        monitor_cnt_ptr=mon_cnt_arg,
        BLOCKS_PER_PROGRAM=bpp,
        WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_stochastic),
        USE_L1_LUT=eff_lut,
        HAS_ACTIVE_MASK=bool(
            (lazy_expert_step and not sparse_pg_indexing) or active_expert_mask is not None
        ),
        HAS_EXPERT_ID_MAP=has_id_map,
        HAS_LR_SCALE=has_lr_scale,
        SPARSE_PG_INDEXING=bool(sparse_pg_indexing and has_id_map),
        PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=lut_mod,
        CAPTURED_TENSORS=False,
        HAS_MONITOR=has_monitor,
        **lkwargs,
    )
    state["step"] = int(state.get("step", 0)) + 1


__all__ = [
    "DEFAULT_BLOCKS_PER_PROGRAM",
    "_MOE3D_CUSTOM_OP_MODE",
    "_step_moe3d_captured_impl",
    "derive_expert_seed",
    "detect_active_expert_mask",
    "init_moe3d_expert_state",
    "launch_zipsr_moe3d_step",
    "moe_expert_state_geometry",
    "step_moe3d_cpu_ref",
    "view_moe_experts_2d",
    "zipsr_adamw_4bit_moe3d_v3_kernel",
]
