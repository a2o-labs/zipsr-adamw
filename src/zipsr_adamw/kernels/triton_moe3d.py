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
from typing import Any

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
from .triton_v3 import (
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    _bf16_half_ulp_f32,
    _dequant_dyn4_reg,
    _dequant_nf4_reg,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
    _triton_jit,
    build_zipsr_v3_l1_tables,
    resolve_backend_profile,
    tl,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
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
):
    """2D-grid `(E, cdiv(B_e, BPP))` coalesced-128 grouped-expert ZipSR kernel with `Lazy-Step`."""
    e_id = tl.program_id(axis=0).to(tl.int64)
    if HAS_ACTIVE_MASK:
        if tl.load(active_expert_mask_ptr + e_id) == 0:
            return

    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
        if not ((lr_sc_f > 0.0) & (lr_sc_f < 3.4028234663852886e38)):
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
    lr_f = lr.to(tl.float32) * lr_sc_f
    nonzero_lr = lr_f != 0.0
    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)
    flt_max_f: tl.constexpr = 3.4028234663852886e38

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
                    m_prev = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                    v_prev = tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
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
                k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32))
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
                    q_m = _quant_nf4_sr_l1_mul(m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD)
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


@torch.no_grad()
def step_moe3d_cpu_ref(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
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
) -> int:
    """Exact CPU reference matching `zipsr_adamw_4bit_moe3d_v3_kernel` (`0` drift on cold experts).

    Returns the number of experts updated in this step.
    """
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}")
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")

    if isinstance(lr_scale, torch.Tensor):
        sc_f = float(lr_scale.detach().reshape(()).tolist())
    elif lr_scale is not None:
        sc_f = float(lr_scale)
    else:
        sc_f = 1.0
    if not math.isfinite(sc_f) or sc_f <= 0.0:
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
                m_q[e_id].reshape(-1), m_scale[e_id], nf4_tbl, padded_numel, block_size=ADAMW4BIT_BLOCK_SIZE
            )
            v_prev = dequantize_table_block128(
                v_q[e_id].reshape(-1), v_scale[e_id], dyn4_tbl, padded_numel, block_size=ADAMW4BIT_BLOCK_SIZE
            )

        m_new = (float(beta1) * m_prev + (1.0 - float(beta1)) * g_pad) * valid_1d
        v_new = torch.clamp(float(beta2) * v_prev + (1.0 - float(beta2)) * (g_pad * g_pad), min=0.0) * valid_1d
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
            upd = (upd.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE) * cm * (v_cnt / act)).reshape(-1)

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
                k_prev = torch.nn.functional.pad(kahan_buf[e_id].to(dtype=torch.float32), (0, pad_len))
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
                fb = float(eco_ef_gain) * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * (1.0 / max(lr_f, 1e-8))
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


def launch_zipsr_moe3d_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float,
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
) -> None:
    """Dispatch grouped-expert MoE 3D/4D update to Triton v3 on accelerators or CPU reference."""
    if isinstance(state.get("step"), torch.Tensor) or isinstance(lr, torch.Tensor):
        raise ValueError(
            "capturable=True / Tensor lr is not supported on grouped 3D/4D MoE kernels yet; "
            "pass capturable=False (use lr_scale for lagged clipping / NaN fusing)."
        )
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}")
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")
    if num_experts == 0 or expert_numel == 0:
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
            lr=float(lr),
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
        )
        return

    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    prof = resolve_backend_profile(dev)
    bpp = int(blocks_per_program if blocks_per_program is not None else prof.blocks_per_program)
    eff_lut = bool(use_l1_lut and prof.use_l1_lut)
    lut_mod = prof.lut_cache_mod if eff_lut else ""
    packed_tbl, sqrt_pair_u64 = (
        build_zipsr_v3_l1_tables(dev)
        if eff_lut
        else (
            torch.empty(1, dtype=torch.float32, device=dev),
            torch.empty(1, dtype=torch.uint64, device=dev),
        )
    )
    n_slots = int(state["m_q"].shape[0]) if sparse_pg_indexing else num_experts
    if active_expert_mask is None:
        eff_mask = (
            detect_active_expert_mask(g_src)
            if (lazy_expert_step and not sparse_pg_indexing)
            else torch.ones(n_slots, dtype=torch.uint8, device=dev)
        )
    else:
        eff_mask = active_expert_mask.to(device=dev, dtype=torch.uint8).reshape(n_slots)

    has_lr_scale = lr_scale is not None
    if isinstance(lr_scale, torch.Tensor):
        lr_sc_t = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
    elif lr_scale is not None:
        lr_sc_t = torch.tensor(float(lr_scale), dtype=torch.float32, device=dev)
    else:
        lr_sc_t = torch.ones((), dtype=torch.float32, device=dev)

    expert_steps = state["expert_steps"]
    if has_lr_scale:
        sc_active = (torch.isfinite(lr_sc_t) & (lr_sc_t > 0.0)).to(dtype=torch.int64)
        expert_steps.add_(eff_mask.to(dtype=torch.int64) * sc_active)
    else:
        expert_steps.add_(eff_mask.to(dtype=torch.int64))
    kahan_buf = state.get("kahan_i8")
    kahan_arg = kahan_buf if kahan_buf is not None else p_2d
    has_id_map = expert_id_map is not None
    id_map_arg = (
        expert_id_map.to(device=dev, dtype=torch.int64).contiguous()
        if expert_id_map is not None
        else p_2d
    )

    lkwargs = triton_launch_kwargs(
        dev,
        num_warps=prof.num_warps if num_warps is None else num_warps,
        num_stages=prof.num_stages if num_stages is None else num_stages,
        maxnreg=maxnreg,
        waves_per_eu=prof.waves_per_eu if waves_per_eu is None else waves_per_eu,
        kernel_fn=zipsr_adamw_4bit_moe3d_v3_kernel,
    )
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
        BLOCKS_PER_PROGRAM=bpp,
        WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_stochastic),
        USE_L1_LUT=eff_lut,
        HAS_ACTIVE_MASK=bool((lazy_expert_step and not sparse_pg_indexing) or active_expert_mask is not None),
        HAS_EXPERT_ID_MAP=has_id_map,
        HAS_LR_SCALE=has_lr_scale,
        SPARSE_PG_INDEXING=bool(sparse_pg_indexing and has_id_map),
        PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=lut_mod,
        **lkwargs,
    )
    state["step"] = int(state.get("step", 0)) + 1


__all__ = [
    "DEFAULT_BLOCKS_PER_PROGRAM",
    "derive_expert_seed",
    "detect_active_expert_mask",
    "init_moe3d_expert_state",
    "launch_zipsr_moe3d_step",
    "moe_expert_state_geometry",
    "step_moe3d_cpu_ref",
    "view_moe_experts_2d",
    "zipsr_adamw_4bit_moe3d_v3_kernel",
]
