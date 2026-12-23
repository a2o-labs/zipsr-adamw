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
"""Single canonical Triton `@triton.jit` block-128 ZipSR-AdamW device core (`R1`).

Every addressing shell (`Single`, `MultiTensor`, `MoE3D`, and `MXFP8Dual`) invokes
`_zipsr_adamw_block_step_device` with compile-time `EPILOGUE: tl.constexpr`:
  - `EPILOGUE_NONE = 0`
  - `EPILOGUE_FP8_MXFP8 = 1`
  - `EPILOGUE_TARGET_EMA = 2`
  - `EPILOGUE_MONITOR = 3`
  - `EPILOGUE_DIRTY_XOR_DELTA = 4` (reserved; launchers raise `NotImplementedError`)
"""

from __future__ import annotations

from ...kernels.backend import _triton_jit, tl
from ...kernels.philox_sr import (
    _bf16_half_ulp_f32,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
)
from ...kernels.quant_device import (
    _dequant_dyn4_reg,
    _dequant_dynsigned_reg,
    _dequant_nf4_reg,
    _quant_dynsigned_rtn_reg_mul,
    _quant_dynsigned_sr_l1_mul,
    _quant_dynsigned_sr_reg_mul,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
)

EPILOGUE_NONE: int = 0
EPILOGUE_FP8_MXFP8: int = 1
EPILOGUE_TARGET_EMA: int = 2
EPILOGUE_MONITOR: int = 3
EPILOGUE_DIRTY_XOR_DELTA: int = 4  # Reserved experimental slot (NotImplementedError in launchers).

FP8_SUBMODE_MXFP8_ROWWISE: int = 0
FP8_SUBMODE_FP8_ROWWISE: int = 1
FP8_SUBMODE_FP8_TENSORWISE: int = 2
FP8_SUBMODE_MXFP8_DUAL_ROW: int = 3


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
def _pack_kahan_i8_sr_triton(res_f32, half_ulp, r16_u32):
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, (res_f32 / safe_hu) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    u_f = r16_u32.to(tl.float32) * 1.52587890625e-05
    q_fl = tl.floor(q_raw)
    q_sr = tl.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl)
    return tl.minimum(tl.maximum(q_sr, -127.0), 127.0).to(tl.int8)


@_triton_jit
def _emit_target_ema_block(
    tgt_blk,
    tk_blk,
    offs_128,
    w_post_f32,
    r16_tgt,
    tau_f,
    one_m_tau_f,
    TARGET_MODE: tl.constexpr,
):
    t_prev = tl.load(tgt_blk + offs_128).to(tl.float32)
    if TARGET_MODE == 1:
        tk_prev = tl.load(tk_blk + offs_128).to(tl.float32)
        t_eff = t_prev + (tk_prev * 0.007874015718698502) * _bf16_half_ulp_f32(t_prev)
        t_ideal = tau_f * t_eff + one_m_tau_f * w_post_f32
        t_new = t_ideal.to(tl.bfloat16)
        t_new_f32 = t_new.to(tl.float32)
        tk_new = _pack_kahan_i8_sr_triton(
            t_ideal - t_new_f32, _bf16_half_ulp_f32(t_new_f32), r16_tgt
        )
        tl.store(tgt_blk + offs_128, t_new.to(tgt_blk.dtype.element_ty))
        tl.store(tk_blk + offs_128, tk_new)
    else:
        t_ideal = tau_f * t_prev + one_m_tau_f * w_post_f32
        t_new = _fp32_to_bf16_sr_u16_triton(t_ideal, r16_tgt)
        tl.store(tgt_blk + offs_128, t_new.to(tgt_blk.dtype.element_ty))


@_triton_jit
def _zipsr_adamw_block_step_device(
    p_blk, g_blk, mq_blk, vq_blk, ms_elem_ptr, vs_elem_ptr, k_blk, packed_tbl_ptr,
    sqrt_pair_u64_ptr, elem_base, byte_base, blk_id_64, eff_lr_f, b1_f, one_m_b1, b2_f,
    one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f,
    nonzero_lr, is_first_rt, seed_u64, c2_scalar, c3_scalar, offs_128, offs_64, mask_128,
    valid_f, fp8_row_data_ptr, fp8_row_scale_ptr, amax_out_ptr, n_cols_64, t_mul, cta_amax_in,
    tgt_blk, tk_blk, tau_f, one_m_tau_f, valid_tau, WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr, M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr, LUT_CACHE_MOD: tl.constexpr, HAS_MASK: tl.constexpr = False,
    EPILOGUE: tl.constexpr = 0, FP8_SUBMODE: tl.constexpr = 0, SCALE_IS_INV: tl.constexpr = False,
    HAS_AMAX_OUT: tl.constexpr = False, TARGET_MODE: tl.constexpr = 0,
    IS_FIRST_STATIC: tl.constexpr = False, CAPTURED_TENSORS: tl.constexpr = False,
    ALWAYS_RT_FIRST: tl.constexpr = False, M_CODEBOOK: tl.constexpr = 0,
    delta_idx_ptr=None, delta_val_ptr=None, delta_cursor_ptr=None, delta_ovf_ptr=None,
    delta_max_entries=0, DELTA_MODE: tl.constexpr = 0,
):  # fmt: skip
    """Single canonical block-128 ZipSR-AdamW step core with composable `tl.constexpr EPILOGUE`.

    Returns `(cta_amax_out, mon_sub_ulp_add, mon_caut_add, mon_flip_add, mon_valid_add)`.
    """
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    tgt_seed_xor: tl.constexpr = 0x517CC1B727220A95
    tl.static_assert(not (EPILOGUE == 4 and WEIGHT_MODE == 0), "EPILOGUE=4 forbids FP32_MASTER")

    if HAS_MASK:
        w = tl.load(p_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32)
        g = tl.load(g_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32)
    else:
        w = tl.load(p_blk + offs_128).to(tl.float32)
        g = tl.load(g_blk + offs_128).to(tl.float32)

    if CAPTURED_TENSORS or ALWAYS_RT_FIRST:
        if ALWAYS_RT_FIRST:
            if is_first_rt:
                m_prev = tl.zeros([128], dtype=tl.float32)
                v_prev = tl.zeros([128], dtype=tl.float32)
            else:
                ms_prev = tl.load(ms_elem_ptr).to(tl.float32)
                vs_prev = tl.load(vs_elem_ptr).to(tl.float32)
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
                    if M_CODEBOOK == 1:
                        m_prev = _dequant_dynsigned_reg(mc_128) * ms_prev
                    else:
                        m_prev = _dequant_nf4_reg(mc_128) * ms_prev
                    v_prev = _dequant_dyn4_reg(vc_128) * vs_prev
        else:
            ms_prev = tl.load(ms_elem_ptr).to(tl.float32)
            vs_prev = tl.load(vs_elem_ptr).to(tl.float32)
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
                m_dec = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                v_dec = (
                    tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
                )
            else:
                if M_CODEBOOK == 1:
                    m_dec = _dequant_dynsigned_reg(mc_128) * ms_prev
                else:
                    m_dec = _dequant_nf4_reg(mc_128) * ms_prev
                v_dec = _dequant_dyn4_reg(vc_128) * vs_prev
            z_128 = tl.zeros([128], dtype=tl.float32)
            m_prev = tl.where(is_first_rt, z_128, m_dec)
            v_prev = tl.where(is_first_rt, z_128, v_dec)
    elif IS_FIRST_STATIC:
        m_prev = tl.zeros([128], dtype=tl.float32)
        v_prev = tl.zeros([128], dtype=tl.float32)
    else:
        ms_prev = tl.load(ms_elem_ptr).to(tl.float32)
        vs_prev = tl.load(vs_elem_ptr).to(tl.float32)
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
            if M_CODEBOOK == 1:
                m_prev = _dequant_dynsigned_reg(mc_128) * ms_prev
            else:
                m_prev = _dequant_nf4_reg(mc_128) * ms_prev
            v_prev = _dequant_dyn4_reg(vc_128) * vs_prev

    if HAS_MASK:
        m_new = (b1_f * m_prev + one_m_b1 * g) * valid_f
        v_pos = tl.maximum(b2_f * v_prev + one_m_b2 * (g * g), 0.0) * valid_f
    else:
        m_new = b1_f * m_prev + one_m_b1 * g
        v_new = b2_f * v_prev + one_m_b2 * (g * g)
        v_pos = tl.maximum(v_new, 0.0)

    sqrt_v_bc2 = tl.sqrt(v_pos) * inv_sbc2_f
    den = sqrt_v_bc2 + eps_f
    inv_den = 1.0 / den
    upd = (m_new * inv_bc1_f) * inv_den

    if USE_CAUTIOUS:
        if HAS_MASK:
            cm = ((m_new * g) > 0.0).to(tl.float32) * valid_f
            act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
            valid_cnt = tl.maximum(tl.sum(valid_f, axis=0), 1.0)
            upd = upd * cm * (valid_cnt / act_c)
        else:
            cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
            act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
            upd = upd * cm * (128.0 / act_c)

    mon_sub_add = 0.0
    mon_caut_add = 0.0
    mon_valid_add = 0.0
    if EPILOGUE == 3:
        _mon_hu = _bf16_half_ulp_f32(w)
        if HAS_MASK:
            _mon_sub = ((tl.abs(eff_lr_f * upd) < _mon_hu).to(tl.float32)) * valid_f
            mon_sub_add = tl.sum(_mon_sub, axis=0)
            if USE_CAUTIOUS:
                mon_caut_add = tl.sum(cm, axis=0)
            else:
                mon_caut_add = tl.sum(valid_f, axis=0)
            mon_valid_add = tl.sum(valid_f, axis=0)
        else:
            _mon_sub = (tl.abs(eff_lr_f * upd) < _mon_hu).to(tl.float32)
            mon_sub_add = tl.sum(_mon_sub, axis=0)
            if USE_CAUTIOUS:
                mon_caut_add = tl.sum(cm, axis=0)
            else:
                mon_caut_add = 128.0
            mon_valid_add = 128.0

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
        w_new_out = w_ideal.to(p_blk.dtype.element_ty)
        if HAS_MASK:
            tl.store(p_blk + offs_128, w_new_out, mask=mask_128)
        else:
            tl.store(p_blk + offs_128, w_new_out)
        w_post_f32 = w_new_out.to(tl.float32)
        m_store = m_new
    elif WEIGHT_MODE == 1:
        w_dec = w * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
        w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
        if HAS_MASK:
            tl.store(p_blk + offs_128, w_new.to(p_blk.dtype.element_ty), mask=mask_128)
        else:
            tl.store(p_blk + offs_128, w_new.to(p_blk.dtype.element_ty))
        w_post_f32 = w_new.to(tl.float32)
        m_store = m_new
    elif WEIGHT_MODE == 2:
        if HAS_MASK:
            k_prev_i8 = tl.load(k_blk + offs_128, mask=mask_128, other=0)
        else:
            k_prev_i8 = tl.load(k_blk + offs_128)
        k_prev = k_prev_i8.to(tl.float32)
        w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
        w_dec = w_eff * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        w_new = w_ideal.to(tl.bfloat16)
        w_new_f32 = w_new.to(tl.float32)
        k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32))
        skip_kahan = (eff_lr_f == 0.0) & (decay_f == 1.0)
        w_store = tl.where(skip_kahan, w.to(tl.bfloat16), w_new)
        k_store = tl.where(skip_kahan, k_prev_i8, k_new)
        w_post_f32 = w_store.to(tl.float32)
        if HAS_MASK:
            tl.store(p_blk + offs_128, w_store.to(p_blk.dtype.element_ty), mask=mask_128)
            tl.store(k_blk + offs_128, k_store, mask=mask_128)
        else:
            tl.store(p_blk + offs_128, w_store.to(p_blk.dtype.element_ty))
            tl.store(k_blk + offs_128, k_store)
        m_store = m_new
    else:
        w_dec = w * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        w_new = w_ideal.to(tl.bfloat16)
        if HAS_MASK:
            tl.store(p_blk + offs_128, w_new.to(p_blk.dtype.element_ty), mask=mask_128)
        else:
            tl.store(p_blk + offs_128, w_new.to(p_blk.dtype.element_ty))
        w_post_f32 = w_new.to(tl.float32)
        fb_raw = eco_gain_f * (w_post_f32 - w_ideal) * den * bc1_f * inv_lr_f
        fb = tl.where(nonzero_lr, fb_raw, 0.0)
        cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
        if HAS_MASK:
            m_store = (m_new + tl.minimum(tl.maximum(fb, -cap), cap)) * valid_f
        else:
            m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)

    mon_flip_add = 0.0
    if EPILOGUE == 3 or EPILOGUE == 4:
        if WEIGHT_MODE == 0:
            _w_old_bits = w.to(tl.uint32, bitcast=True)
            _w_new_bits = w_post_f32.to(tl.uint32, bitcast=True)
        else:
            _w_old_bits = w.to(tl.bfloat16).to(tl.uint16, bitcast=True)
            _w_new_bits = w_post_f32.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        _dirty_b = (_w_old_bits ^ _w_new_bits) != 0
        if EPILOGUE == 3:
            _mon_flip = _dirty_b.to(tl.float32) * valid_f if HAS_MASK else _dirty_b.to(tl.float32)
            mon_flip_add = tl.sum(_mon_flip, axis=0)
        else:
            _dm = (_dirty_b & mask_128) if HAS_MASK else _dirty_b
            _di = _dm.to(tl.int32)
            _bc = tl.sum(_di, axis=0)
            if _bc > 0:
                _bd = tl.atomic_add(delta_cursor_ptr, _bc)
                if (_bd.to(tl.int64) >= 0) & (
                    _bd.to(tl.int64) + _bc.to(tl.int64) <= delta_max_entries
                ):
                    _lp = tl.maximum(tl.cumsum(_di, axis=0) - 1, 0)
                    _emit = (_w_old_bits ^ _w_new_bits) if DELTA_MODE == 1 else _w_new_bits
                    tl.store(
                        delta_idx_ptr + _bd + _lp, (elem_base + offs_128).to(tl.int32), mask=_dm
                    )
                    tl.store(delta_val_ptr + _bd + _lp, _emit.to(tl.uint16), mask=_dm)
                else:
                    tl.atomic_or(delta_ovf_ptr, 1)

    cta_amax_out = cta_amax_in
    if EPILOGUE == 1:
        if FP8_SUBMODE == 0 or FP8_SUBMODE == 3:
            offs_4 = tl.arange(0, 4)
            w_4x32 = tl.reshape(w_post_f32, (4, 32))
            amax_4 = tl.max(tl.abs(w_4x32), axis=1)
            e8m0_4, rcp_4 = _f32_to_e8m0_rceil_triton(amax_4)
            q_4x32 = tl.minimum(tl.maximum(w_4x32 * rcp_4[:, None], -448.0), 448.0).to(
                tl.float8e4nv
            )
            tl.store(fp8_row_data_ptr + elem_base + offs_128, tl.reshape(q_4x32, (128,)))
            tl.store(fp8_row_scale_ptr + blk_id_64 * 4 + offs_4, e8m0_4)
        elif FP8_SUBMODE == 1:
            row_id = elem_base // n_cols_64
            r_sc = tl.load(fp8_row_scale_ptr + row_id).to(tl.float32)
            r_mul = (1.0 / tl.maximum(r_sc, 1e-30)) if SCALE_IS_INV else r_sc
            q_128 = tl.minimum(tl.maximum(w_post_f32 * r_mul, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
            if HAS_AMAX_OUT:
                blk_amax = tl.max(tl.abs(w_post_f32), axis=0)
                tl.atomic_max(amax_out_ptr + row_id, blk_amax.to(tl.int32, bitcast=True))
        else:
            q_128 = tl.minimum(tl.maximum(w_post_f32 * t_mul, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
            if HAS_AMAX_OUT:
                cta_amax_out = tl.maximum(cta_amax_in, tl.max(tl.abs(w_post_f32), axis=0))

    if EPILOGUE == 2 and not M_STOCHASTIC:
        u3_ema = r3.to(tl.uint32, bitcast=True)
        if valid_tau:
            r16_tgt = tl.reshape(tl.join(u3_ema & 0xFFFF, (u3_ema >> 16) & 0xFFFF), (128,))
            _emit_target_ema_block(
                tgt_blk,
                tk_blk,
                offs_128,
                w_post_f32,
                r16_tgt,
                tau_f,
                one_m_tau_f,
                TARGET_MODE=TARGET_MODE,
            )

    m_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f)
    v_sc_new = tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
    inv_m_sc = tl.div_rn(1.0, m_sc_new)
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
        if M_CODEBOOK == 1:
            if USE_L1_LUT:
                q_m = _quant_dynsigned_sr_l1_mul(
                    m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD
                )
            else:
                q_m = _quant_dynsigned_sr_reg_mul(m_store, inv_m_sc, um_128)
        elif USE_L1_LUT:
            q_m = _quant_nf4_sr_l1_mul(
                m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD
            )
        else:
            q_m = _quant_nf4_sr_reg_mul(m_store, inv_m_sc, um_128)
    else:
        if M_CODEBOOK == 1:
            q_m = _quant_dynsigned_rtn_reg_mul(m_store, inv_m_sc)
        else:
            q_m = _quant_nf4_rtn_reg_mul(m_store, inv_m_sc)

    uv_128 = tl.reshape(tl.join((u1 >> 8).to(tl.float32) * 5.960464477539063e-08, (u2 >> 8).to(tl.float32) * 5.960464477539063e-08), (128,))  # fmt: skip
    if USE_L1_LUT:
        q_v = _quant_zipsr_dyn4_l1_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc_new, scale_sqrt_bc2, inv_scale_sqrt_bc2,
            eps_f, uv_128, packed_tbl_ptr, sqrt_pair_u64_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD,
        )  # fmt: skip
    else:
        q_v = _quant_zipsr_dyn4_reg_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc_new, scale_sqrt_bc2, inv_scale_sqrt_bc2,
            eps_f, uv_128,
        )  # fmt: skip

    if M_CODEBOOK == 1:
        q_v = tl.where((q_m != 7) & (q_v == 0) & (v_pos > 0.0), tl.full([128], 1, dtype=tl.uint8), q_v)  # fmt: skip
    if HAS_MASK:
        q_m = tl.where(mask_128, q_m, tl.full([128], 7, dtype=tl.uint8))
        q_v = tl.where(mask_128, q_v, tl.zeros([128], dtype=tl.uint8))

    qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
    qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
    tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
    tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
    tl.store(ms_elem_ptr, m_sc_new)
    tl.store(vs_elem_ptr, v_sc_new)

    if EPILOGUE == 2 and M_STOCHASTIC:
        if valid_tau:
            tgt_seed = seed_u64 ^ tl.full((), tgt_seed_xor, dtype=tl.uint64)
            c1_tgt = c1_scalar ^ tl.full((), 1, dtype=tl.uint32)
            rt0, _rt1, _rt2, _rt3 = _philox4x32_scalar_hi(
                tgt_seed, c0_vec, c1_tgt, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
            )
            ut0 = rt0.to(tl.uint32, bitcast=True)
            r16_tgt = tl.reshape(tl.join(ut0 & 0xFFFF, (ut0 >> 16) & 0xFFFF), (128,))
            _emit_target_ema_block(
                tgt_blk,
                tk_blk,
                offs_128,
                w_post_f32,
                r16_tgt,
                tau_f,
                one_m_tau_f,
                TARGET_MODE=TARGET_MODE,
            )

    return cta_amax_out, mon_sub_add, mon_caut_add, mon_flip_add, mon_valid_add


__all__ = [
    "EPILOGUE_DIRTY_XOR_DELTA",
    "EPILOGUE_FP8_MXFP8",
    "EPILOGUE_MONITOR",
    "EPILOGUE_NONE",
    "EPILOGUE_TARGET_EMA",
    "FP8_SUBMODE_FP8_ROWWISE",
    "FP8_SUBMODE_FP8_TENSORWISE",
    "FP8_SUBMODE_MXFP8_DUAL_ROW",
    "FP8_SUBMODE_MXFP8_ROWWISE",
    "_f32_to_e8m0_rceil_triton",
    "_pack_kahan_i8_sr_triton",
    "_zipsr_adamw_block_step_device",
]
