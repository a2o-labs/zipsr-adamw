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
"""Triton `@triton.jit` NF4 and preconditioner-space Dyn4 register-tree / L1-LUT helpers."""

from __future__ import annotations

from .backend import _triton_jit, tl


@_triton_jit
def _dequant_nf4_reg(c):
    b0 = (c & 1) != 0
    b1 = (c & 2) != 0
    b2 = (c & 4) != 0
    b3 = (c & 8) != 0
    v01 = tl.where(b0, -0.6961928, -1.0000000)
    v23 = tl.where(b0, -0.3949175, -0.5250731)
    v45 = tl.where(b0, -0.1847734, -0.2844414)
    v67 = tl.where(b0, 0.0000000, -0.0910500)
    v89 = tl.where(b0, 0.1609302, 0.0795803)
    vab = tl.where(b0, 0.3379152, 0.2461123)
    vcd = tl.where(b0, 0.5626170, 0.4407098)
    vef = tl.where(b0, 1.0000000, 0.7229568)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _dequant_dyn4_reg(c):
    b0 = (c & 1) != 0
    b1 = (c & 2) != 0
    b2 = (c & 4) != 0
    b3 = (c & 8) != 0
    v01 = tl.where(b0, 0.00325, 0.0)
    v23 = tl.where(b0, 0.02125, 0.00775)
    v45 = tl.where(b0, 0.06625, 0.04375)
    v67 = tl.where(b0, 0.15625, 0.08875)
    v89 = tl.where(b0, 0.38125, 0.26875)
    vab = tl.where(b0, 0.60625, 0.49375)
    vcd = tl.where(b0, 0.83125, 0.71875)
    vef = tl.where(b0, 1.0, 0.94375)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _dequant_sqrt_dyn4_reg(c):
    b0 = (c & 1) != 0
    b1 = (c & 2) != 0
    b2 = (c & 4) != 0
    b3 = (c & 8) != 0
    v01 = tl.where(b0, 0.0570087730884552, 0.0)
    v23 = tl.where(b0, 0.14577379822731018, 0.08803408592939377)
    v45 = tl.where(b0, 0.25739073753356934, 0.20916500687599182)
    v67 = tl.where(b0, 0.3952847123146057, 0.29790937900543213)
    v89 = tl.where(b0, 0.617454469203949, 0.5184110403060913)
    vab = tl.where(b0, 0.7786205410957336, 0.7026734948158264)
    vcd = tl.where(b0, 0.9117291569709778, 0.8477912545204163)
    vef = tl.where(b0, 1.0, 0.9714679718017578)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _dequant_inv_dsqrt_dyn4_reg(lo):
    b0 = (lo & 1) != 0
    b1 = (lo & 2) != 0
    b2 = (lo & 4) != 0
    b3 = (lo & 8) != 0
    v01 = tl.where(b0, 32.231746673583984, 17.541160583496094)
    v23 = tl.where(b0, 15.775057792663574, 17.319103240966797)
    v45 = tl.where(b0, 24.680015563964844, 20.73580551147461)
    v67 = tl.where(b0, 8.121739387512207, 10.269540786743164)
    v89 = tl.where(b0, 11.734468460083008, 10.096580505371094)
    vab = tl.where(b0, 14.456997871398926, 13.167058944702148)
    vcd = tl.where(b0, 16.739519119262695, 15.640190124511719)
    vef = tl.where(b0, 35.04833221435547, 35.04833221435547)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _quant_nf4_rtn_reg_mul(val, inv_s):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    ge3 = y >= 0.03979014977812767
    t2 = tl.where(ge3, 0.3893125057220459, -0.33967944979667664)
    ge2 = y >= t2
    t1_lo = tl.where(ge2, -0.13791170716285706, -0.6106329560279846)
    t1_hi = tl.where(ge2, 0.6427868604660034, 0.2035212516784668)
    t1 = tl.where(ge3, t1_hi, t1_lo)
    ge1 = y >= t1
    t0_0 = tl.where(ge1, -0.459995299577713, -0.8480963706970215)
    t0_1 = tl.where(ge1, -0.045524999499320984, -0.23460739850997925)
    t0_2 = tl.where(ge1, 0.2920137643814087, 0.120255246758461)
    t0_3 = tl.where(ge1, 0.8614783883094788, 0.5016633868217468)
    t0_lo = tl.where(ge2, t0_1, t0_0)
    t0_hi = tl.where(ge2, t0_3, t0_2)
    t0 = tl.where(ge3, t0_hi, t0_lo)
    ge0 = y >= t0
    return (
        (ge3.to(tl.uint8) << 3)
        | (ge2.to(tl.uint8) << 2)
        | (ge1.to(tl.uint8) << 1)
        | ge0.to(tl.uint8)
    )


@_triton_jit
def _quant_nf4_sr_reg_mul(val, inv_s, u_rand):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    gt3 = y > 0.0795803
    t2 = tl.where(gt3, 0.4407098, -0.2844414)
    gt2 = y > t2
    t1_lo = tl.where(gt2, -0.0910500, -0.5250731)
    t1_hi = tl.where(gt2, 0.7229568, 0.2461123)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = y > t1
    t0_0 = tl.where(gt1, -0.3949175, -0.6961928)
    t0_1 = tl.where(gt1, 0.0000000, -0.1847734)
    t0_2 = tl.where(gt1, 0.3379152, 0.1609302)
    t0_3 = tl.where(gt1, 1.0000000, 0.5626170)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = y > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    hi = lo + 1
    lo_val = _dequant_nf4_reg(lo)
    hi_val = _dequant_nf4_reg(hi)
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum((y - lo_val) / span, 0.0), 1.0)
    chosen = tl.where(u_rand < prob_hi, hi, lo)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _quant_nf4_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    gt3 = y > 0.0795803
    t2 = tl.where(gt3, 0.4407098, -0.2844414)
    gt2 = y > t2
    t1_lo = tl.where(gt2, -0.0910500, -0.5250731)
    t1_hi = tl.where(gt2, 0.7229568, 0.2461123)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = y > t1
    t0_0 = tl.where(gt1, -0.3949175, -0.6961928)
    t0_1 = tl.where(gt1, 0.0000000, -0.1847734)
    t0_2 = tl.where(gt1, 0.3379152, 0.1609302)
    t0_3 = tl.where(gt1, 1.0000000, 0.5626170)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = y > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    lo_val = tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD)
    hi_val = tl.load(packed_tbl_ptr + lo + 1, cache_modifier=LUT_CACHE_MOD)
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum((y - lo_val) / span, 0.0), 1.0)
    chosen = tl.where(u_rand < prob_hi, lo + 1, lo)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _quant_zipsr_dyn4_reg_nodiv(
    v_pos,
    sqrt_v_bc2,
    inv_den,
    inv_v_sc,
    v_sc,
    scale_sqrt_bc2,
    inv_scale_sqrt_bc2,
    eps,
    u_rand,
):
    """Zero-div Dyn4 preconditioner-space SR with `d_r > d_l` and zero extra endpoint trees."""
    _ = v_sc
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    gt3 = v_bar > 0.26875
    t2 = tl.where(gt3, 0.71875, 0.04375)
    gt2 = v_bar > t2
    t1_lo = tl.where(gt2, 0.08875, 0.00775)
    t1_hi = tl.where(gt2, 0.94375, 0.49375)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = v_bar > t1
    t0_0 = tl.where(gt1, 0.02125, 0.00325)
    t0_1 = tl.where(gt1, 0.15625, 0.06625)
    t0_2 = tl.where(gt1, 0.60625, 0.38125)
    t0_3 = tl.where(gt1, 1.0, 0.83125)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = v_bar > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    hi = lo + 1

    lo_lvl = _dequant_dyn4_reg(lo)
    hi_lvl = _dequant_dyn4_reg(hi)
    sqrt_lo = _dequant_sqrt_dyn4_reg(lo)
    sqrt_hi = _dequant_sqrt_dyn4_reg(hi)
    inv_dsqrt = _dequant_inv_dsqrt_dyn4_reg(lo)
    d_l_raw = sqrt_lo * scale_sqrt_bc2
    d_r_raw = sqrt_hi * scale_sqrt_bc2
    d_l = d_l_raw + eps
    d_r = d_r_raw + eps
    diff_r = d_r_raw - sqrt_v_bc2
    prob_left_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(at_hi, 0.0, prob_left)
    chosen = tl.where(u_rand < prob_left, lo, hi)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _quant_zipsr_dyn4_l1_nodiv(
    v_pos,
    sqrt_v_bc2,
    inv_den,
    inv_v_sc,
    v_sc,
    scale_sqrt_bc2,
    inv_scale_sqrt_bc2,
    eps,
    u_rand,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    LUT_CACHE_MOD: tl.constexpr,
):
    """L1-cached zero-div Dyn4 SR with exact `lo_lvl`/`hi_lvl` guards and `d_r > d_l`."""
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    gt3 = v_bar > 0.26875
    t2 = tl.where(gt3, 0.71875, 0.04375)
    gt2 = v_bar > t2
    t1_lo = tl.where(gt2, 0.08875, 0.00775)
    t1_hi = tl.where(gt2, 0.94375, 0.49375)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = v_bar > t1
    t0_0 = tl.where(gt1, 0.02125, 0.00325)
    t0_1 = tl.where(gt1, 0.15625, 0.06625)
    t0_2 = tl.where(gt1, 0.60625, 0.38125)
    t0_3 = tl.where(gt1, 1.0, 0.83125)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = v_bar > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    hi = lo + 1
    lo_lvl = tl.load(packed_tbl_ptr + 16 + lo, cache_modifier=LUT_CACHE_MOD)
    hi_lvl = tl.load(packed_tbl_ptr + 16 + hi, cache_modifier=LUT_CACHE_MOD)
    pair_u64 = tl.load(sqrt_pair_u64_ptr + lo, cache_modifier=LUT_CACHE_MOD)
    sqrt_lo = (pair_u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    sqrt_hi = ((pair_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    inv_dsqrt = tl.load(packed_tbl_ptr + 48 + lo, cache_modifier=LUT_CACHE_MOD)
    d_l_raw = sqrt_lo * scale_sqrt_bc2
    d_r_raw = sqrt_hi * scale_sqrt_bc2
    d_l = d_l_raw + eps
    d_r = d_r_raw + eps
    diff_r = d_r_raw - sqrt_v_bc2
    prob_left_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(at_hi, 0.0, prob_left)
    chosen = tl.where(u_rand < prob_left, lo, hi)
    return chosen.to(tl.uint8) & 0x0F
