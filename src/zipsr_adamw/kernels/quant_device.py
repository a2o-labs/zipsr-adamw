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
"""Triton `@triton.jit` NF4, DynSigned, and Dyn4 register-tree / L1-LUT helpers."""

from __future__ import annotations

from .backend import _triton_jit, tl


@_triton_jit
def _dequant_lut16_reg(
    c,
    L0: tl.constexpr, L1: tl.constexpr, L2: tl.constexpr, L3: tl.constexpr,
    L4: tl.constexpr, L5: tl.constexpr, L6: tl.constexpr, L7: tl.constexpr,
    L8: tl.constexpr, L9: tl.constexpr, L10: tl.constexpr, L11: tl.constexpr,
    L12: tl.constexpr, L13: tl.constexpr, L14: tl.constexpr, L15: tl.constexpr,
):  # fmt: skip
    b0, b1, b2, b3 = (c & 1) != 0, (c & 2) != 0, (c & 4) != 0, (c & 8) != 0
    v03 = tl.where(b1, tl.where(b0, L3, L2), tl.where(b0, L1, L0))
    v47 = tl.where(b1, tl.where(b0, L7, L6), tl.where(b0, L5, L4))
    v8b = tl.where(b1, tl.where(b0, L11, L10), tl.where(b0, L9, L8))
    vcf = tl.where(b1, tl.where(b0, L15, L14), tl.where(b0, L13, L12))
    return tl.where(b3, tl.where(b2, vcf, v8b), tl.where(b2, v47, v03))


@_triton_jit
def _dequant_nf4_reg(c):
    return _dequant_lut16_reg(
        c, -1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0,
    )  # fmt: skip


@_triton_jit
def _dequant_dynsigned_reg(c):
    # Cleanroom 16-entry signed dynamic-exponent midpoint LUT (arXiv:1511.04561 / arXiv:2309.01507).
    return _dequant_lut16_reg(
        c, -0.8875, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0,
        0.0055, 0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0,
    )  # fmt: skip


@_triton_jit
def _dequant_dyn4_reg(c):
    return _dequant_lut16_reg(
        c, 0.0, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625,
        0.26875, 0.38125, 0.49375, 0.60625, 0.71875, 0.83125, 0.94375, 1.0,
    )  # fmt: skip


@_triton_jit
def _dequant_sqrt_dyn4_reg(c):
    return _dequant_lut16_reg(
        c, 0.0, 0.0570087730884552, 0.08803408592939377, 0.14577379822731018,
        0.20916500687599182, 0.25739073753356934, 0.29790937900543213, 0.3952847123146057,
        0.5184110403060913, 0.617454469203949, 0.7026734948158264, 0.7786205410957336,
        0.8477912545204163, 0.9117291569709778, 0.9714679718017578, 1.0,
    )  # fmt: skip


@_triton_jit
def _dequant_inv_dsqrt_dyn4_reg(lo):
    return _dequant_lut16_reg(
        lo, 17.541160583496094, 32.231746673583984, 17.319103240966797, 15.775057792663574,
        20.73580551147461, 24.680015563964844, 10.269540786743164, 8.121739387512207,
        10.096580505371094, 11.734468460083008, 13.167058944702148, 14.456997871398926,
        15.640190124511719, 16.739519119262695, 35.04833221435547, 35.04833221435547,
    )  # fmt: skip


@_triton_jit
def _bucket15_tree(
    y,
    T0: tl.constexpr, T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr, T4: tl.constexpr,
    T5: tl.constexpr, T6: tl.constexpr, T7: tl.constexpr, T8: tl.constexpr, T9: tl.constexpr,
    T10: tl.constexpr, T11: tl.constexpr, T12: tl.constexpr, T13: tl.constexpr, T14: tl.constexpr,
    STRICT_GT: tl.constexpr,
):  # fmt: skip
    g3 = (y > T7) if STRICT_GT else (y >= T7)
    g2 = (y > tl.where(g3, T11, T3)) if STRICT_GT else (y >= tl.where(g3, T11, T3))
    t1 = tl.where(g3, tl.where(g2, T13, T9), tl.where(g2, T5, T1))
    g1 = (y > t1) if STRICT_GT else (y >= t1)
    t0_lo = tl.where(g2, tl.where(g1, T6, T4), tl.where(g1, T2, T0))
    t0_hi = tl.where(g2, tl.where(g1, T14, T12), tl.where(g1, T10, T8))
    t0 = tl.where(g3, t0_hi, t0_lo)
    g0 = (y > t0) if STRICT_GT else (y >= t0)
    return (
        (g3.to(tl.int32) << 3) | (g2.to(tl.int32) << 2) | (g1.to(tl.int32) << 1) | g0.to(tl.int32)
    )


@_triton_jit
def _quant_nf4_rtn_reg_mul(val, inv_s):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    return _bucket15_tree(
        y, -0.8480963706970215, -0.6106329560279846, -0.459995299577713, -0.33967944979667664,
        -0.23460739850997925, -0.13791170716285706, -0.045524999499320984, 0.03979014977812767,
        0.120255246758461, 0.2035212516784668, 0.2920137643814087, 0.3893125057220459,
        0.5016633868217468, 0.6427868604660034, 0.8614783883094788, STRICT_GT=False,
    ).to(tl.uint8)  # fmt: skip


@_triton_jit
def _quant_dynsigned_rtn_reg_mul(val, inv_s):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    return _bucket15_tree(
        y, -0.775, -0.55, -0.325, -0.145, -0.055, -0.019, -0.00275, 0.00275,
        0.019, 0.055, 0.145, 0.325, 0.55, 0.775, 0.94375, STRICT_GT=False,
    ).to(tl.uint8)  # fmt: skip


@_triton_jit
def _quant_sr_finish(y, lo, lo_val, hi_val, u_rand):
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum((y - lo_val) / span, 0.0), 1.0)
    return tl.where(u_rand < prob_hi, lo + 1, lo).to(tl.uint8) & 0x0F


@_triton_jit
def _quant_nf4_sr_reg_mul(val, inv_s, u_rand):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803,
        0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(y, lo, _dequant_nf4_reg(lo), _dequant_nf4_reg(lo + 1), u_rand)


@_triton_jit
def _quant_nf4_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803,
        0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo,
        tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + lo + 1, cache_modifier=LUT_CACHE_MOD),
        u_rand,
    )  # fmt: skip


@_triton_jit
def _quant_dynsigned_sr_reg_mul(val, inv_s, u_rand):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0, 0.0055,
        0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo, _dequant_dynsigned_reg(lo), _dequant_dynsigned_reg(lo + 1), u_rand
    )


@_triton_jit
def _quant_dynsigned_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0, 0.0055,
        0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo,
        tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + lo + 1, cache_modifier=LUT_CACHE_MOD),
        u_rand,
    )  # fmt: skip


@_triton_jit
def _dyn4_finish(
    v_pos, v_bar, sqrt_v_bc2, inv_den, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
    lo, lo_lvl, hi_lvl, sqrt_lo, sqrt_hi, inv_dsqrt,
):  # fmt: skip
    d_l_raw, d_r_raw = sqrt_lo * scale_sqrt_bc2, sqrt_hi * scale_sqrt_bc2
    d_l, d_r = d_l_raw + eps, d_r_raw + eps
    prob_left_raw = (inv_den * d_l) * ((d_r_raw - sqrt_v_bc2) * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(at_hi, 0.0, prob_left)
    return tl.where(u_rand < prob_left, lo, lo + 1).to(tl.uint8) & 0x0F


@_triton_jit
def _quant_zipsr_dyn4_reg_nodiv(
    v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
):  # fmt: skip
    """Zero-div Dyn4 preconditioner-space SR with `d_r > d_l` and zero extra endpoint trees."""
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    lo = _bucket15_tree(
        v_bar, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625, 0.26875,
        0.38125, 0.49375, 0.60625, 0.71875, 0.83125, 0.94375, 1.0, STRICT_GT=True,
    )  # fmt: skip
    hi = lo + 1
    return _dyn4_finish(
        v_pos, v_bar, sqrt_v_bc2, inv_den, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
        lo, _dequant_dyn4_reg(lo), _dequant_dyn4_reg(hi),
        _dequant_sqrt_dyn4_reg(lo), _dequant_sqrt_dyn4_reg(hi), _dequant_inv_dsqrt_dyn4_reg(lo),
    )  # fmt: skip


@_triton_jit
def _quant_zipsr_dyn4_l1_nodiv(
    v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
    packed_tbl_ptr, sqrt_pair_u64_ptr, LUT_CACHE_MOD: tl.constexpr,
):  # fmt: skip
    """L1-cached zero-div Dyn4 SR with exact `lo_lvl`/`hi_lvl` guards and `d_r > d_l`."""
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    lo = _bucket15_tree(
        v_bar, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625, 0.26875,
        0.38125, 0.49375, 0.60625, 0.71875, 0.83125, 0.94375, 1.0, STRICT_GT=True,
    )  # fmt: skip
    pair_u64 = tl.load(sqrt_pair_u64_ptr + lo, cache_modifier=LUT_CACHE_MOD)
    return _dyn4_finish(
        v_pos, v_bar, sqrt_v_bc2, inv_den, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
        lo,
        tl.load(packed_tbl_ptr + 16 + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + 17 + lo, cache_modifier=LUT_CACHE_MOD),
        (pair_u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        ((pair_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        tl.load(packed_tbl_ptr + 48 + lo, cache_modifier=LUT_CACHE_MOD),
    )  # fmt: skip
