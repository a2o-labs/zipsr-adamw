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
"""Shared Triton `@triton.jit` Philox-4x32, BF16 stochastic rounding, and Kahan-i8 helpers."""

from __future__ import annotations

from .backend import _triton_jit, tl


@_triton_jit
def _philox4x32_scalar_hi(
    seed_u64,
    c0_vec,
    c1_scalar,
    c2_scalar,
    c3_scalar,
    N_ROUNDS: tl.constexpr,
    VEC_LEN: tl.constexpr = 64,
):
    """Bit-exact Random123 Philox-4x32 keeping `(c1, c2, c3)` as SGPR scalars in round 0."""
    M0: tl.constexpr = 0xD2511F53
    M1: tl.constexpr = 0xCD9E8D57
    W0: tl.constexpr = 0x9E3779B9
    W1: tl.constexpr = 0xBB67AE85
    M0_U64: tl.constexpr = 0x00000000D2511F53
    M1_U64: tl.constexpr = 0x00000000CD9E8D57

    k0 = (seed_u64 & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)

    m0_vec = tl.full([VEC_LEN], M0, dtype=tl.uint32)
    m1_vec = tl.full([VEC_LEN], M1, dtype=tl.uint32)
    hi0 = tl.umulhi(c0_vec, m0_vec)
    lo0 = c0_vec * m0_vec
    p1_s = c2_scalar.to(tl.uint64) * M1_U64
    hi1_s = (p1_s >> 32).to(tl.uint32)
    lo1_s = (p1_s & 0xFFFFFFFF).to(tl.uint32)

    z_vec = tl.zeros([VEC_LEN], dtype=tl.uint32)
    ctr0 = (hi1_s ^ c1_scalar ^ k0) + z_vec
    ctr1 = lo1_s + z_vec
    ctr2 = hi0 ^ c3_scalar ^ k1
    ctr3 = lo0

    for _r in tl.static_range(1, N_ROUNDS):
        _ = M0_U64
        k0 = k0 + W0
        k1 = k1 + W1
        h0 = tl.umulhi(ctr0, m0_vec)
        l0 = ctr0 * m0_vec
        h1 = tl.umulhi(ctr2, m1_vec)
        l1 = ctr2 * m1_vec
        ctr0 = h1 ^ ctr1 ^ k0
        ctr1 = l1
        ctr2 = h0 ^ ctr3 ^ k1
        ctr3 = l0
    return ctr0, ctr1, ctr2, ctr3


@_triton_jit
def _bf16_half_ulp_f32(w_bf16_f32):
    u = w_bf16_f32.to(tl.int32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    is_valid = (exp_bits > 8) & (exp_bits < 255)
    safe_e = tl.where(is_valid, exp_bits - 8, 0)
    hu = (safe_e << 23).to(tl.float32, bitcast=True)
    return tl.where(is_valid, hu, 0.0)


@_triton_jit
def _fp32_to_bf16_sr_u16_triton(x_f32, r16_u32):
    u = x_f32.to(tl.uint32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    is_special = exp_bits == 255
    mag_bits = u & 0x7FFFFFFF
    can_add = (~is_special) & (mag_bits < 0x7F7F0000)
    u_added = tl.where(can_add, u + r16_u32, u)
    u_trunc = tl.where(is_special, u, u_added & 0xFFFF0000)
    return u_trunc.to(tl.float32, bitcast=True).to(tl.bfloat16)


@_triton_jit
def _pack_kahan_i8_rtn_triton(res_f32, half_ulp):
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, (res_f32 / safe_hu) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    q_int = tl.minimum(tl.maximum(tl.floor(q_raw + 0.5), -127.0), 127.0)
    return q_int.to(tl.int8)
