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
"""Block-128 NF4 / preconditioner-space Dyn4 quantization, packing, and 64-bit Philox PRNG."""

from __future__ import annotations

import math

import torch

ADAMW4BIT_BLOCK_SIZE: int = 128
ADAMW4BIT_MIN_NUMEL: int = 4096
GUARDED_ABSMAX_EPS: float = 1e-12
FP32_MAX: float = 3.4028234663852886e38
CHUNK_ELEMS: int = 524288
DEFAULT_PHILOX_ROUNDS: int = 7

NF4_LEVELS_TUPLE: tuple[float, ...] = (
    -1.0,
    -0.6961928,
    -0.5250731,
    -0.3949175,
    -0.2844414,
    -0.1847734,
    -0.09105,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.3379152,
    0.4407098,
    0.562617,
    0.7229568,
    1.0,
)

DYN4_LEVELS_TUPLE: tuple[float, ...] = (
    0.0,
    0.00325,
    0.00775,
    0.02125,
    0.04375,
    0.06625,
    0.08875,
    0.15625,
    0.26875,
    0.38125,
    0.49375,
    0.60625,
    0.71875,
    0.83125,
    0.94375,
    1.0,
)


def _float32_val(x: float) -> float:
    return torch.tensor(x, dtype=torch.float32).item()


SQRT_DYN4_LEVELS_TUPLE: tuple[float, ...] = tuple(
    _float32_val(math.sqrt(x)) for x in DYN4_LEVELS_TUPLE
)

INV_DSQRT_DYN4_TUPLE: tuple[float, ...] = tuple(
    _float32_val(1.0 / (SQRT_DYN4_LEVELS_TUPLE[i + 1] - SQRT_DYN4_LEVELS_TUPLE[i]))
    for i in range(15)
) + (0.0,)

NF4_MIDPOINTS_TUPLE: tuple[float, ...] = tuple(
    _float32_val(0.5 * (NF4_LEVELS_TUPLE[i] + NF4_LEVELS_TUPLE[i + 1])) for i in range(15)
)

# Random123 Philox-4x32 constants
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_U32_MASK = 0xFFFFFFFF


def _mul_hi_lo_u32(a: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unsigned 32-bit `(hi, lo)` of `a * b` using exact `int64` arithmetic."""
    prod = (a & _U32_MASK) * b
    lo = prod & _U32_MASK
    hi = (prod >> 32) & _U32_MASK
    return hi, lo


def philox4x32(
    seed: int | torch.Tensor,
    offsets: torch.Tensor,
    *,
    step_counter: int | torch.Tensor = 0,
    n_rounds: int = DEFAULT_PHILOX_ROUNDS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 64-bit-key, 64-bit-offset Philox-4x32 counter-based PRNG.

    - Uses the full 64-bit `seed` (scalar `int` or per-element `int64` Tensor) across `(k0, k1)`.
    - Preserves full 64-bit `offsets` across `(ctr0, ctr1)`.
    - Mixes `step_counter` (int or 0-D device Tensor, zero `.item()` sync) into `(ctr2, ctr3)`
      so `capturable=True` replays advance RNG streams on-device without reusing draws.
    """
    if n_rounds <= 0:
        raise ValueError(f"n_rounds must be positive, got {n_rounds}")
    offs_i64 = offsets.to(dtype=torch.int64)
    ctr0 = offs_i64 & _U32_MASK
    ctr1 = (offs_i64 >> 32) & _U32_MASK
    if isinstance(step_counter, torch.Tensor):
        st_i64 = step_counter.to(device=offsets.device, dtype=torch.int64).reshape(())
        ctr2 = torch.full_like(ctr0, 0).add_(st_i64 & _U32_MASK)
        ctr3 = torch.full_like(ctr0, 0).add_((st_i64 >> 32) & _U32_MASK)
    else:
        st_int = int(step_counter)
        ctr2 = torch.full_like(ctr0, st_int & _U32_MASK)
        ctr3 = torch.full_like(ctr0, (st_int >> 32) & _U32_MASK)
    k0: int | torch.Tensor
    k1: int | torch.Tensor
    if isinstance(seed, torch.Tensor):
        s_i64 = seed.to(device=offsets.device, dtype=torch.int64)
        k0 = s_i64 & _U32_MASK
        k1 = (s_i64 >> 32) & _U32_MASK
    else:
        k0 = int(seed) & _U32_MASK
        k1 = (int(seed) >> 32) & _U32_MASK

    for r in range(n_rounds):
        hi0, lo0 = _mul_hi_lo_u32(ctr0, _PHILOX_M0)
        hi1, lo1 = _mul_hi_lo_u32(ctr2, _PHILOX_M1)
        ctr0 = (hi1 ^ ctr1 ^ k0) & _U32_MASK
        ctr1 = lo1
        ctr2 = (hi0 ^ ctr3 ^ k1) & _U32_MASK
        ctr3 = lo0
        if r + 1 < n_rounds:
            k0 = (k0 + _PHILOX_W0) & _U32_MASK
            k1 = (k1 + _PHILOX_W1) & _U32_MASK
    return ctr0, ctr1, ctr2, ctr3


def make_codebook_tensor(values: tuple[float, ...], device: torch.device | str) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device)


def pack_uint4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in `[0..15]` two per byte (low nibble = even index, high nibble = odd)."""
    flat = q.reshape(-1).to(dtype=torch.uint8)
    if flat.numel() % 2 != 0:
        raise ValueError(f"pack_uint4 requires even number of elements, got {flat.numel()}")
    even = flat[0::2] & 0x0F
    odd = flat[1::2] & 0x0F
    return (even | (odd << 4)).contiguous()


def unpack_uint4(packed: torch.Tensor, *, numel: int | None = None) -> torch.Tensor:
    """Unpack uint8 nibble-packed tensor back to `[0..15]` uint8 flat vector."""
    flat = packed.reshape(-1).to(dtype=torch.uint8)
    out = torch.empty(flat.numel() * 2, dtype=torch.uint8, device=flat.device)
    out[0::2] = flat & 0x0F
    out[1::2] = (flat >> 4) & 0x0F
    if numel is not None:
        return out[:numel]
    return out


def dequantize_table_block128(
    packed: torch.Tensor,
    scale: torch.Tensor,
    codebook: torch.Tensor,
    numel: int,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize nibble-packed block-scaled 4-bit tensor to flat FP32."""
    codes = unpack_uint4(packed, numel=numel).to(dtype=torch.long)
    vals = codebook.to(device=packed.device, dtype=torch.float32)[codes]
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    if pad:
        vals = torch.nn.functional.pad(vals, (0, pad))
    vals_2d = vals.view(n_blk, block_size) * scale.to(
        device=packed.device, dtype=torch.float32
    ).view(n_blk, 1)
    return vals_2d.reshape(-1)[:numel]


def bf16_half_ulp_f32(w_bf16_f32: torch.Tensor) -> torch.Tensor:
    """Exact `0.5 * ULP_bf16(w) = 2^(exp - 8)` for normal BF16 values (`0.0` for zero/tiny)."""
    bits = w_bf16_f32.to(dtype=torch.float32).contiguous().view(torch.int32)
    exp_bits = (bits >> 23) & 0xFF
    is_valid = (exp_bits > 8) & (exp_bits < 255)
    safe_e = torch.where(is_valid, exp_bits - 8, torch.zeros_like(exp_bits))
    hu = (safe_e << 23).to(dtype=torch.int32).view(torch.float32)
    return torch.where(is_valid, hu, torch.zeros_like(hu))


def fp32_to_bf16_sr_u16(x_f32: torch.Tensor, r16_int: torch.Tensor) -> torch.Tensor:
    """IEEE-754 FP32 -> BF16 unbiased stochastic rounding using integer noise in `[0, 65535]`."""
    x = x_f32.to(dtype=torch.float32).contiguous()
    bits_i64 = x.view(torch.int32).to(dtype=torch.int64) & _U32_MASK
    exp_bits = (bits_i64 >> 23) & 0xFF
    is_special = exp_bits == 255
    mag_bits = bits_i64 & 0x7FFFFFFF
    can_add = (~is_special) & (mag_bits < 0x7F7F0000)
    noise = r16_int.reshape(x.shape).to(device=x.device, dtype=torch.int64) & 0xFFFF
    added = torch.where(can_add, bits_i64 + noise, bits_i64)
    trunc = torch.where(is_special, bits_i64, added & 0xFFFF0000)
    return trunc.to(dtype=torch.int32).view(torch.float32).to(dtype=torch.bfloat16)


def pack_kahan_i8_rtn(res_f32: torch.Tensor, half_ulp: torch.Tensor) -> torch.Tensor:
    """Quantize sub-ULP residual in `[-half_ulp, +half_ulp]` to signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = torch.where(valid, half_ulp, torch.ones_like(half_ulp))
    q_raw = torch.where(valid, (res_f32 / safe_hu) * 127.0, torch.zeros_like(res_f32))
    q_raw = torch.clamp(q_raw, -127.0, 127.0)
    q_int = torch.clamp(torch.floor(q_raw + 0.5), -127.0, 127.0)
    return q_int.to(dtype=torch.int8)


def quantize_nf4_rtn_codes(x_f32: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    """Exact balanced-threshold NF4 RTN quantization matching the Triton register tree."""
    y = torch.clamp(x_f32 * inv_scale, -1.0, 1.0)
    m = NF4_MIDPOINTS_TUPLE
    ge3 = y >= m[7]
    t2 = torch.where(ge3, m[11], m[3])
    ge2 = y >= t2
    t1_lo = torch.where(ge2, m[5], m[1])
    t1_hi = torch.where(ge2, m[13], m[9])
    t1 = torch.where(ge3, t1_hi, t1_lo)
    ge1 = y >= t1
    t0_0 = torch.where(ge1, m[2], m[0])
    t0_1 = torch.where(ge1, m[6], m[4])
    t0_2 = torch.where(ge1, m[10], m[8])
    t0_3 = torch.where(ge1, m[14], m[12])
    t0_lo = torch.where(ge2, t0_1, t0_0)
    t0_hi = torch.where(ge2, t0_3, t0_2)
    t0 = torch.where(ge3, t0_hi, t0_lo)
    ge0 = y >= t0
    return (
        (ge3.to(torch.uint8) << 3)
        | (ge2.to(torch.uint8) << 2)
        | (ge1.to(torch.uint8) << 1)
        | ge0.to(torch.uint8)
    )


def _bracket_lo_15(val: torch.Tensor, levels: tuple[float, ...]) -> torch.Tensor:
    """Find `lo in [0..14]` such that `val > levels[k]` matches the 4-step strict tree."""
    gt3 = val > levels[8]
    t2 = torch.where(gt3, levels[12], levels[4])
    gt2 = val > t2
    t1_lo = torch.where(gt2, levels[6], levels[2])
    t1_hi = torch.where(gt2, levels[14], levels[10])
    t1 = torch.where(gt3, t1_hi, t1_lo)
    gt1 = val > t1
    t0_0 = torch.where(gt1, levels[3], levels[1])
    t0_1 = torch.where(gt1, levels[7], levels[5])
    t0_2 = torch.where(gt1, levels[11], levels[9])
    t0_3 = torch.where(gt1, levels[15], levels[13])
    t0_lo = torch.where(gt2, t0_1, t0_0)
    t0_hi = torch.where(gt2, t0_3, t0_2)
    t0 = torch.where(gt3, t0_hi, t0_lo)
    gt0 = val > t0
    return (
        (gt3.to(torch.int64) << 3)
        | (gt2.to(torch.int64) << 2)
        | (gt1.to(torch.int64) << 1)
        | gt0.to(torch.int64)
    )


def quantize_nf4_sr_codes(
    x_f32: torch.Tensor, inv_scale: torch.Tensor, u_rand: torch.Tensor
) -> torch.Tensor:
    """NF4 stochastic rounding matching the Triton register tree and L1 LUT path bit-for-bit."""
    y = torch.clamp(x_f32 * inv_scale, -1.0, 1.0)
    lo = _bracket_lo_15(y, NF4_LEVELS_TUPLE)
    hi = lo + 1
    nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, x_f32.device)
    lo_val = nf4_tbl[lo]
    hi_val = nf4_tbl[hi]
    span = torch.clamp(hi_val - lo_val, min=1e-30)
    prob_hi = torch.clamp((y - lo_val) / span, 0.0, 1.0)
    chosen = torch.where(u_rand < prob_hi, hi, lo)
    return (chosen.to(torch.uint8)) & 0x0F


def dyn4_sr_prob_and_quant_nodiv(
    v_pos: torch.Tensor,
    sqrt_v_bc2: torch.Tensor,
    inv_den: torch.Tensor,
    inv_v_sc: torch.Tensor,
    scale_sqrt_bc2: torch.Tensor,
    inv_scale_sqrt_bc2: torch.Tensor,
    eps: float,
    u_rand: torch.Tensor,
    *,
    v_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical zero-elementwise-division Dyn4 preconditioner-space SR probability and code.

    Includes:
      - `d_r > d_l` guard for `eps`-dominated brackets (returns `prob_left = 1.0`).
      - Exact endpoint guard `v_bar >= hi_lvl` (or exact `v_pos == hi_lvl * v_scale` tie)
        returning `prob_left = 0.0`, eliminating spurious ~1e-6 downward flips (`P2-02`).
      - Optional exact `v_sc` avoids FP32 `1.0 / (1.0 / v_sc)` 1-ULP roundoff (e.g., at `v_sc=1e3`).
    """
    v_f32 = v_pos.to(dtype=torch.float32)
    inv_v_f32 = inv_v_sc.to(dtype=torch.float32)
    s_f32 = scale_sqrt_bc2.to(dtype=torch.float32)
    inv_s_f32 = inv_scale_sqrt_bc2.to(dtype=torch.float32)
    sqrt_v_f32 = sqrt_v_bc2.to(dtype=torch.float32)
    inv_den_f32 = inv_den.to(dtype=torch.float32)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=v_f32.device)

    v_bar = torch.clamp(v_f32 * inv_v_f32, 0.0, 1.0)
    lo = _bracket_lo_15(v_bar, DYN4_LEVELS_TUPLE)
    hi = lo + 1

    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, v_f32.device)
    sqrt_tbl = make_codebook_tensor(SQRT_DYN4_LEVELS_TUPLE, v_f32.device)
    inv_dsqrt_tbl = make_codebook_tensor(INV_DSQRT_DYN4_TUPLE, v_f32.device)

    lo_lvl = dyn4_tbl[lo]
    hi_lvl = dyn4_tbl[hi]
    sqrt_lo = sqrt_tbl[lo]
    sqrt_hi = sqrt_tbl[hi]
    inv_dsqrt = inv_dsqrt_tbl[lo]

    d_l = sqrt_lo * s_f32 + eps_t
    d_r = sqrt_hi * s_f32 + eps_t
    diff_r = sqrt_hi * s_f32 - sqrt_v_f32
    prob_raw = (inv_den_f32 * d_l) * (diff_r * inv_dsqrt) * inv_s_f32
    valid = (s_f32 > 1e-30) & (d_r > d_l)
    prob_left = torch.where(valid, torch.clamp(prob_raw, 0.0, 1.0), torch.ones_like(prob_raw))
    # Eliminate 1-ULP downward and upward flips on exact Dyn4 codebook levels.
    safe_v_sc = (
        v_sc.to(dtype=torch.float32)
        if v_sc is not None
        else torch.where(inv_v_f32 > 0.0, 1.0 / inv_v_f32, torch.zeros_like(inv_v_f32))
    )
    at_lo = (v_bar <= lo_lvl) | ((safe_v_sc > 0.0) & (v_f32 <= lo_lvl * safe_v_sc))
    at_hi = (v_bar >= hi_lvl) | ((safe_v_sc > 0.0) & (v_f32 >= hi_lvl * safe_v_sc))
    prob_left = torch.where(valid & at_lo, torch.ones_like(prob_left), prob_left)
    prob_left = torch.where(at_hi, torch.zeros_like(prob_left), prob_left)
    chosen = torch.where(u_rand.to(dtype=torch.float32) < prob_left, lo, hi)
    return (chosen.to(torch.uint8)) & 0x0F, prob_left


def quantize_dyn4_sr_codes(
    v_pos: torch.Tensor,
    sqrt_v_bc2: torch.Tensor,
    inv_den: torch.Tensor,
    inv_v_sc: torch.Tensor,
    scale_sqrt_bc2: torch.Tensor,
    inv_scale_sqrt_bc2: torch.Tensor,
    eps: float,
    u_rand: torch.Tensor,
) -> torch.Tensor:
    """Return quantized Dyn4 codes (`uint8` in `[0..15]`)."""
    codes, _ = dyn4_sr_prob_and_quant_nodiv(
        v_pos,
        sqrt_v_bc2,
        inv_den,
        inv_v_sc,
        scale_sqrt_bc2,
        inv_scale_sqrt_bc2,
        eps,
        u_rand,
    )
    return codes


def dyn4_sr_prob_and_quant_lut_ref(
    v_pos: torch.Tensor,
    v_scale: torch.Tensor,
    inv_sqrt_bc2: float,
    eps: float,
    u_rand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aligned LUT-style Dyn4 SR reference using identical FP32 bracket/scale/guard semantics."""
    v_f32 = v_pos.to(dtype=torch.float32)
    safe_s = torch.clamp(v_scale.to(dtype=torch.float32), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_v_sc = 1.0 / safe_s
    inv_sbc2_t = torch.tensor(inv_sqrt_bc2, dtype=torch.float32, device=v_f32.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=v_f32.device)
    sqrt_v_bc2 = torch.sqrt(torch.clamp(v_f32, min=0.0)) * inv_sbc2_t
    inv_den = 1.0 / (sqrt_v_bc2 + eps_t)
    scale_sqrt_bc2 = torch.sqrt(safe_s) * inv_sbc2_t
    inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)
    return dyn4_sr_prob_and_quant_nodiv(
        v_f32,
        sqrt_v_bc2,
        inv_den,
        inv_v_sc,
        scale_sqrt_bc2,
        inv_scale_sqrt_bc2,
        eps,
        u_rand,
        v_sc=safe_s,
    )


def dyn4_sr_prob_and_quant_l1_nodiv_cpu(
    v_pos: torch.Tensor,
    v_scale: torch.Tensor,
    inv_sqrt_bc2: float,
    eps: float,
    u_rand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU mirror of the Triton v3 L1-cached 256 B packed table Dyn4 SR path."""
    packed_tbl, sqrt_pair_u64 = build_l1_tables(v_pos.device)
    v_f32 = v_pos.to(dtype=torch.float32)
    safe_s = torch.clamp(v_scale.to(dtype=torch.float32), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_v_sc = 1.0 / safe_s
    inv_sbc2_t = torch.tensor(inv_sqrt_bc2, dtype=torch.float32, device=v_f32.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=v_f32.device)
    sqrt_v_bc2 = torch.sqrt(torch.clamp(v_f32, min=0.0)) * inv_sbc2_t
    inv_den = 1.0 / (sqrt_v_bc2 + eps_t)
    scale_sqrt_bc2 = torch.sqrt(safe_s) * inv_sbc2_t
    inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)

    v_bar = torch.clamp(v_f32 * inv_v_sc, 0.0, 1.0)
    lo = _bracket_lo_15(v_bar, DYN4_LEVELS_TUPLE)
    hi = lo + 1

    lo_lvl = packed_tbl[16 + lo]
    hi_lvl = packed_tbl[16 + hi]
    pair_u64 = sqrt_pair_u64[lo]
    sqrt_lo = (pair_u64 & 0xFFFFFFFF).to(dtype=torch.int32).view(torch.float32)
    sqrt_hi = ((pair_u64 >> 32) & 0xFFFFFFFF).to(dtype=torch.int32).view(torch.float32)
    inv_dsqrt = packed_tbl[48 + lo]

    d_l = sqrt_lo * scale_sqrt_bc2 + eps_t
    d_r = sqrt_hi * scale_sqrt_bc2 + eps_t
    diff_r = sqrt_hi * scale_sqrt_bc2 - sqrt_v_bc2
    prob_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = torch.where(valid, torch.clamp(prob_raw, 0.0, 1.0), torch.ones_like(prob_raw))
    at_lo = (v_bar <= lo_lvl) | (v_f32 <= lo_lvl * safe_s)
    at_hi = (v_bar >= hi_lvl) | (v_f32 >= hi_lvl * safe_s)
    prob_left = torch.where(valid & at_lo, torch.ones_like(prob_left), prob_left)
    prob_left = torch.where(at_hi, torch.zeros_like(prob_left), prob_left)
    chosen = torch.where(u_rand.to(dtype=torch.float32) < prob_left, lo, hi)
    return (chosen.to(torch.uint8)) & 0x0F, prob_left


def build_l1_tables(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cache-aligned `(packed_f32_tbl, sqrt_pair_u64_tbl)` on `device`."""
    packed = torch.zeros(64, dtype=torch.float32, device=device)
    packed[0:16] = make_codebook_tensor(NF4_LEVELS_TUPLE, device)
    packed[16:32] = make_codebook_tensor(DYN4_LEVELS_TUPLE, device)
    sqrt_t = make_codebook_tensor(SQRT_DYN4_LEVELS_TUPLE, device)
    packed[32:48] = sqrt_t
    packed[48:64] = make_codebook_tensor(INV_DSQRT_DYN4_TUPLE, device)

    sqrt_bits = sqrt_t.view(torch.int32).to(dtype=torch.int64) & _U32_MASK
    pairs = torch.zeros(16, dtype=torch.int64, device=device)
    pairs[:15] = sqrt_bits[:15] | (sqrt_bits[1:16] << 32)
    pairs[15] = sqrt_bits[15] | (sqrt_bits[15] << 32)
    return packed, pairs


def quantize_nf4_block128(
    x: torch.Tensor,
    *,
    u_rand: torch.Tensor | None = None,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor into block-128 nibble-packed NF4 + FP32 absmax scale (clamped to FLT_MAX)."""
    flat = x.reshape(-1).to(dtype=torch.float32)
    numel = flat.numel()
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    padded = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    blocks = padded.view(n_blk, block_size)
    scale = torch.clamp(blocks.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_scale = (1.0 / scale).view(n_blk, 1)
    if u_rand is None:
        codes = quantize_nf4_rtn_codes(blocks, inv_scale)
    else:
        u_flat = u_rand.reshape(-1).to(device=x.device, dtype=torch.float32)
        u_pad = torch.nn.functional.pad(u_flat, (0, pad)) if pad else u_flat
        codes = quantize_nf4_sr_codes(blocks, inv_scale, u_pad.view(n_blk, block_size))
    return pack_uint4(codes), scale.contiguous()


def is_quantizable_tensor(
    p: torch.Tensor,
    *,
    min_numel: int = ADAMW4BIT_MIN_NUMEL,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> bool:
    """Return True if tensor meets minimum size and block-128 divisibility rules."""
    n = p.numel()
    return n >= min_numel and (n % block_size == 0)
