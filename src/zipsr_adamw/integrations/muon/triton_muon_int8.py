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
"""Row-wise block-128 INT8 Muon momentum prepare & Philox-7 BF16 SR writeback kernels.

Guardrails:
  - `NEG-MM-01`: Strictly NO 4-bit Muon momentum anywhere in this module.
  - `MuonQ` (`2605.11396v2` Appendix E): INT8 momentum uses **deterministic RTN**;
    Philox-4x32-7 stochastic rounding is applied **strictly to BF16 weights**.
  - `Shard(0)` invariance: row-wise `[R, cdiv(C, 128)]` scales eliminate cross-row bleeding
    so FSDP2 `Shard(0)` and DCP `2->1` / `2->4` resharding work natively via `DTensor`.
"""

from __future__ import annotations

import math

import torch

from ...kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    tl,
    triton,
    triton_launch_kwargs,
)
from ...kernels.philox_sr import (
    _fp32_to_bf16_sr_u16_triton,
    _philox4x32_scalar_hi,
)
from ...quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32
from ...seed import to_signed_i64

MUON_INT8_BLOCK_SIZE: int = 128
_VALID_SCALE_DTYPES: tuple[str, ...] = ("fp32", "e8m0")


def _validate_scale_dtype(scale_dtype: str) -> str:
    if scale_dtype not in _VALID_SCALE_DTYPES:
        raise ValueError(
            f"Unsupported muon_scale_dtype={scale_dtype!r}; expected one of {_VALID_SCALE_DTYPES}"
        )
    return scale_dtype


def decode_e8m0_to_f32(e8m0_u8: torch.Tensor) -> torch.Tensor:
    """Decode unsigned E8M0 exponent bytes (`s = 2^(byte - 127)`) to FP32."""
    exp = e8m0_u8.to(dtype=torch.int32) - 127
    return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)


_F32_MIN_NORMAL: float = 1.1754943508222875e-38  # 2^-126 (e8m0 = 1)
_E8M0_MIN_SCALE: float = 5.877471754111438e-39  # 2^-127 (e8m0 = 0)


def encode_f32_to_e8m0(scale_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode positive FP32 scales to E8M0 power-of-2 ceil bytes (`uint8`) and effective FP32 scale."""
    s_f32 = scale_f32.to(dtype=torch.float32)
    safe = torch.clamp(s_f32, min=_F32_MIN_NORMAL)
    exp_normal = torch.clamp(torch.ceil(torch.log2(safe)) + 127.0, min=0.0, max=254.0)
    exp_biased = torch.where(s_f32 <= _E8M0_MIN_SCALE, torch.zeros_like(exp_normal), exp_normal).to(
        dtype=torch.uint8
    )
    eff = decode_e8m0_to_f32(exp_biased)
    return exp_biased, eff


def _muon_int8_prepare_ref(
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    is_first: bool = False,
    scale_dtype: str = "fp32",
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-PyTorch bit-exact reference for row-wise block-128 INT8 RTN Muon momentum prepare.

    Updates `m_q`, `m_scale`, and `out_bf16` in-place and returns `out_bf16`.
    """
    _validate_scale_dtype(scale_dtype)
    if g.ndim != 2 or m_q.ndim != 2 or m_scale.ndim != 2 or out_bf16.ndim != 2:
        raise ValueError("muon_int8_prepare expects 2D tensors (g, m_q, m_scale, out_bf16).")
    rows, cols = g.shape
    n_blk = (cols + block_size - 1) // block_size
    if (
        m_q.shape != (rows, cols)
        or out_bf16.shape != (rows, cols)
        or m_scale.shape != (rows, n_blk)
    ):
        raise ValueError(
            f"Shape mismatch: g={tuple(g.shape)}, m_q={tuple(m_q.shape)}, "
            f"m_scale={tuple(m_scale.shape)}, out_bf16={tuple(out_bf16.shape)}"
        )

    g_f32 = g.detach().to(dtype=torch.float32)
    b = float(beta)
    one_m_b = 1.0 - b
    pad = n_blk * block_size - cols

    if is_first:
        m_prev = torch.zeros((rows, cols), dtype=torch.float32, device=g.device)
    else:
        s_prev = (
            decode_e8m0_to_f32(m_scale).to(device=g.device)
            if scale_dtype == "e8m0"
            else m_scale.to(device=g.device, dtype=torch.float32)
        )
        m_q_pad = (
            torch.nn.functional.pad(m_q.to(dtype=torch.float32), (0, pad))
            if pad
            else m_q.to(dtype=torch.float32)
        )
        m_prev_pad = m_q_pad.view(rows, n_blk, block_size) * s_prev.view(rows, n_blk, 1)
        m_prev = m_prev_pad.reshape(rows, n_blk * block_size)[:, :cols]

    m_new = b * m_prev + one_m_b * g_f32

    if pad:
        m_pad = torch.nn.functional.pad(m_new, (0, pad))
        mask_row = torch.arange(n_blk * block_size, device=g.device) < cols
        m_blk = (m_pad * mask_row.view(1, -1)).view(rows, n_blk, block_size)
    else:
        m_blk = m_new.view(rows, n_blk, block_size)

    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0

    if scale_dtype == "e8m0":
        s_for_e8 = torch.where(is_zero, torch.ones_like(amax), amax / 127.0)
        e8m0_u8, s_eff = encode_f32_to_e8m0(s_for_e8)
        e8m0_u8 = torch.where(is_zero, torch.full_like(e8m0_u8, 127), e8m0_u8)
        s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
        m_scale.copy_(e8m0_u8.to(device=m_scale.device, dtype=m_scale.dtype))
    else:
        s_eff = torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30))
        m_scale.copy_(s_eff.to(device=m_scale.device, dtype=m_scale.dtype))

    # Deterministic symmetric INT8 IEEE-754 ties-to-even rint (per MuonQ Appendix E: NO SR on momentum).
    scaled = torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)
    q_blk = torch.clamp(torch.round(scaled), -127.0, 127.0).to(dtype=torch.int8)
    m_q.copy_(q_blk.reshape(rows, n_blk * block_size)[:, :cols].to(device=m_q.device))

    upd_in = (one_m_b * g_f32 + b * m_new) if nesterov else m_new
    out_bf16.copy_(upd_in.to(device=out_bf16.device, dtype=torch.bfloat16))
    return out_bf16


def _muon_bf16_sr_writeback_ref(
    p: torch.Tensor,
    ortho: torch.Tensor,
    *,
    lr: float,
    eff_lr: float,
    weight_decay: float,
    base_seed: int,
    step_counter: int,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
) -> torch.Tensor:
    """Pure-PyTorch reference for decoupled WD + Philox-4x32-7 BF16 SR weight writeback."""
    if p.shape != ortho.shape:
        raise ValueError(f"Shape mismatch: p={tuple(p.shape)}, ortho={tuple(ortho.shape)}")
    p_f32 = p.detach().to(dtype=torch.float32)
    o_f32 = ortho.detach().to(dtype=torch.float32, device=p.device)
    decay = 1.0 - float(lr) * float(weight_decay)
    if float(eff_lr) == 0.0:
        if decay == 1.0:
            return p
        w_ideal = p_f32 * decay
    else:
        w_ideal = p_f32 * decay - float(eff_lr) * o_f32

    if p.dtype == torch.bfloat16:
        offsets = torch.arange(p.numel(), dtype=torch.int64, device=p.device)
        ctr0, _c1, _c2, _c3 = philox4x32(
            int(base_seed),
            offsets,
            step_counter=int(step_counter),
            n_rounds=int(philox_rounds),
        )
        r16 = ctr0 & 0xFFFF
        w_out = fp32_to_bf16_sr_u16(w_ideal.reshape(-1), r16).view(p.shape)
        p.copy_(w_out)
    else:
        p.copy_(w_ideal.to(dtype=p.dtype))
    return p


@_triton_jit
def _muon_int8_momentum_prepare_kernel(
    g_ptr,
    mq_ptr,
    ms_ptr,
    out_ptr,
    rows,
    cols,
    n_blk,
    beta,
    one_m_beta,
    IS_FIRST: tl.constexpr,
    NESTEROV: tl.constexpr,
    IS_E8M0: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    bc = tl.program_id(1).to(tl.int64)
    cols_64 = tl.zeros((), dtype=tl.int64) + cols
    n_blk_64 = tl.zeros((), dtype=tl.int64) + n_blk
    rows_64 = tl.zeros((), dtype=tl.int64) + rows
    c_offs = bc * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = (r < rows_64) & (c_offs < cols_64)
    base_idx = r * cols_64 + c_offs
    s_idx = r * n_blk_64 + bc

    g_val = tl.load(g_ptr + base_idx, mask=mask, other=0.0).to(tl.float32)
    if IS_FIRST:
        m_prev = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        mq_prev = tl.load(mq_ptr + base_idx, mask=mask, other=0).to(tl.float32)
        if IS_E8M0:
            exp_u8 = tl.load(ms_ptr + s_idx, mask=(r < rows_64) & (bc < n_blk_64), other=127).to(
                tl.int32
            )
            s_prev = tl.where(exp_u8 == 0, 1.0, tl.math.exp2((exp_u8 - 127).to(tl.float32)))
            # Guard 2^-127 (subnormal) against CUDA ex2.approx.ftz.f32 / ROCm FTZ flush using normal 2^-126.
            m_prev = tl.where(
                exp_u8 == 0, (mq_prev * 1.1754943508222875e-38) * 0.5, mq_prev * s_prev
            )
        else:
            s_prev = tl.load(ms_ptr + s_idx, mask=(r < rows_64) & (bc < n_blk_64), other=1.0).to(
                tl.float32
            )
            m_prev = mq_prev * s_prev

    m_new = beta * m_prev + one_m_beta * g_val
    abs_m = tl.where(mask, tl.abs(m_new), 0.0)
    amax = tl.max(abs_m, axis=0)
    is_zero = amax == 0.0

    if IS_E8M0:
        raw_s = amax / 127.0
        s_normal = tl.maximum(raw_s, 1.1754943508222875e-38)
        exp_normal = tl.minimum(tl.maximum(tl.ceil(tl.math.log2(s_normal)) + 127.0, 0.0), 254.0)
        exp_b = tl.where(raw_s <= 5.877471754111438e-39, 0.0, exp_normal)
        exp_i = tl.where(is_zero, 127, exp_b.to(tl.int32))
        s_safe = tl.where(is_zero | (exp_i == 0), 1.0, tl.math.exp2((exp_i - 127).to(tl.float32)))
        tl.store(ms_ptr + s_idx, exp_i.to(tl.uint8), mask=(r < rows_64) & (bc < n_blk_64))
        # Avoid dividing by subnormal 2^-127 under FTZ: multiply by normal 2^127 (0x7f000000).
        raw_scaled = tl.where(exp_i == 0, m_new * 1.7014118346046923e38, m_new / s_safe)
    else:
        s_eff = tl.where(is_zero, 1.0, tl.maximum(amax / 127.0, 1e-30))
        tl.store(ms_ptr + s_idx, s_eff.to(tl.float32), mask=(r < rows_64) & (bc < n_blk_64))
        raw_scaled = m_new / s_eff

    scaled = tl.minimum(tl.maximum(raw_scaled, -127.0), 127.0)
    # Cross-backend pure-Triton IEEE-754 ties-to-even rint (avoids absent tl.math.rint & CUDA-only libdevice.rint).
    f_val = tl.floor(scaled)
    diff = scaled - f_val
    is_odd = (f_val.to(tl.int32) & 1) != 0
    r_val = tl.where((diff > 0.5) | ((diff == 0.5) & is_odd), f_val + 1.0, f_val)
    q_new = tl.minimum(tl.maximum(r_val, -127.0), 127.0).to(tl.int8)
    tl.store(mq_ptr + base_idx, q_new, mask=mask)

    upd_in = (one_m_beta * g_val + beta * m_new) if NESTEROV else m_new
    tl.store(out_ptr + base_idx, upd_in.to(tl.bfloat16), mask=mask)


@_triton_jit
def _muon_bf16_sr_writeback_kernel(
    p_ptr,
    o_ptr,
    numel,
    decay,
    eff_lr,
    seed_u64,
    step_lo,
    step_hi,
    N_ROUNDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < (tl.zeros((), dtype=tl.int64) + numel)
    p_f32 = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    o_f32 = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    upd = tl.where(eff_lr == 0.0, tl.zeros([BLOCK], dtype=tl.float32), eff_lr * o_f32)
    w_ideal = p_f32 * decay - upd
    c0_u32 = (offs & 0xFFFFFFFF).to(tl.uint32)
    c1_s = ((tile_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_val = tl.full((), seed_u64, dtype=tl.int64).to(tl.uint64)
    c2_s = tl.full((), step_lo, dtype=tl.uint32)
    c3_s = tl.full((), step_hi, dtype=tl.uint32)
    ctr0, _c1, _c2, _c3 = _philox4x32_scalar_hi(
        seed_val,
        c0_u32,
        c1_s,
        c2_s,
        c3_s,
        N_ROUNDS=N_ROUNDS,
        VEC_LEN=BLOCK,
    )
    r16 = ctr0 & 0xFFFF
    w_bf16 = _fp32_to_bf16_sr_u16_triton(w_ideal, r16)
    tl.store(p_ptr + offs, w_bf16, mask=mask)


def launch_muon_int8_prepare(
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    is_first: bool = False,
    scale_dtype: str = "fp32",
    use_triton: bool = True,
) -> torch.Tensor:
    """Launch fused Triton INT8 Muon momentum prepare on GPU, or exact CPU reference fallback."""
    _validate_scale_dtype(scale_dtype)
    if (
        use_triton
        and TRITON_ZIPSR_AVAILABLE
        and g.device.type in ("cuda", "xpu")
        and g.is_contiguous()
        and m_q.is_contiguous()
        and m_scale.is_contiguous()
        and out_bf16.is_contiguous()
    ):
        rows, cols = g.shape
        n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
        lk = triton_launch_kwargs(g.device, kernel_fn=_muon_int8_momentum_prepare_kernel)
        _muon_int8_momentum_prepare_kernel[(rows, n_blk)](
            g,
            m_q,
            m_scale,
            out_bf16,
            rows,
            cols,
            n_blk,
            float(beta),
            1.0 - float(beta),
            IS_FIRST=bool(is_first),
            NESTEROV=bool(nesterov),
            IS_E8M0=(scale_dtype == "e8m0"),
            BLOCK_C=MUON_INT8_BLOCK_SIZE,
            **lk,
        )
        return out_bf16
    return _muon_int8_prepare_ref(
        g,
        m_q,
        m_scale,
        out_bf16,
        beta=beta,
        nesterov=nesterov,
        is_first=is_first,
        scale_dtype=scale_dtype,
    )


def launch_muon_bf16_sr_writeback(
    p: torch.Tensor,
    ortho: torch.Tensor,
    *,
    lr: float,
    eff_lr: float,
    weight_decay: float,
    base_seed: int,
    step_counter: int,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_triton: bool = True,
) -> torch.Tensor:
    """Launch fused Triton Philox-7 BF16 SR writeback on GPU, or exact CPU reference fallback."""
    if float(eff_lr) == 0.0 and float(lr) * float(weight_decay) == 0.0:
        return p
    if (
        use_triton
        and TRITON_ZIPSR_AVAILABLE
        and p.device.type in ("cuda", "xpu")
        and p.dtype == torch.bfloat16
        and p.is_contiguous()
        and ortho.is_contiguous()
    ):
        numel = p.numel()
        if numel == 0:
            return p
        block = 256
        grid = (triton.cdiv(numel, block),)
        seed_i64 = to_signed_i64(int(base_seed))
        st_u64 = int(step_counter) & 0xFFFFFFFFFFFFFFFF
        step_lo = st_u64 & 0xFFFFFFFF
        step_hi = (st_u64 >> 32) & 0xFFFFFFFF
        lk = triton_launch_kwargs(p.device, kernel_fn=_muon_bf16_sr_writeback_kernel)
        _muon_bf16_sr_writeback_kernel[grid](
            p,
            ortho,
            numel,
            1.0 - float(lr) * float(weight_decay),
            float(eff_lr),
            seed_i64,
            step_lo,
            step_hi,
            N_ROUNDS=int(philox_rounds),
            BLOCK=block,
            **lk,
        )
        return p
    return _muon_bf16_sr_writeback_ref(
        p,
        ortho,
        lr=lr,
        eff_lr=eff_lr,
        weight_decay=weight_decay,
        base_seed=base_seed,
        step_counter=step_counter,
        philox_rounds=philox_rounds,
    )


def compute_muon_trunk_bytes_per_param(
    rows: int,
    cols: int,
    *,
    muon_momentum_mode: str = "int8_block128",
    muon_weight_mode: str = "bf16_sr",
    muon_scale_dtype: str = "fp32",
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> float:
    """Analytical persistent bytes/param for a 2D Muon trunk tensor."""
    numel = max(1, int(rows) * int(cols))
    w_bytes = numel * (2 if muon_weight_mode == "bf16_sr" else 4)
    if muon_momentum_mode == "fp32":
        m_bytes = numel * 4
    elif muon_momentum_mode == "int8_block128":
        n_blk = math.ceil(int(cols) / int(block_size))
        s_elem = 1 if muon_scale_dtype == "e8m0" else 4
        m_bytes = numel * 1 + int(rows) * n_blk * s_elem
    else:
        raise ValueError(f"Unsupported muon_momentum_mode={muon_momentum_mode!r}")
    return float(w_bytes + m_bytes) / float(numel)
