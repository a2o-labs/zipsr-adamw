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
from ...runtime.delta_sync import DELTA_MODE_SIGNED_ULP_MOD16, bf16_to_mono_u16
from ...runtime.kernels.triton_delta_epilogue import (
    DELTA_MODE_MONO_TRIT_1ULP,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
)
from ...seed import to_signed_i64

MUON_INT8_BLOCK_SIZE: int = 128
_I32_MAX: int = (1 << 31) - 1
_VALID_SCALE_DTYPES: tuple[str, ...] = ("fp32", "e8m0")
_VALID_MUON_EPILOGUES: frozenset[int] = frozenset({0, 4})
_VALID_MUON_DELTA_MODES: frozenset[int] = frozenset(
    {
        DELTA_MODE_OVERWRITE_U16,
        DELTA_MODE_XOR_U16,
        DELTA_MODE_MONO_TRIT_1ULP,
        DELTA_MODE_SIGNED_ULP_MOD16,
    }
)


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
    """Encode positive FP32 scales to exact bit-level IEEE-754 RCEIL E8M0 bytes (`uint8`)."""
    s_f32 = scale_f32.to(dtype=torch.float32)
    is_special = (~torch.isfinite(s_f32)) | (s_f32 <= 0.0)
    is_pos_inf = torch.isposinf(s_f32)
    safe = torch.where(is_special, torch.ones_like(s_f32), s_f32)
    u = safe.view(torch.int32)
    exp_bits = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    normal_e = exp_bits + (mant != 0).to(dtype=torch.int32)
    sub_e = (u > 0x00400000).to(dtype=torch.int32)
    raw_e = torch.where(exp_bits == 0, sub_e, normal_e)
    raw_e = torch.clamp(raw_e, min=0, max=254)
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, 254), raw_e)
    raw_e = torch.where(is_special & (~is_pos_inf), torch.zeros_like(raw_e), raw_e)
    exp_biased = raw_e.to(dtype=torch.uint8)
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


def _validate_muon_epilogue(
    epilogue: int,
    delta_mode: int,
    delta_buffers: DeltaBuffers | None,
    p: torch.Tensor,
    ortho: torch.Tensor,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> tuple[int, int]:
    """Validate Muon writeback shape/device and `epilogue=4` delta buffer contracts.

    Delta mode contracts:
      - `DELTA_MODE_OVERWRITE_U16 (0)`: flat `int32` index + absolute `uint16` BF16 bits.
      - `DELTA_MODE_XOR_U16 (1)`: flat `int32` index + `w_old ^ w_new` `uint16`.
      - `DELTA_MODE_MONO_TRIT_1ULP (2)`: **ZDR1 absolute-on-escape** (`int64` packed
        `blk_id_64 << 11 | esc << 7 | bk << 8 | local_rank`; emits `du + 16` when
        `|du| < 16`, or absolute `w_new_u16` when `|du| >= 16`). Not invertible without
        `w_old` on escape slots.
      - `DELTA_MODE_SIGNED_ULP_MOD16 (3)`: flat `int32` index + Abelian `Z/65536Z`
        invertible `(mono(w_new) - mono(w_old)) & 0xFFFF` matching `zdr2_abelian_codec.py`.
    """
    if p.shape != ortho.shape:
        raise ValueError(f"Shape mismatch: p={tuple(p.shape)}, ortho={tuple(ortho.shape)}")
    if p.device != ortho.device:
        raise ValueError(f"Device mismatch: p={p.device} vs ortho={ortho.device}")
    ep = int(epilogue)
    dm = int(delta_mode)
    if ep not in _VALID_MUON_EPILOGUES:
        raise ValueError(
            f"Unsupported Muon epilogue={ep}; expected {sorted(_VALID_MUON_EPILOGUES)}."
        )
    if dm not in _VALID_MUON_DELTA_MODES:
        raise ValueError(
            f"Unsupported Muon delta_mode={dm}; expected {sorted(_VALID_MUON_DELTA_MODES)}."
        )
    if ep == 4:
        if delta_buffers is None:
            raise ValueError("delta_buffers is required when epilogue=4.")
        if p.dtype != torch.bfloat16:
            raise TypeError(f"Muon epilogue=4 requires bfloat16 param, got {p.dtype}.")
        cap = int(delta_buffers.max_entries)
        if cap < 0 or cap > _I32_MAX:
            raise ValueError(f"delta_buffers.max_entries={cap} outside [0, {_I32_MAX}].")
        if dm != DELTA_MODE_MONO_TRIT_1ULP and p.numel() > _I32_MAX:
            raise ValueError(
                f"delta_mode={dm} emits int32 flat indices; numel={p.numel()} exceeds {_I32_MAX}."
            )
        dev = p.device
        for nm, buf, exp_dt, min_ne, exact_ne in (
            (
                "idx_i32",
                delta_buffers.idx_i32,
                torch.int64 if dm == DELTA_MODE_MONO_TRIT_1ULP else torch.int32,
                cap,
                None,
            ),
            ("val_u16", delta_buffers.val_u16, torch.uint16, cap, None),
            ("cursor_i32", delta_buffers.cursor_i32, torch.int32, 1, 1),
            ("overflow_i32", delta_buffers.overflow_i32, torch.int32, 1, 1),
        ):
            if buf.device != dev:
                raise ValueError(f"delta_buffers.{nm} device mismatch: {buf.device} vs {dev}.")
            if not buf.is_contiguous():
                raise ValueError(f"delta_buffers.{nm} must be contiguous.")
            if buf.dtype != exp_dt:
                raise TypeError(
                    f"delta_buffers.{nm} requires dtype {exp_dt} for delta_mode={dm}, got {buf.dtype}."
                )
            if exact_ne is not None and buf.numel() != exact_ne:
                raise ValueError(f"delta_buffers.{nm} numel must be {exact_ne}, got {buf.numel()}.")
            if buf.numel() < min_ne:
                raise ValueError(
                    f"delta_buffers.{nm} too small: numel={buf.numel()}, need >= {min_ne}."
                )
        if dm == DELTA_MODE_MONO_TRIT_1ULP:
            if block_size > 128:
                raise ValueError(
                    f"DELTA_MODE_MONO_TRIT_1ULP requires block_size <= 128, got {block_size}."
                )
            cnt_b = delta_buffers.cnt_b_u8
            if cnt_b is None:
                raise ValueError("DELTA_MODE_MONO_TRIT_1ULP requires delta_buffers.cnt_b_u8.")
            if cnt_b.device != dev:
                raise ValueError(
                    f"delta_buffers.cnt_b_u8 device mismatch: {cnt_b.device} vs {dev}."
                )
            if not cnt_b.is_contiguous():
                raise ValueError("delta_buffers.cnt_b_u8 must be contiguous.")
            if cnt_b.dtype != torch.uint8:
                raise TypeError(f"delta_buffers.cnt_b_u8 requires dtype uint8, got {cnt_b.dtype}.")
            n_blk = (p.numel() + block_size - 1) // block_size
            if cnt_b.numel() < n_blk * 8:
                raise ValueError(f"cnt_b_u8 too small: got {cnt_b.numel()}, need >= {n_blk * 8}.")
    return ep, dm


def _emit_muon_delta_ref(
    old_u16: torch.Tensor,
    new_u16: torch.Tensor,
    delta_buffers: DeltaBuffers,
    *,
    delta_mode: int,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> None:
    """Bit-exact CPU reference for in-register Muon `EPILOGUE=4` delta modes 0/1/2/3.

    Mode 2 emits ZDR1 absolute-on-escape (`w_new_u16` when `|du| >= 16`); mode 3 emits
    Abelian `Z/65536Z` invertible `du_mod16` matching `zdr2_abelian_codec.py`.
    """
    n_el = int(old_u16.numel())
    if n_el == 0:
        return
    old_i32 = old_u16.to(torch.int32)
    new_i32 = new_u16.to(torch.int32)
    dirty_mask = old_i32 != new_i32
    cap = int(delta_buffers.max_entries)

    if delta_mode == DELTA_MODE_MONO_TRIT_1ULP:
        assert delta_buffers.cnt_b_u8 is not None
        e_base = int(delta_buffers.e_base)
        n_blk = (n_el + block_size - 1) // block_size
        cnt_out = delta_buffers.cnt_b_u8
        idx_list: list[int] = []
        val_list: list[int] = []
        # Process strictly per Block-128 matching Triton kernel layout.
        old_list = old_i32.tolist()
        new_list = new_i32.tolist()
        for blk_id in range(n_blk):
            start = blk_id * block_size
            end = min(start + block_size, n_el)
            bucket_counts = [0] * 8
            for local_i in range(end - start):
                ov = old_list[start + local_i]
                nv = new_list[start + local_i]
                eo = (ov >> 7) & 0xFF
                bk = min(max(eo - e_base, 0), 7)
                local_rank = bucket_counts[bk]
                bucket_counts[bk] = local_rank + 1
                if ov != nv:
                    mo = (ov ^ 0x8000) if (ov & 0x8000) == 0 else (ov ^ 0xFFFF)
                    mn = (nv ^ 0x8000) if (nv & 0x8000) == 0 else (nv ^ 0xFFFF)
                    du = mn - mo
                    esc = 1 if abs(du) >= 16 else 0
                    packed_idx = (blk_id << 11) | (esc << 7) | (bk << 8) | local_rank
                    emit_val = nv if esc else ((du + 16) & 0xFFFF)
                    idx_list.append(packed_idx)
                    val_list.append(emit_val)
            cnt_base = blk_id * 8
            for bk in range(8):
                cnt_out[cnt_base + bk] = bucket_counts[bk]
        n_new = len(idx_list)
        if n_new == 0:
            return
        base = int(delta_buffers.cursor_i32.item())
        if base >= 0 and (base + n_new) <= _I32_MAX:
            delta_buffers.cursor_i32.fill_(base + n_new)
        else:
            delta_buffers.overflow_i32.fill_(1)
            return
        if base >= 0 and (base + n_new) <= cap:
            dev = delta_buffers.idx_i32.device
            delta_buffers.idx_i32[base : base + n_new].copy_(
                torch.tensor(idx_list, dtype=torch.int64, device=dev)
            )
            delta_buffers.val_u16[base : base + n_new].copy_(
                torch.tensor(val_list, dtype=torch.uint16, device=dev)
            )
        else:
            delta_buffers.overflow_i32.fill_(1)
        return

    dirty_idx = torch.nonzero(dirty_mask, as_tuple=False).flatten().to(torch.int32)
    n_new = int(dirty_idx.numel())
    if n_new == 0:
        return
    base = int(delta_buffers.cursor_i32.item())
    if base >= 0 and (base + n_new) <= _I32_MAX:
        delta_buffers.cursor_i32.fill_(base + n_new)
    else:
        delta_buffers.overflow_i32.fill_(1)
        return
    if base >= 0 and (base + n_new) <= cap:
        d_l = dirty_idx.to(torch.int64)
        o_sel = old_i32.index_select(0, d_l)
        n_sel = new_i32.index_select(0, d_l)
        if delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
            emit_u16 = (
                (
                    bf16_to_mono_u16(n_sel.to(torch.uint16))
                    - bf16_to_mono_u16(o_sel.to(torch.uint16))
                )
                & 0xFFFF
            ).to(torch.uint16)
        elif delta_mode == DELTA_MODE_XOR_U16:
            emit_u16 = (o_sel ^ n_sel).to(torch.uint16)
        else:
            emit_u16 = n_sel.to(torch.uint16)
        delta_buffers.idx_i32[base : base + n_new].copy_(dirty_idx.to(delta_buffers.idx_i32.device))
        delta_buffers.val_u16[base : base + n_new].copy_(emit_u16.to(delta_buffers.val_u16.device))
    else:
        delta_buffers.overflow_i32.fill_(1)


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
    epilogue: int = 0,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    delta_buffers: DeltaBuffers | None = None,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-PyTorch reference for decoupled WD + Philox-4x32-7 BF16 SR weight writeback."""
    ep, dm = _validate_muon_epilogue(
        epilogue, delta_mode, delta_buffers, p, ortho, block_size=block_size
    )
    old_u16_copy = (
        p.detach().reshape(-1).view(torch.uint16).clone()
        if (ep == 4 and p.dtype == torch.bfloat16)
        else None
    )
    p_f32 = p.detach().to(dtype=torch.float32)
    o_f32 = ortho.detach().to(dtype=torch.float32, device=p.device)
    decay = 1.0 - float(lr) * float(weight_decay)
    if float(eff_lr) == 0.0 and decay == 1.0:
        if ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP and old_u16_copy is not None:
            assert delta_buffers is not None
            _emit_muon_delta_ref(
                old_u16_copy,
                old_u16_copy,
                delta_buffers,
                delta_mode=dm,
                block_size=block_size,
            )
        return p
    if float(eff_lr) == 0.0:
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
        if ep == 4 and old_u16_copy is not None:
            assert delta_buffers is not None
            _emit_muon_delta_ref(
                old_u16_copy,
                w_out.detach().reshape(-1).view(torch.uint16),
                delta_buffers,
                delta_mode=dm,
                block_size=block_size,
            )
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
        is_ftz_zero = amax <= (127.0 * 5.877471754111438e-39)
        raw_s = tl.div_rn(amax, 127.0)
        safe_s = tl.where(is_zero | is_ftz_zero, 1.0, raw_s)
        u_s = safe_s.to(tl.uint32, bitcast=True)
        exp_bits = (u_s >> 23) & 0xFF
        mant = u_s & 0x7FFFFF
        normal_e = exp_bits.to(tl.int32) + tl.where(mant != 0, 1, 0)
        sub_e = tl.where(u_s > 0x00400000, 1, 0)
        raw_e = tl.where(exp_bits == 0, sub_e, normal_e)
        raw_e = tl.minimum(tl.maximum(raw_e, 0), 254)
        exp_b = tl.where(is_ftz_zero, 0, raw_e)
        exp_i = tl.where(is_zero, 127, exp_b)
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
    delta_idx_ptr=None,
    delta_val_ptr=None,
    delta_cursor_ptr=None,
    delta_ovf_ptr=None,
    delta_max_entries=0,
    delta_cnt_b_ptr=None,
    delta_e_base=120,
    N_ROUNDS: tl.constexpr = 7,
    BLOCK: tl.constexpr = 256,
    EPILOGUE: tl.constexpr = 0,
    DELTA_MODE: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < (tl.zeros((), dtype=tl.int64) + numel)
    # Single raw BF16 load kept in registers for zero-W_old HBM read delta emission.
    p_raw = tl.load(p_ptr + offs, mask=mask, other=0.0)
    p_f32 = p_raw.to(tl.float32)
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
    if EPILOGUE == 4:
        _w_old_bits = p_raw.to(tl.uint16, bitcast=True)
        _w_new_bits = w_bf16.to(tl.uint16, bitcast=True)
        _dm = ((_w_old_bits ^ _w_new_bits) != 0) & mask
        _di = _dm.to(tl.int32)
        _bc = tl.sum(_di, axis=0)
        if DELTA_MODE == 2:
            _eo = (_w_old_bits.to(tl.int32) >> 7) & 0xFF
            _bklrk = tl.zeros([BLOCK], dtype=tl.int32)
            for _k in tl.static_range(8):
                _bm = tl.minimum(tl.maximum(_eo - delta_e_base, 0), 7) == _k
                _ik = (_bm & mask).to(tl.int32)
                tl.store(delta_cnt_b_ptr + pid * 8 + _k, tl.sum(_ik, axis=0).to(tl.uint8))
                _bklrk = tl.where(_ik != 0, (_k << 8) | (tl.cumsum(_ik, axis=0) - 1), _bklrk)
        if _bc > 0:
            _bd = tl.atomic_add(delta_cursor_ptr, _bc)
            _max_e = tl.zeros((), dtype=tl.int64) + delta_max_entries
            if (_bd.to(tl.int64) >= 0) & (_bd.to(tl.int64) + _bc.to(tl.int64) <= _max_e):
                _lp = tl.maximum(tl.cumsum(_di, axis=0) - 1, 0)
                _out_off = _bd.to(tl.int64) + _lp.to(tl.int64)
                if DELTA_MODE == 2:
                    # ZDR1 absolute-on-escape payload (w_new_bits when |du| >= 16); use mode 3 for Z/65536Z invertible deltas.
                    _ou = _w_old_bits.to(tl.uint32)
                    _nu = _w_new_bits.to(tl.uint32)
                    _mo = tl.where((_ou & 0x8000) == 0, _ou ^ 0x8000, _ou ^ 0xFFFF).to(tl.int32)
                    _mn = tl.where((_nu & 0x8000) == 0, _nu ^ 0x8000, _nu ^ 0xFFFF).to(tl.int32)
                    _du = _mn - _mo
                    _esc = (tl.abs(_du) >= 16).to(tl.int64)
                    _idx = (pid << 11) | (_esc << 7) | _bklrk.to(tl.int64)
                    _emit = tl.where(_esc != 0, _w_new_bits, (_du + 16).to(tl.uint16))
                    tl.store(delta_idx_ptr + _out_off, _idx, mask=_dm)
                elif DELTA_MODE == 3:
                    # Abelian Z/65536Z invertible signed ULP delta matching zdr2_abelian_codec.py.
                    _ou = _w_old_bits.to(tl.uint32)
                    _nu = _w_new_bits.to(tl.uint32)
                    _mo = tl.where((_ou & 0x8000) == 0, _ou ^ 0x8000, _ou ^ 0xFFFF).to(tl.int32)
                    _mn = tl.where((_nu & 0x8000) == 0, _nu ^ 0x8000, _nu ^ 0xFFFF).to(tl.int32)
                    _emit = ((_mn - _mo) & 0xFFFF).to(tl.uint16)
                    tl.store(delta_idx_ptr + _out_off, offs.to(tl.int32), mask=_dm)
                elif DELTA_MODE == 1:
                    _emit = _w_old_bits ^ _w_new_bits
                    tl.store(delta_idx_ptr + _out_off, offs.to(tl.int32), mask=_dm)
                else:
                    _emit = _w_new_bits
                    tl.store(delta_idx_ptr + _out_off, offs.to(tl.int32), mask=_dm)
                tl.store(delta_val_ptr + _out_off, _emit.to(tl.uint16), mask=_dm)
            else:
                tl.atomic_or(delta_ovf_ptr, 1)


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
    if g.ndim != 2 or m_q.ndim != 2 or m_scale.ndim != 2 or out_bf16.ndim != 2:
        raise ValueError("muon_int8_prepare expects 2D tensors (g, m_q, m_scale, out_bf16).")
    rows, cols = g.shape
    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    if (
        m_q.shape != (rows, cols)
        or out_bf16.shape != (rows, cols)
        or m_scale.shape != (rows, n_blk)
    ):
        raise ValueError(
            f"muon_int8_prepare shape mismatch: g={tuple(g.shape)} m_q={tuple(m_q.shape)} "
            f"m_scale={tuple(m_scale.shape)} out_bf16={tuple(out_bf16.shape)}"
        )
    if not (m_q.device == g.device and m_scale.device == g.device and out_bf16.device == g.device):
        raise ValueError("muon_int8_prepare requires all tensors on the same device.")
    exp_ms_dt = torch.uint8 if scale_dtype == "e8m0" else torch.float32
    if m_q.dtype != torch.int8:
        raise TypeError(f"muon_int8_prepare requires m_q dtype int8, got {m_q.dtype}.")
    if m_scale.dtype != exp_ms_dt:
        raise TypeError(
            f"muon_int8_prepare requires m_scale dtype {exp_ms_dt} for scale_dtype={scale_dtype!r}, "
            f"got {m_scale.dtype}."
        )
    if out_bf16.dtype != torch.bfloat16:
        raise TypeError(
            f"muon_int8_prepare requires out_bf16 dtype bfloat16, got {out_bf16.dtype}."
        )
    if rows == 0 or cols == 0:
        return out_bf16
    if (
        use_triton
        and TRITON_ZIPSR_AVAILABLE
        and g.device.type in ("cuda", "xpu")
        and g.is_contiguous()
        and m_q.is_contiguous()
        and m_scale.is_contiguous()
        and out_bf16.is_contiguous()
    ):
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
    epilogue: int = 0,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    delta_buffers: DeltaBuffers | None = None,
) -> torch.Tensor:
    """Launch fused Triton Philox-7 BF16 SR writeback on GPU, or exact CPU reference fallback."""
    ep, dm = _validate_muon_epilogue(epilogue, delta_mode, delta_buffers, p, ortho)
    if (
        float(eff_lr) == 0.0
        and float(lr) * float(weight_decay) == 0.0
        and not (ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP)
    ):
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
        block = MUON_INT8_BLOCK_SIZE if (ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP) else 256
        grid = (triton.cdiv(numel, block),)
        seed_i64 = to_signed_i64(int(base_seed))
        st_u64 = int(step_counter) & 0xFFFFFFFFFFFFFFFF
        step_lo = st_u64 & 0xFFFFFFFF
        step_hi = (st_u64 >> 32) & 0xFFFFFFFF
        lk = triton_launch_kwargs(p.device, kernel_fn=_muon_bf16_sr_writeback_kernel)
        if ep == 4:
            assert delta_buffers is not None
            _muon_bf16_sr_writeback_kernel[grid](
                p,
                ortho,
                numel,
                1.0 - float(lr) * float(weight_decay),
                float(eff_lr),
                seed_i64,
                step_lo,
                step_hi,
                delta_buffers.idx_i32,
                delta_buffers.val_u16,
                delta_buffers.cursor_i32,
                delta_buffers.overflow_i32,
                int(delta_buffers.max_entries),
                delta_buffers.cnt_b_u8,
                int(delta_buffers.e_base),
                N_ROUNDS=int(philox_rounds),
                BLOCK=block,
                EPILOGUE=ep,
                DELTA_MODE=dm,
                **lk,
            )
        else:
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
                EPILOGUE=0,
                DELTA_MODE=0,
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
        epilogue=ep,
        delta_mode=dm,
        delta_buffers=delta_buffers,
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
