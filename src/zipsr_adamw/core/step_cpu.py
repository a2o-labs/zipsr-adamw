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
"""Pure PyTorch CPU/eager step math and writeback policies for `ZipSRAdamW`."""

from __future__ import annotations

import math
from typing import Any

import torch

from .._dtensor import unwrap_local
from ..kernels.backend import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
)
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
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


def is_zero_lr(lr: float | torch.Tensor) -> bool:
    """Return True if `lr` is known zero on CPU without forcing GPU synchronization."""
    if isinstance(lr, torch.Tensor):
        if lr.device.type == "cpu":
            return float(lr.item()) == 0.0
        return False
    return float(lr) == 0.0


def apply_cautious_block128(
    upd: torch.Tensor,
    m_new: torch.Tensor,
    g: torch.Tensor,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> torch.Tensor:
    """Apply block-128 cautious sign-agreement masking with density rescaling."""
    n_blk = upd.numel() // block_size
    m_2d = m_new.view(n_blk, block_size)
    g_2d = g.view(n_blk, block_size)
    cm = ((m_2d * g_2d) > 0.0).to(dtype=torch.float32)
    act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
    scaled = upd.view(n_blk, block_size) * cm * (float(block_size) / act)
    return scaled.reshape(-1)


def writeback_bf16_policy(
    p_local: torch.Tensor,
    w_flat: torch.Tensor,
    upd: torch.Tensor,
    m_new: torch.Tensor,
    g_flat: torch.Tensor,
    den: torch.Tensor,
    st: dict[str, Any],
    *,
    lr_f: float | torch.Tensor,
    bc1: float | torch.Tensor,
    decay: float | torch.Tensor,
    eff_mode: int,
    base_seed: int,
    step_counter: int | torch.Tensor,
    philox_rounds: int,
    eco_ef_gain: float,
    eco_ef_cap: float,
    lr_sc_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply mode-specific weight writeback (FP32 master / BF16 SR / Kahan / bounded ECO)."""
    keep_mask = (torch.isfinite(lr_sc_dev) & (lr_sc_dev > 0.0)) if lr_sc_dev is not None else None
    is_lr_t = isinstance(lr_f, torch.Tensor)
    nz_lr_t: torch.Tensor | None = lr_f != 0.0 if isinstance(lr_f, torch.Tensor) else None
    nz_lr_b = bool(float(lr_f) != 0.0) if not isinstance(lr_f, torch.Tensor) else True

    def _ideal(w_base: torch.Tensor) -> torch.Tensor:
        w_dec = w_base * decay
        if isinstance(lr_f, torch.Tensor):
            assert nz_lr_t is not None
            return torch.where(nz_lr_t, w_dec - lr_f * upd, w_dec)
        return (w_dec - lr_f * upd) if nz_lr_b else w_dec

    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        w_ideal = _ideal(w_flat)
        w_out = w_ideal.to(dtype=p_local.dtype).view_as(p_local)
        p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
        return m_new

    if eff_mode == WEIGHT_MODE_BF16_SR_NOECO:
        w_ideal = _ideal(w_flat)
        n_el = w_ideal.numel()
        pair_offs = torch.arange((n_el + 1) // 2, device=w_ideal.device, dtype=torch.int64)
        r0, _r1, _r2, _r3 = philox4x32(
            base_seed, pair_offs, step_counter=step_counter, n_rounds=philox_rounds
        )
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        w_out = fp32_to_bf16_sr_u16(w_ideal, r16).to(dtype=p_local.dtype).view_as(p_local)
        p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
        return m_new

    if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
        k_buf = st.get("kahan_i8")
        if k_buf is None:
            k_buf = torch.zeros(w_flat.numel(), dtype=torch.int8, device=w_flat.device)
            st["kahan_i8"] = k_buf
        k_flat = unwrap_local(k_buf).reshape(-1)
        if not is_lr_t and float(lr_f) == 0.0 and float(decay) == 1.0:
            return m_new
        k_prev = k_flat.to(dtype=torch.float32)
        w_eff = w_flat + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_flat)
        w_ideal = _ideal(w_eff)
        w_bf16 = w_ideal.to(dtype=torch.bfloat16)
        w_bf16_f32 = w_bf16.to(dtype=torch.float32)
        k_new = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))
        if isinstance(lr_f, torch.Tensor):
            zero_noop_t = (lr_f == 0.0) & (decay == 1.0)
            eff_keep: torch.Tensor = (
                (~zero_noop_t) if keep_mask is None else (keep_mask & (~zero_noop_t))
            )
            k_flat.copy_(torch.where(eff_keep, k_new, k_flat))
            w_out = w_bf16.to(dtype=p_local.dtype).view_as(p_local)
            p_local.copy_(torch.where(eff_keep, w_out, p_local))
        else:
            k_flat.copy_(torch.where(keep_mask, k_new, k_flat) if keep_mask is not None else k_new)
            w_out = w_bf16.to(dtype=p_local.dtype).view_as(p_local)
            p_local.copy_(
                torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out
            )
        return m_new

    # WEIGHT_MODE_BF16_RTN_ECO050
    w_ideal = _ideal(w_flat)
    w_bf16 = w_ideal.to(dtype=torch.bfloat16)
    w_out = w_bf16.to(dtype=p_local.dtype).view_as(p_local)
    p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
    inv_lr: float | torch.Tensor = (
        1.0 / torch.clamp(lr_f, min=1e-8)
        if isinstance(lr_f, torch.Tensor)
        else 1.0 / max(float(lr_f), 1e-8)
    )
    fb = eco_ef_gain * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr
    if isinstance(lr_f, torch.Tensor):
        assert nz_lr_t is not None
        fb = torch.where(nz_lr_t, fb, torch.zeros_like(fb))
    elif not nz_lr_b:
        fb = torch.zeros_like(fb)
    cap = torch.maximum(m_new.abs(), g_flat.abs()) * eco_ef_cap
    m_out = m_new + torch.clamp(fb, min=-cap, max=cap)
    if keep_mask is not None:
        return torch.where(keep_mask, m_out, m_new)
    if isinstance(lr_f, torch.Tensor):
        assert nz_lr_t is not None
        return torch.where(nz_lr_t, m_out, m_new)
    return m_out if nz_lr_b else m_new


def step_fp32_state_param(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    capturable: bool,
    use_cautious: bool,
    eff_mode: int,
    block_size: int,
    philox_rounds: int,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int = 0,
    lr_scale: torch.Tensor | None = None,
) -> None:
    """Execute one AdamW step for an FP32-state parameter."""
    m = unwrap_local(st["exp_avg"])
    v = unwrap_local(st["exp_avg_sq"])
    g_f32 = g_local.to(dtype=torch.float32)
    lr_sc_dev = (
        lr_scale.to(device=p_local.device, dtype=torch.float32).reshape(())
        if lr_scale is not None
        else None
    )
    lr_t_raw: float | torch.Tensor = (
        lr.to(device=p_local.device, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else float(lr)
    )
    if lr_sc_dev is None and not isinstance(lr_t_raw, torch.Tensor):
        if not (math.isfinite(lr_t_raw) and 0.0 <= lr_t_raw < FP32_MAX):
            return
    if lr_sc_dev is not None:
        lr_prod = lr_t_raw * lr_sc_dev
        base_ok: bool | torch.Tensor = (
            (torch.isfinite(lr_t_raw) & (lr_t_raw >= 0.0) & (lr_t_raw < FP32_MAX))
            if isinstance(lr_t_raw, torch.Tensor)
            else (math.isfinite(lr_t_raw) and 0.0 <= lr_t_raw < FP32_MAX)
        )
        valid_lr_sc: torch.Tensor | None = (
            base_ok
            & torch.isfinite(lr_sc_dev)
            & (lr_sc_dev > 0.0)
            & (lr_sc_dev < FP32_MAX)
            & torch.isfinite(lr_prod)
            & (lr_prod >= 0.0)
            & (lr_prod < FP32_MAX)
        )
    elif capturable and isinstance(lr_t_raw, torch.Tensor):
        valid_lr_sc = torch.isfinite(lr_t_raw) & (lr_t_raw >= 0.0) & (lr_t_raw < FP32_MAX)
    else:
        valid_lr_sc = None

    use_tensor_step = capturable or (lr_sc_dev is not None)
    if use_tensor_step:
        step_t = st["step"]
        if not isinstance(step_t, torch.Tensor):
            step_t = torch.tensor(float(step_t), dtype=torch.float32, device=p_local.device)
            st["step"] = step_t
        step_inc: float | torch.Tensor = (
            valid_lr_sc.to(dtype=torch.float32) if valid_lr_sc is not None else 1.0
        )
        step_t.add_(step_inc)
        bc1_t = 1.0 - (b1**step_t)
        bc2_t = 1.0 - (b2**step_t)
        bc1: float | torch.Tensor = bc1_t
        bc2: float | torch.Tensor = bc2_t
        inv_sqrt_bc2: float | torch.Tensor = torch.rsqrt(torch.clamp(bc2_t, min=1e-30))
        lr_t: float | torch.Tensor = lr_t_raw
        step_counter: int | torch.Tensor = step_t
    else:
        lr_t = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
        if not (math.isfinite(lr_t) and 0.0 <= lr_t < FP32_MAX):
            return
        prev_s = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        step_next = prev_s + 1
        st["step"] = step_next
        bc1 = 1.0 - (b1**step_next)
        bc2 = 1.0 - (b2**step_next)
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
        step_counter = step_next

    if lr_sc_dev is not None:
        assert valid_lr_sc is not None
        lr_t = torch.where(valid_lr_sc, lr_t * lr_sc_dev, torch.zeros_like(lr_sc_dev))
        m_next = b1 * m + (1.0 - b1) * g_f32
        v_next = b2 * v + (1.0 - b2) * (g_f32 * g_f32)
        m.copy_(torch.where(valid_lr_sc, m_next, m))
        v.copy_(torch.where(valid_lr_sc, v_next, v))
    elif valid_lr_sc is not None:
        assert isinstance(lr_t, torch.Tensor)
        lr_t = torch.where(valid_lr_sc, lr_t, torch.zeros_like(lr_t))
        m_next = b1 * m + (1.0 - b1) * g_f32
        v_next = b2 * v + (1.0 - b2) * (g_f32 * g_f32)
        m.copy_(torch.where(valid_lr_sc, m_next, m))
        v.copy_(torch.where(valid_lr_sc, v_next, v))
    else:
        m.mul_(b1).add_(g_f32, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(g_f32, g_f32, value=1.0 - b2)
    den = torch.sqrt(torch.clamp(v, min=0.0)) * inv_sqrt_bc2 + eps
    upd = (m / (bc1 if not isinstance(bc1, torch.Tensor) else torch.clamp(bc1, min=1e-30))) / den
    if use_cautious and upd.numel() >= block_size and upd.numel() % block_size == 0:
        upd = apply_cautious_block128(
            upd.reshape(-1), m.reshape(-1), g_f32.reshape(-1), block_size=block_size
        ).view_as(upd)

    decay: float | torch.Tensor = 1.0 - lr_t * wd
    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        w = p_local.to(dtype=torch.float32)
        if wd != 0.0:
            w = w * decay
        if isinstance(lr_t, torch.Tensor):
            w = torch.where(lr_t != 0.0, w - lr_t * upd, w)
        elif float(lr_t) != 0.0:
            w = w - lr_t * upd
        w_out = w.to(dtype=p_local.dtype)
        p_local.copy_(
            torch.where(valid_lr_sc, w_out, p_local) if valid_lr_sc is not None else w_out
        )
    else:
        m_store = writeback_bf16_policy(
            p_local,
            p_local.reshape(-1).to(dtype=torch.float32),
            upd.reshape(-1),
            m.reshape(-1),
            g_f32.reshape(-1),
            den.reshape(-1),
            st,
            lr_f=lr_t,
            bc1=bc1,
            decay=decay,
            eff_mode=eff_mode,
            base_seed=base_seed,
            step_counter=step_counter,
            philox_rounds=philox_rounds,
            eco_ef_gain=eco_ef_gain,
            eco_ef_cap=eco_ef_cap,
            lr_sc_dev=valid_lr_sc.to(dtype=torch.float32) if valid_lr_sc is not None else None,
        )
        if eff_mode == WEIGHT_MODE_BF16_RTN_ECO050:
            m.copy_(m_store.view_as(m))


def step_quant_cpu_or_eager(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    use_cautious: bool,
    eff_mode: int,
    state_format: str,
    block_size: int,
    philox_rounds: int,
    m_nf4_sr: bool,
    eco_ef_gain: float,
    eco_ef_cap: float,
    lr_scale: torch.Tensor | None = None,
) -> None:
    """Execute one quantized 4-bit ZipSR-AdamW step using PyTorch CPU/eager ops."""
    numel = p_local.numel()
    n_blk = numel // block_size
    dev = p_local.device
    lr_sc_dev = (
        lr_scale.to(device=dev, dtype=torch.float32).reshape(()) if lr_scale is not None else None
    )
    valid_lr_sc: torch.Tensor | None = None

    use_tensor_step = capturable or (lr_sc_dev is not None)
    if use_tensor_step:
        if lr_sc_dev is None and not isinstance(lr, torch.Tensor):
            lr_host_val = float(lr)
            if not (math.isfinite(lr_host_val) and 0.0 <= lr_host_val < FP32_MAX):
                return
        lr_base: float | torch.Tensor = (
            lr.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(lr, torch.Tensor)
            else float(lr)
        )
        if lr_sc_dev is not None:
            lr_prod = lr_base * lr_sc_dev
            base_ok_q: bool | torch.Tensor = (
                (torch.isfinite(lr_base) & (lr_base >= 0.0) & (lr_base < FP32_MAX))
                if isinstance(lr_base, torch.Tensor)
                else (math.isfinite(lr_base) and 0.0 <= lr_base < FP32_MAX)
            )
            valid_lr_sc = (
                base_ok_q
                & torch.isfinite(lr_sc_dev)
                & (lr_sc_dev > 0.0)
                & (lr_sc_dev < FP32_MAX)
                & torch.isfinite(lr_prod)
                & (lr_prod >= 0.0)
                & (lr_prod < FP32_MAX)
            )
            lr_f: float | torch.Tensor = torch.where(
                valid_lr_sc, lr_prod, torch.zeros_like(lr_prod)
            )
        elif isinstance(lr_base, torch.Tensor):
            valid_lr_sc = torch.isfinite(lr_base) & (lr_base >= 0.0) & (lr_base < FP32_MAX)
            lr_f = torch.where(valid_lr_sc, lr_base, torch.zeros_like(lr_base))
        else:
            lr_f = lr_base
        step_t = st["step"]
        if not isinstance(step_t, torch.Tensor):
            step_t = torch.tensor(float(step_t), dtype=torch.float32, device=dev)
            st["step"] = step_t
        step_inc: float | torch.Tensor = (
            valid_lr_sc.to(dtype=torch.float32) if valid_lr_sc is not None else 1.0
        )
        step_t.add_(step_inc)
        bc1_t = 1.0 - (b1**step_t)
        bc2_t = 1.0 - (b2**step_t)
        bc1: float | torch.Tensor = bc1_t
        bc2: float | torch.Tensor = bc2_t
        inv_bc1: float | torch.Tensor = 1.0 / torch.clamp(bc1_t, min=1e-30)
        inv_sqrt_bc2: float | torch.Tensor = torch.rsqrt(torch.clamp(bc2_t, min=1e-30))
        is_first_step = False
        step_counter: int | torch.Tensor = step_t
    else:
        lr_f = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
        if not (math.isfinite(lr_f) and 0.0 <= lr_f < FP32_MAX):
            return
        prev_step = (
            int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        )
        is_first_step = prev_step == 0
        step_next = prev_step + 1
        st["step"] = step_next
        bc1 = 1.0 - (b1**step_next)
        bc2 = 1.0 - (b2**step_next)
        inv_bc1 = 1.0 / max(bc1, 1e-30)
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
        step_counter = step_next

    if state_format == "subclass":
        from .step_dispatch import is_zipsr_state_4bit

        m_obj = unwrap_local(st["exp_avg"])
        v_obj = unwrap_local(st["exp_avg_sq"])
        if not is_zipsr_state_4bit(m_obj) or not is_zipsr_state_4bit(v_obj):
            raise TypeError(
                "state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq"
            )
        m_q, m_scale = m_obj.codes, m_obj.scale
        v_q, v_scale = v_obj.codes, v_obj.scale
    else:
        m_q, m_scale = st["m_q"], st["m_scale"]
        v_q, v_scale = st["v_q"], st["v_scale"]

    w_flat = p_local.reshape(-1).to(dtype=torch.float32)
    g_flat = g_local.reshape(-1).to(dtype=torch.float32)

    if is_first_step:
        m_prev = torch.zeros_like(w_flat)
        v_prev = torch.zeros_like(w_flat)
    else:
        nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, dev)
        dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
        m_prev = dequantize_table_block128(m_q, m_scale, nf4_tbl, numel, block_size=block_size)
        v_prev = dequantize_table_block128(v_q, v_scale, dyn4_tbl, numel, block_size=block_size)
        if use_tensor_step:
            is_first_mask = (step_t <= 1.5).to(dtype=torch.float32)
            m_prev = m_prev * (1.0 - is_first_mask)
            v_prev = v_prev * (1.0 - is_first_mask)

    m_new = b1 * m_prev + (1.0 - b1) * g_flat
    v_new = b2 * v_prev + (1.0 - b2) * (g_flat * g_flat)
    if valid_lr_sc is not None:
        m_new = torch.where(valid_lr_sc, m_new, m_prev)
        v_new = torch.where(valid_lr_sc, v_new, v_prev)
    v_pos = torch.clamp(v_new, min=0.0)
    sqrt_v_bc2 = torch.sqrt(v_pos) * inv_sqrt_bc2
    den = sqrt_v_bc2 + eps
    inv_den = 1.0 / den
    upd = (m_new * inv_bc1) * inv_den

    if use_cautious:
        upd = apply_cautious_block128(upd, m_new, g_flat, block_size=block_size)

    pair_offs = torch.arange(numel // 2, device=dev, dtype=torch.int64)
    r0, r1, r2, r3 = philox4x32(
        base_seed, pair_offs, step_counter=step_counter, n_rounds=philox_rounds
    )
    decay = 1.0 - lr_f * wd
    is_lr_t = isinstance(lr_f, torch.Tensor)
    nz_lr_t: torch.Tensor | None = lr_f != 0.0 if isinstance(lr_f, torch.Tensor) else None
    nz_lr_b = bool(float(lr_f) != 0.0) if not isinstance(lr_f, torch.Tensor) else True

    def _ideal_q(w_base: torch.Tensor) -> torch.Tensor:
        w_dec = w_base * decay
        if isinstance(lr_f, torch.Tensor):
            assert nz_lr_t is not None
            return torch.where(nz_lr_t, w_dec - lr_f * upd, w_dec)
        return (w_dec - lr_f * upd) if nz_lr_b else w_dec

    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        w_out = _ideal_q(w_flat).to(dtype=p_local.dtype)
        m_store = m_new
    elif eff_mode == WEIGHT_MODE_BF16_SR_NOECO:
        w_ideal = _ideal_q(w_flat)
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
        w_out = fp32_to_bf16_sr_u16(w_ideal, r16).to(dtype=p_local.dtype)
        m_store = m_new
    elif eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
        k_buf = st.get("kahan_i8")
        if k_buf is None:
            k_buf = torch.zeros(numel, dtype=torch.int8, device=dev)
            st["kahan_i8"] = k_buf
        k_flat = unwrap_local(k_buf).reshape(-1)
        if not is_lr_t and float(lr_f) == 0.0 and float(decay) == 1.0:
            w_out = w_flat.to(dtype=p_local.dtype)
        else:
            k_prev = k_flat.to(dtype=torch.float32)
            w_eff = w_flat + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_flat)
            w_ideal = _ideal_q(w_eff)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_bf16_f32 = w_bf16.to(dtype=torch.float32)
            k_new = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))
            if isinstance(lr_f, torch.Tensor):
                zero_noop_t = (lr_f == 0.0) & (decay == 1.0)
                eff_keep: torch.Tensor = (
                    (~zero_noop_t) if valid_lr_sc is None else (valid_lr_sc & (~zero_noop_t))
                )
                k_flat.copy_(torch.where(eff_keep, k_new, k_flat))
                w_out = torch.where(
                    eff_keep, w_bf16.to(dtype=p_local.dtype), w_flat.to(dtype=p_local.dtype)
                )
            else:
                if valid_lr_sc is not None:
                    k_flat.copy_(torch.where(valid_lr_sc, k_new, k_flat))
                else:
                    k_flat.copy_(k_new)
                w_out = w_bf16.to(dtype=p_local.dtype)
        m_store = m_new
    else:  # WEIGHT_MODE_BF16_RTN_ECO050
        w_ideal = _ideal_q(w_flat)
        w_bf16 = w_ideal.to(dtype=torch.bfloat16)
        w_out = w_bf16.to(dtype=p_local.dtype)
        inv_lr: float | torch.Tensor = (
            1.0 / torch.clamp(lr_f, min=1e-8)
            if isinstance(lr_f, torch.Tensor)
            else 1.0 / max(float(lr_f), 1e-8)
        )
        fb = eco_ef_gain * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr
        if isinstance(lr_f, torch.Tensor):
            assert nz_lr_t is not None
            fb = torch.where(nz_lr_t, fb, torch.zeros_like(fb))
        elif not nz_lr_b:
            fb = torch.zeros_like(fb)
        cap = torch.maximum(m_new.abs(), g_flat.abs()) * eco_ef_cap
        m_eco = m_new + torch.clamp(fb, min=-cap, max=cap)
        if valid_lr_sc is not None:
            m_store = torch.where(valid_lr_sc, m_eco, m_new)
        elif isinstance(lr_f, torch.Tensor):
            assert nz_lr_t is not None
            m_store = torch.where(nz_lr_t, m_eco, m_new)
        else:
            m_store = m_eco if nz_lr_b else m_new

    if valid_lr_sc is not None:
        p_local.copy_(torch.where(valid_lr_sc, w_out.view_as(p_local), p_local))
    else:
        p_local.copy_(w_out.view_as(p_local))

    m_2d = m_store.view(n_blk, block_size)
    v_2d = v_pos.view(n_blk, block_size)
    m_sc_new = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    v_sc_new = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_m_sc = (1.0 / m_sc_new).view(n_blk, 1)
    inv_v_sc = (1.0 / v_sc_new).view(n_blk, 1)
    scale_sqrt_bc2 = (torch.sqrt(v_sc_new) * inv_sqrt_bc2).view(n_blk, 1)
    inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)

    if m_nf4_sr:
        um = (
            torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1)
            .reshape(n_blk, block_size)
            .to(dtype=torch.float32)
            * 1.52587890625e-05
        )
        q_m = quantize_nf4_sr_codes(m_2d, inv_m_sc, um)
    else:
        q_m = quantize_nf4_rtn_codes(m_2d, inv_m_sc)

    uv = (
        torch.stack(((r1 >> 8) & 0xFFFFFF, (r2 >> 8) & 0xFFFFFF), dim=1)
        .reshape(n_blk, block_size)
        .to(dtype=torch.float32)
        * 5.960464477539063e-08
    )
    q_v, _ = dyn4_sr_prob_and_quant_nodiv(
        v_2d,
        sqrt_v_bc2.view(n_blk, block_size),
        inv_den.view(n_blk, block_size),
        inv_v_sc,
        scale_sqrt_bc2,
        inv_scale_sqrt_bc2,
        eps,
        uv,
    )
    m_q_new = pack_uint4(q_m)
    v_q_new = pack_uint4(q_v)
    if valid_lr_sc is not None:
        m_q.copy_(torch.where(valid_lr_sc, m_q_new, m_q))
        v_q.copy_(torch.where(valid_lr_sc, v_q_new, v_q))
        m_scale.copy_(torch.where(valid_lr_sc, m_sc_new, m_scale))
        v_scale.copy_(torch.where(valid_lr_sc, v_sc_new, v_scale))
    else:
        m_q.copy_(m_q_new)
        v_q.copy_(v_q_new)
        m_scale.copy_(m_sc_new)
        v_scale.copy_(v_sc_new)


def flush_fp32_foreach_bucket(items: list[dict[str, Any]], *, philox_rounds: int) -> None:
    """Vectorize FP32-state non-cautious updates (FP32 and batched BF16-SR) via `torch._foreach_*`."""
    first = items[0]
    b1, b2, eps, wd = first["b1"], first["b2"], first["eps"], first["wd"]
    lr_f = first["lr_f"]
    step_next = first["step_next"]
    eff_mode = int(first.get("eff_mode", WEIGHT_MODE_FP32_MASTER))
    bc1 = 1.0 - (b1**step_next)
    bc2 = 1.0 - (b2**step_next)
    inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
    step_size = lr_f / max(bc1, 1e-30)

    ps = [it["p_local"] for it in items]
    gs = [
        it["g_local"]
        if it["g_local"].dtype is torch.float32
        else it["g_local"].to(dtype=torch.float32)
        for it in items
    ]
    ms = [unwrap_local(it["st"]["exp_avg"]) for it in items]
    vs = [unwrap_local(it["st"]["exp_avg_sq"]) for it in items]

    torch._foreach_mul_(ms, b1)
    torch._foreach_add_(ms, gs, alpha=1.0 - b1)
    torch._foreach_mul_(vs, b2)
    torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
    denoms = torch._foreach_sqrt(vs)
    torch._foreach_mul_(denoms, inv_sqrt_bc2)
    torch._foreach_add_(denoms, eps)

    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        if wd != 0.0 and lr_f != 0.0:
            torch._foreach_mul_(ps, 1.0 - lr_f * wd)
        if lr_f != 0.0:
            torch._foreach_addcdiv_(ps, ms, denoms, value=-step_size)
        return

    w_f32s = [p.reshape(-1).to(dtype=torch.float32) for p in ps]
    if wd != 0.0 and lr_f != 0.0:
        torch._foreach_mul_(w_f32s, 1.0 - lr_f * wd)
    if lr_f != 0.0:
        ms_flat = [m.reshape(-1) for m in ms]
        ds_flat = [d.reshape(-1) for d in denoms]
        torch._foreach_addcdiv_(w_f32s, ms_flat, ds_flat, value=-step_size)
    dev = ps[0].device
    sizes = [int(w.numel()) for w in w_f32s]
    pair_sizes = [(n + 1) // 2 for n in sizes]
    w_cat = torch.cat(w_f32s, dim=0)
    seed_chunks = [
        torch.full((pn,), int(to_signed_i64(it["base_seed"])), device=dev, dtype=torch.int64)
        for it, pn in zip(items, pair_sizes, strict=True)
    ]
    offs_chunks = [torch.arange(pn, device=dev, dtype=torch.int64) for pn in pair_sizes]
    r0, _r1, _r2, _r3 = philox4x32(
        torch.cat(seed_chunks, dim=0),
        torch.cat(offs_chunks, dim=0),
        step_counter=step_next,
        n_rounds=philox_rounds,
    )
    r16_all = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
    if all((n % 2) == 0 for n in sizes):
        w_out_cat = fp32_to_bf16_sr_u16(w_cat, r16_all[: w_cat.numel()]).to(dtype=ps[0].dtype)
        pos = 0
        for p, n in zip(ps, sizes, strict=True):
            p.copy_(w_out_cat[pos : pos + n].view_as(p))
            pos += n
    else:
        r_parts: list[torch.Tensor] = []
        r_pos = 0
        for n, pn in zip(sizes, pair_sizes, strict=True):
            r_parts.append(r16_all[r_pos : r_pos + n])
            r_pos += pn * 2
        w_out_cat = fp32_to_bf16_sr_u16(w_cat, torch.cat(r_parts, dim=0)).to(dtype=ps[0].dtype)
        pos = 0
        for p, n in zip(ps, sizes, strict=True):
            p.copy_(w_out_cat[pos : pos + n].view_as(p))
            pos += n
