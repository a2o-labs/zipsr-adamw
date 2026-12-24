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
from typing import Any, cast

import torch

from .._dtensor import unwrap_local
from ..kernels.backend import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    m_codebook_levels,
    quantize_m_rtn_codes,
    quantize_m_sr_codes,
)
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DYN4_LEVELS_TUPLE,
    FP32_MAX,
    GUARDED_ABSMAX_EPS,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    dyn4_sr_prob_and_quant_nodiv,
    fp32_to_bf16_sr_u16,
    make_codebook_tensor,
    pack_kahan_i8_rtn,
    pack_uint4,
    philox4x32,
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
    m_codebook: str = "nf4",
) -> None:
    """Execute one quantized 4-bit ZipSR-AdamW step using PyTorch CPU/eager ops."""
    if str(m_codebook) == "dyn_signed" and m_nf4_sr:
        raise ValueError("m_codebook='dyn_signed' rejects m_nf4_sr=True (asymmetric -0.8875).")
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
        nf4_tbl = make_codebook_tensor(m_codebook_levels(m_codebook), dev)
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
        q_m = quantize_m_sr_codes(m_2d, inv_m_sc, um, m_codebook)
    else:
        q_m = quantize_m_rtn_codes(m_2d, inv_m_sc, m_codebook)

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
    if str(m_codebook) == "dyn_signed":
        q_v = torch.where((q_m != 7) & (q_v == 0) & (v_2d > 0.0), torch.ones_like(q_v), q_v)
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


_EXPERT_SEED_MIX_U64: int = 0x9E3779B97F4A7C15
VALID_COLD_WD_POLICIES: tuple[str, ...] = ("lazy_exact", "skip")


def validate_cold_wd_policy(policy: str) -> str:
    val = str(policy).strip().lower()
    if val not in VALID_COLD_WD_POLICIES:
        raise ValueError(f"Unsupported cold_wd_policy={policy!r}; expected {VALID_COLD_WD_POLICIES}")  # fmt: skip
    return val


def normalize_active_expert_mask(mask_or_counts: torch.Tensor, n_slots: int, device: torch.device) -> torch.Tensor:  # fmt: skip
    """Normalize bool mask, uint8 mask, or `tokens_per_expert` counts to `[n_slots]` `uint8`."""
    if mask_or_counts.numel() != int(n_slots):
        raise ValueError(f"active_expert_mask length mismatch: got {mask_or_counts.numel()}, expected {n_slots}")  # fmt: skip
    return (mask_or_counts > 0).to(device=device, dtype=torch.uint8).reshape(int(n_slots))


def compute_step_log_decay(lr_f: float, wd: float) -> float:
    """Return `log(1 - lr_f * wd)` using `log1p` (0.0 when inactive)."""
    prod = float(lr_f) * float(wd)
    return 0.0 if prod == 0.0 else (math.log1p(-prod) if prod < 1.0 else math.log(1e-30))


def _apply_lazy_wd_to_row(p_row: torch.Tensor, factor: float, kahan_row: torch.Tensor | None = None) -> None:  # fmt: skip
    if kahan_row is not None and p_row.dtype == torch.bfloat16:
        wf, kp = p_row.to(dtype=torch.float32), kahan_row.to(dtype=torch.float32)
        w_eff = (wf + (kp * (1.0 / 127.0)) * bf16_half_ulp_f32(wf)) * factor
        w_bf = w_eff.to(dtype=torch.bfloat16)
        w_bf_f = w_bf.to(dtype=torch.float32)
        kahan_row.copy_(pack_kahan_i8_rtn(w_eff - w_bf_f, bf16_half_ulp_f32(w_bf_f)))
        p_row.copy_(w_bf)
    else:
        p_row.copy_((p_row.to(dtype=torch.float32) * factor).to(dtype=p_row.dtype))


@torch.no_grad()
def flush_lazy_expert_decay_state(param: torch.Tensor, state: dict[str, Any]) -> int:
    """Apply pending closed-form cold-expert weight decay catch-up before eval or save."""
    acc = state.get("expert_log_decay_acc")
    if not isinstance(acc, torch.Tensor) or "log_decay_acc" not in state:
        return 0
    l_raw = state["log_decay_acc"]
    l_cur = float(l_raw.detach().item() if isinstance(l_raw, torch.Tensor) else l_raw)
    l_cmp = float(torch.tensor(l_cur, dtype=torch.float32).item())
    p_2d, num_experts, _ = view_moe_experts_2d(unwrap_local(param))
    k_raw = state.get("kahan_i8")
    k_buf = unwrap_local(k_raw) if isinstance(k_raw, torch.Tensor) else None
    acc_loc, flushed = unwrap_local(acc), 0
    for e_id in range(min(num_experts, int(acc_loc.numel()))):
        delta = l_cmp - float(acc_loc[e_id].item())
        if delta < 0.0:
            _apply_lazy_wd_to_row(p_2d[e_id], math.exp(delta), k_buf[e_id] if k_buf is not None else None)  # fmt: skip
            acc_loc[e_id], flushed = l_cur, flushed + 1
    return flushed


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
            (num_experts, blocks_per_expert), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev
        ),
        "v_q": torch.zeros(
            (num_experts, blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
            dtype=torch.uint8,
            device=dev,
        ),
        "v_scale": torch.full(
            (num_experts, blocks_per_expert), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev
        ),
        "expert_steps": torch.zeros(num_experts, dtype=torch.int64, device=dev),
        "step": 0,
    }
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and param.dtype == torch.bfloat16:
        st["kahan_i8"] = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
    return st


def _deq_expert_mv(
    m_q: torch.Tensor,
    m_sc: torch.Tensor,
    v_q: torch.Tensor,
    v_sc: torch.Tensor,
    nf4_tbl: torch.Tensor,
    dyn4_tbl: torch.Tensor,
    padded_numel: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bs = ADAMW4BIT_BLOCK_SIZE
    return (
        dequantize_table_block128(m_q.reshape(-1), m_sc, nf4_tbl, padded_numel, block_size=bs),
        dequantize_table_block128(v_q.reshape(-1), v_sc, dyn4_tbl, padded_numel, block_size=bs),
    )


def _moe3d_expert_step_math(
    w_raw: torch.Tensor,
    g_raw: torch.Tensor,
    m_prev: torch.Tensor,
    v_prev: torch.Tensor,
    kahan_row: torch.Tensor | None,
    valid_1d: torch.Tensor,
    pair_offs: torch.Tensor,
    *,
    blocks_per_expert: int,
    expert_numel: int,
    pad_len: int,
    out_dtype: torch.dtype,
    e_seed: int,
    step_arg: int | torch.Tensor,
    lr_f: float | torch.Tensor,
    decay_f: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    m_codebook: str = "nf4",
    philox_rounds: int,
    nz_lr_t: torch.Tensor | None = None,
    catchup_f: float | torch.Tensor = 1.0,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
]:
    """Single-expert masked block-128 ZipSR update shared by eager and capturable MoE3D CPU refs."""
    w_pad = torch.nn.functional.pad(w_raw, (0, pad_len)) if pad_len > 0 else w_raw
    g_pad = torch.nn.functional.pad(g_raw, (0, pad_len)) if pad_len > 0 else g_raw
    m_new = (beta1 * m_prev + (1.0 - beta1) * g_pad) * valid_1d
    v_new = torch.clamp(beta2 * v_prev + (1.0 - beta2) * (g_pad * g_pad), min=0.0) * valid_1d
    sqrt_v_bc2 = torch.sqrt(v_new) * inv_sqrt_bc2
    den = sqrt_v_bc2 + eps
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

    r0, r1, r2, r3 = philox4x32(e_seed, pair_offs, step_counter=step_arg, n_rounds=philox_rounds)
    is_cap = isinstance(lr_f, torch.Tensor)
    k_new_out: torch.Tensor | None = None

    def _ideal(w_base: torch.Tensor) -> torch.Tensor:
        w_dec = (w_base * catchup_f) * decay_f
        if is_cap:
            assert nz_lr_t is not None
            return torch.where(nz_lr_t, w_dec - lr_f * upd, w_dec)
        return (w_dec - lr_f * upd) if float(lr_f) != 0.0 else w_dec

    if weight_mode == WEIGHT_MODE_FP32_MASTER:
        w_out = _ideal(w_pad)[:expert_numel].to(dtype=out_dtype)
        m_store = m_new
    elif weight_mode == WEIGHT_MODE_BF16_SR_NOECO:
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
        w_out = fp32_to_bf16_sr_u16(_ideal(w_pad), r16)[:expert_numel].to(dtype=out_dtype)
        m_store = m_new
    elif weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
        assert kahan_row is not None
        if not is_cap and float(lr_f) == 0.0 and weight_decay == 0.0:
            w_out = w_raw.to(dtype=out_dtype).clone()
        else:
            k_prev = torch.nn.functional.pad(kahan_row.to(dtype=torch.float32), (0, pad_len))
            w_eff = w_pad + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_pad)
            w_ideal = _ideal(w_eff)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_bf16_f32 = w_bf16.to(dtype=torch.float32)
            k_new_out = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))[
                :expert_numel
            ]
            if is_cap:
                assert isinstance(lr_f, torch.Tensor) and isinstance(decay_f, torch.Tensor)
                skip_kahan = (lr_f == 0.0) & (decay_f == 1.0)
                w_out = torch.where(
                    skip_kahan, w_raw.to(dtype=out_dtype), w_bf16[:expert_numel].to(dtype=out_dtype)
                )
            else:
                w_out = w_bf16[:expert_numel].to(dtype=out_dtype)
        m_store = m_new
    else:  # WEIGHT_MODE_BF16_RTN_ECO050
        w_ideal = _ideal(w_pad)
        w_bf16 = w_ideal.to(dtype=torch.bfloat16)
        w_out = w_bf16[:expert_numel].to(dtype=out_dtype)
        if is_cap:
            assert isinstance(lr_f, torch.Tensor) and nz_lr_t is not None
            inv_lr_t = 1.0 / torch.clamp(lr_f, min=1e-8)
            fb_raw = eco_ef_gain * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr_t
            fb = torch.where(nz_lr_t, fb_raw, torch.zeros_like(fb_raw))
            cap = torch.maximum(m_new.abs(), g_pad.abs()) * eco_ef_cap
            m_store = (m_new + torch.clamp(fb, min=-cap, max=cap)) * valid_1d
        elif float(lr_f) != 0.0:
            fb = (
                eco_ef_gain
                * (w_bf16.to(dtype=torch.float32) - w_ideal)
                * den
                * bc1
                * (1.0 / max(float(lr_f), 1e-8))
            )
            cap = torch.maximum(m_new.abs(), g_pad.abs()) * eco_ef_cap
            m_store = (m_new + torch.clamp(fb, min=-cap, max=cap)) * valid_1d
        else:
            m_store = m_new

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
        q_m = quantize_m_sr_codes(m_2d, inv_m_sc, um, m_codebook)
    else:
        q_m = quantize_m_rtn_codes(m_2d, inv_m_sc, m_codebook)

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
        eps,
        uv,
        v_sc=v_sc_new.view(blocks_per_expert, 1),
    )
    valid_u8 = valid_1d.to(dtype=torch.uint8)
    valid_bool = valid_u8 > 0
    q_m = torch.where(valid_bool, q_m.reshape(-1), torch.full_like(valid_u8, 7))
    q_v = torch.where(valid_bool, q_v.reshape(-1), torch.zeros_like(valid_u8))
    m_q_new = pack_uint4(q_m).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2)
    v_q_new = pack_uint4(q_v).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2)
    return w_out, m_q_new, v_q_new, m_sc_new, v_sc_new, k_new_out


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
    m_codebook: str = "nf4",
    lazy_expert_step: bool,
    active_expert_mask: torch.Tensor | None,
    lr_scale: torch.Tensor | float | None,
    philox_rounds: int,
    cold_wd_policy: str = "lazy_exact",
) -> torch.Tensor:
    """Zero-`.item()` pure-tensor reference matching `CAPTURED_TENSORS=True` MoE3D semantics."""
    eff_policy = validate_cold_wd_policy(cold_wd_policy)
    dev = p_2d.device
    lr_t = (
        lr.detach().to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=dev)
    )
    lr_sc_t = (
        lr_scale.detach().to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(lr_scale, torch.Tensor)
        else (
            torch.tensor(float(lr_scale), dtype=torch.float32, device=dev)
            if lr_scale is not None
            else torch.ones((), dtype=torch.float32, device=dev)
        )
    )
    sc_active = (lr_sc_t.abs() < FP32_MAX) & (lr_sc_t > 0.0) & torch.isfinite(lr_t)
    lr_f = lr_t * torch.where(sc_active, lr_sc_t, torch.zeros_like(lr_sc_t))
    decay_f = 1.0 - lr_f * float(weight_decay)
    nz_lr = torch.isfinite(lr_f) & (lr_f.abs() < FP32_MAX) & (lr_f != 0.0)

    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    padded_numel = blocks_per_expert * ADAMW4BIT_BLOCK_SIZE
    pad_len = padded_numel - expert_numel
    m_q, m_scale, v_q, v_scale = state["m_q"], state["m_scale"], state["v_q"], state["v_scale"]
    expert_steps = state["expert_steps"]
    kahan_buf = state.get("kahan_i8")
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and kahan_buf is None:
        kahan_buf = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
        state["kahan_i8"] = kahan_buf

    eff_mask = (
        (
            detect_active_expert_mask(g_src)
            if lazy_expert_step
            else torch.ones(num_experts, dtype=torch.uint8, device=dev)
        )
        if active_expert_mask is None
        else normalize_active_expert_mask(active_expert_mask, num_experts, dev)
    )
    active_and_sc = (eff_mask > 0) & sc_active
    expert_steps.add_(active_and_sc.to(dtype=expert_steps.dtype))

    use_lazy_wd = (
        eff_policy == "lazy_exact"
        and float(weight_decay) != 0.0
        and (lazy_expert_step or active_expert_mask is not None)
    )
    l_acc_t: torch.Tensor | None = None
    e_acc_t: torch.Tensor | None = None
    l_prev_t: torch.Tensor | None = None
    l_next_t: torch.Tensor | None = None
    if use_lazy_wd:
        l_raw = state.get("log_decay_acc")
        if not isinstance(l_raw, torch.Tensor):
            l_acc_t = torch.tensor(float(l_raw or 0.0), dtype=torch.float32, device=dev)
            state["log_decay_acc"] = l_acc_t
        else:
            l_acc_t = l_raw
        e_acc_t = state.get("expert_log_decay_acc")
        if not isinstance(e_acc_t, torch.Tensor):
            e_acc_t = torch.zeros(num_experts, dtype=torch.float32, device=dev)
            state["expert_log_decay_acc"] = e_acc_t
        l_prev_t = l_acc_t.clone()
        prod_t = lr_f * float(weight_decay)
        step_ld = torch.where(
            sc_active & (prod_t > 0.0),
            torch.log1p(-torch.clamp(prod_t, min=0.0, max=1.0 - 1e-7)),
            torch.zeros_like(lr_f),
        )
        l_next_t = l_prev_t + step_ld
        l_acc_t.copy_(l_next_t)

    nf4_tbl = make_codebook_tensor(m_codebook_levels(m_codebook), dev)
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
    pair_offs = torch.arange(padded_numel // 2, device=dev, dtype=torch.int64)
    zeros_pad = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
    valid_1d = torch.ones(padded_numel, dtype=torch.float32, device=dev)
    if pad_len > 0:
        valid_1d[expert_numel:] = 0.0
    skip_kahan = (lr_f == 0.0) & (decay_f == 1.0)

    for e_id in range(num_experts):
        upd_e = active_and_sc[e_id]
        t_e_t = expert_steps[e_id]
        t_e_safe = torch.clamp(t_e_t, min=1)
        is_first_e = t_e_t <= 1
        bc1 = torch.clamp(1.0 - (float(beta1) ** t_e_safe.to(dtype=torch.float32)), min=1e-30)
        bc2 = torch.clamp(1.0 - (float(beta2) ** t_e_safe.to(dtype=torch.float32)), min=1e-30)
        m_dec, v_dec = _deq_expert_mv(
            m_q[e_id], m_scale[e_id], v_q[e_id], v_scale[e_id], nf4_tbl, dyn4_tbl, padded_numel
        )
        catchup_e: float | torch.Tensor = (
            torch.exp(torch.clamp(l_prev_t - e_acc_t[e_id], max=0.0))
            if (use_lazy_wd and l_prev_t is not None and e_acc_t is not None)
            else 1.0
        )
        w_out, m_q_new, v_q_new, m_sc_new, v_sc_new, k_new = _moe3d_expert_step_math(
            p_2d[e_id].to(dtype=torch.float32),
            g_2d[e_id].to(dtype=torch.float32),
            torch.where(is_first_e, zeros_pad, m_dec),
            torch.where(is_first_e, zeros_pad, v_dec),
            kahan_buf[e_id] if kahan_buf is not None else None,
            valid_1d,
            pair_offs,
            blocks_per_expert=blocks_per_expert,
            expert_numel=expert_numel,
            pad_len=pad_len,
            out_dtype=p_2d.dtype,
            e_seed=to_signed_i64(derive_expert_seed(base_seed, e_id)),
            step_arg=t_e_safe,
            lr_f=lr_f,
            decay_f=decay_f,
            bc1=bc1,
            inv_bc1=1.0 / bc1,
            inv_sqrt_bc2=torch.rsqrt(bc2),
            beta1=float(beta1),
            beta2=float(beta2),
            eps=float(eps),
            weight_decay=float(weight_decay),
            eco_ef_gain=float(eco_ef_gain),
            eco_ef_cap=float(eco_ef_cap),
            weight_mode=weight_mode,
            use_cautious=use_cautious,
            m_stochastic=m_stochastic,
            m_codebook=m_codebook,
            philox_rounds=philox_rounds,
            nz_lr_t=nz_lr,
            catchup_f=catchup_e,
        )
        if k_new is not None and kahan_buf is not None:
            kahan_buf[e_id].copy_(torch.where(upd_e & (~skip_kahan), k_new, kahan_buf[e_id]))
        p_2d[e_id].copy_(torch.where(upd_e, w_out, p_2d[e_id]))
        m_q[e_id].copy_(torch.where(upd_e, m_q_new, m_q[e_id]))
        v_q[e_id].copy_(torch.where(upd_e, v_q_new, v_q[e_id]))
        m_scale[e_id].copy_(torch.where(upd_e, m_sc_new, m_scale[e_id]))
        v_scale[e_id].copy_(torch.where(upd_e, v_sc_new, v_scale[e_id]))
        if use_lazy_wd and e_acc_t is not None and l_next_t is not None:
            e_acc_t[e_id].copy_(torch.where(upd_e, l_next_t, e_acc_t[e_id]))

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
    m_codebook: str = "nf4",
    lazy_expert_step: bool = True,
    active_expert_mask: torch.Tensor | None = None,
    expert_id_map: torch.Tensor | None = None,
    lr_scale: torch.Tensor | float | None = None,
    sparse_pg_indexing: bool = False,
    philox_rounds: int = 7,
    capturable: bool = False,
    cold_wd_policy: str = "lazy_exact",
) -> int | torch.Tensor:
    """Single CPU source of truth matching `zipsr_moe3d_shell_kernel` (`0` drift on cold experts)."""
    eff_policy = validate_cold_wd_policy(cold_wd_policy)
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(
            f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}"
        )
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")

    if capturable or isinstance(lr, torch.Tensor) or isinstance(state.get("step"), torch.Tensor):
        if sparse_pg_indexing or expert_id_map is not None:
            raise ValueError(
                "capturable=True on MoE3D does not support sparse_pg_indexing=True or "
                "expert_id_map (host scatter/gather cannot execute inside CUDA Graph capture)."
            )
        return _step_moe3d_cpu_ref_capturable(
            p_2d, g_src, g_2d, state, num_experts=num_experts, expert_numel=expert_numel,
            lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay,
            eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, base_seed=base_seed,
            weight_mode=weight_mode, use_cautious=use_cautious, m_stochastic=m_stochastic, m_codebook=m_codebook,
            lazy_expert_step=lazy_expert_step, active_expert_mask=active_expert_mask,
            lr_scale=lr_scale, philox_rounds=philox_rounds, cold_wd_policy=eff_policy,
        )  # fmt: skip

    sc_f = (
        float(cast(float, lr_scale.detach().reshape(()).tolist()))
        if isinstance(lr_scale, torch.Tensor)
        else (float(lr_scale) if lr_scale is not None else 1.0)
    )
    if not math.isfinite(sc_f) or sc_f <= 0.0 or sc_f >= FP32_MAX or not math.isfinite(float(lr)):
        state["step"] = int(state.get("step", 0)) + 1
        return 0

    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    padded_numel = blocks_per_expert * ADAMW4BIT_BLOCK_SIZE
    pad_len = padded_numel - expert_numel
    dev = param.device
    m_q, m_scale, v_q, v_scale = state["m_q"], state["m_scale"], state["v_q"], state["v_scale"]
    expert_steps = state["expert_steps"]
    kahan_buf = state.get("kahan_i8")
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and kahan_buf is None:
        kahan_buf = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
        state["kahan_i8"] = kahan_buf
    n_slots = int(m_q.shape[0]) if sparse_pg_indexing else num_experts
    eff_mask = (
        (
            detect_active_expert_mask(g_src)
            if (lazy_expert_step and not sparse_pg_indexing)
            else torch.ones(n_slots, dtype=torch.uint8, device=dev)
        )
        if active_expert_mask is None
        else normalize_active_expert_mask(active_expert_mask, n_slots, dev)
    )

    nf4_tbl = make_codebook_tensor(m_codebook_levels(m_codebook), dev)
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
    pair_offs = torch.arange(padded_numel // 2, device=dev, dtype=torch.int64)
    valid_1d = torch.ones(padded_numel, dtype=torch.float32, device=dev)
    if pad_len > 0:
        valid_1d[expert_numel:] = 0.0
    updated = 0
    lr_f = float(lr) * sc_f
    decay_f = 1.0 - lr_f * float(weight_decay)
    use_lazy_wd = (
        eff_policy == "lazy_exact"
        and not sparse_pg_indexing
        and float(weight_decay) != 0.0
        and (lazy_expert_step or active_expert_mask is not None)
    )
    l_prev = 0.0
    l_next = 0.0
    e_acc: torch.Tensor | None = None
    if use_lazy_wd:
        l_raw = state.get("log_decay_acc", 0.0)
        l_prev = float(l_raw.detach().item() if isinstance(l_raw, torch.Tensor) else l_raw)
        l_next = l_prev + compute_step_log_decay(lr_f, float(weight_decay))
        e_acc_raw = state.get("expert_log_decay_acc")
        if not isinstance(e_acc_raw, torch.Tensor):
            e_acc_raw = torch.zeros(n_slots, dtype=torch.float32, device=dev)
            state["expert_log_decay_acc"] = e_acc_raw
        e_acc = e_acc_raw
        state["log_decay_acc"] = l_next

    for e_id in range(n_slots):
        if int(eff_mask[e_id].item()) == 0:
            continue
        t_e = int(expert_steps[e_id].item()) + 1
        expert_steps[e_id] = t_e
        bc1 = max(1.0 - (float(beta1) ** t_e), 1e-30)
        bc2 = max(1.0 - (float(beta2) ** t_e), 1e-30)
        orig_e_id = int(expert_id_map[e_id].item()) if expert_id_map is not None else e_id
        pg_e_id = orig_e_id if (sparse_pg_indexing and expert_id_map is not None) else e_id
        if t_e == 1:
            m_prev = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
            v_prev = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
        else:
            m_prev, v_prev = _deq_expert_mv(
                m_q[e_id], m_scale[e_id], v_q[e_id], v_scale[e_id], nf4_tbl, dyn4_tbl, padded_numel
            )
        catchup_e = (
            math.exp(min(0.0, l_prev - float(e_acc[e_id].item())))
            if (use_lazy_wd and e_acc is not None)
            else 1.0
        )
        w_out, m_q_new, v_q_new, m_sc_new, v_sc_new, k_new = _moe3d_expert_step_math(
            p_2d[pg_e_id].to(dtype=torch.float32),
            g_2d[pg_e_id].to(dtype=torch.float32),
            m_prev,
            v_prev,
            kahan_buf[e_id] if kahan_buf is not None else None,
            valid_1d,
            pair_offs,
            blocks_per_expert=blocks_per_expert,
            expert_numel=expert_numel,
            pad_len=pad_len,
            out_dtype=p_2d.dtype,
            e_seed=to_signed_i64(derive_expert_seed(base_seed, orig_e_id)),
            step_arg=t_e,
            lr_f=lr_f,
            decay_f=decay_f,
            bc1=bc1,
            inv_bc1=1.0 / bc1,
            inv_sqrt_bc2=1.0 / math.sqrt(bc2),
            beta1=float(beta1),
            beta2=float(beta2),
            eps=float(eps),
            weight_decay=float(weight_decay),
            eco_ef_gain=float(eco_ef_gain),
            eco_ef_cap=float(eco_ef_cap),
            weight_mode=weight_mode,
            use_cautious=use_cautious,
            m_stochastic=m_stochastic,
            m_codebook=m_codebook,
            philox_rounds=philox_rounds,
            catchup_f=catchup_e,
        )
        if k_new is not None and kahan_buf is not None:
            kahan_buf[e_id].copy_(k_new)
        p_2d[pg_e_id].copy_(w_out)
        m_q[e_id].copy_(m_q_new)
        v_q[e_id].copy_(v_q_new)
        m_scale[e_id].copy_(m_sc_new)
        v_scale[e_id].copy_(v_sc_new)
        if use_lazy_wd and e_acc is not None:
            e_acc[e_id] = l_next
        updated += 1

    state["step"] = int(state.get("step", 0)) + 1
    return updated
