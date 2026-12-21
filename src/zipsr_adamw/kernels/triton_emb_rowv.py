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
"""Row-FP32 `v_row[V]` + block-128 symmetric INT8 `m` embedding optimizer kernel.

Achieves `1.032 B/p` (`4/d + 1 + 4/128` B/p) on large vocab / PLE tables with full
FP32 dynamic range for row-level second moments and safe 64-bit indexing for `>2.14B`-element
embedding tensors (e.g. `[262144, 8960]`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from .backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, tl, triton_launch_kwargs

EMB_ROWV_BLOCK_C: int = 128

SUPPORTED_EMB_STATE_MODES: tuple[str, ...] = ("4bit", "fp32", "row_v_int8_m")
EMB_STATE_MODE_ALIASES: dict[str, str] = {
    "row_v_fp32_m_int8": "row_v_int8_m",
    "row_fp32_v_int8_m": "row_v_int8_m",
}
SUPPORTED_PRESETS: tuple[str, ...] = ("rlvr",)
RLVR_PRESET_DEFAULTS: dict[str, Any] = {
    "mode": "bf16_int8_kahan",
    "use_cautious": False,
    "emb_state_mode": "row_v_int8_m",
}


def normalize_emb_state_mode(
    emb_state_mode: str | None,
    *,
    emb_state_fp32: bool = False,
) -> tuple[str, bool]:
    """Validate and normalize `(emb_state_mode, emb_state_fp32)` -> `(canonical_mode, is_fp32)`."""
    if emb_state_mode is None:
        return ("fp32", True) if emb_state_fp32 else ("4bit", False)
    raw = str(emb_state_mode).strip().lower()
    canonical = EMB_STATE_MODE_ALIASES.get(raw, raw)
    if canonical not in SUPPORTED_EMB_STATE_MODES:
        raise ValueError(
            f"Unsupported emb_state_mode={emb_state_mode!r}; expected one of "
            f"{SUPPORTED_EMB_STATE_MODES} (or alias {tuple(EMB_STATE_MODE_ALIASES)})"
        )
    if emb_state_fp32 and canonical in ("4bit", "row_v_int8_m"):
        raise ValueError(
            f"Contradictory options: emb_state_fp32=True cannot be combined with "
            f"emb_state_mode={emb_state_mode!r}"
        )
    return canonical, (canonical == "fp32")


def resolve_preset(
    preset: str | None,
    *,
    mode: str | None,
    use_cautious: bool | None,
    emb_state_mode: str | None,
    default_mode: str = "bf16_sr_noeco",
    default_use_cautious: bool = True,
) -> tuple[str, bool, str | None]:
    """Resolve optional named `preset` (e.g. `'rlvr'`) while preserving explicit overrides."""
    if preset is None:
        return (
            default_mode if mode is None else mode,
            default_use_cautious if use_cautious is None else bool(use_cautious),
            emb_state_mode,
        )
    key = str(preset).strip().lower()
    if key != "rlvr":
        raise ValueError(f"Unsupported preset={preset!r}; expected one of {SUPPORTED_PRESETS}")
    return (
        RLVR_PRESET_DEFAULTS["mode"] if mode is None else mode,
        RLVR_PRESET_DEFAULTS["use_cautious"] if use_cautious is None else bool(use_cautious),
        RLVR_PRESET_DEFAULTS["emb_state_mode"] if emb_state_mode is None else emb_state_mode,
    )


def init_emb_rowv_state(
    p_local: torch.Tensor,
    *,
    capturable: bool = False,
    block_c: int = EMB_ROWV_BLOCK_C,
) -> dict[str, Any]:
    """Allocate `v_row` (`fp32`), `m_q_i8` (`int8`), and `m_scale_i8` (`fp32`) for a 2D embedding."""
    if p_local.ndim < 2:
        raise ValueError(f"row_v_int8_m requires >=2D embedding, got shape={tuple(p_local.shape)}")
    v_dim = int(p_local.shape[0])
    d_dim = p_local.numel() // v_dim
    n_blk = (d_dim + block_c - 1) // block_c
    dev = p_local.device
    step_val: int | torch.Tensor = (
        torch.zeros((), dtype=torch.float32, device=dev) if capturable else 0
    )
    return {
        "step": step_val,
        "v_row": torch.zeros((v_dim,), dtype=torch.float32, device=dev),
        "m_q_i8": torch.zeros((v_dim, d_dim), dtype=torch.int8, device=dev),
        "m_scale_i8": torch.ones((v_dim, n_blk), dtype=torch.float32, device=dev),
    }


@_triton_jit
def _emb_row_v_fp32_m_int8_kernel(
    p_ptr,
    g_ptr,
    v_row_ptr,
    m_q_ptr,
    m_scale_ptr,
    rows,
    cols,
    n_blk,
    inv_cols,
    lr,
    beta1,
    one_m_beta1,
    beta2,
    one_m_beta2,
    inv_bc1,
    inv_sqrt_bc2,
    eps,
    wd,
    lr_scale_ptr,
    step_ptr,
    IS_FIRST: tl.constexpr,
    IS_BF16_P: tl.constexpr,
    IS_BF16_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_LR_SCALE: tl.constexpr = False,
    CAPTURED_STEP: tl.constexpr = False,
):
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
    else:
        lr_sc_f = tl.full((), 1.0, dtype=tl.float32)
    lr_f = lr.to(tl.float32) * lr_sc_f
    if not (
        (lr_sc_f == lr_sc_f)
        & (lr_sc_f > 0.0)
        & (lr_f == lr_f)
        & (tl.abs(lr_f) < flt_max_f)
        & (lr_f >= 0.0)
    ):
        return

    r = tl.program_id(0).to(tl.int64)
    # Safe 64-bit promotion (Triton specializes scalar args == 1 as Python int).
    rows_64 = tl.zeros((), dtype=tl.int64) + rows
    cols_64 = tl.zeros((), dtype=tl.int64) + cols
    n_blk_64 = tl.zeros((), dtype=tl.int64) + n_blk
    if r >= rows_64:
        return

    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    if CAPTURED_STEP:
        step_f = tl.load(step_ptr).to(tl.float32)
        b1_pow = tl.where(b1_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
        b2_pow = tl.where(b2_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
        inv_bc1_f = 1.0 / tl.maximum(1.0 - b1_pow, 1e-30)
        inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
        is_first_rt = step_f <= 1.5
    else:
        inv_bc1_f = inv_bc1.to(tl.float32)
        inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
        is_first_rt = IS_FIRST

    row_base = r * cols_64
    s_row_base = r * n_blk_64
    c_local = tl.arange(0, BLOCK_C).to(tl.int64)

    # Pass 1: row-level FP32 second moment v_row[r] = beta2 * v_prev + (1 - beta2) * mean_d(g^2).
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for b in range(0, n_blk):
        b_64 = tl.zeros((), dtype=tl.int64) + b
        c_offs = b_64 * BLOCK_C + c_local
        mask = c_offs < cols_64
        g_val = tl.load(g_ptr + row_base + c_offs, mask=mask, other=0.0).to(tl.float32)
        acc += g_val * g_val

    sum_g2 = tl.sum(acc, axis=0)
    if is_first_rt:
        v_prev = 0.0
    else:
        v_prev = tl.load(v_row_ptr + r).to(tl.float32)
    v_new = b2_f * v_prev + one_m_beta2 * (sum_g2 * inv_cols)
    tl.store(v_row_ptr + r, v_new)
    inv_den = 1.0 / (tl.sqrt(tl.maximum(v_new, 0.0)) * inv_sbc2_f + eps)

    # Pass 2: block-128 symmetric INT8 first moment m + decoupled weight decay update.
    decay_step = lr_f * wd.to(tl.float32)
    for b in range(0, n_blk):
        b_64 = tl.zeros((), dtype=tl.int64) + b
        c_offs = b_64 * BLOCK_C + c_local
        mask = c_offs < cols_64
        elem_offs = row_base + c_offs

        g_val = tl.load(g_ptr + elem_offs, mask=mask, other=0.0).to(tl.float32)
        w_f32 = tl.load(p_ptr + elem_offs, mask=mask, other=0.0).to(tl.float32)

        if is_first_rt:
            m_prev = tl.zeros([BLOCK_C], dtype=tl.float32)
        else:
            s_prev = tl.load(m_scale_ptr + s_row_base + b_64).to(tl.float32)
            mq_prev = tl.load(m_q_ptr + elem_offs, mask=mask, other=0).to(tl.float32)
            m_prev = mq_prev * s_prev

        m_new = b1_f * m_prev + one_m_beta1 * g_val
        upd = (m_new * inv_bc1_f) * inv_den
        w_dec = w_f32 - decay_step * w_f32
        w_out = tl.where(lr_f != 0.0, w_dec - lr_f * upd, w_dec)

        if IS_BF16_P:
            tl.store(p_ptr + elem_offs, w_out.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + elem_offs, w_out.to(tl.float32), mask=mask)

        abs_m = tl.where(mask, tl.abs(m_new), 0.0)
        amax = tl.max(abs_m, axis=0)
        is_zero = amax == 0.0
        s_new = tl.where(is_zero, 1.0, tl.maximum(amax * (1.0 / 127.0), 1e-35))
        scaled = tl.minimum(tl.maximum(m_new / s_new, -127.0), 127.0)
        q_f = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        q_i8 = tl.where(is_zero, 0, q_f.to(tl.int32)).to(tl.int8)

        tl.store(m_q_ptr + elem_offs, q_i8, mask=mask)
        tl.store(m_scale_ptr + s_row_base + b_64, s_new.to(tl.float32))


def step_emb_rowv_int8_m_eager(
    p: torch.Tensor,
    g: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    capturable: bool = False,
    block_c: int = EMB_ROWV_BLOCK_C,
    lr_scale: torch.Tensor | None = None,
) -> None:
    """Exact CPU/eager parity reference for `_emb_row_v_fp32_m_int8_kernel` with `lr_scale` guard."""
    dev = p.device
    v_dim = int(p.shape[0])
    d_dim = p.numel() // v_dim
    n_blk = (d_dim + block_c - 1) // block_c
    pad = n_blk * block_c - d_dim

    v_row = st["v_row"]
    m_q = st["m_q_i8"]
    m_scale = st["m_scale_i8"]

    lr_base = (
        lr.to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=dev)
    )
    use_tensor_step = capturable or (lr_scale is not None) or isinstance(lr, torch.Tensor)
    if lr_scale is not None:
        ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
        eff_lr = lr_base * ls_f
        do_step_t = torch.isfinite(ls_f) & (ls_f > 0.0) & torch.isfinite(eff_lr) & (eff_lr >= 0.0)
    else:
        eff_lr = lr_base
        do_step_t = torch.isfinite(eff_lr) & (eff_lr >= 0.0)

    if use_tensor_step:
        prev_raw = st["step"]
        step_t = (
            prev_raw.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(prev_raw, torch.Tensor)
            else torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        )
        st["step"] = step_t
        step_t.add_(do_step_t.to(dtype=torch.float32))
        is_first_t = step_t <= 1.5
        bc1 = torch.clamp(1.0 - (float(beta1) ** step_t), min=1e-30)
        bc2 = torch.clamp(1.0 - (float(beta2) ** step_t), min=1e-30)
        inv_bc1: float | torch.Tensor = 1.0 / bc1
        inv_sqrt_bc2: float | torch.Tensor = torch.rsqrt(bc2)
        is_first_flag = False
    else:
        if not bool(do_step_t.item()):
            return
        prev_step = (
            int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        )
        step_next = prev_step + 1
        st["step"] = step_next
        is_first_flag = step_next == 1
        is_first_t = torch.tensor(is_first_flag, dtype=torch.bool, device=dev)
        bc1_f = 1.0 - (float(beta1) ** step_next)
        bc2_f = 1.0 - (float(beta2) ** step_next)
        inv_bc1 = 1.0 / max(bc1_f, 1e-30)
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2_f, 1e-30))

    g2d = g.detach().reshape(v_dim, d_dim).to(dtype=torch.float32)
    w2d = p.detach().reshape(v_dim, d_dim).to(dtype=torch.float32)
    mean_g2 = (g2d * g2d).sum(dim=1) * (1.0 / float(d_dim))
    v_prev = torch.where(is_first_t, torch.zeros_like(v_row), v_row)
    v_new = float(beta2) * v_prev + (1.0 - float(beta2)) * mean_g2
    inv_den = 1.0 / (torch.sqrt(torch.clamp(v_new, min=0.0)) * inv_sqrt_bc2 + float(eps))

    if is_first_flag:
        m_prev = torch.zeros_like(g2d)
    else:
        mq_f = m_q.to(dtype=torch.float32)
        mq_pad = F.pad(mq_f, (0, pad)) if pad else mq_f
        m_prev_all = (mq_pad.view(v_dim, n_blk, block_c) * m_scale.view(v_dim, n_blk, 1)).reshape(
            v_dim, n_blk * block_c
        )[:, :d_dim]
        m_prev = torch.where(is_first_t, torch.zeros_like(g2d), m_prev_all)

    m_new = float(beta1) * m_prev + (1.0 - float(beta1)) * g2d
    upd = (m_new * inv_bc1) * inv_den.view(v_dim, 1)
    w_dec = w2d - (eff_lr * float(weight_decay)) * w2d
    w_out = torch.where(eff_lr != 0.0, w_dec - eff_lr * upd, w_dec)

    if pad:
        m_pad = F.pad(m_new, (0, pad))
        col_mask = (torch.arange(n_blk * block_c, device=dev) < d_dim).view(1, -1)
        m_blk = (m_pad * col_mask).view(v_dim, n_blk, block_c)
    else:
        m_blk = m_new.view(v_dim, n_blk, block_c)

    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0
    s_new = torch.where(
        is_zero, torch.ones_like(amax), torch.clamp(amax * (1.0 / 127.0), min=1e-35)
    )
    scaled = torch.clamp(m_blk / s_new.view(v_dim, n_blk, 1), -127.0, 127.0)
    q_f = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
    q_i8 = (
        torch.where(is_zero.view(v_dim, n_blk, 1), torch.zeros_like(q_f), q_f)
        .to(dtype=torch.int8)
        .reshape(v_dim, n_blk * block_c)[:, :d_dim]
    )

    # Apply fail-closed mask cleanly without `.item()` host sync on device tensors.
    if use_tensor_step:
        v_row.copy_(torch.where(do_step_t, v_new, v_row))
        m_q.copy_(torch.where(do_step_t, q_i8, m_q))
        m_scale.copy_(torch.where(do_step_t, s_new.to(dtype=torch.float32), m_scale))
        p_new = w_out.to(dtype=p.dtype).reshape_as(p)
        p.copy_(torch.where(do_step_t, p_new, p))
    else:
        v_row.copy_(v_new)
        m_q.copy_(q_i8)
        m_scale.copy_(s_new.to(dtype=torch.float32))
        p.copy_(w_out.to(dtype=p.dtype).reshape_as(p))


def launch_emb_rowv_int8_m_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    capturable: bool = False,
    use_triton: bool = True,
    block_c: int = EMB_ROWV_BLOCK_C,
    lr_scale: torch.Tensor | None = None,
) -> str:
    """Launch `_emb_row_v_fp32_m_int8_kernel` on GPU or fall back to exact eager reference."""
    dev = p_local.device
    can_triton = (
        bool(use_triton)
        and TRITON_ZIPSR_AVAILABLE
        and dev.type in ("cuda", "xpu")
        and p_local.ndim >= 2
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and p_local.dtype in (torch.float32, torch.bfloat16)
        and g_local.dtype in (torch.float32, torch.bfloat16)
        and not isinstance(lr, torch.Tensor)
        and (
            lr_scale is None
            or (
                isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
            )
        )
    )
    if not can_triton:
        step_emb_rowv_int8_m_eager(
            p_local,
            g_local,
            st,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            capturable=capturable,
            block_c=block_c,
            lr_scale=lr_scale,
        )
        return "eager_emb_rowv_int8_m"

    v_dim = int(p_local.shape[0])
    d_dim = p_local.numel() // v_dim
    n_blk = (d_dim + block_c - 1) // block_c
    has_lr_scale = lr_scale is not None
    captured_step = bool(capturable or has_lr_scale)

    if captured_step:
        prev_raw = st["step"]
        step_t = (
            prev_raw.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(prev_raw, torch.Tensor)
            else torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        )
        st["step"] = step_t
        if has_lr_scale:
            assert lr_scale is not None
            ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
            lr_f = float(lr) * ls_f
            inc = (torch.isfinite(ls_f) & (ls_f > 0.0) & torch.isfinite(lr_f) & (lr_f >= 0.0)).to(
                dtype=torch.float32
            )
            step_t.add_(inc)
        else:
            step_t.add_(1.0)
        inv_bc1 = 1.0
        inv_sqrt_bc2 = 1.0
        is_first = False
        step_ptr = step_t
    else:
        prev_step = (
            int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        )
        step_next = prev_step + 1
        st["step"] = step_next
        bc1 = 1.0 - (float(beta1) ** step_next)
        bc2 = 1.0 - (float(beta2) ** step_next)
        inv_bc1 = 1.0 / max(bc1, 1e-30)
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
        is_first = step_next == 1
        step_ptr = st["v_row"]

    lr_scale_ptr = lr_scale if has_lr_scale else st["v_row"]
    lk = triton_launch_kwargs(
        dev, num_warps=4, num_stages=1, kernel_fn=_emb_row_v_fp32_m_int8_kernel
    )
    _emb_row_v_fp32_m_int8_kernel[(v_dim,)](
        p_local,
        g_local,
        st["v_row"],
        st["m_q_i8"],
        st["m_scale_i8"],
        v_dim,
        d_dim,
        n_blk,
        1.0 / float(d_dim),
        float(lr),
        float(beta1),
        1.0 - float(beta1),
        float(beta2),
        1.0 - float(beta2),
        inv_bc1,
        inv_sqrt_bc2,
        float(eps),
        float(weight_decay),
        lr_scale_ptr,
        step_ptr,
        IS_FIRST=is_first,
        IS_BF16_P=(p_local.dtype == torch.bfloat16),
        IS_BF16_G=(g_local.dtype == torch.bfloat16),
        BLOCK_C=block_c,
        HAS_LR_SCALE=has_lr_scale,
        CAPTURED_STEP=captured_step,
        **lk,
    )
    return "triton_emb_rowv_int8_m"


__all__ = [
    "EMB_ROWV_BLOCK_C",
    "EMB_STATE_MODE_ALIASES",
    "RLVR_PRESET_DEFAULTS",
    "SUPPORTED_EMB_STATE_MODES",
    "SUPPORTED_PRESETS",
    "_emb_row_v_fp32_m_int8_kernel",
    "init_emb_rowv_state",
    "launch_emb_rowv_int8_m_step",
    "normalize_emb_state_mode",
    "resolve_preset",
    "step_emb_rowv_int8_m_eager",
]
