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
"""Single-pass Target-Encoder EMA epilogue launcher over the unified Triton core (`R1`).

All GPU step math delegates to `core/kernels/shells.py::zipsr_single_shell_kernel` with
`EPILOGUE=EPILOGUE_TARGET_EMA`.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch

from ..._device import is_triton_device
from ...core.kernels.shells import check_epilogue_supported
from ...core.kernels.shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_target_ema_v3_kernel,
)
from ...core.kernels.step_device import EPILOGUE_TARGET_EMA, _pack_kahan_i8_sr_triton
from ...core.plugin import register_target_ema_launcher
from ...core.step_cpu import step_quant_cpu_or_eager
from ...kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    extract_and_validate_4bit_state,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from ...quant import ADAMW4BIT_BLOCK_SIZE, bf16_half_ulp_f32, fp32_to_bf16_sr_u16, philox4x32
from ...seed import to_signed_i64

SUPPORTED_TARGET_EMA_MODES: tuple[str, ...] = ("bf16_sr", "bf16_kahan_sr")
_TARGET_MODE_TO_INT: dict[str, int] = {"bf16_sr": 0, "bf16_kahan_sr": 1}
_TARGET_EMA_SEED_XOR: int = 0x517CC1B727220A95
_TARGET_EMA_OFF_XOR: int = 1 << 32
_FLT_MAX_F32: float = 3.4028234663852886e38
_WARNED_TARGET_EMA_FALLBACK: set[str] = set()


def validate_target_ema_mode(target_mode: str) -> int:
    if target_mode not in _TARGET_MODE_TO_INT:
        raise ValueError(
            f"Unsupported target_mode={target_mode!r}; expected one of {SUPPORTED_TARGET_EMA_MODES}."
        )
    return _TARGET_MODE_TO_INT[target_mode]


def pack_kahan_i8_sr(
    res_f32: torch.Tensor, half_ulp: torch.Tensor, r16_int: torch.Tensor
) -> torch.Tensor:
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = torch.where(valid, half_ulp, torch.ones_like(half_ulp))
    q_raw = torch.clamp(
        torch.where(valid, (res_f32 / safe_hu) * 127.0, torch.zeros_like(res_f32)), -127.0, 127.0
    )
    u_f = (r16_int.reshape(res_f32.shape).to(device=res_f32.device, dtype=torch.int64) & 0xFFFF).to(
        dtype=torch.float32
    ) * 1.52587890625e-05
    q_fl = torch.floor(q_raw)
    return torch.clamp(torch.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl), -127.0, 127.0).to(
        dtype=torch.int8
    )


def _step_valid_mask_cpu(
    lr: float | torch.Tensor, lr_scale: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    lr_t = (
        lr.to(device=device, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=device)
    )
    ok = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t.abs() < _FLT_MAX_F32)
    if lr_scale is not None:
        ls = lr_scale.to(device=device, dtype=torch.float32).reshape(())
        prod = lr_t * ls
        ok = (
            ok & torch.isfinite(ls) & (ls > 0.0) & (ls < _FLT_MAX_F32)
            & torch.isfinite(prod) & (prod >= 0.0) & (prod.abs() < _FLT_MAX_F32)
        )  # fmt: skip
    return ok


def step_target_ema_eager(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    lr_scale: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Exact CPU/eager reference for Student ZipSR step + Target-Encoder EMA epilogue."""
    validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    step_ok = _step_valid_mask_cpu(lr, lr_scale, dev)
    if not capturable and not bool(step_ok.item()):
        return tgt_kahan
    if capturable and not bool(step_ok.item()) and not isinstance(lr, torch.Tensor):
        if lr_scale is None:
            return tgt_kahan

    prev_step_val = st["step"]
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)

    eff_lr_scale = lr_scale
    if capturable and (isinstance(lr, torch.Tensor) or lr_scale is not None):
        if eff_lr_scale is None:
            eff_lr_scale = torch.where(
                step_ok,
                torch.ones((), dtype=torch.float32, device=dev),
                torch.zeros((), dtype=torch.float32, device=dev),
            )
    elif not bool(step_ok.item()):
        return tgt_kahan

    step_quant_cpu_or_eager(
        p_local, g_local, st, lr=lr, b1=float(beta1), b2=float(beta2), eps=float(eps),
        wd=float(weight_decay), base_seed=int(base_seed), capturable=bool(capturable),
        use_cautious=bool(use_cautious), eff_mode=int(weight_mode),
        state_format=str(state_format), block_size=int(block_size),
        philox_rounds=int(philox_rounds), m_nf4_sr=bool(m_nf4_sr),
        eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap), lr_scale=eff_lr_scale,
    )  # fmt: skip

    tau_t = (
        tau.to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(tau, torch.Tensor)
        else torch.tensor(float(tau), dtype=torch.float32, device=dev)
    )
    do_tgt = step_ok & torch.isfinite(tau_t) & (tau_t >= 0.0) & (tau_t <= 1.0)
    step_after = st["step"]
    step_counter: int | torch.Tensor = (
        step_after.to(device=dev, dtype=torch.int64).reshape(())
        if isinstance(step_after, torch.Tensor)
        else int(step_after)
    )
    if not capturable and prev_step_val == step_after:
        return tgt_kahan

    n_el = int(p_local.numel())
    w_post_f32 = p_local.detach().reshape(-1).to(dtype=torch.float32)
    t_flat = tgt_local.reshape(-1)
    t_prev_f32 = t_flat.detach().to(dtype=torch.float32)

    if tgt_local.dtype == torch.bfloat16:
        pair_offs = torch.arange((n_el + 1) // 2, device=dev, dtype=torch.int64)
        if m_nf4_sr:
            r0_t, _r1_t, _r2_t, _r3_t = philox4x32(
                int(base_seed) ^ _TARGET_EMA_SEED_XOR,
                pair_offs ^ _TARGET_EMA_OFF_XOR,
                step_counter=step_counter,
                n_rounds=int(philox_rounds),
            )
            r_word = r0_t
        else:
            _r0, _r1, _r2, r3 = philox4x32(
                int(base_seed), pair_offs, step_counter=step_counter, n_rounds=int(philox_rounds)
            )
            r_word = r3
        r16 = torch.stack((r_word & 0xFFFF, (r_word >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        if target_mode == "bf16_kahan_sr":
            assert tgt_kahan is not None
            tk_flat = tgt_kahan.reshape(-1)
            tk_prev = tk_flat.detach().to(dtype=torch.float32)
            t_eff = t_prev_f32 + (tk_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(t_prev_f32)
            t_ideal = tau_t * t_eff + (1.0 - tau_t) * w_post_f32
            t_new_bf16 = t_ideal.to(dtype=torch.bfloat16)
            t_new_f32 = t_new_bf16.to(dtype=torch.float32)
            tk_new = pack_kahan_i8_sr(t_ideal - t_new_f32, bf16_half_ulp_f32(t_new_f32), r16)
            t_flat.copy_(torch.where(do_tgt, t_new_bf16, t_flat))
            tk_flat.copy_(torch.where(do_tgt, tk_new, tk_flat))
        else:
            t_ideal = tau_t * t_prev_f32 + (1.0 - tau_t) * w_post_f32
            t_flat.copy_(torch.where(do_tgt, fp32_to_bf16_sr_u16(t_ideal, r16), t_flat))
    else:
        t_out = (tau_t * t_prev_f32 + (1.0 - tau_t) * w_post_f32).to(dtype=tgt_local.dtype)
        t_flat.copy_(torch.where(do_tgt, t_out, t_flat))
    return tgt_kahan


def launch_zipsr_target_ema_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    use_l1_lut: bool = True,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    blocks_per_program: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    use_triton: bool = True,
    lr_scale: torch.Tensor | None = None,
) -> tuple[str, torch.Tensor | None]:
    """Launch fused single-pass Target-EMA epilogue shell (or CPU/eager fallback)."""
    check_epilogue_supported(EPILOGUE_TARGET_EMA)
    t_mode_int = validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)

    lr_scale_ok = lr_scale is None or (
        isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
    )
    tau_is_tensor = isinstance(tau, torch.Tensor)
    tau_ok = (not isinstance(tau, torch.Tensor)) or (tau.ndim == 0 and tau.device == dev)
    can_triton = (
        bool(use_triton)
        and TRITON_ZIPSR_AVAILABLE
        and is_triton_device(dev)
        and lr_scale_ok
        and tau_ok
        and p_local.dtype == torch.bfloat16
        and tgt_local.dtype == torch.bfloat16
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and tgt_local.is_contiguous()
        and p_local.numel() >= block_size
        and (p_local.numel() % block_size == 0)
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
    )
    if not can_triton:
        if is_triton_device(dev) and bool(use_triton):
            tag = f"{dev.type}:{target_mode}:{p_local.dtype}"
            if tag not in _WARNED_TARGET_EMA_FALLBACK:
                _WARNED_TARGET_EMA_FALLBACK.add(tag)
                warnings.warn(
                    f"Target EMA epilogue falling back to eager reference on {dev} "
                    f"(dtype={p_local.dtype}, numel={p_local.numel()}).",
                    UserWarning,
                    stacklevel=2,
                )
        tk_out = step_target_ema_eager(
            p_local, g_local, tgt_local, st, tau=tau, target_mode=target_mode,
            tgt_kahan=tgt_kahan, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
            weight_decay=weight_decay, base_seed=base_seed, capturable=capturable,
            use_cautious=use_cautious, weight_mode=weight_mode, state_format=state_format,
            block_size=block_size, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr,
            eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale,
        )  # fmt: skip
        return "cpu_ref_target_ema", tk_out

    m_q, m_scale, v_q, v_scale, k_raw = extract_and_validate_4bit_state(
        st, state_format, p_local, weight_mode=weight_mode, alloc_kahan_shape=tuple(p_local.shape)
    )
    kahan_ptr = k_raw if k_raw is not None else p_local
    tk_ptr = tgt_kahan if tgt_kahan is not None else p_local
    has_lr_scale = lr_scale is not None
    has_lr_ptr = isinstance(lr, torch.Tensor)
    sa = advance_step_and_validate_lr(
        st, lr=lr, beta1=beta1, beta2=beta2, dev=dev, lr_scale=lr_scale,
        capturable=bool(capturable or tau_is_tensor),
    )  # fmt: skip
    if not sa.ok:
        return "skipped_invalid_lr", tgt_kahan
    use_captured = sa.use_cap
    if use_captured:
        tau_t = tau.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), dtype=torch.float32, device=dev)  # fmt: skip
        lr_val, lr_ptr_arg = (0.0 if has_lr_ptr else float(lr)), (sa.lr_t if has_lr_ptr else p_local)  # fmt: skip
        step_t, step_next, inv_bc1, bc1, inv_sqrt_bc2, is_first_step, tau_val = sa.step_dev, 1, 1.0, 1.0, 1.0, False, 0.0  # fmt: skip
    else:
        step_t, step_next, inv_bc1, bc1, inv_sqrt_bc2, is_first_step = p_local, sa.step_int, sa.inv_bc1, sa.bc1, sa.inv_sqrt_bc2, sa.is_first  # fmt: skip
        tau_t, lr_val, lr_ptr_arg, tau_val = p_local, sa.lr_f, p_local, float(tau)
    prof, bpp, eff_l1, _cm, tbl_f32, tbl_u64, lk, _cb = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_adamw_4bit_target_ema_v3_kernel,
        blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut,
        num_warps=num_warps, num_stages=num_stages, available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    lr_scale_ptr = lr_scale if has_lr_scale else p_local
    zipsr_adamw_4bit_target_ema_v3_kernel[(triton.cdiv(p_local.numel() // block_size, bpp),)](
        p_local, g_local, m_q, m_scale, v_q, v_scale, kahan_ptr,
        tbl_f32, tbl_u64, p_local.numel(), lr_val, lr_ptr_arg, step_t, lr_scale_ptr,
        step_next, float(beta1), float(beta2), inv_bc1, bc1, inv_sqrt_bc2,
        float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap),
        to_signed_i64(base_seed),
        fp8_row_data_ptr=p_local, fp8_row_scale_ptr=m_scale, amax_out_ptr=m_scale, n_cols=1,
        tgt_ptr=tgt_local, tgt_kahan_ptr=tk_ptr, tau=tau_val, tau_ptr=tau_t,
        monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale,
        BLOCKS_PER_PROGRAM=bpp, IS_FIRST_STEP=is_first_step, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr), USE_L1_LUT=eff_l1,
        PHILOX_ROUNDS=int(philox_rounds), CAPTURED_TENSORS=use_captured,
        HAS_LR_PTR=has_lr_ptr, HAS_LR_SCALE=has_lr_scale, CAPTURED_STEP=use_captured,
        LUT_CACHE_MOD=prof.lut_cache_mod, EPILOGUE=EPILOGUE_TARGET_EMA,
        TARGET_MODE=t_mode_int, **lk,
    )  # fmt: skip
    return "triton_target_ema", tgt_kahan


def _dispatch_target_ema_epilogue(*args: Any, **kwargs: Any) -> tuple[str, torch.Tensor | None]:
    return launch_zipsr_target_ema_step(*args, **kwargs)


register_target_ema_launcher(_dispatch_target_ema_epilogue)

__all__ = [
    "SUPPORTED_TARGET_EMA_MODES",
    "_pack_kahan_i8_sr_triton",
    "launch_zipsr_target_ema_step",
    "pack_kahan_i8_sr",
    "step_target_ema_eager",
    "validate_target_ema_mode",
    "zipsr_adamw_4bit_target_ema_v3_kernel",
]
