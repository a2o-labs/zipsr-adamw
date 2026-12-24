# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Shared DTensor unwrap, step/LR validation, and Triton launch context for epilogue shells."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from .._dtensor import is_dtensor, is_shard_placement, unwrap_local
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    BackendProfile,
    StepAdvance,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    extract_and_validate_4bit_state,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton_launch_kwargs,
)


def validate_optional_scalar_on_device(t: torch.Tensor | None, dev: torch.device) -> bool:
    """Return True iff `t` is `None` or a 0-D tensor placed on `dev`."""
    return t is None or (isinstance(t, torch.Tensor) and t.ndim == 0 and t.device == dev)


def unwrap_checked(t: torch.Tensor, name: str, allow_sharded: bool) -> torch.Tensor:
    """Unwrap DTensor to local storage, rejecting sharded DTensors unless `allow_sharded=True`."""
    if is_dtensor(t) and not allow_sharded:
        if any(is_shard_placement(pl) for pl in getattr(t, "placements", ())):
            raise ValueError(f"Sharded DTensor {name!r} rejected; pass allow_sharded_dtensor=True.")
    return unwrap_local(t)


class _EpilogueLaunchContext(NamedTuple):
    adv: StepAdvance
    m_q: torch.Tensor
    m_scale: torch.Tensor
    v_q: torch.Tensor
    v_scale: torch.Tensor
    kahan_ptr: torch.Tensor
    prof: BackendProfile
    bpp: int
    eff_l1: bool
    cache_mod: str
    tbl_f32: torch.Tensor
    tbl_u64: torch.Tensor
    lk: dict[str, Any]
    m_cb_id: int
    has_lr_scale: bool
    has_lr_ptr: bool
    captured_step: bool
    lr_val: float
    lr_ptr_arg: torch.Tensor
    step_ptr: torch.Tensor
    lr_scale_ptr: torch.Tensor
    valid_step_dev: torch.Tensor | None
    step_next: int
    is_first_step: bool
    inv_bc1: float
    bc1: float
    inv_sqrt_bc2: float


def prepare_epilogue_launch(
    p_local: torch.Tensor, st: dict[str, Any], *, kernel_fn: Any, state_format: str,
    weight_mode: int, lr: float | torch.Tensor, beta1: float, beta2: float,
    lr_scale: torch.Tensor | None = None, capturable: bool = False,
    step_t: torch.Tensor | None = None, step_counter: int | None = None,
    is_first_step: bool | None = None, strict_step_t: bool = False,
    blocks_per_program: int | None = None, use_l1_lut: bool = True, m_codebook: str = "nf4",
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, allow_sharded: bool = True, empty_kahan_fallback: bool = False,
    cap_lr_from_item: bool = False, dummy_on_m_scale: bool = False,
    preextracted_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> _EpilogueLaunchContext | None:  # fmt: skip
    """Validate 4-bit state, advance step/LR, and assemble Triton launch kwargs (`None` if skipped)."""
    dev = p_local.device
    m_q, m_sc, v_q, v_sc, k_raw = (
        extract_and_validate_4bit_state(st, state_format, p_local, weight_mode=weight_mode, alloc_kahan_shape=tuple(p_local.shape), allow_sharded=allow_sharded)
        if preextracted_state is None else preextracted_state
    )  # fmt: skip
    adv = advance_step_and_validate_lr(
        st, lr=lr, beta1=beta1, beta2=beta2, dev=dev, lr_scale=lr_scale, capturable=capturable,
        step_t=step_t, step_counter=step_counter, is_first_step=is_first_step, strict_step_t=strict_step_t,
    )  # fmt: skip
    if not adv.ok:
        return None
    kahan_ptr = k_raw if k_raw is not None else (torch.empty(0, dtype=torch.int8, device=dev) if empty_kahan_fallback else p_local)  # fmt: skip
    prof, bpp, eff_l1, cache_mod, tbl_f32, tbl_u64, lk, m_cb_id = prepare_triton_launch_env(
        dev, kernel_fn=kernel_fn, blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut,
        m_codebook=m_codebook, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg,
        waves_per_eu=waves_per_eu, available=TRITON_ZIPSR_AVAILABLE, launch_kwargs_fn=triton_launch_kwargs,
        l1_tables_fn=build_zipsr_v3_l1_tables, profile_fn=resolve_backend_profile,
    )  # fmt: skip
    dummy = m_sc if dummy_on_m_scale else p_local
    has_lrs, has_lrp = adv.lr_sc_dev is not None, isinstance(lr, torch.Tensor)
    if adv.use_cap:
        lr_val = (float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)) if cap_lr_from_item else (adv.lr_f if strict_step_t else (0.0 if has_lrp else float(lr)))  # fmt: skip
        lr_ptr_arg = (adv.lr_t if adv.lr_t is not None else p_local) if (strict_step_t or has_lrp) else p_local  # fmt: skip
        step_ptr, step_next, is_first_out, inv_bc1, bc1, inv_sbc2 = (adv.step_dev if adv.step_dev is not None else dummy), (adv.step_int if strict_step_t else 1), False, 1.0, 1.0, 1.0  # fmt: skip
    else:
        lr_val, lr_ptr_arg, step_ptr, step_next, is_first_out, inv_bc1, bc1, inv_sbc2 = adv.lr_f, p_local, dummy, adv.step_int, adv.is_first, adv.inv_bc1, adv.bc1, adv.inv_sqrt_bc2  # fmt: skip
    return _EpilogueLaunchContext(
        adv, m_q, m_sc, v_q, v_sc, kahan_ptr, prof, bpp, eff_l1, cache_mod, tbl_f32, tbl_u64, lk,
        m_cb_id, has_lrs, has_lrp, adv.use_cap, lr_val, lr_ptr_arg, step_ptr,
        adv.lr_sc_dev if adv.lr_sc_dev is not None else dummy,
        adv.valid_step_dev if has_lrs else None, step_next, is_first_out, inv_bc1, bc1, inv_sbc2,
    )  # fmt: skip


__all__ = ["_EpilogueLaunchContext", "prepare_epilogue_launch", "unwrap_checked", "validate_optional_scalar_on_device"]  # fmt: skip
