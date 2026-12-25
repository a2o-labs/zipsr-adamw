# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Typed immutable configs, unified `PROFILE_SPECS`, fail-fast validator, and startup summary."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from .._dtensor import unwrap_local
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL, DEFAULT_PHILOX_ROUNDS
from .grouping_policy import normalize_emb_state_mode

_STARTUP_LOGGER = logging.getLogger("zipsr_adamw")
_SUPPORTED_MODES: tuple[str, ...] = ("fp32_master", "bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050")  # fmt: skip
_VALID_HW_SR: tuple[Any, ...] = ("auto", True, False)


@dataclass(frozen=True, slots=True)
class PrecisionConfig:
    """Immutable precision config (instance attr only; never inside optimizer state/meta)."""

    mode: str = "bf16_sr_noeco"
    m_codebook: str = "nf4"
    m_nf4_sr: bool = False
    emb_state_mode: str = "4bit"
    use_cautious: bool = True
    cautious_2d_only: bool = True
    eco_ef_gain: float | None = None
    eco_ef_cap: float = 0.15
    block_size: int = ADAMW4BIT_BLOCK_SIZE
    min_numel: int = ADAMW4BIT_MIN_NUMEL
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS


@dataclass(frozen=True, slots=True)
class KernelConfig:
    """Immutable kernel execution config (instance attr only; never inside state/meta)."""

    backend: str | None = "triton"
    use_triton: bool = True
    use_l1_lut: bool = True
    capturable: bool = False
    num_warps: int | None = None
    num_stages: int | None = None
    maxnreg: int | None = None
    waves_per_eu: int | None = None
    blocks_per_program: int | None = None
    mt_max_numel: int | None = None
    mt_cache_max_entries: int = 128
    use_hw_bf16_sr: str | bool = "auto"


@dataclass(frozen=True, slots=True)
class MoEConfig:
    """Immutable grouped-3D MoE config (instance attr only; never inside state/meta)."""

    expert_chunked_3d: bool = False
    lazy_expert_step: bool = False
    cold_wd_policy: str = "lazy_exact"


# fmt: off
PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "llm_pretrain": {"mode": "bf16_sr_noeco", "m_codebook": "nf4", "emb_state_mode": "fp32", "use_cautious": True, "cautious_2d_only": True, "philox_rounds": 7},
    "llm_sft": {"mode": "bf16_sr_noeco", "emb_state_mode": "fp32", "use_cautious": True, "cautious_2d_only": True, "philox_rounds": 7},
    "vla_continuous": {"mode": "bf16_int8_kahan", "use_cautious": True, "cautious_2d_only": True, "emb_state_mode": "4bit", "default_weight_decay": 0.01, "philox_rounds": 7},
    "rlvr_colocated": {"mode": "bf16_sr_noeco", "m_codebook": "nf4", "emb_state_mode": "fp32", "use_cautious": False, "default_weight_decay": 0.0, "philox_rounds": 7},
    "moe_sparse": {"mode": "bf16_sr_noeco", "m_codebook": "nf4", "emb_state_mode": "fp32", "use_cautious": True, "cautious_2d_only": True, "expert_chunked_3d": True, "lazy_expert_step": True, "cold_wd_policy": "lazy_exact", "philox_rounds": 7},
}
# fmt: on


def validate_config_matrix(
    *, mode: str | None = None, weight_mode: int | None = None, m_codebook: str = "nf4",
    block_size: int = ADAMW4BIT_BLOCK_SIZE, eco_ef_gain: float | None = None,
    eco_ef_cap: float = 0.15, philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_hw_bf16_sr: str | bool = "auto", epilogue: int | None = None,
    fp8_epilogue: bool = False, target_ema: bool = False, delta_epilogue: bool = False,
    expert_chunked_3d: bool = False, step_in_backward: bool = False,
    max_grad_norm: float | None = None, lagged_global_clip: bool = False,
    use_ddp_transient_hook: bool = False, has_host_anchor: bool = False,
    has_step_controller: bool = False, capturable: bool = False,
    cpu_offload: bool = False, expert_pager: bool = False,
    plugin_supports_negative_lr_skip: bool = True,
) -> None:  # fmt: skip
    """Fail-fast validator raising `ValueError` on unsupported option combinations."""
    if mode is not None and mode not in _SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {_SUPPORTED_MODES}")
    if int(block_size) != ADAMW4BIT_BLOCK_SIZE:
        raise ValueError(f"ZipSRAdamW supports block_size={ADAMW4BIT_BLOCK_SIZE} only, got {block_size}")  # fmt: skip
    if float(eco_ef_cap) < 0.0:
        raise ValueError(f"eco_ef_cap must be >= 0.0, got {eco_ef_cap}")
    eff_eco = (0.5 if mode == "bf16_rtn_eco050" else 0.0) if eco_ef_gain is None else float(eco_ef_gain)  # fmt: skip
    if eff_eco < 0.0:
        raise ValueError(f"eco_ef_gain must be >= 0.0, got {eff_eco}")
    # fmt: off
    if mode == "bf16_sr_noeco" and eff_eco > 0.0:
        raise ValueError(f"eco_ef_gain={eff_eco} (> 0.0) is incompatible with mode='bf16_sr_noeco'.")
    if int(philox_rounds) < 1:
        raise ValueError(f"philox_rounds must be >= 1, got {philox_rounds}")
    if use_hw_bf16_sr not in _VALID_HW_SR:
        raise ValueError(f"use_hw_bf16_sr must be 'auto', True, or False; got {use_hw_bf16_sr!r}")
    if str(m_codebook) != "nf4" and (fp8_epilogue or target_ema or delta_epilogue or epilogue == 4):
        raise ValueError(f"Epilogues support m_codebook='nf4' only, got {m_codebook!r}.")
    if (delta_epilogue or epilogue == 4) and (mode == "fp32_master" or weight_mode == 0):
        raise ValueError("EPILOGUE_DIRTY_XOR_DELTA (4) supports BF16 weight modes (1/2/3) only.")
    if (delta_epilogue or epilogue == 4) and expert_chunked_3d:
        raise ValueError("EPILOGUE_DIRTY_XOR_DELTA (4) is incompatible with expert_chunked_3d=True.")
    if step_in_backward and use_ddp_transient_hook:
        raise ValueError("use_ddp_transient_hook=True cannot be combined with step_in_backward=True.")
    if step_in_backward and max_grad_norm is not None and not lagged_global_clip:
        raise ValueError("step_in_backward=True with max_grad_norm requires lagged_global_clip=True.")
    if step_in_backward and has_host_anchor and not has_step_controller:
        raise ValueError("HostAnchorW0 with step_in_backward=True requires a step controller plugin.")
    if capturable and (cpu_offload or expert_pager or not plugin_supports_negative_lr_skip):
        raise ValueError("capturable=True incompatible with offload/pager or unsupported plugin.")
    # fmt: on


def _pick(name: str, flat: Any, cfg_val: Any, prof_val: Any, default: Any, *, has_cfg: bool, has_flat: bool) -> Any:  # fmt: skip
    if has_flat and has_cfg and flat != cfg_val:
        raise ValueError(f"Conflicting {name}: flat kwarg={flat!r} vs config field={cfg_val!r}")
    return flat if has_flat else (cfg_val if has_cfg else (prof_val if prof_val is not None else default))  # fmt: skip


def resolve_optimizer_configs(
    *, profile: str | None, preset: str | None, precision: PrecisionConfig | None,
    kernel: KernelConfig | None, moe: MoEConfig | None, flat: Mapping[str, Any],
    unset_token: Any, lr: float | torch.Tensor, resolve_legacy_preset: Any,
) -> tuple[PrecisionConfig, KernelConfig, MoEConfig, str | None, float, bool]:  # fmt: skip
    """Fold `profile=`, Config objects, and legacy flat kwargs with conflict rejection."""
    if profile is not None and preset is not None:
        raise ValueError(f"Cannot combine profile={profile!r} and legacy preset={preset!r}.")
    if (profile is not None or preset is not None) and (precision is not None or moe is not None):
        raise ValueError("Cannot combine profile=/preset= with precision=/moe= (pass either profile/preset or config objects).")  # fmt: skip
    for lbl, obj, cls in (
        ("precision", precision, PrecisionConfig),
        ("kernel", kernel, KernelConfig),
        ("moe", moe, MoEConfig),
    ):
        if obj is not None and not isinstance(obj, cls):
            raise TypeError(f"{lbl} must be {cls.__name__} or None, got {type(obj).__name__}")
    # fmt: off
    for rk in ("weight_decay", "block_size", "min_numel", "philox_rounds", "cold_wd_policy", "cautious_2d_only", "eco_ef_cap", "m_codebook", "m_nf4_sr", "use_triton", "use_l1_lut", "capturable", "mt_cache_max_entries", "use_hw_bf16_sr", "expert_chunked_3d", "lazy_expert_step"):
        if flat.get(rk, unset_token) is None:
            raise ValueError(f"{rk} cannot be None; omit it to use the default.")
    # fmt: on
    prof_key = str(profile).strip().lower() if profile is not None else None
    if prof_key is not None and prof_key not in PROFILE_SPECS:
        raise ValueError(f"Unsupported profile={profile!r}; expected one of {tuple(PROFILE_SPECS)}")
    ps = PROFILE_SPECS[prof_key] if prof_key is not None else {}
    _has = lambda k: flat.get(k, unset_token) is not unset_token and flat.get(k) is not None  # noqa: E731
    lm, lc, le = resolve_legacy_preset(preset, mode=flat["mode"] if _has("mode") else None, use_cautious=flat["use_cautious"] if _has("use_cautious") else None, emb_state_mode=flat["emb_state_mode"] if _has("emb_state_mode") else None) if preset is not None else (None, None, None)  # fmt: skip
    _p = lambda k, d, pv=None: _pick(k, flat.get(k), getattr(precision, k) if precision else None, ps.get(k) if pv is None else pv, d, has_cfg=precision is not None, has_flat=_has(k))  # noqa: E731  # fmt: skip
    _k = lambda k, fk, d: _pick(fk, flat.get(fk), getattr(kernel, k) if kernel else None, None, d, has_cfg=kernel is not None, has_flat=_has(fk))  # noqa: E731  # fmt: skip
    _m = lambda k, d: _pick(k, flat.get(k), getattr(moe, k) if moe else None, ps.get(k), d, has_cfg=moe is not None, has_flat=_has(k))  # noqa: E731  # fmt: skip
    mode = _p("mode", "bf16_sr_noeco", lm if lm is not None else ps.get("mode"))
    emb_raw = _p("emb_state_mode", "4bit", le if le is not None else ps.get("emb_state_mode"))
    use_emb_arg = _has("emb_state_mode") or precision is not None or ps.get("emb_state_mode") is not None or le is not None  # fmt: skip
    canon_emb, is_emb_fp32 = normalize_emb_state_mode(emb_raw if use_emb_arg else None, emb_state_fp32=bool(flat["emb_state_fp32"]) if _has("emb_state_fp32") else False)  # fmt: skip
    raw_kb = flat.get("kernel_backend", unset_token)
    # fmt: off
    if _has("kernel_backend") and kernel is not None and isinstance(raw_kb, str) and raw_kb != kernel.backend:
        raise ValueError(f"Conflicting kernel_backend: {raw_kb!r} vs {kernel.backend!r}")
    # fmt: on
    # fmt: off
    p_cfg = PrecisionConfig(
        mode=mode, m_codebook=str(_p("m_codebook", "nf4")), m_nf4_sr=bool(_p("m_nf4_sr", False)),
        emb_state_mode=canon_emb, use_cautious=bool(_p("use_cautious", True, lc if lc is not None else ps.get("use_cautious"))),
        cautious_2d_only=bool(_p("cautious_2d_only", True)),
        eco_ef_gain=(0.5 if mode == "bf16_rtn_eco050" else 0.0) if (eg := _p("eco_ef_gain", None)) is None else float(eg),
        eco_ef_cap=float(_p("eco_ef_cap", 0.15)), block_size=int(_p("block_size", ADAMW4BIT_BLOCK_SIZE)),
        min_numel=int(_p("min_numel", ADAMW4BIT_MIN_NUMEL)), philox_rounds=int(_p("philox_rounds", DEFAULT_PHILOX_ROUNDS)),
    )
    # fmt: on
    # fmt: off
    k_cfg = KernelConfig(
        backend=raw_kb if (_has("kernel_backend") and isinstance(raw_kb, str)) else (kernel.backend if kernel else None),
        use_triton=bool(_k("use_triton", "use_triton", True)), use_l1_lut=bool(_k("use_l1_lut", "use_l1_lut", True)),
        capturable=bool(_k("capturable", "capturable", False)), num_warps=_k("num_warps", "triton_num_warps", None),
        num_stages=int(v) if (v := _k("num_stages", "triton_num_stages", None)) is not None else None,
        maxnreg=_k("maxnreg", "triton_maxnreg", None),
        waves_per_eu=int(v) if (v := _k("waves_per_eu", "triton_waves_per_eu", None)) is not None else None,
        blocks_per_program=int(v) if (v := _k("blocks_per_program", "blocks_per_program", None)) is not None else None,
        mt_max_numel=int(v) if (v := _k("mt_max_numel", "mt_max_numel", None)) is not None else None,
        mt_cache_max_entries=max(1, int(_k("mt_cache_max_entries", "mt_cache_max_entries", 128))),
        use_hw_bf16_sr=_k("use_hw_bf16_sr", "use_hw_bf16_sr", "auto"),
    )
    m_cfg = MoEConfig(expert_chunked_3d=bool(_m("expert_chunked_3d", False)), lazy_expert_step=bool(_m("lazy_expert_step", False)), cold_wd_policy=str(_m("cold_wd_policy", "lazy_exact")))
    validate_config_matrix(mode=p_cfg.mode, m_codebook=p_cfg.m_codebook, block_size=p_cfg.block_size, eco_ef_gain=p_cfg.eco_ef_gain, eco_ef_cap=p_cfg.eco_ef_cap, philox_rounds=p_cfg.philox_rounds, use_hw_bf16_sr=k_cfg.use_hw_bf16_sr)
    # fmt: on
    if prof_key == "llm_sft" and not isinstance(lr, torch.Tensor) and float(lr) <= 0.00001:
        warnings.warn("profile='llm_sft' with lr <= 1e-5: consider mode='bf16_int8_kahan' or BF16 HostAnchorW0 / WiSE-FT.", UserWarning, stacklevel=3)  # fmt: skip
    elif prof_key == "vla_continuous":
        warnings.warn("profile='vla_continuous': recommend attaching HostPolyakEMA (0 B GPU VRAM).", UserWarning, stacklevel=3)  # fmt: skip
    eff_wd = float(flat["weight_decay"]) if _has("weight_decay") else float(ps.get("default_weight_decay", 0.01))  # fmt: skip
    return p_cfg, k_cfg, m_cfg, prof_key or preset, eff_wd, is_emb_fp32


def _is_fp32_state_readonly(opt: Any, p: torch.Tensor, g: dict[str, Any]) -> bool:
    pl = unwrap_local(p)
    if bool(g.get("fp32_state", False)) or ((opt.emb_state_fp32 or opt.emb_state_mode == "row_v_int8_m") and bool(g.get("zipsr_emb", False)) and not bool(g.get("emb_row_v_int8_m", False))) or pl.ndim < 2 or int(p.numel()) == 0:  # fmt: skip
        return True
    if opt._should_use_moe3d(p, g) and int(p.numel()) >= opt.min_numel:
        return False
    return int(p.numel()) < opt.min_numel or (int(pl.numel()) % opt.block_size != 0)


def format_startup_summary(optimizer: Any, *, profile_name: str | None, max_ratio: float = 0.05) -> tuple[str, str, str]:  # fmt: skip
    """Build the canonical 3-line Rank-0 startup memory & FP32-2D summary (zero side effects)."""
    seen: set[int] = set()
    tot = q_n = rv_n = f32_n = ne2_tot = ne2_f32 = w_bytes = s_bytes = 0
    pats: dict[str, int] = {}
    for g in optimizer.param_groups:
        pn = list(g.get("param_names") or ())
        pn += [""] * (len(g["params"]) - len(pn))
        for nm, p in zip(pn, g["params"], strict=False):
            if id(p) in seen:
                continue
            seen.add(id(p))
            pl = unwrap_local(p)
            ne = int(pl.numel())
            tot, w_bytes = tot + ne, w_bytes + ne * int(pl.element_size())
            is_2d_ne = (not bool(g.get("zipsr_emb", False))) and pl.ndim >= 2
            ne2_tot += ne if is_2d_ne else 0
            if _is_fp32_state_readonly(optimizer, p, g):
                f32_n, s_bytes = f32_n + ne, s_bytes + ne * 8
                if is_2d_ne:
                    ne2_f32 += ne
                    pat = ".".join("N" if s.isdigit() else s for s in str(nm or "<unnamed>").split("."))  # fmt: skip
                    pats[pat] = pats.get(pat, 0) + ne
            elif bool(g.get("emb_row_v_int8_m", False)):
                rv_n, s_bytes = rv_n + ne, s_bytes + ne + int(pl.shape[0]) * 4
            else:
                q_n, s_bytes = q_n + ne, s_bytes + int(ne * 1.0625) + (ne if optimizer.mode == "bf16_int8_kahan" else 0)  # fmt: skip
    # fmt: off
    den, d2 = float(max(1, tot)), float(max(1, ne2_tot))
    e_ratio, w_g, s_g, bpp = float(ne2_f32) / d2, w_bytes / float(1024**3), s_bytes / float(1024**3), float(w_bytes + s_bytes) / den
    top3 = sorted(pats.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    top_str = ", ".join(f"{k}({100.0 * v / d2:.1f}%)" for k, v in top3) if top3 else "none(0.0%)"
    bk = getattr(optimizer, "_plugin_requested", None) or ("triton" if optimizer.use_triton else "eager")
    # fmt: on
    return (
        f"ZipSRAdamW[profile={profile_name or 'default'} mode={optimizer.mode} backend={bk}]: total={tot / 1e6:.2f}M | 4-bit={100.0 * q_n / den:.1f}% ({q_n * 1.0625 / 1e9:.2f} GB) | row_v={100.0 * rv_n / den:.1f}% | fp32={100.0 * f32_n / den:.1f}% (non_emb_2d={100.0 * e_ratio:.1f}%)",
        f"ZipSRAdamW memory estimate: weights={w_g:.2f} GiB + opt_state={s_g:.2f} GiB = {w_g + s_g:.2f} GiB persistent ({bpp:.2f} B/p vs 12.00 B/p FP32, {12.0 / max(bpp, 1e-6):.2f}x)",
        f"ZipSRAdamW top FP32-2D: {top_str} | guard<={100.0 * max_ratio:.1f}% [{'OK' if e_ratio <= max_ratio else 'WARN'}]",
    )


def emit_startup_summary(optimizer: Any, *, profile_name: str | None, quiet: bool = False, max_ratio: float = 0.05) -> tuple[str, str, str] | None:  # fmt: skip
    if (
        quiet
        or int(getattr(optimizer, "rank", 0)) != 0
        or (dist.is_available() and dist.is_initialized() and int(dist.get_rank()) != 0)
    ):
        return None
    lines = format_startup_summary(optimizer, profile_name=profile_name, max_ratio=max_ratio)
    for ln in lines:
        _STARTUP_LOGGER.info(ln)
    return lines


__all__ = ["PROFILE_SPECS", "KernelConfig", "MoEConfig", "PrecisionConfig", "emit_startup_summary", "format_startup_summary", "resolve_optimizer_configs", "validate_config_matrix"]  # fmt: skip
