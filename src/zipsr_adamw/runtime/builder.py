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
"""Turnkey `ZipSRBundle` and `build_zipsr_adamw` factory."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from .._dtensor import unwrap_local
from ..controller import DEFAULT_TRANSIENT_FP32_MIN_GA, ZipsrEmb32StepController
from ..core.config import KernelConfig, MoEConfig, PrecisionConfig, resolve_optimizer_configs
from ..core.grouping_policy import is_inside_repeating_block as _is_inside_repeating_block
from ..distributed.ddp_controller import DDPTransientFP32GradController
from ..grouping import (
    _SSM_FP32_TOKENS,
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    ParamOverrideRule,
    _collect_module_maps,
    _is_conv_param_name,
    _name_matches_patterns,
    is_modality_fp32_param_name,
    match_exempt_cautious_param_ids,
    split_zipsr_named_params,
    split_zipsr_param_groups,
)

if TYPE_CHECKING:
    from ..optim import ZipSRAdamW

_GROUPING_LOGGER = logging.getLogger("zipsr_adamw")
_UNSET: Any = object()


@dataclass
class ZipSRBundle:
    """Turnkey bundle returned by `build_zipsr_adamw` / `build_zipsr_preset`."""

    optimizer: ZipSRAdamW
    controller: ZipsrEmb32StepController | None
    ddp_controller: DDPTransientFP32GradController | None
    emb_param_ids: set[int]
    norm_param_ids: set[int]
    ema: Any | None = None
    target_ema_handle: Any | None = None
    anchor: Any | None = None
    grouping_summary: dict[str, Any] = field(default_factory=dict)


def _collapse_param_pattern(name: str) -> str:
    if not name:
        return "<unnamed>"
    return ".".join("N" if seg.isdigit() else seg for seg in str(name).split("."))


def _compute_grouping_summary(
    groups: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    adaln_ids: set[int],
    conv_ids: set[int],
) -> dict[str, Any]:
    seen_ids: set[int] = set()
    total_params = 0
    quant_params = 0
    quant_tensors = 0
    rowv_params = 0
    rowv_tensors = 0
    fp32_params = 0
    fp32_tensors = 0
    fp32_breakdown: dict[str, int] = {
        "embeddings": 0,
        "norms": 0,
        "ssm": 0,
        "adaln": 0,
        "conv": 0,
        "modality": 0,
        "other": 0,
    }
    fp32_patterns: dict[str, list[int]] = {}

    for grp in groups:
        params = grp["params"]
        p_names = grp.get("param_names") or [""] * len(params)
        is_fp32_grp_state = (
            bool(grp.get("fp32_state", False)) or str(grp.get("mode", mode)) == "fp32_master"
        )
        is_emb_grp = bool(grp.get("zipsr_emb", False))
        is_norm_grp = bool(grp.get("zipsr_norm", False))
        is_rowv_grp = bool(grp.get("emb_row_v_int8_m", False))
        for name, p in zip(p_names, params, strict=True):
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            p_loc = unwrap_local(p)
            n_elem = int(p_loc.numel())
            total_params += n_elem
            if is_fp32_grp_state:
                fp32_params += n_elem
                fp32_tensors += 1
                if is_emb_grp:
                    fp32_breakdown["embeddings"] += n_elem
                elif name and _name_matches_patterns(name, _SSM_FP32_TOKENS):
                    fp32_breakdown["ssm"] += n_elem
                elif pid in adaln_ids:
                    fp32_breakdown["adaln"] += n_elem
                elif is_norm_grp:
                    fp32_breakdown["norms"] += n_elem
                elif pid in conv_ids or (name and _is_conv_param_name(name, p)):
                    fp32_breakdown["conv"] += n_elem
                elif name and is_modality_fp32_param_name(name):
                    fp32_breakdown["modality"] += n_elem
                else:
                    fp32_breakdown["other"] += n_elem
                pat = _collapse_param_pattern(name)
                entry = fp32_patterns.get(pat)
                if entry is None:
                    fp32_patterns[pat] = [1, n_elem]
                else:
                    entry[0] += 1
                    entry[1] += n_elem
            elif is_rowv_grp:
                rowv_params += n_elem
                rowv_tensors += 1
            else:
                quant_params += n_elem
                quant_tensors += 1

    denom = float(total_params)
    top_patterns = [
        {
            "pattern": pat,
            "count": cnt,
            "params": p_cnt,
            "fraction": (p_cnt / denom) if total_params > 0 else 0.0,
        }
        for pat, (cnt, p_cnt) in sorted(
            fp32_patterns.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0])
        )[:3]
    ]
    return {
        "mode": str(mode),
        "total_trainable_params": total_params,
        "quant_4bit_params": quant_params,
        "quant_4bit_tensors": quant_tensors,
        "quant_4bit_fraction": (quant_params / denom) if total_params > 0 else 0.0,
        "row_v_int8_m_params": rowv_params,
        "row_v_int8_m_tensors": rowv_tensors,
        "row_v_int8_m_fraction": (rowv_params / denom) if total_params > 0 else 0.0,
        "fp32_state_params": fp32_params,
        "fp32_state_tensors": fp32_tensors,
        "fp32_state_fraction": (fp32_params / denom) if total_params > 0 else 0.0,
        "fp32_breakdown": fp32_breakdown,
        "top_fp32_patterns": top_patterns,
    }


def build_zipsr_adamw(
    model: nn.Module,
    *,
    lr: float = 1e-3,
    weight_decay: float = _UNSET,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    profile: str | None = None,
    precision: PrecisionConfig | None = None,
    kernel: KernelConfig | None = None,
    moe: MoEConfig | None = None,
    mode: str | None = None,
    use_cautious: bool | None = None,
    cautious_2d_only: bool = _UNSET,
    exempt_cautious_patterns: Sequence[str] | None = None,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    cast_2d_to_bf16: bool = True,
    m_nf4_sr: bool = _UNSET,
    m_codebook: str = _UNSET,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    preset: str | None = None,
    eco_ef_gain: float | None = None,
    eco_ef_cap: float = _UNSET,
    use_triton: bool = _UNSET,
    use_l1_lut: bool = _UNSET,
    triton_num_warps: int | None = None,
    triton_num_stages: int | None = None,
    triton_maxnreg: int | None = None,
    triton_waves_per_eu: int | None = None,
    blocks_per_program: int | None = None,
    mt_max_numel: int | None = None,
    capturable: bool = _UNSET,
    grad_accum: int = 1,
    use_transient_fp32_grad: bool | str = "auto",
    transient_fp32_min_grad_accum: int = DEFAULT_TRANSIENT_FP32_MIN_GA,
    scale_grads_by_inv_ga: bool = False,
    step_in_backward: bool = False,
    max_grad_norm: float | None = None,
    per_param_clip_norm: float | None = None,
    lagged_global_clip: bool = False,
    lagged_clip_ema_beta: float = 0.0,
    use_ddp_transient_hook: bool = False,
    ddp_async_comm: bool = True,
    process_group: Any | None = None,
    scaler: Any | None = None,
    global_seed: int = 0,
    sharded_optimizer: bool = False,
    rank: int = 0,
    state_format: str = "packed",
    create_step_controller: bool = True,
    expert_chunked_3d: bool = _UNSET,
    lazy_expert_step: bool = _UNSET,
    cold_wd_policy: str = _UNSET,
    monitor: Any | None = None,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    promote_ssm_conv_fp32: bool = False,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    warn_non_multiple: str = "summary",
    log_grouping_summary: bool = True,
    fp32_warn_threshold: float = 0.15,
) -> ZipSRBundle:
    """Build a configured `ZipSRAdamW` optimizer plus optional step/DDP controllers."""
    if use_ddp_transient_hook and step_in_backward:
        raise ValueError(
            "use_ddp_transient_hook=True cannot be combined with step_in_backward=True."
        )

    from ..core.grouping_policy import normalize_emb_state_mode, resolve_preset
    from ..optim import ZipSRAdamW as _ZipSRAdamWCls
    from .kernels import triton_emb_rowv as _emb_rowv_ops  # noqa: F401

    p_cfg: PrecisionConfig | None = None
    k_cfg: KernelConfig | None = None
    m_cfg: MoEConfig | None = None
    prof_name: str | None = preset
    if profile is not None or precision is not None or kernel is not None or moe is not None:
        p_cfg, k_cfg, m_cfg, prof_name, eff_wd, eff_emb_fp32 = resolve_optimizer_configs(
            profile=profile, preset=preset, precision=precision, kernel=kernel, moe=moe,
            flat={
                "weight_decay": weight_decay, "mode": mode, "use_cautious": use_cautious,
                "cautious_2d_only": cautious_2d_only, "m_nf4_sr": m_nf4_sr, "m_codebook": m_codebook,
                "emb_state_fp32": emb_state_fp32, "emb_state_mode": emb_state_mode,
                "eco_ef_gain": eco_ef_gain, "eco_ef_cap": eco_ef_cap,
                "use_triton": use_triton, "use_l1_lut": use_l1_lut,
                "triton_num_warps": triton_num_warps, "triton_num_stages": triton_num_stages,
                "triton_maxnreg": triton_maxnreg, "triton_waves_per_eu": triton_waves_per_eu,
                "blocks_per_program": blocks_per_program, "mt_max_numel": mt_max_numel,
                "capturable": capturable, "expert_chunked_3d": expert_chunked_3d,
                "lazy_expert_step": lazy_expert_step, "cold_wd_policy": cold_wd_policy,
            },
            unset_token=_UNSET, lr=lr, resolve_legacy_preset=resolve_preset,
        )  # fmt: skip
        mode, use_cautious, canon_emb_mode = p_cfg.mode, p_cfg.use_cautious, p_cfg.emb_state_mode
        weight_decay = eff_wd
    else:
        mode_res, use_cautious_res, emb_mode_raw = resolve_preset(
            preset,
            mode=mode,
            use_cautious=use_cautious,
            emb_state_mode=emb_state_mode,
        )
        canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
            emb_mode_raw, emb_state_fp32=emb_state_fp32
        )
        mode, use_cautious = mode_res, use_cautious_res
        weight_decay = 0.1 if weight_decay is _UNSET else float(weight_decay)

    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    quant_groups, fp32_groups, emb_ids, norm_ids = split_zipsr_param_groups(
        model,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        emb_state_fp32=eff_emb_fp32,
        emb_state_mode=canon_emb_mode,
        exempt_cautious_patterns=pats,
        conv_fp32_max_numel=conv_fp32_max_numel,
        adaln_fp32_max_numel=adaln_fp32_max_numel,
        promote_ssm_conv_fp32=promote_ssm_conv_fp32,
        lr_rules=lr_rules,
        param_overrides=param_overrides,
    )
    if mode != "fp32_master" and cast_2d_to_bf16:
        cast_count = 0
        has_bf16_linear = False
        for grp in quant_groups:
            if bool(grp.get("fp32_state", False)):
                continue
            grp_mode = str(grp.get("mode", mode))
            if grp_mode == "fp32_master":
                continue
            p_names = grp.get("param_names") or [""] * len(grp["params"])
            for name, p in zip(p_names, grp["params"], strict=True):
                if name and (
                    _name_matches_patterns(name, ("lora_a", "lora_b"))
                    or is_modality_fp32_param_name(name)
                ):
                    continue
                p_loc = unwrap_local(p)
                if (
                    p_loc.is_floating_point()
                    and p_loc.dtype == torch.float32
                    and p_loc.ndim >= 2
                    and id(p) not in emb_ids
                    and id(p) not in norm_ids
                ):
                    p.data = p.data.to(dtype=torch.bfloat16)
                    cast_count += 1
                    has_bf16_linear = True
                elif (
                    p_loc.is_floating_point() and p_loc.dtype == torch.bfloat16 and p_loc.ndim >= 2
                ):
                    has_bf16_linear = True
        if (cast_count > 0 or has_bf16_linear) and (emb_ids or norm_ids):
            warnings.warn(
                f"build_zipsr_adamw cast {cast_count} 2D parameter(s) to BF16 while keeping "
                "promoted embeddings/norms in FP32. Run forward passes under "
                "torch.amp.autocast(..., dtype=torch.bfloat16) or pass cast_2d_to_bf16=False "
                "to avoid mixed-dtype Linear errors.",
                UserWarning,
                stacklevel=2,
            )

    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    all_groups = quant_groups + fp32_groups
    _param_mod_map, conv_ids, adaln_ids = _collect_module_maps(model)
    grouping_summary = _compute_grouping_summary(
        all_groups,
        mode=mode,
        adaln_ids=adaln_ids,
        conv_ids=conv_ids,
    )
    if log_grouping_summary:
        _GROUPING_LOGGER.info(
            "ZipSR grouping (mode=%s, trainable=%d): quant_4bit=%d (%.2f%%), "
            "row_v_int8_m=%d (%.2f%%), fp32_state=%d (%.2f%%)",
            mode,
            grouping_summary["total_trainable_params"],
            grouping_summary["quant_4bit_params"],
            grouping_summary["quant_4bit_fraction"] * 100.0,
            grouping_summary["row_v_int8_m_params"],
            grouping_summary["row_v_int8_m_fraction"] * 100.0,
            grouping_summary["fp32_state_params"],
            grouping_summary["fp32_state_fraction"] * 100.0,
        )
        bd = grouping_summary["fp32_breakdown"]
        _GROUPING_LOGGER.info(
            "ZipSR fp32 breakdown: embeddings=%d, norms=%d, ssm=%d, adaln=%d, "
            "conv=%d, modality=%d, other=%d",
            bd["embeddings"],
            bd["norms"],
            bd["ssm"],
            bd["adaln"],
            bd["conv"],
            bd["modality"],
            bd["other"],
        )
        top_str = (
            ", ".join(
                f"{item['pattern']}(n={item['count']}, {item['params']} params, "
                f"{item['fraction'] * 100.0:.2f}%)"
                for item in grouping_summary["top_fp32_patterns"]
            )
            if grouping_summary["top_fp32_patterns"]
            else "none"
        )
        _GROUPING_LOGGER.info("ZipSR top fp32 patterns: %s", top_str)

    if (
        float(fp32_warn_threshold) > 0.0
        and mode != "fp32_master"
        and grouping_summary["total_trainable_params"] > 0
        and grouping_summary["fp32_state_fraction"] > float(fp32_warn_threshold)
    ):
        top_warn = ", ".join(
            f"{item['pattern']} ({item['params']} params, {item['fraction'] * 100.0:.2f}%)"
            for item in grouping_summary["top_fp32_patterns"]
        )
        warnings.warn(
            f"ZipSR FP32-state trainable parameters are "
            f"{grouping_summary['fp32_state_fraction'] * 100.0:.2f}% "
            f"({grouping_summary['fp32_state_params']}/{grouping_summary['total_trainable_params']}), "
            f"exceeding fp32_warn_threshold={float(fp32_warn_threshold) * 100.0:.1f}%. "
            f"Top FP32 patterns: {top_warn or 'none'}.",
            UserWarning,
            stacklevel=2,
        )

    if p_cfg is not None and k_cfg is not None and m_cfg is not None:
        optimizer = _ZipSRAdamWCls(
            all_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precision=p_cfg,
            kernel=k_cfg,
            moe=m_cfg,
            exempt_cautious_param_ids=exempt_ids,
            global_seed=global_seed,
            sharded_optimizer=sharded_optimizer,
            rank=rank,
            state_format=state_format,
            monitor=monitor,
            warn_non_multiple=warn_non_multiple,
            quiet_startup_summary=True,
        )
        optimizer.profile_name = prof_name
    else:
        optimizer = _ZipSRAdamWCls(
            all_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            mode=mode,
            use_cautious=use_cautious,
            cautious_2d_only=True if cautious_2d_only is _UNSET else cautious_2d_only,
            exempt_cautious_param_ids=exempt_ids,
            m_nf4_sr=False if m_nf4_sr is _UNSET else m_nf4_sr,
            m_codebook="nf4" if m_codebook is _UNSET else m_codebook,
            emb_state_fp32=eff_emb_fp32,
            emb_state_mode=canon_emb_mode,
            eco_ef_gain=eco_ef_gain,
            eco_ef_cap=0.15 if eco_ef_cap is _UNSET else eco_ef_cap,
            use_triton=True if use_triton is _UNSET else use_triton,
            use_l1_lut=True if use_l1_lut is _UNSET else use_l1_lut,
            triton_num_warps=triton_num_warps,
            triton_num_stages=triton_num_stages,
            triton_maxnreg=triton_maxnreg,
            triton_waves_per_eu=triton_waves_per_eu,
            blocks_per_program=blocks_per_program,
            mt_max_numel=mt_max_numel,
            capturable=False if capturable is _UNSET else capturable,
            global_seed=global_seed,
            sharded_optimizer=sharded_optimizer,
            rank=rank,
            state_format=state_format,
            expert_chunked_3d=False if expert_chunked_3d is _UNSET else expert_chunked_3d,
            lazy_expert_step=False if lazy_expert_step is _UNSET else lazy_expert_step,
            cold_wd_policy="lazy_exact" if cold_wd_policy is _UNSET else cold_wd_policy,
            monitor=monitor,
            warn_non_multiple=warn_non_multiple,
            quiet_startup_summary=True,
        )

    ddp_ctl: DDPTransientFP32GradController | None = None
    if use_ddp_transient_hook:
        ddp_ctl = DDPTransientFP32GradController(
            model,
            optimizer,
            grad_accum=grad_accum,
            scale_grads_by_inv_ga=scale_grads_by_inv_ga,
            async_comm=ddp_async_comm,
            process_group=process_group,
            max_grad_norm=max_grad_norm,
            use_transient_fp32_grad=True
            if use_transient_fp32_grad is True
            else (
                grad_accum >= transient_fp32_min_grad_accum
                if use_transient_fp32_grad == "auto"
                else False
            ),
            transient_fp32_min_grad_accum=transient_fp32_min_grad_accum
            if use_transient_fp32_grad == "auto"
            else None,
        )

    step_ctl: ZipsrEmb32StepController | None = None
    if create_step_controller:
        step_ctl = ZipsrEmb32StepController(
            model,
            optimizer,
            grad_accum=grad_accum,
            use_transient_fp32_grad=use_transient_fp32_grad,
            transient_fp32_min_grad_accum=transient_fp32_min_grad_accum,
            scale_grads_by_inv_ga=scale_grads_by_inv_ga,
            step_in_backward=step_in_backward,
            max_grad_norm=max_grad_norm,
            per_param_clip_norm=per_param_clip_norm,
            lagged_global_clip=lagged_global_clip,
            lagged_clip_ema_beta=lagged_clip_ema_beta,
            ddp_controller=ddp_ctl,
            scaler=scaler,
            monitor=monitor,
        )
        optimizer._step_controller = step_ctl

    return ZipSRBundle(
        optimizer=optimizer,
        controller=step_ctl,
        ddp_controller=ddp_ctl,
        emb_param_ids=emb_ids,
        norm_param_ids=norm_ids,
        grouping_summary=grouping_summary,
    )


def unfreeze_module_for_zipsr(
    model: nn.Module,
    module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: ZipSRAdamW,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    betas: tuple[float, float] | None = None,
    eps: float | None = None,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    cast_2d_to_bf16: bool = True,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    ema: Any | None = None,
    controller: Any | None = None,
    scheduler: Any | None = None,
) -> list[dict[str, Any]]:
    """Hot-unfreeze a frozen submodule or prefix and append tagged ZipSR param groups."""
    existing_ids = set(optimizer._param_index_cache.keys())
    matched: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()
    if isinstance(module_or_prefix, nn.Module):
        target_ids = {id(p) for p in module_or_prefix.parameters()}
        for name, p in model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if pid in target_ids and pid not in seen:
                seen.add(pid)
                if not p.requires_grad:
                    p.requires_grad_(True)
                if pid not in existing_ids:
                    matched.append((str(name), p))
    elif isinstance(module_or_prefix, str):
        prefix = module_or_prefix
        for name, p in model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if (name == prefix or name.startswith(prefix)) and pid not in seen:
                seen.add(pid)
                if not p.requires_grad:
                    p.requires_grad_(True)
                if pid not in existing_ids:
                    matched.append((str(name), p))
    else:
        target_ids = {id(p) for p in module_or_prefix}
        for name, p in model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if pid in target_ids and pid not in seen:
                seen.add(pid)
                if not p.requires_grad:
                    p.requires_grad_(True)
                if pid not in existing_ids:
                    matched.append((str(name), p))

    if not matched:
        return []

    base_lr = float(optimizer.defaults["lr"]) if lr is None else float(lr)
    base_wd = (
        float(optimizer.defaults["weight_decay"]) if weight_decay is None else float(weight_decay)
    )
    base_betas = (
        tuple(optimizer.defaults["betas"]) if betas is None else (float(betas[0]), float(betas[1]))
    )
    base_eps = float(optimizer.defaults["eps"]) if eps is None else float(eps)

    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model)
    promo_adaln_ids = {
        id(p)
        for nm, p in matched
        if id(p) in adaln_ids
        and not (
            adaln_fp32_max_numel is not None
            and _is_inside_repeating_block(nm)
            and p.ndim >= 2
            and int(p.numel()) >= int(adaln_fp32_max_numel)
        )
    }
    q_grps, f_grps, emb_ids, norm_ids = split_zipsr_named_params(
        matched,
        lr=base_lr,
        weight_decay=base_wd,
        betas=base_betas,
        eps=base_eps,
        promote_embeddings=True,
        promote_norms=True,
        emb_state_fp32=optimizer.emb_state_fp32,
        emb_state_mode=optimizer.emb_state_mode,
        conv_fp32_max_numel=conv_fp32_max_numel,
        adaln_fp32_max_numel=adaln_fp32_max_numel,
        lr_rules=lr_rules,
        param_overrides=param_overrides,
        param_module_map=param_module_map,
        conv_ids=conv_ids,
        adaln_ids=adaln_ids,
    )
    # RT1-11/RT2-27: promote only non-giant AdaLayerNorm* descendants without tainting shared buckets.
    split_q: list[dict[str, Any]] = []
    for grp in q_grps:
        if any(id(p) in promo_adaln_ids for p in grp["params"]) and not all(
            id(p) in promo_adaln_ids for p in grp["params"]
        ):
            p_names = grp.get("param_names") or [""] * len(grp["params"])
            ada_p: list[torch.nn.Parameter] = []
            ada_n: list[str] = []
            reg_p: list[torch.nn.Parameter] = []
            reg_n: list[str] = []
            for p_obj, nm in zip(grp["params"], p_names, strict=False):
                if id(p_obj) in promo_adaln_ids:
                    ada_p.append(p_obj)
                    ada_n.append(nm)
                else:
                    reg_p.append(p_obj)
                    reg_n.append(nm)
            if reg_p:
                reg_grp = dict(grp)
                reg_grp["params"] = reg_p
                reg_grp["param_names"] = reg_n
                split_q.append(reg_grp)
            ada_grp = dict(grp)
            ada_grp["params"] = ada_p
            ada_grp["param_names"] = ada_n
            ada_grp["zipsr_norm"] = True
            ada_grp["fp32_state"] = True
            ada_grp["cautious_exempt"] = True
            ada_grp["weight_decay"] = 0.0
            f_grps.append(ada_grp)
        else:
            if any(id(p) in promo_adaln_ids for p in grp["params"]):
                grp["zipsr_norm"] = True
                grp["fp32_state"] = True
                grp["cautious_exempt"] = True
                grp["weight_decay"] = 0.0
            split_q.append(grp)
    q_grps = split_q
    for grp in f_grps:
        if any(id(p) in promo_adaln_ids for p in grp["params"]):
            grp["zipsr_norm"] = True
            grp["fp32_state"] = True
            grp["cautious_exempt"] = True
            grp["weight_decay"] = 0.0

    if optimizer.mode != "fp32_master" and cast_2d_to_bf16:
        for grp in q_grps:
            if (
                bool(grp.get("fp32_state", False))
                or str(grp.get("mode", optimizer.mode)) == "fp32_master"
            ):
                continue
            p_names = grp.get("param_names") or [""] * len(grp["params"])
            for name, p in zip(p_names, grp["params"], strict=True):
                if name and (
                    _name_matches_patterns(name, ("lora_a", "lora_b"))
                    or is_modality_fp32_param_name(name)
                ):
                    continue
                p_loc = unwrap_local(p)
                if (
                    p_loc.is_floating_point()
                    and p_loc.dtype == torch.float32
                    and p_loc.ndim >= 2
                    and id(p) not in emb_ids
                    and id(p) not in norm_ids
                    and id(p) not in promo_adaln_ids
                ):
                    p.data = p.data.to(dtype=torch.bfloat16)

    appended: list[dict[str, Any]] = []
    for grp in q_grps + f_grps:
        optimizer.add_param_group(grp)
        appended.append(optimizer.param_groups[-1])

    if ema is not None and hasattr(ema, "register_module"):
        ema.register_module(matched)

    new_params = [p for _n, p in matched]
    if controller is not None:
        if hasattr(controller, "register_params"):
            controller.register_params(new_params)
        if getattr(controller, "_hook_handles", None):
            warnings.warn(
                "unfreeze_module_for_zipsr updated controller backward hooks for newly unfrozen "
                "parameters; verify grad_accum microstep boundaries before next backward().",
                UserWarning,
                stacklevel=2,
            )

    if scheduler is not None and hasattr(scheduler, "base_lrs"):
        if len(scheduler.base_lrs) < len(optimizer.param_groups):
            warnings.warn(
                f"unfreeze_module_for_zipsr appended {len(appended)} param group(s), "
                f"so optimizer has {len(optimizer.param_groups)} groups while LRScheduler tracks "
                f"{len(scheduler.base_lrs)} base_lrs; rebuild the LRScheduler for Phase 2.",
                UserWarning,
                stacklevel=2,
            )
    return appended
