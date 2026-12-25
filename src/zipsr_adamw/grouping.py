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
"""Parameter grouping consumer backed by declarative `core.grouping_policy` (`R5`)."""

from __future__ import annotations

import fnmatch
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ._dtensor import unwrap_local as _unwrap_local
from .core.grouping_policy import (
    CONV_MODULES as _CONV_MODULES,
)
from .core.grouping_policy import (
    ArchProfile,
    GroupingPolicy,
    get_arch_profile,
    is_1d_norm_module,
    is_adaln_module,
    is_embedding_module,
    is_modality_fp32_param_name,
    is_moe_grouped_tensor,
    is_moe_router_2d_param,
    is_moe_router_param_name,
    is_ssm_fp32_param_name,
    is_ssm_tier2_param_name,
    list_arch_profiles,
    register_arch_profile,
)
from .core.grouping_policy import collect_module_maps as _collect_module_maps
from .core.grouping_policy import is_conv_param_name as _is_conv_param_name
from .core.grouping_policy import is_norm_param_name as _is_norm_param_name
from .core.grouping_policy import name_matches_exempt_cautious as _name_matches_exempt_cautious
from .core.grouping_policy import name_matches_segments as _name_matches_patterns

_DEFAULT_PROF = get_arch_profile("default")
_VALID_OVERRIDE_MODES: frozenset[str] = frozenset(
    {"fp32_master", "bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"}
)
DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: tuple[str, ...] = _DEFAULT_PROF.cautious_exempt_tokens
_DIRECT_EMBED_PARAM_TOKENS: tuple[str, ...] = _DEFAULT_PROF.direct_embed_param_tokens
_EMBED_NAME_TOKENS: tuple[str, ...] = _DEFAULT_PROF.embed_module_tokens
_SSM_FP32_TOKENS: tuple[str, ...] = _DEFAULT_PROF.ssm_fp32_tokens
_ALWAYS_FP32_CONV_TOKENS: tuple[str, ...] = _DEFAULT_PROF.always_fp32_conv_tokens
_DIT_COND_FP32_TOKENS: tuple[str, ...] = (
    get_arch_profile("dit_diffusion").modality_fp32_tokens
    + get_arch_profile("dit_diffusion").head_only_modality_fp32_tokens
)
_VLA_FP32_HEAD_TOKENS: tuple[str, ...] = (
    get_arch_profile("vla_robotics").modality_fp32_tokens
    + get_arch_profile("vlm").modality_fp32_tokens
)
_RESERVED_GROUP_KEYS: frozenset[str] = frozenset(
    {
        "params",
        "param_names",
        "lr",
        "betas",
        "eps",
        "weight_decay",
        "zipsr_emb",
        "is_embedding",
        "emb_state_mode",
        "zipsr_norm",
        "fp32_state",
        "cautious_exempt",
        "is_moe_grouped",
        "emb_row_v_int8_m",
    }  # fmt: skip
)


@dataclass(frozen=True, slots=True)
class ParamOverrideRule:
    """First-match-wins per-parameter hyperparameter override preserving ZipSR safety tags."""

    pattern: str
    lr: float | None = None
    lr_scale: float | None = None
    weight_decay: float | None = None
    betas: tuple[float, float] | None = None
    eps: float | None = None
    mode: str | None = None
    fp32_state: bool | None = None
    cautious_exempt: bool | None = None
    allow_1d_decay: bool = False
    match_kind: Literal["auto", "prefix", "glob", "regex"] = "auto"

    def __post_init__(self) -> None:
        if not str(self.pattern).strip():
            raise ValueError("ParamOverrideRule.pattern must be non-empty.")
        if self.lr is not None and self.lr_scale is not None:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): 'lr' and 'lr_scale' are mutually exclusive."
            )
        for field_name, val in (
            ("lr", self.lr),
            ("lr_scale", self.lr_scale),
            ("weight_decay", self.weight_decay),
            ("eps", self.eps),
        ):
            if val is not None and float(val) < 0.0:
                raise ValueError(
                    f"ParamOverrideRule({self.pattern!r}): {field_name} must be >= 0, got {val}"
                )
        if self.betas is not None and not (
            0.0 <= float(self.betas[0]) < 1.0 and 0.0 <= float(self.betas[1]) < 1.0
        ):
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): betas must be in [0, 1), got {self.betas}"
            )
        if self.mode is not None and str(self.mode) not in _VALID_OVERRIDE_MODES:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): unsupported mode={self.mode!r}; "
                f"expected one of {sorted(_VALID_OVERRIDE_MODES)}"
            )
        if self.match_kind not in ("auto", "prefix", "glob", "regex"):
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): invalid match_kind={self.match_kind!r}"
            )


def _rule_matches_name(name: str, rule: ParamOverrideRule) -> bool:
    pat, kind = str(rule.pattern), rule.match_kind
    if kind == "regex" or (kind == "auto" and pat.startswith("re:")):
        return re.search(pat[3:] if pat.startswith("re:") else pat, name) is not None
    if kind == "glob" or (kind == "auto" and any(ch in pat for ch in ("*", "?", "["))):
        return fnmatch.fnmatchcase(name, pat)
    if kind == "prefix" or (kind == "auto" and pat.endswith(".")):
        return name.startswith(pat)
    return name == pat or name.startswith(pat + ".") or _name_matches_patterns(name, (pat,))


def _coerce_override_rules(
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ),
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[ParamOverrideRule]:
    rules: list[ParamOverrideRule] = []
    if param_overrides is not None:
        for pat, spec in param_overrides.items():
            if not isinstance(spec, Mapping):
                raise TypeError(
                    f"param_overrides[{pat!r}] must be a mapping, got {type(spec).__name__}"
                )
            rules.append(ParamOverrideRule(pattern=str(pat), **dict(spec)))
    if lr_rules is None:
        return rules
    if isinstance(lr_rules, Mapping):
        for pat, val in lr_rules.items():
            if isinstance(val, ParamOverrideRule):
                rules.append(val)
            elif isinstance(val, Mapping):
                rules.append(ParamOverrideRule(pattern=str(pat), **dict(val)))
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                rules.append(ParamOverrideRule(pattern=str(pat), lr=float(val)))
            else:
                raise TypeError(
                    f"lr_rules[{pat!r}] must be float, mapping, or ParamOverrideRule, got {type(val).__name__}"
                )
    else:
        for item in lr_rules:
            if isinstance(item, ParamOverrideRule):
                rules.append(item)
            elif isinstance(item, Mapping):
                rules.append(ParamOverrideRule(**dict(item)))
            else:
                raise TypeError(
                    f"lr_rules entry must be ParamOverrideRule or mapping, got {type(item).__name__}"
                )
    return rules


def _match_first_rule(name: str, rules: Sequence[ParamOverrideRule]) -> ParamOverrideRule | None:
    return next((r for r in rules if _rule_matches_name(name, r)), None)


def match_exempt_cautious_names(
    names: Sequence[str], patterns: Sequence[str] | None = None
) -> set[str]:
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    return {str(name) for name in names if _name_matches_exempt_cautious(str(name), pats)}


def match_exempt_cautious_param_names(
    model: nn.Module, patterns: Sequence[str] | None = None
) -> set[str]:
    return match_exempt_cautious_names(
        [str(n) for n, _p in model.named_parameters(remove_duplicate=False)], patterns=patterns
    )


def match_exempt_cautious_param_ids(
    model: nn.Module, patterns: Sequence[str] | None = None
) -> set[int]:
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    return {
        id(p)
        for n, p in model.named_parameters(remove_duplicate=False)
        if _name_matches_exempt_cautious(n, pats)
    }


def _maybe_promote_fp32(p: nn.Parameter, *, promote_dtypes: bool) -> None:
    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
        p.data = p.data.to(dtype=torch.float32)


def promote_embeddings_and_norms_to_fp32(
    model: nn.Module,
    *,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    adaln_fp32_max_numel: int | None = 1_048_576,
    promote_ssm_conv_fp32: bool = False,
    profile: ArchProfile | None = None,
) -> tuple[set[int], set[int]]:
    """Identify (and optionally cast in-place to FP32) embedding, positional/cls, and norm params."""
    prof = _DEFAULT_PROF if profile is None else profile
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    seen: set[int] = set()
    for mod_name, module in model.named_modules():
        if promote_embeddings and isinstance(module, nn.Embedding):
            target, params_iter = emb_ids, module.parameters(recurse=False)
        elif promote_norms and is_adaln_module(module, prof):
            emb_desc = {id(ep) for sub in module.modules() if isinstance(sub, nn.Embedding) for ep in sub.parameters(recurse=False)} if promote_embeddings else set()  # fmt: skip
            for p in module.parameters(recurse=True):
                pid = id(p)
                if not p.requires_grad or pid in seen or pid in emb_desc:
                    continue
                if adaln_fp32_max_numel is not None and p.ndim >= 2 and int(p.numel()) >= int(adaln_fp32_max_numel):  # fmt: skip
                    continue
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
                norm_ids.add(pid)
            continue
        elif promote_norms and is_1d_norm_module(module, prof):
            target, params_iter = norm_ids, module.parameters(recurse=False)
        elif (
            promote_embeddings
            and mod_name
            and _name_matches_patterns(mod_name, prof.embed_module_tokens)
        ):
            target, params_iter = emb_ids, module.parameters(recurse=False)
        else:
            continue
        for p in params_iter:
            pid = id(p)
            if p.requires_grad and pid not in seen:
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
                target.add(pid)
    if promote_embeddings or promote_norms:
        for param_name, p in model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if not p.requires_grad or pid in seen:
                continue
            if promote_embeddings and _name_matches_patterns(
                param_name, prof.direct_embed_param_tokens
            ):
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
                emb_ids.add(pid)
            elif promote_norms and p.ndim <= 1 and _is_norm_param_name(param_name, prof):
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
                norm_ids.add(pid)
            elif promote_norms and (
                is_ssm_fp32_param_name(param_name, prof)
                or is_moe_router_param_name(param_name)
                or is_moe_router_2d_param(param_name, p)
            ):
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
                norm_ids.add(pid)
            elif promote_norms and promote_ssm_conv_fp32 and is_ssm_tier2_param_name(param_name):
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
            elif promote_norms and is_modality_fp32_param_name(param_name, prof):
                seen.add(pid)
                _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
    return emb_ids, norm_ids


def _apply_override_rule(
    name: str,
    p: torch.Tensor,
    rule: ParamOverrideRule,
    *,
    lr: float | torch.Tensor,
    eff_lr: float | torch.Tensor,
    eff_lr_key: Any,
    eff_wd: float,
    eff_betas: tuple[float, float],
    eff_eps: float,
    eff_mode: str | None,
    is_fp32_state: bool,
    is_exempt: bool,
    protected_fp32: bool,
    no_decay_target: bool,
) -> tuple[float | torch.Tensor, Any, float, tuple[float, float], float, str | None, bool, bool]:
    if rule.lr is not None:
        eff_lr, eff_lr_key = float(rule.lr), float(rule.lr)
    elif rule.lr_scale is not None:
        sc = float(rule.lr_scale)
        if isinstance(lr, torch.Tensor):
            eff_lr, eff_lr_key = lr * sc, ("tensor_scaled", id(lr), sc)
        else:
            eff_lr, eff_lr_key = float(lr) * sc, float(lr) * sc
    if rule.weight_decay is not None:
        eff_wd = 0.0 if (no_decay_target and not rule.allow_1d_decay) else float(rule.weight_decay)
    if rule.betas is not None:
        eff_betas = (float(rule.betas[0]), float(rule.betas[1]))
    if rule.eps is not None:
        eff_eps = float(rule.eps)
    if rule.mode is not None:
        eff_mode = str(rule.mode)
    if rule.fp32_state is True:
        is_fp32_state = True
    elif rule.fp32_state is False:
        if protected_fp32:
            raise ValueError(
                f"ParamOverrideRule({rule.pattern!r}) cannot force fp32_state=False "
                f"on safety-protected parameter {name!r}"
            )
        is_fp32_state = False
    if rule.cautious_exempt is True:
        is_exempt = True
    elif rule.cautious_exempt is False and is_exempt:
        raise ValueError(
            f"ParamOverrideRule({rule.pattern!r}) cannot strip cautious_exempt=True "
            f"on safety-protected parameter {name!r}"
        )
    return eff_lr, eff_lr_key, eff_wd, eff_betas, eff_eps, eff_mode, is_fp32_state, is_exempt


def _build_groups_from_named_params(
    named_params: Iterable[tuple[str, torch.Tensor]],
    emb_ids: set[int],
    norm_ids: set[int],
    exempt_ids: set[int],
    *,
    lr: float | torch.Tensor,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    emb_state_fp32: bool,
    pats: tuple[str, ...],
    no_decay_1d: bool,
    param_module_map: dict[int, nn.Module] | None = None,
    conv_ids: set[int] | None = None,
    moe_grouped_ids: dict[int, bool] | None = None,
    block_size: int = 128,
    emb_state_mode: str | None = None,
    conv_fp32_max_numel: int | None = 65536,
    override_rules: Sequence[ParamOverrideRule] | None = None,
    adaln_ids: set[int] | None = None,
    adaln_fp32_max_numel: int | None = 1_048_576,
    extra_group_meta: Mapping[str, Any] | None = None,
    preserve_user_decay_1d: bool = False,
    promote_ssm_conv_fp32: bool = False,
    promote_norms: bool = True,
    profile: ArchProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .core.grouping_policy import normalize_emb_state_mode

    prof = _DEFAULT_PROF if profile is None else profile
    canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
        emb_state_mode, emb_state_fp32=emb_state_fp32
    )
    rules = tuple(override_rules) if override_rules else ()
    buckets: dict[tuple[Any, ...], tuple[list[torch.Tensor], list[str], float | torch.Tensor]] = {}
    seen_ids: set[int] = set()
    base_betas = (float(betas[0]), float(betas[1]))
    base_eps, base_wd = float(eps), float(weight_decay)

    for name, p in named_params:
        pid = id(p)
        if not p.requires_grad or pid in seen_ids:
            continue
        seen_ids.add(pid)
        mod = param_module_map.get(pid) if param_module_map is not None else None
        is_emb = pid in emb_ids
        is_ssm = (
            is_ssm_fp32_param_name(name, prof)
            or is_moe_router_param_name(name)
            or is_moe_router_2d_param(name, p)
        )
        is_ssm_tier2 = is_ssm_tier2_param_name(name)
        is_adaln = adaln_ids is not None and pid in adaln_ids
        is_large_block_adaln_2d = bool(
            is_adaln
            and adaln_fp32_max_numel is not None
            and p.ndim >= 2
            and int(p.numel()) >= int(adaln_fp32_max_numel)
        )
        eff_ssm = promote_norms and is_ssm
        eff_adaln = promote_norms and is_adaln
        is_norm = (pid in norm_ids) or eff_ssm or (eff_adaln and not is_large_block_adaln_2d)
        is_modality_fp32 = is_modality_fp32_param_name(name, prof)
        is_conv = (
            (conv_ids is not None and pid in conv_ids)
            or (mod is not None and isinstance(mod, _CONV_MODULES))
            or _is_conv_param_name(name, p, prof)
        )
        p_loc = _unwrap_local(p)
        is_conv_always_fp32 = bool(
            is_conv
            and (
                conv_fp32_max_numel is None
                or (
                    mod is not None
                    and isinstance(mod, _CONV_MODULES)
                    and int(getattr(mod, "groups", 1)) > 1
                )
                or _name_matches_patterns(name, prof.always_fp32_conv_tokens)
                or p_loc.ndim < 2
                or int(p_loc.numel()) < int(conv_fp32_max_numel)
                or (int(p_loc.numel()) % int(block_size)) != 0
            )
        )
        is_exempt = (
            (is_emb or is_norm)
            or is_conv
            or eff_ssm
            or is_ssm_tier2
            or (eff_adaln and not is_large_block_adaln_2d)
            or is_modality_fp32
            or (pid in exempt_ids)
            or _name_matches_exempt_cautious(name, pats, prof)
        )
        if moe_grouped_ids is not None and pid in moe_grouped_ids:
            is_moe_grouped = bool(moe_grouped_ids[pid]) and not (is_emb or is_norm or is_conv)
        else:
            is_moe_grouped = not (
                is_emb or is_norm or is_conv or is_modality_fp32
            ) and is_moe_grouped_tensor(str(name), p, mod, block_size=block_size, profile=prof)
        is_emb_rowv = bool(is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim >= 2)
        is_fp32_state = bool(
            is_norm
            or is_conv_always_fp32
            or eff_ssm
            or is_ssm_tier2
            or is_modality_fp32
            or p.ndim < 2
            or (is_emb and eff_emb_fp32)
            or (is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim < 2)
        )
        is_1d_or_bias = p.ndim < 2 or name.endswith(".bias")
        use_decay = (
            (not is_norm)
            and (not eff_ssm)
            and (preserve_user_decay_1d or not (no_decay_1d and is_1d_or_bias))
        )
        eff_wd = base_wd if use_decay else 0.0
        eff_lr: float | torch.Tensor = lr if isinstance(lr, torch.Tensor) else float(lr)
        eff_lr_key: Any = ("tensor", id(lr)) if isinstance(lr, torch.Tensor) else float(eff_lr)
        eff_betas, eff_eps, eff_mode = base_betas, base_eps, None
        rule = _match_first_rule(name, rules) if rules else None
        if rule is not None:
            (
                eff_lr, eff_lr_key, eff_wd, eff_betas, eff_eps, eff_mode, is_fp32_state, is_exempt
            ) = _apply_override_rule(
                name, p, rule, lr=lr, eff_lr=eff_lr, eff_lr_key=eff_lr_key,
                eff_wd=eff_wd, eff_betas=eff_betas, eff_eps=eff_eps, eff_mode=eff_mode,
                is_fp32_state=is_fp32_state, is_exempt=is_exempt,
                protected_fp32=bool(
                    p.ndim < 2 or is_emb or is_norm or eff_ssm or is_conv_always_fp32 or is_modality_fp32
                ),
                no_decay_target=bool(is_norm or eff_ssm or is_1d_or_bias),
            )  # fmt: skip
        is_fp32_grp = bool(
            is_emb
            or is_norm
            or eff_ssm
            or (is_ssm_tier2 and promote_ssm_conv_fp32)
            or is_modality_fp32
            or (is_conv_always_fp32 and is_fp32_state)
        )
        key = (
            is_fp32_grp, eff_wd, is_emb, is_norm, is_exempt, is_fp32_state,
            is_moe_grouped, is_emb_rowv, eff_lr_key, eff_betas, eff_eps, eff_mode,
        )  # fmt: skip
        bucket = buckets.setdefault(key, ([], [], eff_lr))
        bucket[0].append(p)
        bucket[1].append(str(name))

    quant_groups: list[dict[str, Any]] = []
    fp32_groups: list[dict[str, Any]] = []
    for (
        is_fp32_grp, eff_wd, is_emb, is_norm, is_exempt, is_fp32_state,
        is_moe_grouped, is_emb_rowv, _eff_lr_key, eff_betas, eff_eps, eff_mode,
    ), (params, names, grp_lr) in buckets.items():  # fmt: skip
        if not params:
            continue
        grp: dict[str, Any] = dict(extra_group_meta) if extra_group_meta is not None else {}
        grp_emb_mode = (
            (
                "fp32"
                if (is_fp32_state and canon_emb_mode == "row_v_int8_m" and not is_emb_rowv)
                else canon_emb_mode
            )
            if is_emb
            else None
        )
        grp.update(
            {
                "params": params,
                "param_names": names,
                "lr": grp_lr,
                "betas": eff_betas,
                "eps": eff_eps,
                "weight_decay": eff_wd,
                "zipsr_emb": bool(is_emb),
                "is_embedding": bool(is_emb),
                "emb_state_mode": grp_emb_mode,
                "zipsr_norm": bool(is_norm),
                "fp32_state": bool(is_fp32_state),
                "cautious_exempt": bool(is_exempt),
                "is_moe_grouped": bool(is_moe_grouped),
            }
        )
        if is_emb_rowv:
            grp["emb_row_v_int8_m"] = True
        if eff_mode is not None:
            grp["mode"] = eff_mode
        (fp32_groups if is_fp32_grp else quant_groups).append(grp)
    return quant_groups, fp32_groups


def _check_fp32_non_emb_2d_guard(
    groups: Sequence[Mapping[str, Any]],
    *,
    max_ratio: float = 0.05,
    action: str = "warn",
) -> float:
    if action not in ("warn", "raise", "ignore"):
        raise ValueError(f"fp32_guard_action must be 'warn', 'raise', or 'ignore'; got {action!r}")
    seen: set[int] = set()
    tot_2d = f32_2d = 0
    pats: dict[str, int] = {}
    for g in groups:
        is_emb = bool(g.get("zipsr_emb", False))
        is_f32 = bool(g.get("fp32_state", False))
        names = list(g.get("param_names") or ())
        names += [""] * (len(g["params"]) - len(names))
        for nm, p in zip(names, g["params"], strict=False):
            pid = id(p)
            if pid in seen or is_emb:
                continue
            seen.add(pid)
            if p.ndim < 2:
                continue
            ne = int(p.numel())
            tot_2d += ne
            if is_f32:
                f32_2d += ne
                pat = ".".join("N" if s.isdigit() else s for s in str(nm or "<unnamed>").split("."))
                pats[pat] = pats.get(pat, 0) + ne
    ratio = float(f32_2d) / float(max(1, tot_2d))
    if tot_2d > 0 and ratio > float(max_ratio) and action != "ignore":
        top3 = sorted(pats.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        detail = ", ".join(f"{k}({100.0 * v / float(tot_2d):.1f}%)" for k, v in top3)
        msg = f"fp32_non_emb_2d_ratio={100.0 * ratio:.1f}% exceeds guard {100.0 * max_ratio:.1f}%; top 2D FP32 patterns: {detail}"
        if action == "raise":
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
    return ratio


def split_zipsr_named_params(
    named_parameters: Iterable[tuple[str, torch.Tensor]],
    *,
    lr: float | torch.Tensor,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    exempt_cautious_patterns: Sequence[str] | None = None,
    no_decay_1d: bool = True,
    block_size: int = 128,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    param_module_map: dict[int, nn.Module] | None = None,
    conv_ids: set[int] | None = None,
    adaln_ids: set[int] | None = None,
    promote_ssm_conv_fp32: bool = False,
    profile: ArchProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split a `(name, param)` iterable into ZipSR param groups without mutating dtypes."""
    prof = _DEFAULT_PROF if profile is None else profile
    pats = (
        prof.cautious_exempt_tokens
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    items = [(str(name), p) for name, p in named_parameters]
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    exempt_ids: set[int] = set()
    for name, p in items:
        pid = id(p)
        if (
            _name_matches_exempt_cautious(name, pats, prof)
            or is_modality_fp32_param_name(name, prof)
            or is_ssm_tier2_param_name(name)
        ):
            exempt_ids.add(pid)
        if promote_embeddings and _name_matches_patterns(name, prof.direct_embed_param_tokens):
            emb_ids.add(pid)
            exempt_ids.add(pid)
        elif promote_norms and p.ndim <= 1 and _is_norm_param_name(name, prof):
            norm_ids.add(pid)
        elif promote_norms and (
            is_ssm_fp32_param_name(name, prof)
            or is_moe_router_param_name(name)
            or is_moe_router_2d_param(name, p)
        ):
            norm_ids.add(pid)
            exempt_ids.add(pid)
    q_grps, f_grps = _build_groups_from_named_params(
        items, emb_ids, norm_ids, exempt_ids, lr=lr, weight_decay=weight_decay,
        betas=betas, eps=eps, emb_state_fp32=emb_state_fp32, emb_state_mode=emb_state_mode,
        pats=pats, no_decay_1d=no_decay_1d, block_size=block_size,
        conv_fp32_max_numel=conv_fp32_max_numel, adaln_ids=adaln_ids,
        adaln_fp32_max_numel=adaln_fp32_max_numel, param_module_map=param_module_map,
        conv_ids=conv_ids, override_rules=_coerce_override_rules(lr_rules, param_overrides),
        promote_ssm_conv_fp32=promote_ssm_conv_fp32, promote_norms=promote_norms, profile=prof,
    )  # fmt: skip
    return q_grps, f_grps, emb_ids, norm_ids


def split_zipsr_param_groups(
    model: nn.Module,
    *,
    lr: float | torch.Tensor,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    exempt_cautious_patterns: Sequence[str] | None = None,
    no_decay_1d: bool = True,
    block_size: int = 128,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    promote_ssm_conv_fp32: bool = False,
    profile: ArchProfile | None = None,
    max_fp32_non_emb_2d_ratio: float = 0.05,
    fp32_guard_action: str = "warn",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split model parameters into serializable ZipSR parameter groups."""
    prof = _DEFAULT_PROF if profile is None else profile
    pats = (
        prof.cautious_exempt_tokens
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model, promote_embeddings=promote_embeddings, promote_norms=promote_norms,
        promote_dtypes=promote_dtypes, adaln_fp32_max_numel=adaln_fp32_max_numel,
        promote_ssm_conv_fp32=promote_ssm_conv_fp32, profile=prof,
    )  # fmt: skip
    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model, prof)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    q_grps, f_grps = _build_groups_from_named_params(
        model.named_parameters(), emb_ids, norm_ids, exempt_ids, lr=lr,
        weight_decay=weight_decay, betas=betas, eps=eps, emb_state_fp32=emb_state_fp32,
        emb_state_mode=emb_state_mode, pats=pats, no_decay_1d=no_decay_1d,
        param_module_map=param_module_map, conv_ids=conv_ids, block_size=block_size,
        conv_fp32_max_numel=conv_fp32_max_numel,
        override_rules=_coerce_override_rules(lr_rules, param_overrides),
        adaln_ids=adaln_ids if promote_norms else None, adaln_fp32_max_numel=adaln_fp32_max_numel,
        promote_ssm_conv_fp32=promote_ssm_conv_fp32, promote_norms=promote_norms, profile=prof,
    )  # fmt: skip
    _check_fp32_non_emb_2d_guard(q_grps + f_grps, max_ratio=max_fp32_non_emb_2d_ratio, action=fp32_guard_action)  # fmt: skip
    return q_grps, f_grps, emb_ids, norm_ids


def tag_zipsr_param_groups(
    model: nn.Module,
    raw_groups: Sequence[dict[str, Any]],
    *,
    promote_dtypes: bool = False,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    exempt_cautious_patterns: Sequence[str] | None = None,
    block_size: int = 128,
    promote_ssm_conv_fp32: bool = False,
    profile: ArchProfile | None = None,
) -> list[dict[str, Any]]:
    """Tag user-supplied raw param groups with ZipSR safety metadata while preserving user keys."""
    from .core.runtime_meta import get_param_name

    prof = _DEFAULT_PROF if profile is None else profile
    pats = (
        prof.cautious_exempt_tokens
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model, promote_embeddings=True, promote_norms=True, promote_dtypes=promote_dtypes,
        adaln_fp32_max_numel=adaln_fp32_max_numel, promote_ssm_conv_fp32=promote_ssm_conv_fp32,
        profile=prof,
    )  # fmt: skip
    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model, prof)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    id_to_name = {id(p): str(n) for n, p in model.named_parameters(remove_duplicate=False)}
    tagged: list[dict[str, Any]] = []
    for raw_grp in raw_groups:
        if not isinstance(raw_grp, dict) or "params" not in raw_grp:
            raise ValueError("Each raw param group must be a dict containing 'params'.")
        raw_ps = raw_grp["params"]
        ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
        named_sub = [(id_to_name.get(id(p)) or get_param_name(p, raw_grp), p) for p in ps_list]
        extra_meta = {k: v for k, v in raw_grp.items() if k not in _RESERVED_GROUP_KEYS}
        g_betas = tuple(raw_grp.get("betas", (0.9, 0.999)))
        q_grps, f_grps = _build_groups_from_named_params(
            named_sub, emb_ids, norm_ids, exempt_ids, lr=raw_grp.get("lr", 1e-3),
            weight_decay=float(raw_grp.get("weight_decay", 0.0)),
            betas=(float(g_betas[0]), float(g_betas[1])),
            eps=float(raw_grp.get("eps", 1e-8)), emb_state_fp32=emb_state_fp32,
            emb_state_mode=emb_state_mode, pats=pats, no_decay_1d=False,
            param_module_map=param_module_map, conv_ids=conv_ids, block_size=block_size,
            conv_fp32_max_numel=conv_fp32_max_numel, adaln_ids=adaln_ids,
            adaln_fp32_max_numel=adaln_fp32_max_numel, extra_group_meta=extra_meta,
            preserve_user_decay_1d=True, promote_ssm_conv_fp32=promote_ssm_conv_fp32,
            profile=prof,
        )  # fmt: skip
        tagged.extend(q_grps)
        tagged.extend(f_grps)
    return tagged


__all__ = [
    "ArchProfile", "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS", "GroupingPolicy", "ParamOverrideRule",
    "get_arch_profile", "is_1d_norm_module", "is_adaln_module", "is_embedding_module",
    "is_modality_fp32_param_name", "is_moe_grouped_tensor", "list_arch_profiles",
    "match_exempt_cautious_names", "match_exempt_cautious_param_ids",
    "match_exempt_cautious_param_names", "promote_embeddings_and_norms_to_fp32",
    "register_arch_profile", "split_zipsr_named_params", "split_zipsr_param_groups",
    "tag_zipsr_param_groups",
]  # fmt: skip
