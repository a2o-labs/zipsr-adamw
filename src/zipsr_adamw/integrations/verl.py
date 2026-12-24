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
"""Apache-2.0 zero-fork `verl` integration (`Tier-0` YAML helper + `Tier-1` `ZipSRVerlAdamW`).

Zero hard dependency on `verl`. Solves the `FSDPEngine._build_optimizer(module)` unnamed
parameter iterator gap without modifying upstream `verl`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.grouping_policy import is_moe_router_param_name, is_ssm_fp32_param_name
from ..core.runtime_meta import StagedParamTags, get_staged_param_tags, stage_param_tags
from ..grouping import (
    _CONV_MODULES,
    _DIRECT_EMBED_PARAM_TOKENS,
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _build_groups_from_named_params,
    _is_conv_param_name,
    _is_norm_param_name,
    _name_matches_patterns,
    is_1d_norm_module,
    is_embedding_module,
    is_moe_grouped_tensor,
    match_exempt_cautious_names,
)
from ..losses.chunked_ce import chunked_per_token_logps_and_entropy
from ..optim import ZipSRAdamW


def build_verl_tier0_config(
    *,
    lr: float = 1.0e-6,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    mode: str | None = None,
    emb_state_mode: str | None = None,
    preset: str | None = None,
    state_format: str = "auto",
) -> dict[str, Any]:
    """Return a zero-code `verl` `FSDPOptimizerConfig` dict safe for unnamed iterators."""
    from ..core.grouping_policy import resolve_preset

    mode_res, _caut_unused, emb_mode_res = resolve_preset(
        preset,
        mode=mode,
        use_cautious=False,
        emb_state_mode=emb_state_mode,
    )
    override: dict[str, Any] = {
        "state_format": state_format,
        "mode": mode_res,
        "use_cautious": False,
    }
    if emb_mode_res is not None:
        override["emb_state_mode"] = emb_mode_res
    if preset is not None:
        override["preset"] = str(preset).strip().lower()
    return {
        "optimizer": "ZipSRAdamW",
        "optimizer_impl": "zipsr_adamw",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": [float(betas[0]), float(betas[1])],
        "override_optimizer_config": override,
    }


def tag_verl_model_for_zipsr(module: nn.Module) -> int:
    """Attach non-persistent ZipSR metadata tags onto every parameter of `module`.

    Survives `FSDP2` `fully_shard` wrapping when called before or after sharding, enabling
    `ZipSRVerlAdamW` to reconstruct `Emb32`/`LN32` promotion and dot-segment MoE-router
    Cautious exemptions even when `verl` passes an unnamed `module.parameters()` iterator.
    """
    modules_by_name = dict(module.named_modules())
    tagged = 0
    seen: set[int] = set()
    for name, p in module.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent_mod = modules_by_name.get(parent_name)
        is_emb = (
            parent_mod is not None and is_embedding_module(parent_mod, parent_name)
        ) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS)
        is_norm = (
            (parent_mod is not None and is_1d_norm_module(parent_mod))
            or (p.ndim <= 1 and _is_norm_param_name(name))
            or is_ssm_fp32_param_name(name)
            or is_moe_router_param_name(name)
        )
        is_conv = (
            parent_mod is not None and isinstance(parent_mod, _CONV_MODULES)
        ) or _is_conv_param_name(name, p)
        is_moe = (
            (not is_emb)
            and (not is_norm)
            and (not is_conv)
            and is_moe_grouped_tensor(name, p, parent_mod)
        )
        stage_param_tags(
            p,
            StagedParamTags(
                name=name,
                is_emb=bool(is_emb),
                is_norm=bool(is_norm),
                is_conv=bool(is_conv),
                is_moe_grouped=bool(is_moe),
            ),
        )
        tagged += 1
    return tagged


class ZipSRVerlAdamW(ZipSRAdamW):
    """`verl`-compatible `ZipSRAdamW` reconstructing parameter groups from tagged parameters.

    Class name intentionally contains `"AdamW"` so `verl`'s `build_optimizer` forwards `betas`.
    If parameters are untagged and `use_cautious=True`:
      - With `require_param_names_for_cautious=True` (default): raises `ValueError` (fail-closed)
        to prevent silently Cautious-masking MoE routers or untied `lm_head`.
      - With `require_param_names_for_cautious=False`: warns and disables Cautious masking.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float | torch.Tensor = 1e-6,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        use_cautious: bool | None = None,
        cautious_2d_only: bool = True,
        exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        promote_embeddings: bool = True,
        promote_norms: bool = True,
        emb_state_fp32: bool = False,
        emb_state_mode: str | None = None,
        preset: str | None = None,
        cast_2d_to_bf16: bool = True,
        mode: str | None = None,
        state_format: str = "auto",
        require_param_names_for_cautious: bool = True,
        **kwargs: Any,
    ) -> None:
        from ..core.grouping_policy import normalize_emb_state_mode, resolve_preset
        from ..runtime.kernels import triton_emb_rowv as _emb_rowv_ops  # noqa: F401

        mode_res, use_cautious_res, emb_mode_raw = resolve_preset(
            preset,
            mode=mode,
            use_cautious=use_cautious,
            emb_state_mode=emb_state_mode,
        )
        canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
            emb_mode_raw, emb_state_fp32=emb_state_fp32
        )
        mode = mode_res
        use_cautious = use_cautious_res
        raw_items = list(params)
        already_grouped = bool(raw_items) and isinstance(raw_items[0], dict)
        eff_use_cautious = bool(use_cautious)
        exempt_ids: set[int] = set(kwargs.pop("exempt_cautious_param_ids", None) or ())

        if already_grouped:
            final_params: Any = raw_items
        else:
            p_list: list[torch.Tensor] = raw_items  # type: ignore[assignment]
            staged_list = [get_staged_param_tags(p) for p in p_list]
            all_tagged = bool(p_list) and all(t is not None for t in staged_list)
            if all_tagged:
                tags_by_pid = {
                    id(p): t for p, t in zip(p_list, staged_list, strict=True) if t is not None
                }
                named_params = [(tags_by_pid[id(p)].name, p) for p in p_list]
                pats = tuple(exempt_cautious_patterns)
                exempt_names = match_exempt_cautious_names(
                    [n for n, _ in named_params], patterns=pats
                )
                emb_ids: set[int] = set()
                norm_ids: set[int] = set()
                conv_ids: set[int] = set()
                moe_grouped_ids: dict[int, bool] = {}
                promoted_any = False
                has_non_fp32 = False
                for name, p in named_params:
                    if not p.requires_grad:
                        continue
                    pid = id(p)
                    tag = tags_by_pid[pid]
                    is_emb = bool(tag.is_emb)
                    is_norm = bool(tag.is_norm)
                    is_conv = bool(tag.is_conv)
                    if is_emb and promote_embeddings:
                        emb_ids.add(pid)
                    if is_norm and promote_norms:
                        norm_ids.add(pid)
                    if is_conv:
                        conv_ids.add(pid)
                    moe_grouped_ids[pid] = bool(tag.is_moe_grouped)
                    if is_emb or is_conv or name in exempt_names:
                        exempt_ids.add(pid)
                    keep_fp32 = (promote_embeddings and is_emb) or (promote_norms and is_norm)
                    if keep_fp32:
                        if p.is_floating_point() and p.dtype != torch.float32:
                            p.data = p.data.to(dtype=torch.float32)
                            promoted_any = True
                    elif (
                        mode != "fp32_master"
                        and cast_2d_to_bf16
                        and p.ndim >= 2
                        and not is_conv
                        and not _name_matches_patterns(name, ("lora_a", "lora_b"))
                        and p.is_floating_point()
                        and p.dtype == torch.float32
                    ):
                        p.data = p.data.to(dtype=torch.bfloat16)
                    if p.is_floating_point() and p.dtype != torch.float32:
                        has_non_fp32 = True

                if promoted_any and has_non_fp32:
                    warnings.warn(
                        "ZipSRVerlAdamW promoted embedding/norm parameters to FP32 while leaving "
                        "other trainable weights in non-FP32 (e.g. BF16). Run forward passes under "
                        "torch.amp.autocast(..., dtype=torch.bfloat16) or pass promote_embeddings=False/promote_norms=False.",
                        UserWarning,
                        stacklevel=2,
                    )

                quant_groups, fp32_groups = _build_groups_from_named_params(
                    named_params,
                    emb_ids,
                    norm_ids,
                    exempt_ids,
                    lr=lr,
                    weight_decay=weight_decay,
                    betas=betas,
                    eps=eps,
                    emb_state_fp32=eff_emb_fp32,
                    emb_state_mode=canon_emb_mode,
                    pats=pats,
                    no_decay_1d=True,
                    conv_ids=conv_ids,
                    moe_grouped_ids=moe_grouped_ids,
                )
                final_params = quant_groups + fp32_groups
            else:
                if eff_use_cautious:
                    if require_param_names_for_cautious:
                        raise ValueError(
                            "ZipSRVerlAdamW received untagged parameters with use_cautious=True. "
                            "Call tag_verl_model_for_zipsr(model) before build_optimizer, "
                            "or pass use_cautious=False (Tier-0) / require_param_names_for_cautious=False."
                        )
                    warnings.warn(
                        "ZipSRVerlAdamW received untagged parameters; disabling Cautious masking "
                        "to protect MoE routers and untied lm_head.",
                        UserWarning,
                        stacklevel=2,
                    )
                    eff_use_cautious = False
                final_params = p_list

        super().__init__(
            final_params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            mode=mode,
            emb_state_fp32=eff_emb_fp32,
            emb_state_mode=canon_emb_mode,
            use_cautious=eff_use_cautious,
            cautious_2d_only=cautious_2d_only,
            exempt_cautious_param_ids=exempt_ids,
            state_format=state_format,
            **kwargs,
        )


def verl_chunked_logps_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    logits_to_keep: int | None = None,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement returning `(entropy, log_probs)` matching `verl` actor output order."""
    log_probs, entropy = chunked_per_token_logps_and_entropy(
        hidden_states,
        lm_head_weight,
        target_ids,
        lm_head_bias=lm_head_bias,
        logits_to_keep=logits_to_keep,
        temperature=temperature,
        compute_entropy=True,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    assert entropy is not None
    return entropy, log_probs


__all__ = [
    "ZipSRVerlAdamW",
    "build_verl_tier0_config",
    "tag_verl_model_for_zipsr",
    "verl_chunked_logps_entropy",
]
