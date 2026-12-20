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

from ..grouping import (
    _DIRECT_EMBED_PARAM_TOKENS,
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _name_matches_patterns,
    is_1d_norm_module,
    is_embedding_module,
    match_exempt_cautious_names,
)
from ..losses.chunked_ce import chunked_per_token_logps_and_entropy
from ..optim import ZipSRAdamW

_PARAM_NAME_ATTR = "_zipsr_param_name"
_PARAM_IS_EMB_ATTR = "_zipsr_is_emb"
_PARAM_IS_NORM_ATTR = "_zipsr_is_norm"


def build_verl_tier0_config(
    *,
    lr: float = 1.0e-6,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    mode: str = "bf16_sr_noeco",
    state_format: str = "auto",
) -> dict[str, Any]:
    """Return a zero-code `verl` `FSDPOptimizerConfig` dict safe for unnamed iterators."""
    return {
        "optimizer": "ZipSRAdamW",
        "optimizer_impl": "zipsr_adamw",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": [float(betas[0]), float(betas[1])],
        "override_optimizer_config": {
            "state_format": state_format,
            "mode": mode,
            "use_cautious": False,
        },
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
            (parent_mod is not None and is_embedding_module(parent_mod, parent_name))
            or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS)
        )
        is_norm = (parent_mod is not None and is_1d_norm_module(parent_mod)) or (p.ndim < 2)
        setattr(p, _PARAM_NAME_ATTR, name)
        setattr(p, _PARAM_IS_EMB_ATTR, bool(is_emb))
        setattr(p, _PARAM_IS_NORM_ATTR, bool(is_norm))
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
        use_cautious: bool = True,
        cautious_2d_only: bool = True,
        exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        promote_embeddings: bool = True,
        promote_norms: bool = True,
        emb_state_fp32: bool = False,
        cast_2d_to_bf16: bool = True,
        mode: str = "bf16_sr_noeco",
        state_format: str = "auto",
        require_param_names_for_cautious: bool = True,
        **kwargs: Any,
    ) -> None:
        raw_items = list(params)
        already_grouped = bool(raw_items) and isinstance(raw_items[0], dict)
        eff_use_cautious = bool(use_cautious)
        exempt_ids: set[int] = set(kwargs.pop("exempt_cautious_param_ids", None) or ())

        if already_grouped:
            final_params: Any = raw_items
        else:
            p_list: list[torch.Tensor] = raw_items  # type: ignore[assignment]
            all_tagged = bool(p_list) and all(hasattr(p, _PARAM_NAME_ATTR) for p in p_list)
            if all_tagged:
                named_params = [(str(getattr(p, _PARAM_NAME_ATTR)), p) for p in p_list]
                exempt_names = match_exempt_cautious_names(
                    [n for n, _ in named_params], patterns=exempt_cautious_patterns
                )
                # Bucket identically to `split_zipsr_param_groups`:
                # (is_emb, is_norm, use_decay, is_exempt) -> (params, names)
                buckets: dict[tuple[bool, bool, bool, bool], tuple[list[torch.Tensor], list[str]]] = {}
                for name, p in named_params:
                    if not p.requires_grad:
                        continue
                    is_emb = bool(getattr(p, _PARAM_IS_EMB_ATTR, False))
                    is_norm = bool(getattr(p, _PARAM_IS_NORM_ATTR, False))
                    is_exempt = name in exempt_names
                    if is_exempt:
                        exempt_ids.add(id(p))
                    keep_fp32 = (promote_embeddings and is_emb) or (promote_norms and is_norm) or (p.ndim < 2)
                    no_decay = is_norm or p.ndim < 2 or name.endswith(".bias") or name == "bias"
                    use_decay = not no_decay
                    if keep_fp32:
                        if p.is_floating_point() and p.dtype != torch.float32:
                            p.data = p.data.to(dtype=torch.float32)
                    else:
                        is_lora = _name_matches_patterns(name, ("lora_a", "lora_b"))
                        if (
                            mode != "fp32_master"
                            and cast_2d_to_bf16
                            and not is_lora
                            and p.is_floating_point()
                            and p.dtype == torch.float32
                        ):
                            p.data = p.data.to(dtype=torch.bfloat16)
                    bkey = (is_emb, is_norm, use_decay, is_exempt)
                    if bkey not in buckets:
                        buckets[bkey] = ([], [])
                    buckets[bkey][0].append(p)
                    buckets[bkey][1].append(name)

                groups: list[dict[str, Any]] = []
                for (is_emb, is_norm, use_decay, is_exempt), (g_params, g_names) in buckets.items():
                    if not g_params:
                        continue
                    groups.append(
                        {
                            "params": g_params,
                            "param_names": g_names,
                            "weight_decay": float(weight_decay) if use_decay else 0.0,
                            "zipsr_emb": bool(is_emb),
                            "zipsr_norm": bool(is_norm),
                            "fp32_state": bool(is_norm or (is_emb and emb_state_fp32)),
                            "cautious_exempt": bool(is_exempt),
                        }
                    )
                final_params = groups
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
            emb_state_fp32=emb_state_fp32,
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
