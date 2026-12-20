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
"""Parameter grouping, embedding/norm FP32 promotion, and serializable group flags."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "wte",
    "wpe",
    "tok_embeddings",
    "word_embeddings",
    "position_embeddings",
    "router",
    "mlp.gate",
    "gate",
)

_NORM_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "LayerNorm",
        "RMSNorm",
        "GroupNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "LlamaRMSNorm",
        "GemmaRMSNorm",
        "Qwen2RMSNorm",
    }
)

_EMBED_NAME_TOKENS: tuple[str, ...] = (
    "wte",
    "wpe",
    "embed_tokens",
    "tok_embeddings",
    "word_embeddings",
    "position_embeddings",
    "token_embedding",
    "pos_embedding",
)


def is_1d_norm_module(module: nn.Module) -> bool:
    """Return True if `module` is a standard or common LLM normalization layer."""
    cls_name = type(module).__name__
    if cls_name in _NORM_CLASS_NAMES or "RMSNorm" in cls_name or "LayerNorm" in cls_name:
        return True
    return isinstance(
        module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    )


def is_embedding_module(module: nn.Module, name: str = "") -> bool:
    """Return True if `module` is an embedding layer (dot-segment match; excludes untied `lm_head`)."""
    if isinstance(module, nn.Embedding):
        return True
    return bool(name) and _name_matches_patterns(name, _EMBED_NAME_TOKENS)


_DIRECT_EMBED_PARAM_TOKENS: tuple[str, ...] = (
    "pos_embed",
    "cls_token",
    "wte",
    "wpe",
    "embed_tokens",
    "tok_embeddings",
    "word_embeddings",
    "position_embeddings",
    "token_embedding",
    "pos_embedding",
)


def _normalize_pattern_segments(patterns: Sequence[str]) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for p in patterns:
        parts = tuple(seg for seg in str(p).strip().lower().split(".") if seg)
        if parts:
            out.append(parts)
    return out


def _name_matches_patterns(name: str, patterns: Sequence[str]) -> bool:
    """Exact dot-separated segment slice matching (never raw substring on `'gate'`)."""
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    n_segs = len(segs)
    for pat_segs in _normalize_pattern_segments(patterns):
        m = len(pat_segs)
        if m <= n_segs:
            for i in range(n_segs - m + 1):
                if segs[i : i + m] == pat_segs:
                    return True
    return False


def match_exempt_cautious_names(
    names: Sequence[str],
    patterns: Sequence[str] | None = None,
) -> set[str]:
    """Return canonical parameter names from a sequence exempt from Cautious masking."""
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    return {str(name) for name in names if _name_matches_patterns(str(name), pats)}


def match_exempt_cautious_param_names(
    model: nn.Module,
    patterns: Sequence[str] | None = None,
) -> set[str]:
    """Return canonical parameter names exempt from Cautious masking via segment matching."""
    return match_exempt_cautious_names(
        [str(name) for name, _p in model.named_parameters(remove_duplicate=False)],
        patterns=patterns,
    )


def match_exempt_cautious_param_ids(
    model: nn.Module,
    patterns: Sequence[str] | None = None,
) -> set[int]:
    """Return parameter `id(p)` values exempt from Cautious masking via segment matching."""
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    matched: set[int] = set()
    for name, p in model.named_parameters(remove_duplicate=False):
        if _name_matches_patterns(name, pats):
            matched.add(id(p))
    return matched


def promote_embeddings_and_norms_to_fp32(
    model: nn.Module,
    *,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
) -> tuple[set[int], set[int]]:
    """Cast embedding, direct positional/cls `nn.Parameter`, and norm params to FP32 in-place.

    Returns `(embedding_param_ids, norm_param_ids)`. Tied parameters (shared `nn.Parameter`
    object) are handled once without double casting.
    """
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    seen: set[int] = set()
    for mod_name, module in model.named_modules():
        if promote_embeddings and isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    if p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    emb_ids.add(pid)
        elif promote_norms and is_1d_norm_module(module):
            for p in module.parameters(recurse=False):
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    if p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    norm_ids.add(pid)
        elif promote_embeddings and mod_name and _name_matches_patterns(
            mod_name, ("wte", "wpe", "embed_tokens", "tok_embeddings", "word_embeddings", "position_embeddings")
        ):
            for p in module.parameters(recurse=False):
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    if p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    emb_ids.add(pid)
    if promote_embeddings:
        for param_name, p in model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if pid in seen:
                continue
            if _name_matches_patterns(param_name, _DIRECT_EMBED_PARAM_TOKENS):
                seen.add(pid)
                if p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
                emb_ids.add(pid)
    return emb_ids, norm_ids


def split_zipsr_param_groups(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    emb_state_fp32: bool = False,
    exempt_cautious_patterns: Sequence[str] | None = None,
    no_decay_1d: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split model parameters into serializable ZipSR parameter groups.

    Attaches plain JSON-safe boolean metadata keys to each group dictionary so optimizer
    semantics survive `state_dict` / `load_state_dict` and do not rely solely on `id(p)`:
      - `zipsr_emb` (`bool`): embedding / untied head parameters
      - `zipsr_norm` (`bool`): 1D normalization parameters
      - `fp32_state` (`bool`): keep optimizer state in FP32
      - `cautious_exempt` (`bool`): skip Cautious masking
      - `param_names` (`list[str]`): canonical FQNs aligned 1:1 with `params`
    """
    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
    )
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)

    # Buckets keyed by (is_fp32_group, weight_decay_nonzero, zipsr_emb, zipsr_norm, cautious_exempt)
    buckets: dict[tuple[bool, bool, bool, bool, bool], tuple[list[nn.Parameter], list[str]]] = {}
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        is_emb = pid in emb_ids
        is_norm = pid in norm_ids
        is_exempt = pid in exempt_ids or _name_matches_patterns(name, pats)
        is_1d_or_bias = p.ndim < 2 or name.endswith(".bias")
        use_decay = (not is_norm) and (not (no_decay_1d and is_1d_or_bias))
        is_fp32_grp = is_emb or is_norm
        key = (is_fp32_grp, use_decay, is_emb, is_norm, is_exempt)
        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(p)
        buckets[key][1].append(name)

    quant_groups: list[dict[str, Any]] = []
    fp32_groups: list[dict[str, Any]] = []
    betas_t = (float(betas[0]), float(betas[1]))

    for (is_fp32_grp, use_decay, is_emb, is_norm, is_exempt), (params, names) in buckets.items():
        if not params:
            continue
        grp: dict[str, Any] = {
            "params": params,
            "param_names": names,
            "lr": float(lr),
            "betas": betas_t,
            "eps": float(eps),
            "weight_decay": float(weight_decay) if use_decay else 0.0,
            "zipsr_emb": bool(is_emb),
            "zipsr_norm": bool(is_norm),
            "fp32_state": bool(is_norm or (is_emb and emb_state_fp32)),
            "cautious_exempt": bool(is_exempt),
        }
        if is_fp32_grp:
            fp32_groups.append(grp)
        else:
            quant_groups.append(grp)

    return quant_groups, fp32_groups, emb_ids, norm_ids
