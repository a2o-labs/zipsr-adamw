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

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn

from ._dtensor import unwrap_local as _unwrap_local

DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "embeddings",
    "embed_tokens_per_layer",
    "ngram_embedding",
    "position_embedding_table",
    "wte",
    "wpe",
    "tok_embeddings",
    "word_embeddings",
    "position_embeddings",
    "router",
    "mlp.gate",
    "gate",
    "shared_expert_gate",
    "conv",
    "conv1d",
    "short_conv",
    "dconv",
    "causal_conv",
    "a_log",
    "dt_bias",
    "in_proj_a",
    "in_proj_b",
    "per_layer_input_gate",
)

_CONV_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_CONV_NAME_TOKENS: tuple[str, ...] = (
    "conv",
    "conv1d",
    "short_conv",
    "dconv",
    "causal_conv",
)
_CONV_TOKEN_SET: frozenset[str] = frozenset(_CONV_NAME_TOKENS)
_CONV_SUFFIX_TOKENS: tuple[str, ...] = (
    "_conv",
    "_conv1d",
    "_short_conv",
    "_dconv",
    "_causal_conv",
)
_SSM_FP32_TOKENS: tuple[str, ...] = ("a_log", "dt_bias")
_SSM_FP32_1D_TOKENS = _SSM_FP32_TOKENS


def _is_conv_segment(seg: str) -> bool:
    s = seg.lower()
    return s in _CONV_TOKEN_SET or s.endswith(_CONV_SUFFIX_TOKENS)


def _is_conv_param_name(name: str, param: torch.Tensor) -> bool:
    """Match conv kernel params (incl. `*_conv1d`, squeezed 2D `[D, K]`, `patch_embed.proj`) without hijacking 2D `conv.in_proj`/`out_proj`."""
    segs = name.lower().split(".")
    if len(segs) >= 2 and segs[-1] in ("weight", "bias"):
        parent = segs[-2]
        if _is_conv_segment(parent):
            if parent in ("conv", "short_conv") and param.ndim == 2 and min(param.shape) > 8:
                return False
            return True
        # Match Conv2d patch embeddings (`patch_embed.proj.weight`) identically across model and named_parameters().
        if (
            param.ndim >= 3
            and parent == "proj"
            and ("patch_embed" in segs or "patch_embedder" in segs)
        ):
            return True
    if param.ndim >= 3 and _name_matches_patterns(name, _CONV_NAME_TOKENS):
        return True
    if (
        param.ndim == 2
        and min(param.shape) <= 8
        and len(segs) >= 2
        and segs[-1] == "weight"
        and segs[-2] not in ("in_proj", "out_proj")
        and any(_is_conv_segment(seg) for seg in segs[:-1])
    ):
        return True
    return False


_NON_MOE_3D_REJECT_PATTERNS: tuple[str, ...] = (
    "conv1d",
    "conv",
    "short_conv",
    "dconv",
    "causal_conv",
    "patch_embed",
    "patch_embedder",
    "position_embedding_table",
    "ngram_embedding",
    "attn",
    "self_attn",
)

_MOE_GROUPED_NAME_PATTERNS: tuple[str, ...] = (
    "experts",
    "routed_experts",
    "moe_experts",
    "moe",
)

_MOE_GROUPED_PREFIXES: tuple[str, ...] = (
    "expert_",
    "experts_",
)

_MOE_GROUPED_LEAF_TOKENS: frozenset[str] = frozenset(
    {
        "w13",
        "w2",
        "gate_up_proj",
        "down_proj",
    }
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
    "embeddings",
    "embed_tokens_per_layer",
    "ngram_embedding",
    "position_embedding_table",
    "tok_embeddings",
    "tok_emb",
    "word_embeddings",
    "position_embeddings",
    "token_embedding",
    "pos_embedding",
    "pos_emb",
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
    "embeddings",
    "embed_tokens_per_layer",
    "ngram_embedding",
    "position_embedding_table",
    "tok_embeddings",
    "tok_emb",
    "word_embeddings",
    "position_embeddings",
    "token_embedding",
    "pos_embedding",
    "pos_emb",
)

_NORM_NAME_TOKENS: tuple[str, ...] = (
    "norm",
    "norm1",
    "norm2",
    "ln_1",
    "ln_2",
    "ln_f",
    "ln1",
    "ln2",
    "lnf",
    "layernorm",
    "layer_norm",
    "rmsnorm",
    "rms_norm",
    "input_layernorm",
    "post_attention_layernorm",
    "final_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "post_feedforward_layernorm_1",
    "post_feedforward_layernorm_2",
    "pre_norm",
    "post_norm",
    "hc_norm",
    "norm_conv",
    "norm_key",
    "norm_query",
    "operator_norm",
    "post_operator_norm",
    "post_ffn_norm",
    "embedding_norm",
    "q_layernorm",
    "k_layernorm",
    "q_a_layernorm",
    "kv_a_layernorm",
    "norm_f",
    "enorm",
    "hnorm",
    "q_norm",
    "k_norm",
    "qk_norm",
    "attn_norm",
    "ffn_norm",
)


def is_moe_grouped_tensor(
    name: str,
    param: torch.Tensor,
    module: nn.Module | None = None,
    *,
    block_size: int = 128,
) -> bool:
    """Return True only for grouped 3D/4D MoE expert tensors (never conv/embed/vision tensors).

    For 4D `DTensor` shards (including `E_loc == 1` when `E == ep * edp_shard`), inspects the
    local shard shape `(E_loc, 2, F, D)` via `_dtensor.unwrap_local`.
    """
    p_local = _unwrap_local(param)
    if p_local.ndim not in (3, 4):
        return False
    expert_numel = math.prod(int(d) for d in p_local.shape[1:])
    if expert_numel < int(block_size):
        return False
    if module is not None:
        if isinstance(module, _CONV_MODULES) or isinstance(module, nn.Embedding):
            return False
        if is_1d_norm_module(module):
            return False
    if name:
        segs = tuple(seg for seg in str(name).lower().split(".") if seg)
        if _name_matches_patterns(name, _NON_MOE_3D_REJECT_PATTERNS) or any(
            _is_conv_segment(seg) for seg in segs
        ):
            return False
    if module is not None and type(module).__name__.endswith("Experts"):
        return True
    if not name:
        return False
    if _name_matches_patterns(name, _MOE_GROUPED_NAME_PATTERNS):
        return True
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    if any(seg.startswith(_MOE_GROUPED_PREFIXES) for seg in segs):
        return True
    # Match TorchTitan/HF fused grouped leaves (e.g. `layers.0.w13.weight`, `layers.0.w2.weight`).
    return any(seg in _MOE_GROUPED_LEAF_TOKENS for seg in segs[-2:])


def _is_norm_param_name(name: str) -> bool:
    if _name_matches_patterns(name, _NORM_NAME_TOKENS):
        return True
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    cand_segs = segs[-2:] if len(segs) >= 2 else segs
    for seg in cand_segs:
        if seg.endswith(("_norm", "layernorm", "rmsnorm")):
            return True
    return False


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


def _name_matches_exempt_cautious(name: str, patterns: Sequence[str]) -> bool:
    """Match Cautious-exempt patterns while keeping 2D `conv.in_proj`/`conv.out_proj` unexempt."""
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    if not segs:
        return False
    non_conv_pats: list[str] = []
    has_conv_pat = False
    for p in patterns:
        ps = str(p).strip().lower()
        if ps in ("conv", "short_conv"):
            has_conv_pat = True
        else:
            non_conv_pats.append(ps)
    if non_conv_pats and _name_matches_patterns(name, non_conv_pats):
        return True
    if has_conv_pat:
        # Match actual conv kernel weights (`conv.conv.weight`, `q_conv1d.weight`), not `conv.in_proj`/`out_proj`.
        if len(segs) >= 2 and segs[-1] in ("weight", "bias") and _is_conv_segment(segs[-2]):
            return True
    return False


def match_exempt_cautious_names(
    names: Sequence[str],
    patterns: Sequence[str] | None = None,
) -> set[str]:
    """Return canonical parameter names from a sequence exempt from Cautious masking."""
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    return {str(name) for name in names if _name_matches_exempt_cautious(str(name), pats)}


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
        if _name_matches_exempt_cautious(name, pats):
            matched.add(id(p))
    return matched


def promote_embeddings_and_norms_to_fp32(
    model: nn.Module,
    *,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
) -> tuple[set[int], set[int]]:
    """Identify (and optionally cast in-place to FP32) embedding, positional/cls, and norm params.

    Returns `(embedding_param_ids, norm_param_ids)`. Tied parameters (shared `nn.Parameter`
    object) are handled once without double casting. Set `promote_dtypes=False` to classify
    parameters without mutating `.data` dtypes in-place.
    """
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    seen: set[int] = set()
    for mod_name, module in model.named_modules():
        if promote_embeddings and isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    emb_ids.add(pid)
        elif promote_norms and is_1d_norm_module(module):
            for p in module.parameters(recurse=False):
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    norm_ids.add(pid)
        elif (
            promote_embeddings and mod_name and _name_matches_patterns(mod_name, _EMBED_NAME_TOKENS)
        ):
            for p in module.parameters(recurse=False):
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    emb_ids.add(pid)
    if promote_embeddings or promote_norms:
        for param_name, p in model.named_parameters(remove_duplicate=False):
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            if promote_embeddings and _name_matches_patterns(
                param_name, _DIRECT_EMBED_PARAM_TOKENS
            ):
                seen.add(pid)
                if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
                emb_ids.add(pid)
            elif promote_norms and p.ndim <= 1 and _is_norm_param_name(param_name):
                seen.add(pid)
                if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
                norm_ids.add(pid)
            elif promote_norms and _name_matches_patterns(param_name, _SSM_FP32_TOKENS):
                seen.add(pid)
                if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
                norm_ids.add(pid)
    return emb_ids, norm_ids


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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .kernels.triton_emb_rowv import normalize_emb_state_mode

    canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
        emb_state_mode, emb_state_fp32=emb_state_fp32
    )
    buckets: dict[
        tuple[bool, bool, bool, bool, bool, bool, bool, bool],
        tuple[list[torch.Tensor], list[str]],
    ] = {}
    seen_ids: set[int] = set()
    for name, p in named_params:
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        mod = param_module_map.get(pid) if param_module_map is not None else None
        is_emb = pid in emb_ids
        is_ssm = _name_matches_patterns(name, _SSM_FP32_TOKENS)
        is_norm = (pid in norm_ids) or is_ssm
        is_conv = (
            (conv_ids is not None and pid in conv_ids)
            or (mod is not None and isinstance(mod, _CONV_MODULES))
            or _is_conv_param_name(name, p)
        )
        is_exempt = (
            is_emb
            or is_conv
            or is_ssm
            or (pid in exempt_ids)
            or _name_matches_exempt_cautious(name, pats)
        )
        if moe_grouped_ids is not None and pid in moe_grouped_ids:
            is_moe_grouped = (
                bool(moe_grouped_ids[pid]) and (not is_emb) and (not is_norm) and (not is_conv)
            )
        else:
            is_moe_grouped = (
                (not is_emb)
                and (not is_norm)
                and (not is_conv)
                and is_moe_grouped_tensor(str(name), p, mod, block_size=block_size)
            )
        is_emb_rowv = bool(is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim >= 2)
        is_fp32_state = bool(
            is_norm
            or is_conv
            or is_ssm
            or (p.ndim < 2)
            or (is_emb and eff_emb_fp32)
            or (is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim < 2)
        )
        is_1d_or_bias = p.ndim < 2 or name.endswith(".bias")
        use_decay = (not is_norm) and (not is_ssm) and (not (no_decay_1d and is_1d_or_bias))
        is_fp32_grp = is_emb or is_norm or is_ssm
        # Attach canonical FQN attribute for downstream inspection/debugging (`RT13-13`, G4 Clue #2).
        try:
            p._zipsr_name = str(name)  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass
        key = (
            is_fp32_grp,
            use_decay,
            is_emb,
            is_norm,
            is_exempt,
            is_fp32_state,
            is_moe_grouped,
            is_emb_rowv,
        )
        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(p)
        buckets[key][1].append(str(name))

    quant_groups: list[dict[str, Any]] = []
    fp32_groups: list[dict[str, Any]] = []
    betas_t = (float(betas[0]), float(betas[1]))
    lr_val: float | torch.Tensor = lr if isinstance(lr, torch.Tensor) else float(lr)

    for (
        is_fp32_grp,
        use_decay,
        is_emb,
        is_norm,
        is_exempt,
        is_fp32_state,
        is_moe_grouped,
        is_emb_rowv,
    ), (params, names) in buckets.items():
        if not params:
            continue
        grp: dict[str, Any] = {
            "params": params,
            "param_names": names,
            "lr": lr_val,
            "betas": betas_t,
            "eps": float(eps),
            "weight_decay": float(weight_decay) if use_decay else 0.0,
            "zipsr_emb": bool(is_emb),
            "zipsr_norm": bool(is_norm),
            "fp32_state": bool(is_fp32_state),
            "cautious_exempt": bool(is_exempt),
            "is_moe_grouped": bool(is_moe_grouped),
        }
        if is_emb_rowv:
            grp["emb_row_v_int8_m"] = True
        if is_fp32_grp:
            fp32_groups.append(grp)
        else:
            quant_groups.append(grp)

    return quant_groups, fp32_groups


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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split a `(name, param)` iterable into ZipSR param groups without mutating dtypes.

    Uses dot-segment pattern matching for embeddings (`_DIRECT_EMBED_PARAM_TOKENS`, excluding
    untied `lm_head`), 1D norms (`_NORM_NAME_TOKENS` or norm-suffix leaf parents with
    `p.ndim <= 1`), Cautious exemptions, and strict `is_moe_grouped` classification.
    """
    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    items = [(str(name), p) for name, p in named_parameters]
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    exempt_ids: set[int] = set()
    for name, p in items:
        pid = id(p)
        if _name_matches_exempt_cautious(name, pats):
            exempt_ids.add(pid)
        if promote_embeddings and _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):
            emb_ids.add(pid)
            exempt_ids.add(pid)
        elif promote_norms and p.ndim <= 1 and _is_norm_param_name(name):
            norm_ids.add(pid)
        elif promote_norms and _name_matches_patterns(name, _SSM_FP32_TOKENS):
            norm_ids.add(pid)
            exempt_ids.add(pid)
    quant_groups, fp32_groups = _build_groups_from_named_params(
        items,
        emb_ids,
        norm_ids,
        exempt_ids,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        emb_state_fp32=emb_state_fp32,
        emb_state_mode=emb_state_mode,
        pats=pats,
        no_decay_1d=no_decay_1d,
        block_size=block_size,
    )
    return quant_groups, fp32_groups, emb_ids, norm_ids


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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split model parameters into serializable ZipSR parameter groups.

    Attaches plain JSON-safe boolean metadata keys to each group dictionary so optimizer
    semantics survive `state_dict` / `load_state_dict` and do not rely solely on `id(p)`:
      - `zipsr_emb` (`bool`): embedding parameters (excludes untied `lm_head`)
      - `zipsr_norm` (`bool`): 1D normalization parameters
      - `fp32_state` (`bool`): keep optimizer state in FP32
      - `cautious_exempt` (`bool`): skip Cautious masking
      - `is_moe_grouped` (`bool`): strictly verified 3D/4D grouped MoE expert tensor
      - `param_names` (`list[str]`): canonical FQNs aligned 1:1 with `params`

    Pass `promote_dtypes=False` to apply auto-grouping without mutating parameter dtypes in-place.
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
        promote_dtypes=promote_dtypes,
    )
    param_module_map: dict[int, nn.Module] = {}
    conv_ids: set[int] = set()
    for _mod_name, module in model.named_modules():
        is_conv_mod = isinstance(module, _CONV_MODULES)
        for p in module.parameters(recurse=False):
            pid = id(p)
            param_module_map.setdefault(pid, module)
            if is_conv_mod:
                conv_ids.add(pid)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    quant_groups, fp32_groups = _build_groups_from_named_params(
        model.named_parameters(),
        emb_ids,
        norm_ids,
        exempt_ids,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        emb_state_fp32=emb_state_fp32,
        emb_state_mode=emb_state_mode,
        pats=pats,
        no_decay_1d=no_decay_1d,
        param_module_map=param_module_map,
        conv_ids=conv_ids,
        block_size=block_size,
    )
    return quant_groups, fp32_groups, emb_ids, norm_ids
