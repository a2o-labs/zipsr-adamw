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

import fnmatch
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ._dtensor import unwrap_local as _unwrap_local

_VALID_OVERRIDE_MODES: frozenset[str] = frozenset(
    {"fp32_master", "bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"}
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
        if self.lr is not None and float(self.lr) < 0.0:
            raise ValueError(f"ParamOverrideRule({self.pattern!r}): lr must be >= 0, got {self.lr}")
        if self.lr_scale is not None and float(self.lr_scale) < 0.0:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): lr_scale must be >= 0, got {self.lr_scale}"
            )
        if self.weight_decay is not None and float(self.weight_decay) < 0.0:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): weight_decay must be >= 0, got {self.weight_decay}"
            )
        if self.eps is not None and float(self.eps) < 0.0:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): eps must be >= 0, got {self.eps}"
            )
        if self.betas is not None:
            b1, b2 = self.betas
            if not (0.0 <= float(b1) < 1.0 and 0.0 <= float(b2) < 1.0):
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
    pat = str(rule.pattern)
    kind = rule.match_kind
    if kind == "regex" or (kind == "auto" and pat.startswith("re:")):
        rx = pat[3:] if pat.startswith("re:") else pat
        return re.search(rx, name) is not None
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
                    f"lr_rules[{pat!r}] must be float, mapping, or ParamOverrideRule, "
                    f"got {type(val).__name__}"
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
    for rule in rules:
        if _rule_matches_name(name, rule):
            return rule
    return None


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
    "block_inject_weight",
    "input_mix_weight_down",
    "input_mix_weight_up",
    "index_qk_proj",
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


_ALWAYS_FP32_CONV_TOKENS: tuple[str, ...] = (
    "patch_embed",
    "patch_embedder",
    "patch_embedding",
    "patch_embed_img",
    "short_conv",
    "causal_conv",
    "dconv",
    "final_conv",
)

_VLA_FP32_HEAD_TOKENS: tuple[str, ...] = (
    "action_in_proj",
    "action_out_proj",
    "action_head",
    "action_encoder",
    "action_decoder",
    "action_time_mlp_in",
    "action_time_mlp_out",
    "state_proj",
    "state_encoder",
    "proprio_proj",
    "final_layer",
    "encoder_robot_state_input_proj",
    "encoder_env_state_input_proj",
    "encoder_latent_input_proj",
    "vae_encoder_robot_state_input_proj",
    "vae_encoder_action_input_proj",
    "vae_encoder_latent_output_proj",
    "deepstack_merger_list",
)

_DIT_COND_FP32_TOKENS: tuple[str, ...] = (
    "t_embedder",
    "time_embed",
    "timestep_embedder",
    "timestep_encoder",
    "diffusion_step_encoder",
    "time_text_embed",
    "condition_embedder",
    "time_mlp_in",
    "time_mlp_out",
    "adaln_modulation",
    "sigma_embed",
    "guidance_in",
    "guidance_embedder",
    "scale_shift_table",
    "norm_out",
    "proj_out",
    "proj_out_1",
    "proj_out_2",
    "time_guidance_embed",
    "double_stream_modulation_img",
    "double_stream_modulation_txt",
    "single_stream_modulation",
)

_REPEATING_BLOCK_TOKENS: frozenset[str] = frozenset(
    {
        "blocks",
        "double_blocks",
        "single_blocks",
        "joint_blocks",
        "down_blocks",
        "up_blocks",
        "mid_block",
        "transformer_blocks",
        "single_transformer_blocks",
        "layers",
        "decoder_layers",
        "encoder_layers",
    }
)
_HEAD_ONLY_MODALITY_FP32_TOKENS: tuple[str, ...] = (
    "proj_out",
    "proj_out_1",
    "proj_out_2",
    "norm_out",
)
_QWEN4_SMALL_ROUTING_FP32_TOKENS: tuple[str, ...] = (
    "block_inject_weight",
    "index_qk_proj",
)
_NON_HEAD_MODALITY_FP32_TOKENS: tuple[str, ...] = (
    _VLA_FP32_HEAD_TOKENS
    + tuple(t for t in _DIT_COND_FP32_TOKENS if t not in _HEAD_ONLY_MODALITY_FP32_TOKENS)
    + _QWEN4_SMALL_ROUTING_FP32_TOKENS
)

_MODALITY_FP32_TOKENS: tuple[str, ...] = (
    _VLA_FP32_HEAD_TOKENS + _DIT_COND_FP32_TOKENS + _QWEN4_SMALL_ROUTING_FP32_TOKENS
)
_ADALN_CLASS_PREFIXES: tuple[str, ...] = ("AdaLayerNorm", "AdaRMSNorm")


def _is_inside_repeating_block(name: str) -> bool:
    """Return True if `name` lies inside a repeating transformer/diffusion block container."""
    return any(seg in _REPEATING_BLOCK_TOKENS for seg in str(name).lower().split("."))


def is_adaln_module(module: nn.Module) -> bool:
    """Return True if `module` is an AdaLayerNorm / AdaRMSNorm conditioning module."""
    return type(module).__name__.startswith(_ADALN_CLASS_PREFIXES)


def is_modality_fp32_param_name(name: str) -> bool:
    """Return True for VLA action/proprio, Qwen3-VL deepstack, or DiT/FLUX conditioning/head params."""
    if _name_matches_patterns(name, _NON_HEAD_MODALITY_FP32_TOKENS):
        return True
    if not _is_inside_repeating_block(name) and _name_matches_patterns(
        name, _HEAD_ONLY_MODALITY_FP32_TOKENS
    ):
        return True
    return False


def _is_conv_segment(seg: str) -> bool:
    s = seg.lower()
    return s in _CONV_TOKEN_SET or s.endswith(_CONV_SUFFIX_TOKENS)


def _is_conv_param_name(name: str, param: torch.Tensor) -> bool:
    """Match conv kernel params (incl. `*_conv1d`, squeezed 2D `[D, K]`, `patch_embed*.proj`, `patch_embedding`) without hijacking 2D `conv.in_proj`/`out_proj`."""
    segs = name.lower().split(".")
    if len(segs) >= 2 and segs[-1] in ("weight", "bias"):
        parent = segs[-2]
        if _is_conv_segment(parent):
            if parent in ("conv", "short_conv") and param.ndim == 2 and min(param.shape) > 8:
                return False
            return True
        if parent in ("patch_embed", "patch_embedder", "patch_embedding", "patch_embed_img"):
            return True
        # Match Conv2d/Conv3d patch embeddings (`patch_embed.proj.weight`) identically across model and named_parameters().
        if (
            param.ndim >= 3
            and parent == "proj"
            and any(
                tok in segs
                for tok in ("patch_embed", "patch_embedder", "patch_embedding", "patch_embed_img")
            )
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
    "patch_embedding",
    "patch_embed_img",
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
    "register_tokens",
    "mask_token",
    "mask_tokens",
    "action_queries",
    "spatial_pos_embed",
    "temporal_pos_embed",
    "predictor_pos_embed",
    "encoder_1d_feature_pos_embed",
    "decoder_pos_embed",
    "img_mod_embed",
    "video_mod_embed",
    "position_embedding",
    "storage_tokens",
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
    "vlln",
    "per_layer_projection_norm",
    "pre_fc_norm_embedding",
    "pre_fc_norm_hidden",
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
    adaln_fp32_max_numel: int | None = 1_048_576,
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
        elif promote_norms and is_adaln_module(module):
            in_block = _is_inside_repeating_block(mod_name)
            for p in module.parameters(recurse=True):
                if not p.requires_grad:
                    continue
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    is_large_block_2d = (
                        adaln_fp32_max_numel is not None
                        and in_block
                        and p.ndim >= 2
                        and int(p.numel()) >= int(adaln_fp32_max_numel)
                    )
                    if is_large_block_2d:
                        continue
                    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.to(dtype=torch.float32)
                    norm_ids.add(pid)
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
            elif promote_norms and is_modality_fp32_param_name(param_name):
                seen.add(pid)
                if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
                    p.data = p.data.to(dtype=torch.float32)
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
    conv_fp32_max_numel: int | None = 65536,
    override_rules: Sequence[ParamOverrideRule] | None = None,
    adaln_ids: set[int] | None = None,
    adaln_fp32_max_numel: int | None = 1_048_576,
    extra_group_meta: Mapping[str, Any] | None = None,
    preserve_user_decay_1d: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .kernels.triton_emb_rowv import normalize_emb_state_mode

    canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
        emb_state_mode, emb_state_fp32=emb_state_fp32
    )
    rules = tuple(override_rules) if override_rules else ()
    buckets: dict[tuple[Any, ...], tuple[list[torch.Tensor], list[str], float | torch.Tensor]] = {}
    seen_ids: set[int] = set()
    base_betas = (float(betas[0]), float(betas[1]))
    base_eps = float(eps)
    base_wd = float(weight_decay)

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
        is_adaln = adaln_ids is not None and pid in adaln_ids
        is_large_block_adaln_2d = bool(
            is_adaln
            and adaln_fp32_max_numel is not None
            and _is_inside_repeating_block(name)
            and p.ndim >= 2
            and int(p.numel()) >= int(adaln_fp32_max_numel)
        )
        is_norm = (pid in norm_ids) or is_ssm or (is_adaln and not is_large_block_adaln_2d)
        is_modality_fp32 = is_modality_fp32_param_name(name)
        is_conv = (
            (conv_ids is not None and pid in conv_ids)
            or (mod is not None and isinstance(mod, _CONV_MODULES))
            or _is_conv_param_name(name, p)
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
                or _name_matches_patterns(name, _ALWAYS_FP32_CONV_TOKENS)
                or p_loc.ndim < 2
                or int(p_loc.numel()) < int(conv_fp32_max_numel)
                or (int(p_loc.numel()) % int(block_size)) != 0
            )
        )
        is_exempt = (
            is_emb
            or is_conv
            or is_ssm
            or is_adaln
            or is_modality_fp32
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
                and (not is_modality_fp32)
                and is_moe_grouped_tensor(str(name), p, mod, block_size=block_size)
            )
        is_emb_rowv = bool(is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim >= 2)
        is_fp32_state = bool(
            is_norm
            or is_conv_always_fp32
            or is_ssm
            or is_modality_fp32
            or (p.ndim < 2)
            or (is_emb and eff_emb_fp32)
            or (is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim < 2)
        )
        is_1d_or_bias = p.ndim < 2 or name.endswith(".bias")
        use_decay = (
            (not is_norm)
            and (not is_ssm)
            and (preserve_user_decay_1d or not (no_decay_1d and is_1d_or_bias))
        )
        eff_wd = base_wd if use_decay else 0.0
        eff_lr: float | torch.Tensor = lr if isinstance(lr, torch.Tensor) else float(lr)
        eff_lr_key: Any = ("tensor", id(lr)) if isinstance(lr, torch.Tensor) else float(eff_lr)
        eff_betas = base_betas
        eff_eps = base_eps
        eff_mode: str | None = None

        rule = _match_first_rule(name, rules) if rules else None
        if rule is not None:
            if rule.lr is not None:
                eff_lr = float(rule.lr)
                eff_lr_key = float(eff_lr)
            elif rule.lr_scale is not None:
                sc = float(rule.lr_scale)
                if isinstance(lr, torch.Tensor):
                    eff_lr = lr * sc
                    eff_lr_key = ("tensor_scaled", id(lr), sc)
                else:
                    eff_lr = float(lr) * sc
                    eff_lr_key = float(eff_lr)
            if rule.weight_decay is not None:
                if (is_norm or is_ssm or is_1d_or_bias) and not rule.allow_1d_decay:
                    eff_wd = 0.0
                else:
                    eff_wd = float(rule.weight_decay)
            if rule.betas is not None:
                eff_betas = (float(rule.betas[0]), float(rule.betas[1]))
            if rule.eps is not None:
                eff_eps = float(rule.eps)
            if rule.mode is not None:
                eff_mode = str(rule.mode)
            if rule.fp32_state is True:
                is_fp32_state = True
            elif rule.fp32_state is False:
                if (
                    p.ndim < 2
                    or is_emb
                    or is_norm
                    or is_ssm
                    or is_conv_always_fp32
                    or is_modality_fp32
                ):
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

        is_fp32_grp = bool(
            is_emb
            or is_norm
            or is_ssm
            or is_modality_fp32
            or (is_conv_always_fp32 and is_fp32_state)
        )
        # Attach canonical FQN attribute for downstream inspection/debugging (`RT13-13`, G4 Clue #2).
        try:
            p._zipsr_name = str(name)  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass
        key = (
            is_fp32_grp,
            eff_wd,
            is_emb,
            is_norm,
            is_exempt,
            is_fp32_state,
            is_moe_grouped,
            is_emb_rowv,
            eff_lr_key,
            eff_betas,
            eff_eps,
            eff_mode,
        )
        if key not in buckets:
            buckets[key] = ([], [], eff_lr)
        buckets[key][0].append(p)
        buckets[key][1].append(str(name))

    quant_groups: list[dict[str, Any]] = []
    fp32_groups: list[dict[str, Any]] = []

    for (
        is_fp32_grp,
        eff_wd,
        is_emb,
        is_norm,
        is_exempt,
        is_fp32_state,
        is_moe_grouped,
        is_emb_rowv,
        _eff_lr_key,
        eff_betas,
        eff_eps,
        eff_mode,
    ), (params, names, grp_lr) in buckets.items():
        if not params:
            continue
        grp: dict[str, Any] = dict(extra_group_meta) if extra_group_meta is not None else {}
        grp_emb_mode: str | None
        if is_emb:
            if is_emb_rowv:
                grp_emb_mode = canon_emb_mode
            elif is_fp32_state and canon_emb_mode == "row_v_int8_m":
                grp_emb_mode = "fp32"
            else:
                grp_emb_mode = canon_emb_mode
        else:
            grp_emb_mode = None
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split a `(name, param)` iterable into ZipSR param groups without mutating dtypes.

    Uses dot-segment pattern matching for embeddings (`_DIRECT_EMBED_PARAM_TOKENS`, excluding
    untied `lm_head`), 1D norms (`_NORM_NAME_TOKENS` or norm-suffix leaf parents with
    `p.ndim <= 1`), multimodal FP32 heads/conditioning tokens, Cautious exemptions, size-gated
    dense Conv compression, declarative `lr_rules`/`param_overrides`, and strict `is_moe_grouped`.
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
        if _name_matches_exempt_cautious(name, pats) or is_modality_fp32_param_name(name):
            exempt_ids.add(pid)
        if promote_embeddings and _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):
            emb_ids.add(pid)
            exempt_ids.add(pid)
        elif promote_norms and p.ndim <= 1 and _is_norm_param_name(name):
            norm_ids.add(pid)
        elif promote_norms and _name_matches_patterns(name, _SSM_FP32_TOKENS):
            norm_ids.add(pid)
            exempt_ids.add(pid)
    rules = _coerce_override_rules(lr_rules, param_overrides)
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
        conv_fp32_max_numel=conv_fp32_max_numel,
        adaln_ids=adaln_ids,
        adaln_fp32_max_numel=adaln_fp32_max_numel,
        param_module_map=param_module_map,
        conv_ids=conv_ids,
        override_rules=rules,
    )
    return quant_groups, fp32_groups, emb_ids, norm_ids


def _collect_module_maps(model: nn.Module) -> tuple[dict[int, nn.Module], set[int], set[int]]:
    param_module_map: dict[int, nn.Module] = {}
    conv_ids: set[int] = set()
    adaln_ids: set[int] = set()
    for _mod_name, module in model.named_modules():
        is_conv_mod = isinstance(module, _CONV_MODULES)
        if is_adaln_module(module):
            for p in module.parameters(recurse=True):
                adaln_ids.add(id(p))
        for p in module.parameters(recurse=False):
            pid = id(p)
            param_module_map.setdefault(pid, module)
            if is_conv_mod:
                conv_ids.add(pid)
    return param_module_map, conv_ids, adaln_ids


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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split model parameters into serializable ZipSR parameter groups.

    Attaches plain JSON-safe metadata keys to each group dictionary so optimizer semantics
    survive `state_dict` / `load_state_dict` and do not rely solely on `id(p)`:
      - `zipsr_emb` (`bool`): embedding and learnable multimodal token parameters
      - `is_embedding` (`bool`): canonical alias matching `zipsr_emb`
      - `emb_state_mode` (`str | None`): embedding optimizer mode (`"4bit"`, `"fp32"`, `"row_v_int8_m"`, or `None`)
      - `zipsr_norm` (`bool`): 1D normalization / AdaLayerNorm / SSM parameters
      - `fp32_state` (`bool`): keep optimizer state in FP32
      - `cautious_exempt` (`bool`): skip Cautious masking
      - `is_moe_grouped` (`bool`): strictly verified 3D/4D grouped MoE expert tensor
      - `param_names` (`list[str]`): canonical FQNs aligned 1:1 with `params`
      - optional `mode` (`str`) / `emb_row_v_int8_m` (`bool`)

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
        adaln_fp32_max_numel=adaln_fp32_max_numel,
    )
    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats) | adaln_ids
    rules = _coerce_override_rules(lr_rules, param_overrides)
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
        conv_fp32_max_numel=conv_fp32_max_numel,
        override_rules=rules,
        adaln_ids=adaln_ids,
        adaln_fp32_max_numel=adaln_fp32_max_numel,
    )
    return quant_groups, fp32_groups, emb_ids, norm_ids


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
) -> list[dict[str, Any]]:
    """Tag user-supplied raw param groups with ZipSR safety metadata while preserving user keys."""
    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model,
        promote_embeddings=True,
        promote_norms=True,
        promote_dtypes=promote_dtypes,
        adaln_fp32_max_numel=adaln_fp32_max_numel,
    )
    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats) | adaln_ids
    id_to_name = {id(p): str(n) for n, p in model.named_parameters(remove_duplicate=False)}

    tagged: list[dict[str, Any]] = []
    reserved = {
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
    }
    for raw_grp in raw_groups:
        if not isinstance(raw_grp, dict) or "params" not in raw_grp:
            raise ValueError("Each raw param group must be a dict containing 'params'.")
        raw_ps = raw_grp["params"]
        ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
        named_sub = [
            (id_to_name.get(id(p), str(getattr(p, "_zipsr_name", ""))), p) for p in ps_list
        ]
        extra_meta = {k: v for k, v in raw_grp.items() if k not in reserved}
        g_lr = raw_grp.get("lr", 1e-3)
        g_wd = float(raw_grp.get("weight_decay", 0.0))
        g_betas = tuple(raw_grp.get("betas", (0.9, 0.999)))
        g_eps = float(raw_grp.get("eps", 1e-8))
        q_grps, f_grps = _build_groups_from_named_params(
            named_sub,
            emb_ids,
            norm_ids,
            exempt_ids,
            lr=g_lr,
            weight_decay=g_wd,
            betas=(float(g_betas[0]), float(g_betas[1])),
            eps=g_eps,
            emb_state_fp32=emb_state_fp32,
            emb_state_mode=emb_state_mode,
            pats=pats,
            no_decay_1d=False,
            param_module_map=param_module_map,
            conv_ids=conv_ids,
            block_size=block_size,
            conv_fp32_max_numel=conv_fp32_max_numel,
            adaln_ids=adaln_ids,
            adaln_fp32_max_numel=adaln_fp32_max_numel,
            extra_group_meta=extra_meta,
            preserve_user_decay_1d=True,
        )
        tagged.extend(q_grps)
        tagged.extend(f_grps)
    return tagged
