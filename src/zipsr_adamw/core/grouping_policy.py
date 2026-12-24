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
"""Declarative structure-first `GroupingPolicy` and data-only `ArchProfile` registry (`R5`).

Stage 1 classifies parameters structurally via module type, tensor rank, and numel thresholds.
Stage 2 applies data-only `ArchProfile` token globs (built-ins: `llm_dense`, `vlm`,
`dit_diffusion`, `vla_robotics`, `moe`, `ssm`, and union `default`). Custom profiles can be
registered in <= 5 lines via `register_arch_profile(ArchProfile(...))` or `from_json(...)`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .._dtensor import unwrap_local as _unwrap_local

CONV_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _dedup_tuple(*parts: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for seq in parts:
        for item in seq:
            s = str(item)
            if s not in seen:
                seen.add(s)
                out.append(s)
    return tuple(out)


@dataclass(frozen=True)
class ArchProfile:
    """Data-only architecture classification profile loaded from Python or JSON."""

    name: str
    embed_module_tokens: tuple[str, ...] = ()
    direct_embed_param_tokens: tuple[str, ...] = ()
    norm_class_names: frozenset[str] = frozenset()
    norm_name_tokens: tuple[str, ...] = ()
    norm_suffixes: tuple[str, ...] = ("_norm", "layernorm", "rmsnorm")
    conv_name_tokens: tuple[str, ...] = ()
    conv_suffixes: tuple[str, ...] = ()
    always_fp32_conv_tokens: tuple[str, ...] = ()
    patch_embed_tokens: tuple[str, ...] = ()
    ssm_fp32_tokens: tuple[str, ...] = ()
    modality_fp32_tokens: tuple[str, ...] = ()
    head_only_modality_fp32_tokens: tuple[str, ...] = ()
    repeating_block_tokens: frozenset[str] = frozenset()
    adaln_class_prefixes: tuple[str, ...] = ()
    moe_grouped_name_tokens: tuple[str, ...] = ()
    moe_grouped_prefixes: tuple[str, ...] = ()
    moe_grouped_leaf_tokens: frozenset[str] = frozenset()
    non_moe_3d_reject_tokens: tuple[str, ...] = ()
    cautious_exempt_tokens: tuple[str, ...] = ()
    default_conv_fp32_max_numel: int | None = 65536
    default_adaln_fp32_max_numel: int | None = 1_048_576

    @classmethod
    def from_json(cls, source: str | Path | Mapping[str, Any]) -> ArchProfile:
        """Construct an `ArchProfile` from a JSON file path, JSON string, or mapping."""
        data: Mapping[str, Any]
        if isinstance(source, Mapping):
            data = source
        elif isinstance(source, Path) or (
            isinstance(source, str) and not source.lstrip().startswith("{")
        ):
            data = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            data = json.loads(source)
        if not isinstance(data, Mapping) or "name" not in data:
            raise ValueError("ArchProfile JSON must be an object containing 'name'.")
        fset_fields = {"norm_class_names", "repeating_block_tokens", "moe_grouped_leaf_tokens"}
        tup_fields = {
            "embed_module_tokens",
            "direct_embed_param_tokens",
            "norm_name_tokens",
            "norm_suffixes",
            "conv_name_tokens",
            "conv_suffixes",
            "always_fp32_conv_tokens",
            "patch_embed_tokens",
            "ssm_fp32_tokens",
            "modality_fp32_tokens",
            "head_only_modality_fp32_tokens",
            "adaln_class_prefixes",
            "moe_grouped_name_tokens",
            "moe_grouped_prefixes",
            "non_moe_3d_reject_tokens",
            "cautious_exempt_tokens",
        }
        kw: dict[str, Any] = {"name": str(data["name"])}
        for key in fset_fields:
            if key in data:
                kw[key] = frozenset(str(x) for x in data[key])
        for key in tup_fields:
            if key in data:
                kw[key] = tuple(str(x) for x in data[key])
        for key in ("default_conv_fp32_max_numel", "default_adaln_fp32_max_numel"):
            if key in data:
                kw[key] = None if data[key] is None else int(data[key])
        return cls(**kw)


def merge_arch_profiles(name: str, profiles: Sequence[ArchProfile]) -> ArchProfile:
    """Merge multiple `ArchProfile` instances preserving insertion order."""
    return ArchProfile(
        name=name,
        embed_module_tokens=_dedup_tuple(*(p.embed_module_tokens for p in profiles)),
        direct_embed_param_tokens=_dedup_tuple(*(p.direct_embed_param_tokens for p in profiles)),
        norm_class_names=frozenset().union(*(p.norm_class_names for p in profiles)),
        norm_name_tokens=_dedup_tuple(*(p.norm_name_tokens for p in profiles)),
        norm_suffixes=_dedup_tuple(*(p.norm_suffixes for p in profiles)),
        conv_name_tokens=_dedup_tuple(*(p.conv_name_tokens for p in profiles)),
        conv_suffixes=_dedup_tuple(*(p.conv_suffixes for p in profiles)),
        always_fp32_conv_tokens=_dedup_tuple(*(p.always_fp32_conv_tokens for p in profiles)),
        patch_embed_tokens=_dedup_tuple(*(p.patch_embed_tokens for p in profiles)),
        ssm_fp32_tokens=_dedup_tuple(*(p.ssm_fp32_tokens for p in profiles)),
        modality_fp32_tokens=_dedup_tuple(*(p.modality_fp32_tokens for p in profiles)),
        head_only_modality_fp32_tokens=_dedup_tuple(
            *(p.head_only_modality_fp32_tokens for p in profiles)
        ),
        repeating_block_tokens=frozenset().union(*(p.repeating_block_tokens for p in profiles)),
        adaln_class_prefixes=_dedup_tuple(*(p.adaln_class_prefixes for p in profiles)),
        moe_grouped_name_tokens=_dedup_tuple(*(p.moe_grouped_name_tokens for p in profiles)),
        moe_grouped_prefixes=_dedup_tuple(*(p.moe_grouped_prefixes for p in profiles)),
        moe_grouped_leaf_tokens=frozenset().union(*(p.moe_grouped_leaf_tokens for p in profiles)),
        non_moe_3d_reject_tokens=_dedup_tuple(*(p.non_moe_3d_reject_tokens for p in profiles)),
        cautious_exempt_tokens=_dedup_tuple(*(p.cautious_exempt_tokens for p in profiles)),
    )


_EMBED_CORE = (
    "wte", "wpe", "embed_tokens", "embeddings", "embed_tokens_per_layer",
    "ngram_embedding", "position_embedding_table", "tok_embeddings", "tok_emb",
    "word_embeddings", "position_embeddings", "token_embedding", "pos_embedding", "pos_emb",
)  # fmt: skip
_NORM_CORE = (
    "norm", "norm1", "norm2", "ln_1", "ln_2", "ln_f", "ln1", "ln2", "lnf",
    "layernorm", "layer_norm", "rmsnorm", "rms_norm", "input_layernorm",
    "post_attention_layernorm", "final_layernorm", "pre_feedforward_layernorm",
    "post_feedforward_layernorm", "post_feedforward_layernorm_1",
    "post_feedforward_layernorm_2", "pre_norm", "post_norm", "hc_norm",
    "norm_conv", "norm_key", "norm_query", "operator_norm", "post_operator_norm",
    "post_ffn_norm", "embedding_norm", "q_layernorm", "k_layernorm", "q_a_layernorm",
    "kv_a_layernorm", "norm_f", "enorm", "hnorm", "q_norm", "k_norm", "qk_norm", "o_norm", "g_norm",
    "attn_norm", "ffn_norm", "vlln", "per_layer_projection_norm",
    "pre_fc_norm_embedding", "pre_fc_norm_hidden",
)  # fmt: skip
_LLM_DENSE_PROFILE = ArchProfile(
    name="llm_dense",
    embed_module_tokens=_EMBED_CORE,
    direct_embed_param_tokens=_EMBED_CORE,
    norm_class_names=frozenset(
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
        }  # fmt: skip
    ),
    norm_name_tokens=_NORM_CORE,
    modality_fp32_tokens=("block_inject_weight", "index_qk_proj"),
    repeating_block_tokens=frozenset({"blocks", "layers", "decoder_layers", "encoder_layers"}),
    cautious_exempt_tokens=(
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
        "per_layer_input_gate",
        "block_inject_weight",
        "input_mix_weight_down",
        "input_mix_weight_up",
        "index_qk_proj",
        "o_norm",
        "g_norm",
    ),  # fmt: skip
)
_VLM_PROFILE = ArchProfile(
    name="vlm",
    direct_embed_param_tokens=(
        "pos_embed",
        "cls_token",
        "register_tokens",
        "mask_token",
        "mask_tokens",
        "spatial_pos_embed",
        "temporal_pos_embed",
        "predictor_pos_embed",
        "encoder_1d_feature_pos_embed",
        "decoder_pos_embed",
        "img_mod_embed",
        "video_mod_embed",
        "position_embedding",
        "storage_tokens",
    ),  # fmt: skip
    patch_embed_tokens=("patch_embed", "patch_embedder", "patch_embedding", "patch_embed_img"),
    always_fp32_conv_tokens=("patch_embed", "patch_embedder", "patch_embedding", "patch_embed_img"),
    modality_fp32_tokens=("deepstack_merger_list",),
    non_moe_3d_reject_tokens=(
        "patch_embed",
        "patch_embedder",
        "patch_embedding",
        "patch_embed_img",
        "position_embedding_table",
        "ngram_embedding",
        "attn",
        "self_attn",
    ),  # fmt: skip
)
_DIT_PROFILE = ArchProfile(
    name="dit_diffusion",
    modality_fp32_tokens=(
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
        "time_guidance_embed",
        "double_stream_modulation_img",
        "double_stream_modulation_txt",
        "single_stream_modulation",
    ),  # fmt: skip
    head_only_modality_fp32_tokens=("proj_out", "proj_out_1", "proj_out_2", "norm_out"),
    always_fp32_conv_tokens=("final_conv",),
    repeating_block_tokens=frozenset(
        {
            "double_blocks",
            "single_blocks",
            "joint_blocks",
            "down_blocks",
            "up_blocks",
            "mid_block",
            "transformer_blocks",
            "single_transformer_blocks",
        }  # fmt: skip
    ),
    adaln_class_prefixes=("AdaLayerNorm", "AdaRMSNorm"),
)
_VLA_PROFILE = ArchProfile(
    name="vla_robotics",
    direct_embed_param_tokens=("action_queries",),
    modality_fp32_tokens=(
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
    ),  # fmt: skip
)
_MOE_PROFILE = ArchProfile(
    name="moe",
    moe_grouped_name_tokens=("experts", "routed_experts", "moe_experts", "moe"),
    moe_grouped_prefixes=("expert_", "experts_"),
    moe_grouped_leaf_tokens=frozenset({"w13", "w2", "gate_up_proj", "down_proj"}),
    cautious_exempt_tokens=("router", "mlp.gate", "gate", "shared_expert_gate"),
)
_SSM_PROFILE = ArchProfile(
    name="ssm",
    conv_name_tokens=("conv", "conv1d", "short_conv", "dconv", "causal_conv"),
    conv_suffixes=("_conv", "_conv1d", "_short_conv", "_dconv", "_causal_conv"),
    always_fp32_conv_tokens=("short_conv", "causal_conv", "dconv"),
    non_moe_3d_reject_tokens=("conv1d", "conv", "short_conv", "dconv", "causal_conv"),
    ssm_fp32_tokens=("a_log", "dt_bias"),
    cautious_exempt_tokens=(
        "conv",
        "conv1d",
        "q_conv1d",
        "k_conv1d",
        "v_conv1d",
        "short_conv",
        "dconv",
        "causal_conv",
        "a_log",
        "dt_bias",
        "in_proj_a",
        "in_proj_b",
        "a_proj",
        "b_proj",
    ),  # fmt: skip
)

_PROFILE_REGISTRY: dict[str, ArchProfile] = {
    p.name: p
    for p in (
        _LLM_DENSE_PROFILE,
        _VLM_PROFILE,
        _DIT_PROFILE,
        _VLA_PROFILE,
        _MOE_PROFILE,
        _SSM_PROFILE,
    )
}
_DEFAULT_PROFILE = merge_arch_profiles("default", tuple(_PROFILE_REGISTRY.values()))
_PROFILE_REGISTRY["default"] = _DEFAULT_PROFILE


def register_arch_profile(profile: ArchProfile, *, overwrite: bool = True) -> None:
    """Register a custom `ArchProfile` in the global grouping profile registry."""
    key = str(profile.name).strip()
    if not key:
        raise ValueError("ArchProfile.name must be a non-empty string.")
    if not overwrite and key in _PROFILE_REGISTRY:
        raise ValueError(f"ArchProfile {key!r} is already registered.")
    _PROFILE_REGISTRY[key] = profile


def get_arch_profile(name: str = "default") -> ArchProfile:
    """Fetch a registered `ArchProfile` by name (raises `KeyError` if missing)."""
    key = str(name).strip()
    if key not in _PROFILE_REGISTRY:
        raise KeyError(
            f"Unknown ArchProfile {name!r}; registered: {sorted(_PROFILE_REGISTRY.keys())}"
        )
    return _PROFILE_REGISTRY[key]


def list_arch_profiles() -> tuple[str, ...]:
    """Return sorted names of all registered `ArchProfile` entries."""
    return tuple(sorted(_PROFILE_REGISTRY.keys()))


@dataclass(frozen=True, slots=True)
class GroupingPolicy:
    """Declarative two-stage parameter grouping policy (structure first, profile globs second)."""

    profile: str | ArchProfile = "default"
    conv_fp32_max_numel: int | None = 65536
    adaln_fp32_max_numel: int | None = 1_048_576
    block_size: int = 128
    promote_embeddings: bool = True
    promote_norms: bool = True
    promote_dtypes: bool = True
    emb_state_fp32: bool = False
    emb_state_mode: str | None = None
    no_decay_1d: bool = True
    promote_ssm_conv_fp32: bool = False
    exempt_cautious_patterns: tuple[str, ...] | None = None

    def resolve_profile(self) -> ArchProfile:
        return (
            self.profile
            if isinstance(self.profile, ArchProfile)
            else get_arch_profile(self.profile)
        )

    def split_model(
        self,
        model: nn.Module,
        *,
        lr: float | torch.Tensor,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        lr_rules: Any = None,
        param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
        """Apply this policy to `model` and return `(quant_groups, fp32_groups, emb_ids, norm_ids)`."""
        from ..grouping import split_zipsr_param_groups

        prof = self.resolve_profile()
        pats = (
            self.exempt_cautious_patterns
            if self.exempt_cautious_patterns is not None
            else prof.cautious_exempt_tokens
        )
        return split_zipsr_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            promote_embeddings=self.promote_embeddings,
            promote_norms=self.promote_norms,
            promote_dtypes=self.promote_dtypes,
            emb_state_fp32=self.emb_state_fp32,
            emb_state_mode=self.emb_state_mode,
            exempt_cautious_patterns=pats,
            no_decay_1d=self.no_decay_1d,
            block_size=self.block_size,
            conv_fp32_max_numel=self.conv_fp32_max_numel,
            adaln_fp32_max_numel=self.adaln_fp32_max_numel,
            promote_ssm_conv_fp32=self.promote_ssm_conv_fp32,
            lr_rules=lr_rules,
            param_overrides=param_overrides,
            profile=prof,
        )


_SSM_CONTEXT_TOKENS: frozenset[str] = frozenset({"mamba", "ssm", "mixer", "deltanet", "gdn", "linear_attn"})  # fmt: skip
_MOE_ROUTER_CONTEXT_TOKENS: frozenset[str] = frozenset({"moe", "experts", "routed_experts", "block_sparse_moe", "sparse_moe", "feed_forward", "mlp"})  # fmt: skip
_SSM_TIER2_TOKENS: tuple[str, ...] = ("conv1d", "q_conv1d", "k_conv1d", "v_conv1d", "in_proj_a", "in_proj_b", "a_proj", "b_proj")  # fmt: skip


def is_ssm_fp32_param_name(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    """Match Tier-1 SSM/GDN/Mamba2 scalars (`a_log`, `dt_bias`, and context-scoped `.d`)."""
    if name_matches_segments(name, profile.ssm_fp32_tokens):
        return True
    segs = tuple(s for s in str(name).lower().split(".") if s)
    return bool(segs and segs[-1] == "d" and any(s in _SSM_CONTEXT_TOKENS for s in segs[:-1]))


def is_moe_router_param_name(name: str) -> bool:
    """Match Tier-1 MoE router params without catching dense MLP `gate_proj` weights."""
    segs = tuple(s for s in str(name).lower().split(".") if s)
    if "e_score_correction_bias" in segs:
        return True
    if len(segs) >= 2 and segs[-2] == "router" and segs[-1] in ("weight", "bias"):
        return True
    return bool(len(segs) >= 3 and segs[-2] == "gate" and segs[-1] in ("weight", "bias") and any(s in _MOE_ROUTER_CONTEXT_TOKENS for s in segs[:-2]))  # fmt: skip


def is_ssm_tier2_param_name(name: str) -> bool:
    """Match Tier-2 SSM conv1d / narrow gating projections (default FP32 state, opt-in FP32 weight)."""
    return name_matches_segments(name, _SSM_TIER2_TOKENS)


def name_matches_segments(name: str, patterns: Sequence[str]) -> bool:
    """Exact dot-separated segment slice matching (never raw substring on `'gate'`)."""
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    n_segs = len(segs)
    for pat in patterns:
        pat_segs = tuple(seg for seg in str(pat).strip().lower().split(".") if seg)
        m = len(pat_segs)
        if m and m <= n_segs:
            for i in range(n_segs - m + 1):
                if segs[i : i + m] == pat_segs:
                    return True
    return False


def is_conv_segment(seg: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    s = seg.lower()
    return s in profile.conv_name_tokens or s.endswith(profile.conv_suffixes)


def is_inside_repeating_block(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    return any(seg in profile.repeating_block_tokens for seg in str(name).lower().split("."))


def is_adaln_module(module: nn.Module, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    return type(module).__name__.startswith(profile.adaln_class_prefixes)


def is_1d_norm_module(module: nn.Module, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    cls_name = type(module).__name__
    if cls_name in profile.norm_class_names or "RMSNorm" in cls_name or "LayerNorm" in cls_name:
        return True
    return isinstance(
        module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    )


def is_embedding_module(
    module: nn.Module, name: str = "", profile: ArchProfile = _DEFAULT_PROFILE
) -> bool:
    if isinstance(module, nn.Embedding):
        return True
    return bool(name) and name_matches_segments(name, profile.embed_module_tokens)


def is_modality_fp32_param_name(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    if name_matches_segments(name, profile.modality_fp32_tokens):
        return True
    return not is_inside_repeating_block(name, profile) and name_matches_segments(
        name, profile.head_only_modality_fp32_tokens
    )


def is_norm_param_name(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    if name_matches_segments(name, profile.norm_name_tokens):
        return True
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    cand = segs[-2:] if len(segs) >= 2 else segs
    return any(seg.endswith(profile.norm_suffixes) for seg in cand)


def is_conv_param_name(
    name: str, param: torch.Tensor, profile: ArchProfile = _DEFAULT_PROFILE
) -> bool:
    segs = name.lower().split(".")
    if len(segs) >= 2 and segs[-1] in ("weight", "bias"):
        parent = segs[-2]
        if is_conv_segment(parent, profile):
            if parent in ("conv", "short_conv") and param.ndim == 2 and min(param.shape) > 8:
                return False
            return True
        if parent in profile.patch_embed_tokens:
            return True
        if (
            param.ndim >= 3
            and parent == "proj"
            and any(tok in segs for tok in profile.patch_embed_tokens)
        ):
            return True
    if param.ndim >= 3 and name_matches_segments(name, profile.conv_name_tokens):
        return True
    return bool(
        param.ndim == 2
        and min(param.shape) <= 8
        and len(segs) >= 2
        and segs[-1] == "weight"
        and segs[-2] not in ("in_proj", "out_proj")
        and any(is_conv_segment(seg, profile) for seg in segs[:-1])
    )


def is_moe_grouped_tensor(
    name: str,
    param: torch.Tensor,
    module: nn.Module | None = None,
    *,
    block_size: int = 128,
    profile: ArchProfile = _DEFAULT_PROFILE,
) -> bool:
    p_local = _unwrap_local(param)
    if p_local.ndim not in (3, 4) or math.prod(int(d) for d in p_local.shape[1:]) < int(block_size):
        return False
    if module is not None and (
        isinstance(module, CONV_MODULES)
        or isinstance(module, nn.Embedding)
        or is_1d_norm_module(module, profile)
    ):
        return False
    if name:
        segs = tuple(seg for seg in str(name).lower().split(".") if seg)
        if name_matches_segments(name, profile.non_moe_3d_reject_tokens) or any(
            is_conv_segment(seg, profile) for seg in segs
        ):
            return False
    if module is not None and type(module).__name__.endswith("Experts"):
        return True
    if not name:
        return False
    if name_matches_segments(name, profile.moe_grouped_name_tokens):
        return True
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    if any(seg.startswith(profile.moe_grouped_prefixes) for seg in segs):
        return True
    return any(seg in profile.moe_grouped_leaf_tokens for seg in segs[-2:])


def name_matches_exempt_cautious(
    name: str, patterns: Sequence[str], profile: ArchProfile = _DEFAULT_PROFILE
) -> bool:
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    if not segs:
        return False
    non_conv = [
        p.strip().lower() for p in patterns if p.strip().lower() not in ("conv", "short_conv")
    ]
    has_conv = any(p.strip().lower() in ("conv", "short_conv") for p in patterns)
    if non_conv and name_matches_segments(name, non_conv):
        return True
    return bool(
        has_conv
        and len(segs) >= 2
        and segs[-1] in ("weight", "bias")
        and is_conv_segment(segs[-2], profile)
    )


def collect_module_maps(
    model: nn.Module, profile: ArchProfile = _DEFAULT_PROFILE
) -> tuple[dict[int, nn.Module], set[int], set[int]]:
    param_module_map: dict[int, nn.Module] = {}
    conv_ids: set[int] = set()
    adaln_ids: set[int] = set()
    for _mod_name, module in model.named_modules():
        is_conv_mod = isinstance(module, CONV_MODULES)
        if is_adaln_module(module, profile):
            for p in module.parameters(recurse=True):
                adaln_ids.add(id(p))
        for p in module.parameters(recurse=False):
            pid = id(p)
            param_module_map.setdefault(pid, module)
            if is_conv_mod:
                conv_ids.add(pid)
    return param_module_map, conv_ids, adaln_ids


EMB_ROWV_BLOCK_C: int = 128

SUPPORTED_EMB_STATE_MODES: tuple[str, ...] = ("4bit", "fp32", "row_v_int8_m")
EMB_STATE_MODE_ALIASES: dict[str, str] = {
    "row_v_fp32_m_int8": "row_v_int8_m",
    "row_fp32_v_int8_m": "row_v_int8_m",
}
SUPPORTED_PRESETS: tuple[str, ...] = ("rlvr",)
RLVR_PRESET_DEFAULTS: dict[str, Any] = {
    "mode": "bf16_int8_kahan",
    "use_cautious": False,
    "emb_state_mode": "row_v_int8_m",
}


def normalize_emb_state_mode(
    emb_state_mode: str | None,
    *,
    emb_state_fp32: bool = False,
) -> tuple[str, bool]:
    """Validate and normalize `(emb_state_mode, emb_state_fp32)` -> `(canonical_mode, is_fp32)`."""
    if emb_state_mode is None:
        return ("fp32", True) if emb_state_fp32 else ("4bit", False)
    raw = str(emb_state_mode).strip().lower()
    canonical = EMB_STATE_MODE_ALIASES.get(raw, raw)
    if canonical not in SUPPORTED_EMB_STATE_MODES:
        raise ValueError(
            f"Unsupported emb_state_mode={emb_state_mode!r}; expected one of "
            f"{SUPPORTED_EMB_STATE_MODES} (or alias {tuple(EMB_STATE_MODE_ALIASES)})"
        )
    if emb_state_fp32 and canonical in ("4bit", "row_v_int8_m"):
        raise ValueError(
            f"Contradictory options: emb_state_fp32=True cannot be combined with "
            f"emb_state_mode={emb_state_mode!r}"
        )
    return canonical, (canonical == "fp32")


def resolve_preset(
    preset: str | None,
    *,
    mode: str | None,
    use_cautious: bool | None,
    emb_state_mode: str | None,
    default_mode: str = "bf16_sr_noeco",
    default_use_cautious: bool = True,
) -> tuple[str, bool, str | None]:
    """Resolve optional named `preset` (e.g. `'rlvr'`) while preserving explicit overrides."""
    if preset is None:
        return (
            default_mode if mode is None else mode,
            default_use_cautious if use_cautious is None else bool(use_cautious),
            emb_state_mode,
        )
    key = str(preset).strip().lower()
    if key != "rlvr":
        raise ValueError(f"Unsupported preset={preset!r}; expected one of {SUPPORTED_PRESETS}")
    return (
        RLVR_PRESET_DEFAULTS["mode"] if mode is None else mode,
        RLVR_PRESET_DEFAULTS["use_cautious"] if use_cautious is None else bool(use_cautious),
        RLVR_PRESET_DEFAULTS["emb_state_mode"] if emb_state_mode is None else emb_state_mode,
    )


__all__ = [
    "CONV_MODULES",
    "EMB_ROWV_BLOCK_C",
    "EMB_STATE_MODE_ALIASES",
    "RLVR_PRESET_DEFAULTS",
    "SUPPORTED_EMB_STATE_MODES",
    "SUPPORTED_PRESETS",
    "ArchProfile",
    "GroupingPolicy",
    "collect_module_maps",
    "get_arch_profile",
    "is_1d_norm_module",
    "is_adaln_module",
    "is_conv_param_name",
    "is_conv_segment",
    "is_embedding_module",
    "is_inside_repeating_block",
    "is_modality_fp32_param_name",
    "is_moe_grouped_tensor",
    "is_moe_router_param_name",
    "is_norm_param_name",
    "is_ssm_fp32_param_name",
    "is_ssm_tier2_param_name",
    "list_arch_profiles",
    "merge_arch_profiles",
    "name_matches_exempt_cautious",
    "name_matches_segments",
    "normalize_emb_state_mode",
    "register_arch_profile",
    "resolve_preset",
]
