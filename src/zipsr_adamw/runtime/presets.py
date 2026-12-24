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
"""Turnkey cross-domain presets for VLA, Diffusion/Flow, World Models, VLM, and RLVR."""

from __future__ import annotations

import copy
from typing import Any

import torch.nn as nn

from ..core.grouping_policy import normalize_emb_state_mode
from ..ema import HostPolyakEMA
from .builder import ZipSRBundle, build_zipsr_adamw
from .target_ema import attach_target_encoder_ema_epilogue

VLA_CONTINUOUS_TOKENS: tuple[str, ...] = (
    "action_head",
    "action_in_proj",
    "action_out_proj",
    "state_proj",
    "time_mlp_in",
    "time_mlp_out",
    "action_time_mlp_in",
    "action_time_mlp_out",
    "unet",
    "diffusion",
    "conv1d",
)

PRESET_ALIASES: dict[str, str] = {
    "rlvr": "llm_rlvr",
    "low_forget": "sft_low_forget",
    "agent_posttrain": "moe_agent_posttrain",
}

PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "vla_finetune": {
        "mode": "bf16_int8_kahan",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "continuous_tokens": VLA_CONTINUOUS_TOKENS,
        "enable_ema_default": True,
        "ema_config": {
            "mode": "ema",
            "decay": 0.995,
            "decay_schedule": "diffusers_power",
            "power": 0.75,
            "update_every": 1,
        },
        "target_ema_config": None,
        "lr_rules": {
            "vision_tower": {"lr_scale": 0.1},
            "vlm": {"lr_scale": 0.1},
            "language_model": {"lr_scale": 0.1},
        },
    },
    "diffusion_flow": {
        "mode": "bf16_int8_kahan",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "continuous_tokens": VLA_CONTINUOUS_TOKENS,
        "enable_ema_default": True,
        "ema_config": {
            "mode": "edm2_power",
            "sigma_rel": 0.10,
            "update_every": 10,
        },
        "target_ema_config": None,
        "lr_rules": None,
    },
    "looped_tied": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "conv_fp32_max_numel": 65536,
        "continuous_tokens": VLA_CONTINUOUS_TOKENS,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "lr_rules": None,
    },
    "world_model_jepa": {
        "mode": "bf16_sr_noeco",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": {
            "tau": 0.996,
            "target_mode": "bf16_sr",
        },
        "lr_rules": {
            "predictor": {"lr_scale": 1.0},
        },
    },
    "vlm_multistage": {
        "mode": "bf16_sr_noeco",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": {
            "mode": "ema",
            "decay": 0.999,
            "update_every": 10,
        },
        "target_ema_config": None,
        "lr_rules": {
            "vision_tower": {"lr_scale": 0.1},
            "visual": {"lr_scale": 0.1},
            "mm_projector": {"lr_scale": 1.0},
            "multi_modal_projector": {"lr_scale": 1.0},
            "aligner": {"lr_scale": 1.0},
        },
    },
    # Verified v0.2.2 Gemma-4-E2B 7-arm RLVR champion defaults.
    "llm_rlvr": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "lr_rules": None,
    },
    # Low-forgetting SFT preset: decoupled W_0 anchor pull instead of decay-to-zero.
    "sft_low_forget": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "weight_decay": 0.0,
        "lr": 1e-5,
        "conv_fp32_max_numel": 65536,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "enable_anchor_default": False,
        "anchor_config": {
            "anchor_decay": 0.01,
            "pull_every": 16,
            "storage_dtype": "bf16",
            "anchor_2d_only": True,
        },
        "lr_rules": None,
    },
    # Vals RSI Index Task-04 / Qwen3.6-35B-A3B anti-forgetting MoE post-training recipe:
    # bf16_int8_kahan + row_v_int8_m (248K vocab) + 3D/4D MoE lazy cold-expert skip +
    # NF4-block128 HostAnchorW0 (0.53 B/p host RAM, skip_cold_experts=True).
    "moe_agent_posttrain": {
        "mode": "bf16_int8_kahan",
        "use_cautious": False,
        "cautious_2d_only": True,
        "emb_state_mode": "row_v_int8_m",
        "weight_decay": 0.0,
        "lr": 1e-5,
        "conv_fp32_max_numel": 65536,
        "expert_chunked_3d": True,
        "lazy_expert_step": True,
        "enable_ema_default": False,
        "ema_config": None,
        "target_ema_config": None,
        "enable_anchor_default": True,
        "anchor_config": {
            "anchor_decay": 0.01,
            "pull_every": 16,
            "storage_dtype": "nf4_block128",
            "anchor_2d_only": True,
            "skip_cold_experts": True,
        },
        "lr_rules": None,
    },
}


def resolve_domain_preset(preset: str) -> str:
    key = str(preset).strip().lower()
    canon = PRESET_ALIASES.get(key, key)
    if canon not in PRESET_CONFIGS:
        raise ValueError(
            f"Unsupported preset={preset!r}; expected one of {tuple(PRESET_CONFIGS)} "
            f"(or alias {tuple(PRESET_ALIASES)})."
        )
    return canon


def build_zipsr_preset(
    model: nn.Module,
    preset: str,
    *,
    target_encoder: nn.Module | None = None,
    enable_ema: bool | None = None,
    ema_kwargs: dict[str, Any] | None = None,
    target_ema_kwargs: dict[str, Any] | None = None,
    enable_anchor: bool | None = None,
    anchor_kwargs: dict[str, Any] | None = None,
    **overrides: Any,
) -> ZipSRBundle:
    """Build a domain-configured `ZipSRBundle` with optional `HostPolyakEMA`, Target-EMA, or `HostAnchorW0`.

    All embedding state modes implemented in `v0.2.2` (`'4bit'`, `'fp32'`, `'row_v_int8_m'`,
    and aliases `'row_v_fp32_m_int8'`, `'row_fp32_v_int8_m'`) are accepted directly.
    """
    canon = resolve_domain_preset(preset)
    cfg = copy.deepcopy(PRESET_CONFIGS[canon])
    ema_cfg_base = cfg.pop("ema_config")
    target_ema_cfg_base = cfg.pop("target_ema_config")
    enable_ema_default = bool(cfg.pop("enable_ema_default"))
    anchor_cfg_base = cfg.pop("anchor_config", None)
    enable_anchor_default = bool(cfg.pop("enable_anchor_default", False))
    cfg.pop("continuous_tokens", None)

    build_kwargs: dict[str, Any] = {
        "mode": cfg["mode"],
        "use_cautious": cfg["use_cautious"],
        "cautious_2d_only": cfg["cautious_2d_only"],
        "emb_state_mode": cfg["emb_state_mode"],
        "conv_fp32_max_numel": cfg["conv_fp32_max_numel"],
        "lr_rules": cfg["lr_rules"],
    }
    if "weight_decay" in cfg:
        build_kwargs["weight_decay"] = cfg["weight_decay"]
    if "lr" in cfg:
        build_kwargs["lr"] = cfg["lr"]
    if "expert_chunked_3d" in cfg:
        build_kwargs["expert_chunked_3d"] = cfg["expert_chunked_3d"]
    if "lazy_expert_step" in cfg:
        build_kwargs["lazy_expert_step"] = cfg["lazy_expert_step"]
    build_kwargs.update(overrides)
    emb_fp32_flag = bool(build_kwargs.get("emb_state_fp32", False))
    norm_emb_mode, _ = normalize_emb_state_mode(
        build_kwargs.get("emb_state_mode"), emb_state_fp32=emb_fp32_flag
    )
    build_kwargs["emb_state_mode"] = norm_emb_mode

    want_anchor = (
        enable_anchor
        if enable_anchor is not None
        else (enable_anchor_default or (anchor_kwargs is not None))
    )
    if want_anchor and bool(build_kwargs.get("step_in_backward", False)):
        raise ValueError(
            f"Preset {canon!r} cannot combine HostAnchorW0 with step_in_backward=True; "
            "step-in-backward skips optimizer step_post_hooks so HostAnchorW0 would never fire. "
            "Pass enable_anchor=False or step_in_backward=False."
        )

    from .kernels import triton_emb_rowv as _emb_rowv_ops  # noqa: F401

    bundle = build_zipsr_adamw(model, **build_kwargs)

    want_ema = (
        enable_ema if enable_ema is not None else (enable_ema_default or (ema_kwargs is not None))
    )
    ema_obj: HostPolyakEMA | None = None
    if want_ema and (ema_cfg_base is not None or ema_kwargs is not None):
        merged_ema = dict(ema_cfg_base or {})
        if ema_kwargs:
            merged_ema.update(ema_kwargs)
        ema_obj = HostPolyakEMA(model, **merged_ema)

    tgt_handle = None
    if target_encoder is not None:
        merged_tgt = dict(target_ema_cfg_base or {"tau": 0.996, "target_mode": "bf16_sr"})
        if target_ema_kwargs:
            merged_tgt.update(target_ema_kwargs)
        tgt_handle = attach_target_encoder_ema_epilogue(
            model, target_encoder, bundle.optimizer, **merged_tgt
        )

    anchor_obj = None
    if want_anchor:
        from ..anchor import HostAnchorW0

        merged_anchor = dict(
            anchor_cfg_base
            or {
                "anchor_decay": 0.01,
                "pull_every": 16,
                "storage_dtype": "bf16",
                "anchor_2d_only": True,
            }
        )
        if anchor_kwargs:
            merged_anchor.update(anchor_kwargs)
        anchor_obj = HostAnchorW0(model, **merged_anchor)
        anchor_obj.attach(bundle.optimizer)

    bundle.ema = ema_obj
    bundle.target_ema_handle = tgt_handle
    bundle.anchor = anchor_obj
    return bundle


__all__ = [
    "PRESET_ALIASES",
    "PRESET_CONFIGS",
    "VLA_CONTINUOUS_TOKENS",
    "build_zipsr_preset",
    "resolve_domain_preset",
]
