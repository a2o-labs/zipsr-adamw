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
"""Apache-2.0 LlamaFactory integration promoting `ZipSRTrainerMixin`, VLM multi-LR & v1 plugin."""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from types import SimpleNamespace
from typing import Any

import torch.nn as nn

from ..runtime.builder import unfreeze_module_for_zipsr
from .hf_trainer import ZipSROptimizerFactory, ZipSRTrainerMixin

_VISION_TOWER_PREFIXES: tuple[str, ...] = ("visual", "vision_tower", "vision_model")
_MM_PROJECTOR_PREFIXES: tuple[str, ...] = (
    "mm_projector",
    "multi_modal_projector",
    "merger",
    "aligner",
    "deepstack_merger_list",
)

_PLUGIN_CFG_RESERVED_KEYS: frozenset[str] = frozenset(
    {
        "lr",
        "learning_rate",
        "weight_decay",
        "betas",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "eps",
        "gradient_accumulation_steps",
        "vision_tower_lr",
        "mm_projector_lr",
        "dynamic_resolution",
        "mode",
        "optimizer",
        "optim",
        "optim_type",
        "name",
        "type",
    }
)


def _adapt_training_args_or_plugin_config(
    config: Any,
    *,
    vision_tower_lr: float | None,
    mm_projector_lr: float | None,
    dynamic_resolution: bool | None,
    overrides: dict[str, Any],
) -> tuple[Any, float | None, float | None, bool]:
    """Normalize LlamaFactory v1 dict-like `PluginConfig` or HF `TrainingArguments`."""
    if not isinstance(config, Mapping):
        eff_dyn = True if dynamic_resolution is None else bool(dynamic_resolution)
        return config, vision_tower_lr, mm_projector_lr, eff_dyn

    lr_val = config.get("lr", config.get("learning_rate", 1e-3))
    wd_val = config.get("weight_decay", 0.01)
    betas_raw = config.get("betas")
    if betas_raw is not None:
        beta1_val, beta2_val = float(betas_raw[0]), float(betas_raw[1])
    else:
        beta1_val = float(config.get("adam_beta1", 0.9))
        beta2_val = float(config.get("adam_beta2", 0.999))
    eps_val = config.get("adam_epsilon", config.get("eps", 1e-8))
    ga_val = config.get("gradient_accumulation_steps", 1)

    eff_vt_lr = (
        vision_tower_lr if vision_tower_lr is not None else config.get("vision_tower_lr", None)
    )
    eff_mm_lr = (
        mm_projector_lr if mm_projector_lr is not None else config.get("mm_projector_lr", None)
    )
    if dynamic_resolution is None:
        raw_dyn = config.get("dynamic_resolution", True)
        eff_dyn = True if raw_dyn is None else bool(raw_dyn)
    else:
        eff_dyn = bool(dynamic_resolution)

    if "mode" in config and "mode" not in overrides:
        overrides["mode"] = config["mode"]
    for key, val in config.items():
        if key not in _PLUGIN_CFG_RESERVED_KEYS:
            overrides.setdefault(key, val)

    adapted = SimpleNamespace(
        learning_rate=float(lr_val),
        weight_decay=float(wd_val),
        adam_beta1=beta1_val,
        adam_beta2=beta2_val,
        adam_epsilon=float(eps_val),
        gradient_accumulation_steps=int(ga_val),
    )
    return adapted, eff_vt_lr, eff_mm_lr, eff_dyn


def build_llamafactory_zipsr_optimizer(
    model: nn.Module,
    training_args: Any,
    *,
    vision_tower_lr: float | None = None,
    mm_projector_lr: float | None = None,
    dynamic_resolution: bool = True,
    **overrides: Any,
) -> Any:
    """Build a ZipSR optimizer from HF `TrainingArguments` or v1 dict-like `PluginConfig`.

    Auto-builds differential VLM `lr_rules` when `vision_tower_lr` or `mm_projector_lr` is
    specified, and keeps `capturable=False` safe default under `dynamic_resolution=True`
    (Qwen2.5-VL / Qwen3-VL / InternVL variable image token shapes).
    """
    eff_overrides = dict(overrides)
    dyn_arg: bool | None = None if isinstance(training_args, Mapping) else dynamic_resolution
    if isinstance(training_args, Mapping) and dynamic_resolution is not True:
        dyn_arg = dynamic_resolution
    adapted_args, eff_vt_lr, eff_mm_lr, eff_dyn = _adapt_training_args_or_plugin_config(
        training_args,
        vision_tower_lr=vision_tower_lr,
        mm_projector_lr=mm_projector_lr,
        dynamic_resolution=dyn_arg,
        overrides=eff_overrides,
    )

    rules: dict[str, dict[str, Any]] = {}
    if eff_vt_lr is not None:
        for pfx in _VISION_TOWER_PREFIXES:
            rules[pfx] = {"lr": float(eff_vt_lr)}
    if eff_mm_lr is not None:
        for pfx in _MM_PROJECTOR_PREFIXES:
            rules[pfx] = {"lr": float(eff_mm_lr)}
    caller_rules = eff_overrides.pop("lr_rules", None)
    if isinstance(caller_rules, dict):
        merged_rules: Any = {**rules, **caller_rules}
    elif caller_rules is not None:
        merged_rules = list(caller_rules)
    else:
        merged_rules = rules or None

    if eff_dyn:
        eff_overrides.setdefault("capturable", False)

    factory = ZipSROptimizerFactory(
        mode=eff_overrides.pop("mode", "bf16_sr_noeco"),
        use_cautious=eff_overrides.pop("use_cautious", True),
        cautious_2d_only=eff_overrides.pop("cautious_2d_only", True),
        emb_state_fp32=eff_overrides.pop("emb_state_fp32", False),
        use_l1_lut=eff_overrides.pop("use_l1_lut", True),
        lr_rules=merged_rules,
        **eff_overrides,
    )
    return factory(model, adapted_args)


def unfreeze_llamafactory_stage(
    model: nn.Module,
    module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: Any,
    *,
    lr: float | None = None,
    lr_rules: Any = None,
    cast_2d_to_bf16: bool = True,
    ema: Any | None = None,
    controller: Any | None = None,
) -> list[dict[str, Any]]:
    """Unfreeze Stage-2 VLM modules into an existing ZipSR optimizer (wraps `unfreeze_module_for_zipsr`)."""
    return unfreeze_module_for_zipsr(
        model,
        module_or_prefix,
        optimizer,
        lr=lr,
        lr_rules=lr_rules,
        cast_2d_to_bf16=cast_2d_to_bf16,
        ema=ema,
        controller=controller,
    )


def register_llamafactory_v1_plugin(name: str = "zipsr") -> Any:
    """Lazily register ZipSR in LlamaFactory v1 `OptimizerPlugin` registry (zero eager import)."""
    plugin_mod = importlib.import_module(
        "llamafactory.v1.plugins.trainer_plugins.optimizers.optimizer"
    )
    plugin_cls = plugin_mod.OptimizerPlugin

    @plugin_cls(name).register()
    def _build_zipsr_v1(model: nn.Module, optim_config: Any, **kwargs: Any) -> Any:
        return build_llamafactory_zipsr_optimizer(model, optim_config, **kwargs)

    return _build_zipsr_v1


def patch_llamafactory_custom_trainer(
    trainer_cls: type[Any],
    *,
    use_chunked_ce: bool = True,
    chunk_size: int = 2048,
    **zipsr_kwargs: Any,
) -> type[Any]:
    """Return a subclass of LlamaFactory's `CustomSeq2SeqTrainer` with ZipSR + chunked CE.

    Works identically for LoRA/QLoRA (`requires_grad=True` params are filtered cleanly by
    `build_zipsr_adamw`) and full-parameter SFT (`Emb32`/`LN32` + 4-bit states + chunked CE).
    """

    class _ZipSRCustomSeq2SeqTrainer(ZipSRTrainerMixin, trainer_cls):
        zipsr_optimizer_overrides = dict(zipsr_kwargs)
        zipsr_chunked_ce = bool(use_chunked_ce)
        zipsr_chunked_ce_chunk_size = int(chunk_size)

    _ZipSRCustomSeq2SeqTrainer.__name__ = f"ZipSR{trainer_cls.__name__}"
    _ZipSRCustomSeq2SeqTrainer.__qualname__ = _ZipSRCustomSeq2SeqTrainer.__name__
    return _ZipSRCustomSeq2SeqTrainer


__all__ = [
    "ZipSRTrainerMixin",
    "build_llamafactory_zipsr_optimizer",
    "patch_llamafactory_custom_trainer",
    "register_llamafactory_v1_plugin",
    "unfreeze_llamafactory_stage",
]
