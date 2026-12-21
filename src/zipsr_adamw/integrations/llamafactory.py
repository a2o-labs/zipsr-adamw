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
"""Apache-2.0 LLaMA-Factory integration promoting `ZipSRTrainerMixin`, VLM multi-LR & v1 plugin."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from typing import Any

import torch.nn as nn

from ..core.builder import unfreeze_module_for_zipsr
from .hf_trainer import ZipSROptimizerFactory, ZipSRTrainerMixin

_VISION_TOWER_PREFIXES: tuple[str, ...] = ("visual", "vision_tower", "vision_model")
_MM_PROJECTOR_PREFIXES: tuple[str, ...] = (
    "mm_projector",
    "multi_modal_projector",
    "merger",
    "aligner",
    "deepstack_merger_list",
)


def build_llamafactory_zipsr_optimizer(
    model: nn.Module,
    training_args: Any,
    *,
    vision_tower_lr: float | None = None,
    mm_projector_lr: float | None = None,
    dynamic_resolution: bool = True,
    **overrides: Any,
) -> Any:
    """Explicit helper called inside a `Trainer.create_optimizer(self)` override.

    Auto-builds differential VLM `lr_rules` when `vision_tower_lr` or `mm_projector_lr` is
    specified, and keeps `capturable=False` safe default under `dynamic_resolution=True`
    (Qwen2.5-VL / Qwen3-VL / InternVL variable image token shapes).
    """
    rules: dict[str, dict[str, Any]] = {}
    if vision_tower_lr is not None:
        for pfx in _VISION_TOWER_PREFIXES:
            rules[pfx] = {"lr": float(vision_tower_lr)}
    if mm_projector_lr is not None:
        for pfx in _MM_PROJECTOR_PREFIXES:
            rules[pfx] = {"lr": float(mm_projector_lr)}
    caller_rules = overrides.pop("lr_rules", None)
    if isinstance(caller_rules, dict):
        merged_rules: Any = {**rules, **caller_rules}
    elif caller_rules is not None:
        merged_rules = list(caller_rules)
    else:
        merged_rules = rules or None

    if dynamic_resolution:
        overrides.setdefault("capturable", False)

    factory = ZipSROptimizerFactory(
        mode=overrides.pop("mode", "bf16_sr_noeco"),
        use_cautious=overrides.pop("use_cautious", True),
        cautious_2d_only=overrides.pop("cautious_2d_only", True),
        emb_state_fp32=overrides.pop("emb_state_fp32", False),
        use_l1_lut=overrides.pop("use_l1_lut", True),
        lr_rules=merged_rules,
        **overrides,
    )
    opt = factory(model, training_args)
    try:
        opt._zipsr_dynamic_resolution = bool(dynamic_resolution)
    except Exception:
        pass
    return opt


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
    """Lazily register ZipSR in LLaMA-Factory v1 `OptimizerPlugin` registry (zero eager import)."""
    plugin_mod = importlib.import_module(
        "llamafactory.v1.plugins.trainer_plugins.optimizers.optimizer"
    )
    plugin_cls = plugin_mod.OptimizerPlugin

    @plugin_cls(name).register()
    def _build_zipsr_v1(model: nn.Module, training_args: Any, **kwargs: Any) -> Any:
        return build_llamafactory_zipsr_optimizer(model, training_args, **kwargs)

    return _build_zipsr_v1


def patch_llamafactory_custom_trainer(
    trainer_cls: type[Any],
    *,
    use_chunked_ce: bool = True,
    chunk_size: int = 2048,
    **zipsr_kwargs: Any,
) -> type[Any]:
    """Return a subclass of LLaMA-Factory's `CustomSeq2SeqTrainer` with ZipSR + chunked CE.

    Works identically for LoRA/QLoRA (`requires_grad=True` params are filtered cleanly by
    `build_zipsr_adamw`) and full-parameter SFT (`Emb32`/`LN32` + 4-bit states + chunked CE).
    """

    class _ZipSRCustomSeq2SeqTrainer(ZipSRTrainerMixin, trainer_cls):  # type: ignore[valid-type, misc]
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
