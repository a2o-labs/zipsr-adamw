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
"""Zero-dep `ms-swift` multimodal optimizer callback and lazy registry helper."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from typing import Any

import torch.nn as nn

from ..runtime.builder import build_zipsr_adamw


def _as_prefixes(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items: Iterable[str] = [raw]
    elif isinstance(raw, Iterable):
        items = raw
    else:
        return []
    out: list[str] = []
    for item in items:
        s = str(item).strip().rstrip(".")
        if not s:
            continue
        out.append(s)
        if not s.startswith("base_model.model."):
            out.append(f"base_model.model.{s}")
    return out


class ZipSRMultimodalOptimizerCallback:
    """Duck-types `swift.optimizers.base.OptimizerCallback` with full ZipSR safety tags.

    Reads `model.model_meta.model_arch` (`vision_tower`, `aligner`, incl. PEFT
    `base_model.model.` prefixes) and translates `args.vit_lr` / `args.aligner_lr` /
    `args.learning_rate` into declarative `lr_rules` passed to `build_zipsr_adamw`.
    """

    def __init__(self, args: Any, trainer: Any | None = None, **zipsr_overrides: Any) -> None:
        self.args = args
        self.trainer = trainer
        self.zipsr_overrides = dict(zipsr_overrides)

    def _build_lr_rules(self, model: nn.Module) -> dict[str, dict[str, Any]]:
        vit_lr = getattr(self.args, "vit_lr", None)
        aligner_lr = getattr(self.args, "aligner_lr", None)
        model_meta = getattr(model, "model_meta", None)
        model_arch = getattr(model_meta, "model_arch", None)
        vit_names = _as_prefixes(getattr(model_arch, "vision_tower", None))
        aligner_names = _as_prefixes(getattr(model_arch, "aligner", None))

        rules: dict[str, dict[str, Any]] = {}
        if vit_lr is not None:
            for pfx in vit_names or ["vision_tower", "visual", "base_model.model.vision_tower"]:
                key = pfx if pfx.endswith(".") else f"{pfx}."
                rules[key] = {"lr": float(vit_lr)}
        if aligner_lr is not None:
            for pfx in aligner_names or [
                "mm_projector",
                "multi_modal_projector",
                "aligner",
                "base_model.model.mm_projector",
            ]:
                key = pfx if pfx.endswith(".") else f"{pfx}."
                rules[key] = {"lr": float(aligner_lr)}
        return rules

    def create_optimizer(self, model: nn.Module | None = None) -> Any:
        target = model
        if target is None and self.trainer is not None:
            target = getattr(self.trainer, "model", None)
        if target is None:
            raise ValueError(
                "ZipSRMultimodalOptimizerCallback.create_optimizer() requires a model."
            )
        base_lr = float(getattr(self.args, "learning_rate", 2e-5))
        wd = float(getattr(self.args, "weight_decay", 0.01))
        b1 = float(getattr(self.args, "adam_beta1", 0.9))
        b2 = float(getattr(self.args, "adam_beta2", 0.999))
        eps = float(getattr(self.args, "adam_epsilon", 1e-8))
        rules = self._build_lr_rules(target)
        cfg = dict(self.zipsr_overrides)
        caller_rules = cfg.pop("lr_rules", None)
        if isinstance(caller_rules, dict):
            rules.update(caller_rules)
            final_rules: Any = rules
        elif caller_rules is not None:
            final_rules = list(caller_rules)
        else:
            final_rules = rules or None

        bundle = build_zipsr_adamw(
            target,
            lr=base_lr,
            weight_decay=wd,
            betas=(b1, b2),
            eps=eps,
            mode=cfg.pop("mode", "bf16_sr_noeco"),
            use_cautious=cfg.pop("use_cautious", True),
            cautious_2d_only=cfg.pop("cautious_2d_only", True),
            lr_rules=final_rules,
            create_step_controller=False,
            **cfg,
        )
        return bundle.optimizer


def register_ms_swift_optimizer(name: str = "zipsr") -> type[ZipSRMultimodalOptimizerCallback]:
    """Lazily register `ZipSRMultimodalOptimizerCallback` into `ms-swift` (idempotent)."""
    mapping_mod = importlib.import_module("swift.optimizers.mapping")
    opt_map = mapping_mod.optimizers_map
    opt_map[name] = ZipSRMultimodalOptimizerCallback
    return ZipSRMultimodalOptimizerCallback


__all__ = [
    "ZipSRMultimodalOptimizerCallback",
    "register_ms_swift_optimizer",
]
