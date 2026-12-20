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
"""LLaMA-Factory / HF `Trainer` mixin attaching `ZipSRAdamW` without modifying upstream core."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from zipsr_adamw.integrations import ZipSROptimizerFactory


class ZipSRTrainerMixin:
    """Mixin overriding `transformers.Trainer.create_optimizer(self)` cleanly (`P1-08`).

    Usage:
        class MyCustomTrainer(ZipSRTrainerMixin, CustomTrainer):
            zipsr_optimizer_overrides = {"mode": "bf16_sr_noeco", "emb_state_fp32": False}
    """

    zipsr_optimizer_overrides: dict[str, Any] = {}

    def create_optimizer(self) -> Any:
        if getattr(self, "optimizer", None) is None:
            factory = ZipSROptimizerFactory(
                mode="bf16_sr_noeco",
                use_cautious=True,
                cautious_2d_only=True,
                emb_state_fp32=False,
                use_l1_lut=True,
                **dict(self.zipsr_optimizer_overrides),
            )
            self.optimizer = factory(self.model, self.args)  # type: ignore[attr-defined]
        return self.optimizer  # type: ignore[attr-defined]


def build_llamafactory_zipsr_optimizer(
    model: nn.Module,
    training_args: Any,
    **overrides: Any,
) -> Any:
    """Explicit helper called inside a `Trainer.create_optimizer(self)` override."""
    factory = ZipSROptimizerFactory(
        mode=overrides.pop("mode", "bf16_sr_noeco"),
        use_cautious=overrides.pop("use_cautious", True),
        cautious_2d_only=overrides.pop("cautious_2d_only", True),
        emb_state_fp32=overrides.pop("emb_state_fp32", False),
        use_l1_lut=overrides.pop("use_l1_lut", True),
        **overrides,
    )
    return factory(model, training_args)
