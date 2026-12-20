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
"""Apache-2.0 LLaMA-Factory integration promoting `ZipSRTrainerMixin` + chunked CE."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from .hf_trainer import ZipSROptimizerFactory, ZipSRTrainerMixin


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
]
