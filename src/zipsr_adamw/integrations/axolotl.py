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
"""Apache-2.0 Axolotl plugin adapter (`ZipSRAxolotlPlugin`) with soft dynamic import."""

from __future__ import annotations

import types
from typing import Any

from ..distributed.cpu_offload import CPUOffloadZipSR
from .hf_trainer import ZipSROptimizerFactory, compute_chunked_ce_loss

try:
    from axolotl.integrations.base import (
        BasePlugin as _AxolotlBasePlugin,  # type: ignore[import-not-found]
    )
except ImportError:
    class _AxolotlBasePlugin:  # type: ignore[no-redef]
        """Minimal stand-in when optional `axolotl` package is not installed."""


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class ZipSRAxolotlPlugin(_AxolotlBasePlugin):
    """Axolotl `BasePlugin` registering `zipsr_adamw` / `zipsr_adamw_4bit` and optional chunked CE."""

    SUPPORTED_OPTIMIZERS = ("zipsr_adamw", "zipsr_adamw_4bit")

    def get_input_args(self) -> dict[str, Any]:
        """Return plugin config fields accepted inside Axolotl YAML."""
        return {
            "zipsr_use_cautious": True,
            "zipsr_weight_mode": "bf16_sr_noeco",
            "zipsr_state_format": "auto",
            "zipsr_chunked_ce": True,
            "zipsr_chunk_size": 2048,
            "zipsr_cpu_offload": False,
        }

    def create_optimizer(self, cfg: Any, trainer: Any) -> Any | None:
        """Instantiate `ZipSRAdamW` (or `CPUOffloadZipSR`) when configured in `cfg.optimizer`."""
        opt_name = str(_cfg_get(cfg, "optimizer", "") or "").lower()
        if opt_name not in self.SUPPORTED_OPTIMIZERS:
            return None
        extra_kwargs = dict(_cfg_get(cfg, "optimizer_kwargs", None) or {})
        factory = ZipSROptimizerFactory(
            mode=extra_kwargs.pop("mode", _cfg_get(cfg, "zipsr_weight_mode", "bf16_sr_noeco")),
            use_cautious=extra_kwargs.pop("use_cautious", _cfg_get(cfg, "zipsr_use_cautious", True)),
            cautious_2d_only=extra_kwargs.pop("cautious_2d_only", True),
            emb_state_fp32=extra_kwargs.pop("emb_state_fp32", False),
            state_format=extra_kwargs.pop("state_format", _cfg_get(cfg, "zipsr_state_format", "auto")),
            **extra_kwargs,
        )
        opt: Any = factory(trainer.model, getattr(trainer, "args", cfg))
        if bool(_cfg_get(cfg, "zipsr_cpu_offload", False)):
            opt = CPUOffloadZipSR(opt)
        trainer.optimizer = opt
        return opt

    def post_trainer_create(self, cfg: Any, trainer: Any) -> None:
        """Bind `compute_chunked_ce_loss` onto `trainer.compute_loss` when `zipsr_chunked_ce=True`."""
        if not bool(_cfg_get(cfg, "zipsr_chunked_ce", False)):
            return
        chunk_size = int(_cfg_get(cfg, "zipsr_chunk_size", 2048))
        orig_compute_loss = trainer.compute_loss

        def _zipsr_compute_loss(
            _self: Any,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            if not return_outputs and "labels" in inputs:
                loss = compute_chunked_ce_loss(
                    model,
                    inputs,
                    chunk_size=chunk_size,
                    num_items_in_batch=num_items_in_batch,
                )
                if loss is not None:
                    return loss
            return orig_compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        trainer.compute_loss = types.MethodType(_zipsr_compute_loss, trainer)


__all__ = ["ZipSRAxolotlPlugin"]
