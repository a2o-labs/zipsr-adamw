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
from typing import Any, Literal

from ..distributed.cpu_offload import CPUOffloadZipSR
from ..distributed.expert_pager import ExpertPagedZipSR
from .hf_trainer import ZipSROptimizerFactory, compute_chunked_ce_loss


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _has_explicit_zipsr_config(cfg: Any) -> bool:
    if bool(_cfg_get(cfg, "zipsr_enabled", False)):
        return True
    keys = (
        cfg.keys()
        if isinstance(cfg, dict)
        else vars(cfg).keys()
        if hasattr(cfg, "__dict__")
        else ()
    )
    return any(str(k).startswith("zipsr_") for k in keys)


def get_axolotl_base_plugin_cls() -> type[Any]:
    """Lazily import `axolotl.integrations.base.BasePlugin` without eager top-level coupling."""
    try:
        from axolotl.integrations.base import (
            BasePlugin as _AxolotlBasePlugin,  # type: ignore[import-not-found]
        )

        return _AxolotlBasePlugin
    except ImportError:
        return object


class ZipSRAxolotlPlugin:
    """Axolotl plugin registering `zipsr_adamw` / `zipsr_adamw_4bit` (plus `adamw_torch` + `zipsr_*`)."""

    SUPPORTED_OPTIMIZERS = ("zipsr_adamw", "zipsr_adamw_4bit")

    def get_input_args(self) -> dict[str, Any]:
        """Return plugin config fields accepted inside Axolotl YAML."""
        return {
            "zipsr_enabled": False,
            "zipsr_use_cautious": True,
            "zipsr_weight_mode": "bf16_sr_noeco",
            "zipsr_state_format": "auto",
            "zipsr_chunked_ce": True,
            "zipsr_chunk_size": 2048,
            "zipsr_cpu_offload": False,
            "zipsr_expert_chunked_3d": False,
            "zipsr_expert_paged": None,
            "zipsr_page_mode": "states_only",
            "zipsr_hot_cache_experts": 0,
            "zipsr_lazy_expert_step": True,
        }

    def create_optimizer(self, cfg: Any, trainer: Any) -> Any | None:
        """Instantiate `ZipSRAdamW` (or `CPUOffloadZipSR` / `ExpertPagedZipSR`).

        Activates on `optimizer: zipsr_adamw` / `zipsr_adamw_4bit`, OR on unpatched Axolotl
        when `optimizer: adamw_torch` is paired with `zipsr_enabled: true` or any `zipsr_*` key.
        """
        opt_name = str(_cfg_get(cfg, "optimizer", "") or "").lower()
        if opt_name not in self.SUPPORTED_OPTIMIZERS and not (
            opt_name == "adamw_torch" and _has_explicit_zipsr_config(cfg)
        ):
            return None
        extra_kwargs = dict(_cfg_get(cfg, "optimizer_kwargs", None) or {})
        factory = ZipSROptimizerFactory(
            mode=extra_kwargs.pop("mode", _cfg_get(cfg, "zipsr_weight_mode", "bf16_sr_noeco")),
            use_cautious=extra_kwargs.pop(
                "use_cautious", _cfg_get(cfg, "zipsr_use_cautious", True)
            ),
            cautious_2d_only=extra_kwargs.pop("cautious_2d_only", True),
            emb_state_fp32=extra_kwargs.pop("emb_state_fp32", False),
            state_format=extra_kwargs.pop(
                "state_format", _cfg_get(cfg, "zipsr_state_format", "auto")
            ),
            expert_chunked_3d=extra_kwargs.pop(
                "expert_chunked_3d", _cfg_get(cfg, "zipsr_expert_chunked_3d", False)
            ),
            lazy_expert_step=extra_kwargs.pop(
                "lazy_expert_step", _cfg_get(cfg, "zipsr_lazy_expert_step", True)
            ),
            **extra_kwargs,
        )
        opt: Any = factory(trainer.model, getattr(trainer, "args", cfg))
        if bool(_cfg_get(cfg, "zipsr_cpu_offload", False)):
            ep_cfg = _cfg_get(cfg, "zipsr_expert_paged", None)
            use_paged = bool(ep_cfg) if ep_cfg is not None else bool(opt.expert_chunked_3d)
            if use_paged:
                page_mode_raw = str(_cfg_get(cfg, "zipsr_page_mode", "states_only"))
                if page_mode_raw == "weights_and_states":
                    page_mode_val: Literal["states_only", "weights_and_states"] = (
                        "weights_and_states"
                    )
                elif page_mode_raw == "states_only":
                    page_mode_val = "states_only"
                else:
                    raise ValueError(f"Unsupported zipsr_page_mode: {page_mode_raw!r}")
                opt = ExpertPagedZipSR(
                    opt,
                    model=trainer.model,
                    page_mode=page_mode_val,
                    hot_cache_experts=int(_cfg_get(cfg, "zipsr_hot_cache_experts", 0)),
                )
            else:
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
