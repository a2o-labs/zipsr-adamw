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
"""Apache-2.0 TRL (`SFTTrainer` / `GRPOTrainer`) drop-in subclasses for `ZipSRAdamW`.

`trl` is imported lazily so `zipsr-adamw` remains importable with `torch>=2.4` only.
Use `make_zipsr_sft_trainer_cls(base_cls)` or `make_zipsr_grpo_trainer_cls(base_cls)` to
bind against a custom subclass or test stub, or import `ZipSRSFTTrainer` / `ZipSRGRPOTrainer`
directly when `trl` is installed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from ..distributed.cpu_offload import CPUOffloadZipSR
from ..distributed.expert_pager import ExpertPagedZipSR
from ..losses.chunked_ce import chunked_per_token_logps_and_entropy
from ..optim import build_zipsr_adamw
from .hf_trainer import compute_chunked_ce_loss, resolve_base_and_lm_head


@dataclass
class ZipSRTRLConfig:
    """Optimizer and chunked-loss knobs forwarded to TRL trainer subclasses."""

    mode: str | None = None
    use_cautious: bool | None = None
    cautious_2d_only: bool = True
    emb_state_fp32: bool = False
    emb_state_mode: str | None = None
    preset: str | None = None
    state_format: str = "auto"
    use_chunked_ce: bool = True
    chunk_size: int = 2048
    cpu_offload: bool = False
    expert_paged: bool | None = None
    page_mode: Literal["states_only", "weights_and_states"] = "states_only"
    hot_cache_experts: int = 0
    zipsr_kwargs: dict[str, Any] = field(default_factory=dict)


def _create_zipsr_optimizer_for_trainer(trainer: Any, cfg: ZipSRTRLConfig) -> Any:
    if getattr(trainer, "optimizer", None) is None:
        args = getattr(trainer, "args", None)
        lr = float(getattr(args, "learning_rate", 2e-5))
        weight_decay = float(getattr(args, "weight_decay", 0.01))
        beta1 = float(getattr(args, "adam_beta1", 0.9))
        beta2 = float(getattr(args, "adam_beta2", 0.999))
        eps = float(getattr(args, "adam_epsilon", 1e-8))
        grad_accum = int(getattr(args, "gradient_accumulation_steps", 1))
        bundle = build_zipsr_adamw(
            trainer.model,
            lr=lr,
            weight_decay=weight_decay,
            betas=(beta1, beta2),
            eps=eps,
            mode=cfg.mode,
            use_cautious=cfg.use_cautious,
            cautious_2d_only=cfg.cautious_2d_only,
            emb_state_fp32=cfg.emb_state_fp32,
            emb_state_mode=cfg.emb_state_mode,
            preset=cfg.preset,
            state_format=cfg.state_format,
            grad_accum=grad_accum,
            create_step_controller=False,
            **dict(cfg.zipsr_kwargs),
        )
        opt: Any = bundle.optimizer
        if cfg.cpu_offload:
            use_paged = (
                bool(cfg.expert_paged)
                if cfg.expert_paged is not None
                else bool(opt.expert_chunked_3d)
            )
            if use_paged:
                opt = ExpertPagedZipSR(
                    opt,
                    model=trainer.model,
                    page_mode=cfg.page_mode,
                    hot_cache_experts=int(cfg.hot_cache_experts),
                )
            else:
                opt = CPUOffloadZipSR(opt)
        trainer.optimizer = opt
    return trainer.optimizer


def make_zipsr_sft_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Create a `ZipSRSFTTrainer` subclass bound to `base_cls` (real `trl.SFTTrainer` or stub)."""

    class _ZipSRSFTTrainer(base_cls):  # type: ignore[valid-type, misc]
        """Drop-in TRL `SFTTrainer` pairing `build_zipsr_adamw` + `chunked_linear_cross_entropy`.

        Avoids deprecated TRL v2.0.0 `compute_loss_func` and rejects conflicting
        `args.use_liger_kernel=True` when ZipSR chunked CE is enabled.
        """

        def __init__(
            self,
            *args: Any,
            zipsr_config: ZipSRTRLConfig | None = None,
            **kwargs: Any,
        ) -> None:
            self._zipsr_cfg = zipsr_config or ZipSRTRLConfig()
            train_args = kwargs.get("args")
            if train_args is None and len(args) >= 2:
                train_args = args[1]
            if self._zipsr_cfg.use_chunked_ce and bool(
                getattr(train_args, "use_liger_kernel", False)
            ):
                raise ValueError(
                    "ZipSRSFTTrainer with use_chunked_ce=True cannot be combined with "
                    "deprecated args.use_liger_kernel=True; set use_liger_kernel=False."
                )
            if kwargs.get("compute_loss_func") is not None:
                warnings.warn(
                    "ZipSRSFTTrainer overrides compute_loss() directly instead of deprecated "
                    "TRL v2 compute_loss_func; consider removing compute_loss_func.",
                    UserWarning,
                    stacklevel=2,
                )
            super().__init__(*args, **kwargs)

        def create_optimizer(self) -> Any:
            return _create_zipsr_optimizer_for_trainer(self, self._zipsr_cfg)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            if self._zipsr_cfg.use_chunked_ce and not return_outputs and "labels" in inputs:
                loss = compute_chunked_ce_loss(
                    model,
                    inputs,
                    chunk_size=self._zipsr_cfg.chunk_size,
                    num_items_in_batch=num_items_in_batch,
                )
                if loss is not None:
                    return loss
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

    _ZipSRSFTTrainer.__name__ = "ZipSRSFTTrainer"
    _ZipSRSFTTrainer.__qualname__ = "ZipSRSFTTrainer"
    return _ZipSRSFTTrainer


def make_zipsr_grpo_trainer_cls(base_cls: type[Any]) -> type[Any]:
    """Create a `ZipSRGRPOTrainer` subclass bound to `base_cls` (real `trl.GRPOTrainer` or stub)."""

    class _ZipSRGRPOTrainer(base_cls):  # type: ignore[valid-type, misc]
        """Drop-in TRL `GRPOTrainer` pairing `build_zipsr_adamw` + `chunked_per_token_logps_and_entropy`."""

        def __init__(
            self,
            *args: Any,
            zipsr_config: ZipSRTRLConfig | None = None,
            **kwargs: Any,
        ) -> None:
            self._zipsr_cfg = zipsr_config or ZipSRTRLConfig()
            super().__init__(*args, **kwargs)

        def create_optimizer(self) -> Any:
            return _create_zipsr_optimizer_for_trainer(self, self._zipsr_cfg)

        def _get_per_token_logps_and_entropies(
            self,
            model: Any,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None,
            logits_to_keep: int,
            batch_size: int | None = None,
            compute_entropy: bool = False,
            pixel_values: Any = None,
            image_grid_thw: Any = None,
            num_images: Any = None,
            pixel_attention_mask: Any = None,
            image_sizes: Any = None,
            token_type_ids: Any = None,
            mm_token_type_ids: Any = None,
            sampling_mask: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if (
                not self._zipsr_cfg.use_chunked_ce
                or sampling_mask is not None
                or pixel_values is not None
                or image_grid_thw is not None
                or num_images is not None
                or pixel_attention_mask is not None
                or image_sizes is not None
                or mm_token_type_ids is not None
            ):
                return super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=batch_size,
                    compute_entropy=compute_entropy,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    num_images=num_images,
                    pixel_attention_mask=pixel_attention_mask,
                    image_sizes=image_sizes,
                    token_type_ids=token_type_ids,
                    mm_token_type_ids=mm_token_type_ids,
                    sampling_mask=sampling_mask,
                )

            resolved = resolve_base_and_lm_head(model)
            if resolved is None:
                return super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=batch_size,
                    compute_entropy=compute_entropy,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    num_images=num_images,
                    pixel_attention_mask=pixel_attention_mask,
                    image_sizes=image_sizes,
                    token_type_ids=token_type_ids,
                    mm_token_type_ids=mm_token_type_ids,
                    sampling_mask=sampling_mask,
                )

            if logits_to_keep is not None and int(logits_to_keep) >= int(input_ids.shape[1]):
                raise ValueError(
                    f"logits_to_keep={int(logits_to_keep)} must be strictly less than "
                    f"input_ids seq len={int(input_ids.shape[1])} to prevent causal self-prediction leakage."
                )
            backbone, lm_head = resolved
            temperature = float(getattr(self, "temperature", 1.0))
            mb_size = (
                int(batch_size)
                if batch_size is not None and int(batch_size) > 0
                else int(input_ids.shape[0])
            )
            all_logps: list[torch.Tensor] = []
            all_ents: list[torch.Tensor] = []
            for start in range(0, int(input_ids.shape[0]), mb_size):
                end = min(start + mb_size, int(input_ids.shape[0]))
                fwd_kw: dict[str, Any] = {
                    "input_ids": input_ids[start:end],
                    "use_cache": False,
                }
                if attention_mask is not None:
                    fwd_kw["attention_mask"] = attention_mask[start:end]
                if token_type_ids is not None:
                    fwd_kw["token_type_ids"] = token_type_ids[start:end]
                out = backbone(**fwd_kw)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                target_ids = input_ids[start:end]
                logps, ent = chunked_per_token_logps_and_entropy(
                    hidden,
                    lm_head.weight,
                    target_ids,
                    lm_head_bias=getattr(lm_head, "bias", None),
                    logits_to_keep=int(logits_to_keep),
                    shift_inputs=True,
                    temperature=temperature,
                    compute_entropy=bool(compute_entropy),
                    chunk_size=self._zipsr_cfg.chunk_size,
                )
                all_logps.append(logps)
                if compute_entropy and ent is not None:
                    all_ents.append(ent)

            logps_cat = torch.cat(all_logps, dim=0)
            ent_cat = torch.cat(all_ents, dim=0) if compute_entropy else None
            return logps_cat, ent_cat

    _ZipSRGRPOTrainer.__name__ = "ZipSRGRPOTrainer"
    _ZipSRGRPOTrainer.__qualname__ = "ZipSRGRPOTrainer"
    return _ZipSRGRPOTrainer


def __getattr__(name: str) -> Any:
    if name in ("ZipSRSFTTrainer", "ZipSRGRPOTrainer"):
        try:
            import trl  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"{name} requires optional dependency `trl` (pip install trl). "
                "For custom stubs/base classes use make_zipsr_sft_trainer_cls / make_zipsr_grpo_trainer_cls."
            ) from exc
        if name == "ZipSRSFTTrainer":
            cls = make_zipsr_sft_trainer_cls(trl.SFTTrainer)
        else:
            cls = make_zipsr_grpo_trainer_cls(trl.GRPOTrainer)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ZipSRTRLConfig",
    "make_zipsr_grpo_trainer_cls",
    "make_zipsr_sft_trainer_cls",
]
