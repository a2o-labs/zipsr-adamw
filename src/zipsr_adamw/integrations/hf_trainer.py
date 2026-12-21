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
"""Hugging Face `Trainer` and Axolotl factory helpers for `ZipSRAdamW`."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import torch.nn as nn

from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
from ..losses.chunked_ce import _is_plain_linear, chunked_linear_cross_entropy
from ..optim import ZipSRAdamW, build_zipsr_adamw

_WARNED_SOFTCAP_FALLBACK: set[int] = set()


def _is_dtensor(t: Any) -> bool:
    return hasattr(t, "device_mesh") and hasattr(t, "placements")


def resolve_base_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Linear] | None:
    """Unwrap DDP/FSDP2/PEFT wrappers to locate `(backbone, lm_head)` without allocating logits.

    Fails closed (returns `None`) for custom/non-Linear heads (including PEFT `lora.Linear` and
    quantized heads), sharded `DTensor` `lm_head.weight`, or models declaring
    `final_logit_softcapping` or non-unit `logit_scale` / `logits_scaling`.
    """
    raw = model.module if hasattr(model, "module") else model
    if hasattr(raw, "get_base_model") and callable(raw.get_base_model):
        inner = raw.get_base_model()
    else:
        inner = raw
    lm_head = getattr(inner, "lm_head", None) or getattr(inner, "embed_out", None)
    backbone = (
        getattr(inner, "model", None)
        or getattr(inner, "transformer", None)
        or getattr(inner, "gpt_neox", None)
    )
    if backbone is None or lm_head is None or not _is_plain_linear(lm_head):
        return None
    if _is_dtensor(lm_head.weight):
        return None
    cfg = getattr(inner, "config", None)
    softcap = getattr(cfg, "final_logit_softcapping", None)
    logit_scale = getattr(cfg, "logit_scale", None)
    logits_scaling = getattr(cfg, "logits_scaling", None)
    bad_scale = (
        (logit_scale is not None and float(logit_scale) != 1.0)
        or (logits_scaling is not None and float(logits_scaling) != 1.0)
    )
    if softcap is not None or bad_scale:
        mid = id(inner)
        if mid not in _WARNED_SOFTCAP_FALLBACK:
            _WARNED_SOFTCAP_FALLBACK.add(mid)
            reason = (
                "final_logit_softcapping"
                if softcap is not None
                else "non-unit logit_scale/logits_scaling"
            )
            warnings.warn(
                f"resolve_base_and_lm_head: model declares {reason}; "
                "failing closed to standard forward/loss.",
                UserWarning,
                stacklevel=2,
            )
        return None
    return backbone, lm_head


def compute_chunked_ce_loss(
    model: nn.Module,
    inputs: dict[str, Any],
    *,
    chunk_size: int = 2048,
    num_items_in_batch: Any = None,
    ignore_index: int = -100,
) -> Any | None:
    """Compute exact chunked CE loss without `[B, T, V]` logits, honoring `num_items_in_batch`."""
    if "labels" not in inputs:
        return None
    resolved = resolve_base_and_lm_head(model)
    if resolved is None:
        return None
    backbone, lm_head = resolved
    labels = inputs["labels"]
    fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
    out = backbone(**fwd_inputs, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return chunked_linear_cross_entropy(
        hidden,
        lm_head.weight,
        labels,
        bias=getattr(lm_head, "bias", None),
        ignore_index=ignore_index,
        shift_labels=True,
        n_items=num_items_in_batch,
        chunk_size=chunk_size,
        reduction="mean",
    )


class ZipSRTrainerMixin:
    """Shared HF `Trainer` / `LLaMA-Factory` mixin attaching `ZipSRAdamW` + optional chunked CE."""

    zipsr_optimizer_overrides: dict[str, Any] | None = None
    zipsr_chunked_ce: bool = False
    zipsr_chunked_ce_chunk_size: int = 2048

    def create_optimizer(self) -> Any:
        if getattr(self, "optimizer", None) is None:
            factory = ZipSROptimizerFactory(
                mode="bf16_sr_noeco",
                use_cautious=True,
                cautious_2d_only=True,
                emb_state_fp32=False,
                use_l1_lut=True,
                **dict(self.zipsr_optimizer_overrides or {}),
            )
            self.optimizer = factory(self.model, self.args)  # type: ignore[attr-defined]
        return self.optimizer  # type: ignore[attr-defined]

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        if self.zipsr_chunked_ce and not return_outputs and "labels" in inputs:
            loss = compute_chunked_ce_loss(
                model,
                inputs,
                chunk_size=self.zipsr_chunked_ce_chunk_size,
                num_items_in_batch=num_items_in_batch,
            )
            if loss is not None:
                return loss
        return super().compute_loss(  # type: ignore[misc]
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def make_zipsr_factory(
    model: nn.Module | None = None,
    *,
    mode: str = "bf16_sr_noeco",
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    cast_2d_to_bf16: bool = True,
    use_cautious: bool = True,
    cautious_2d_only: bool = True,
    exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    m_nf4_sr: bool = False,
    emb_state_fp32: bool = False,
    eco_ef_gain: float | None = None,
    eco_ef_cap: float = 0.15,
    use_l1_lut: bool = True,
    use_triton: bool = True,
    triton_num_warps: int | None = None,
    triton_maxnreg: int | None = None,
    grad_accum: int = 1,
    use_transient_fp32_grad: bool | str = "auto",
    scale_grads_by_inv_ga: bool = False,
    capturable: bool = False,
    global_seed: int = 0,
    state_format: str = "packed",
    expert_chunked_3d: bool = False,
    lazy_expert_step: bool = True,
) -> tuple[type[ZipSRAdamW], dict[str, Any]] | ZipSRAdamW:
    """Build a model-aware `ZipSRAdamW`, or return `(ZipSRAdamW, kwargs)` when `model is None`.

    IMPORTANT: Hugging Face `Trainer(optimizer_cls_and_kwargs=...)` passes neither `model` nor
    parameter names to `Optimizer.__init__`, so `model=None` cannot promote embeddings/norms to
    FP32 or exempt embeddings/routers/untied `lm_head` from Cautious masking by name. For full
    Emb32/LN32 and untied-head protection, pass `optimizers=(make_zipsr_factory(model, ...), None)`
    or override `Trainer.create_optimizer(self)` (`P0-06`).
    """
    kwargs: dict[str, Any] = {
        "mode": mode,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": tuple(float(b) for b in betas),
        "eps": float(eps),
        "use_cautious": bool(use_cautious),
        "cautious_2d_only": bool(cautious_2d_only),
        "m_nf4_sr": bool(m_nf4_sr),
        "emb_state_fp32": bool(emb_state_fp32),
        "eco_ef_gain": eco_ef_gain,
        "eco_ef_cap": float(eco_ef_cap),
        "use_l1_lut": bool(use_l1_lut),
        "use_triton": bool(use_triton),
        "triton_num_warps": triton_num_warps,
        "triton_maxnreg": triton_maxnreg,
        "capturable": bool(capturable),
        "global_seed": int(global_seed),
        "state_format": state_format,
        "expert_chunked_3d": bool(expert_chunked_3d),
        "lazy_expert_step": bool(lazy_expert_step),
    }
    if model is None:
        warnings.warn(
            "make_zipsr_factory(model=None) returns untagged (ZipSRAdamW, kwargs); "
            "HF Trainer(optimizer_cls_and_kwargs=...) does not pass model/param_names, "
            "so Emb32/LN32 promotion and name-based Cautious exemptions (embed/router/lm_head) "
            "will NOT be applied. Prefer optimizers=(make_zipsr_factory(model, ...), None).",
            UserWarning,
            stacklevel=2,
        )
        return ZipSRAdamW, kwargs

    bundle = build_zipsr_adamw(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        cast_2d_to_bf16=cast_2d_to_bf16,
        exempt_cautious_patterns=exempt_cautious_patterns,
        grad_accum=grad_accum,
        use_transient_fp32_grad=use_transient_fp32_grad,
        scale_grads_by_inv_ga=scale_grads_by_inv_ga,
        create_step_controller=False,
        **kwargs,
    )
    return bundle.optimizer


class ZipSROptimizerFactory:
    """Axolotl / custom-builder double-call factory (`cls()(model, training_args, **kwargs)`).

    Do NOT pass `ZipSROptimizerFactory` as `optimizer_cls` to HF `Trainer(optimizer_cls_and_kwargs=...)`:
    HF passes a `list[dict]` of parameter groups instead of an `nn.Module`.
    """

    def __init__(self, **defaults: Any) -> None:
        self._defaults = dict(defaults)

    def __call__(
        self,
        model: nn.Module,
        training_args: Any | None = None,
        **kwargs: Any,
    ) -> ZipSRAdamW:
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"ZipSROptimizerFactory expects an nn.Module as its first argument, got {type(model).__name__}. "
                "Do not pass ZipSROptimizerFactory to HF Trainer(optimizer_cls_and_kwargs=...); "
                "use optimizers=(make_zipsr_factory(model, ...), None) or subclass Trainer.create_optimizer(self)."
            )
        cfg = dict(self._defaults)
        cfg.update(kwargs)
        lr = cfg.pop("lr", getattr(training_args, "learning_rate", 2e-5))
        weight_decay = cfg.pop("weight_decay", getattr(training_args, "weight_decay", 0.01))
        grad_accum = cfg.pop(
            "grad_accum", getattr(training_args, "gradient_accumulation_steps", 1)
        )
        betas = cfg.pop(
            "betas",
            (
                getattr(training_args, "adam_beta1", 0.9),
                getattr(training_args, "adam_beta2", 0.999),
            ),
        )
        eps = cfg.pop("eps", getattr(training_args, "adam_epsilon", 1e-8))
        bundle = build_zipsr_adamw(
            model,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            grad_accum=int(grad_accum),
            create_step_controller=False,
            **cfg,
        )
        return bundle.optimizer
