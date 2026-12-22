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
"""Unified `GradPipeline(accum_mode, dist_mode)` facade over ZipSR gradient controllers."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any, Literal

import torch
import torch.nn as nn

from ..controller import ZipsrEmb32StepController
from ..distributed.ddp_controller import DDPTransientFP32GradController
from ..distributed.fsdp2_controller import (
    FSDP2StepInBackwardController,
    ZeroSyncInBackwardClipper,
)

AccumMode = Literal["native", "transient_fp32", "step_in_backward"]
DistMode = Literal["single", "ddp", "fsdp2"]

_VALID_ACCUM_MODES: tuple[str, ...] = ("native", "transient_fp32", "step_in_backward")
_VALID_DIST_MODES: tuple[str, ...] = ("single", "ddp", "fsdp2")


def _base_optimizer(optimizer: Any) -> Any:
    return getattr(optimizer, "base_optimizer", optimizer)


class GradPipeline:
    """Unified gradient accumulation, clipping, and hook-lifecycle coordinator.

    Delegates cleanly to `ZipsrEmb32StepController`, `DDPTransientFP32GradController`,
    `FSDP2StepInBackwardController`, and `ZeroSyncInBackwardClipper` while owning a
    single `register_post_accumulate_grad_hook` registry and deterministic `detach()`.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Any,
        *,
        accum_mode: AccumMode = "native",
        dist_mode: DistMode = "single",
        grad_accum_steps: int = 1,
        max_grad_norm: float | None = 1.0,
        per_param_clip_norm: float | None = None,
        process_group: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if accum_mode not in _VALID_ACCUM_MODES:
            raise ValueError(
                f"Invalid accum_mode={accum_mode!r}; expected one of {_VALID_ACCUM_MODES}"
            )
        if dist_mode not in _VALID_DIST_MODES:
            raise ValueError(
                f"Invalid dist_mode={dist_mode!r}; expected one of {_VALID_DIST_MODES}"
            )
        if int(grad_accum_steps) < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

        base_opt: Any = _base_optimizer(optimizer)
        if getattr(base_opt, "_step_controller", None) is not None:
            raise ValueError(
                "Cannot attach GradPipeline: optimizer._step_controller is already attached."
            )

        if accum_mode == "step_in_backward" and dist_mode == "ddp":
            raise ValueError(
                "accum_mode='step_in_backward' is incompatible with dist_mode='ddp' "
                "(DDP fires post_accumulate_grad_hook before bucket all-reduce)."
            )
        if accum_mode == "transient_fp32" and dist_mode == "fsdp2":
            raise ValueError(
                "accum_mode='transient_fp32' is not supported for dist_mode='fsdp2'; "
                "use accum_mode='native' or 'step_in_backward'."
            )
        if accum_mode == "step_in_backward" and max_grad_norm is not None:
            if dist_mode == "fsdp2" or not bool(kwargs.get("lagged_global_clip", False)):
                raise ValueError(
                    "accum_mode='step_in_backward' is incompatible with global max_grad_norm; "
                    "pass max_grad_norm=None (optionally with per_param_clip_norm or clip_mode)."
                )

        self.model = model
        self.optimizer = optimizer
        self.accum_mode: AccumMode = accum_mode
        self.dist_mode: DistMode = dist_mode
        self.grad_accum_steps = int(grad_accum_steps)
        self.max_grad_norm = max_grad_norm
        self.per_param_clip_norm = per_param_clip_norm
        self.process_group = process_group
        self._hook_handles: list[Any] = []
        self._detached = False
        self._backend: Any
        self.clipper: ZeroSyncInBackwardClipper | None = None

        if dist_mode == "single":
            use_transient = accum_mode == "transient_fp32"
            use_sib = accum_mode == "step_in_backward"
            self._backend = ZipsrEmb32StepController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                use_transient_fp32_grad=use_transient,
                step_in_backward=use_sib,
                max_grad_norm=max_grad_norm,
                per_param_clip_norm=per_param_clip_norm,
                **kwargs,
            )
        elif dist_mode == "ddp":
            use_transient = accum_mode == "transient_fp32"
            self._backend = DDPTransientFP32GradController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                process_group=process_group,
                max_grad_norm=max_grad_norm,
                use_transient_fp32_grad=use_transient,
                **kwargs,
            )
            base_opt._step_controller = self
        elif accum_mode == "step_in_backward":
            self._backend = FSDP2StepInBackwardController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                per_param_clip_norm=per_param_clip_norm,
                global_max_grad_norm=max_grad_norm,
                process_group=process_group,
                **kwargs,
            )
            self.clipper = self._backend.clipper
            base_opt._step_controller = self
        else:
            self._backend = ZipsrEmb32StepController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                use_transient_fp32_grad=False,
                step_in_backward=False,
                max_grad_norm=max_grad_norm,
                per_param_clip_norm=per_param_clip_norm,
                **kwargs,
            )

    @property
    def backend(self) -> Any:
        """Underlying legacy controller instance."""
        return self._backend

    @property
    def detached(self) -> bool:
        return self._detached

    def register_post_accumulate_grad_hook(
        self,
        param: nn.Parameter,
        hook: Callable[[torch.Tensor], Any],
    ) -> Any:
        """Register a custom post-accumulate grad hook tracked for deterministic `detach()`."""
        if self._detached:
            raise RuntimeError("Cannot register hooks on a detached GradPipeline.")
        handle = param.register_post_accumulate_grad_hook(hook)
        self._hook_handles.append(handle)
        return handle

    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Forward to backend microstep context when supported."""
        if hasattr(self._backend, "microstep_context"):
            with self._backend.microstep_context(microstep_idx):
                yield
            return
        if hasattr(self._backend, "set_sync_microstep"):
            is_sync = (microstep_idx + 1) >= self.grad_accum_steps
            self._backend.set_sync_microstep(is_sync)
        yield

    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None:
        """Release transient gradient buffers held by the underlying controller."""
        if hasattr(self._backend, "release_transient_grads"):
            self._backend.release_transient_grads(clear_native_grads=clear_native_grads)
        elif clear_native_grads:
            for p in self.model.parameters():
                p.grad = None

    def step(self, *, set_to_none: bool = True) -> Any:
        """Run one full optimizer/controller step through the active backend."""
        if self._detached:
            raise RuntimeError("Cannot call step() on a detached GradPipeline.")
        if isinstance(self._backend, ZipsrEmb32StepController):
            return self._backend.step(set_to_none=set_to_none)
        if isinstance(self._backend, DDPTransientFP32GradController):
            return self._backend.step_and_release(
                max_grad_norm=self.max_grad_norm,
                set_to_none=set_to_none,
            )
        return self._backend.finish_step()

    def detach(self) -> None:
        """Idempotently remove all registered hooks, release transient grads, and clear slot."""
        if self._detached:
            return
        self._detached = True
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        if hasattr(self._backend, "remove_hooks"):
            self._backend.remove_hooks()
        if hasattr(self._backend, "release_transient_grads"):
            self._backend.release_transient_grads(clear_native_grads=False)
        base_opt: Any = _base_optimizer(self.optimizer)
        if getattr(base_opt, "_step_controller", None) in (self, self._backend):
            base_opt._step_controller = None

    def __enter__(self) -> GradPipeline:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.detach()


__all__ = [
    "AccumMode",
    "DistMode",
    "GradPipeline",
]
