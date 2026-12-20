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
"""Hugging Face Accelerate bridge coordinating `sync_gradients` and `clip_grad_norm_`."""

from __future__ import annotations

from typing import Any

import torch

from ..controller import ZipsrEmb32StepController


class AccelerateZipSRBridge:
    """Thin adapter connecting `accelerate.Accelerator` to `ZipsrEmb32StepController`.

    Avoids dropped sync-step gradients, clips `_transient_grad_overrides` in-place via
    `controller.clip_grads()`, and fails closed if multi-process transient FP32 accumulation
    is enabled without `DDPTransientFP32GradController` (`P0-05`).
    """

    def __init__(
        self,
        accelerator: Any,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        controller: ZipsrEmb32StepController | None = None,
        *,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        self.accelerator = accelerator
        self.model = model
        self.optimizer = optimizer
        self.controller = controller
        self.max_grad_norm = max_grad_norm
        self._last_norm: torch.Tensor | None = None

    @property
    def sync_gradients(self) -> bool:
        return bool(getattr(self.accelerator, "sync_gradients", True))

    def _num_processes(self) -> int:
        return int(getattr(self.accelerator, "num_processes", 1) or 1)

    def _guard_multiprocess_transient(self) -> None:
        if (
            self.controller is not None
            and self.controller.use_transient_fp32_grad
            and self._num_processes() > 1
            and self.controller.ddp_controller is None
        ):
            raise RuntimeError(
                "AccelerateZipSRBridge with num_processes > 1 and transient FP32 accumulation "
                "requires DDPTransientFP32GradController so no_sync() microsteps are not mixed "
                "with an already all-reduced sync microstep gradient."
            )

    def clip_grad_norm_(self, max_norm: float | None = None) -> torch.Tensor | None:
        """Clip gradients (including BF16 `_transient_grad_overrides`) when `sync_gradients=True`."""
        if not self.sync_gradients:
            return None
        cap = self.max_grad_norm if max_norm is None else max_norm
        if cap is None:
            return None
        if self.controller is not None and (
            self.controller.has_transient_grads
            or bool(getattr(self.optimizer, "_transient_grad_overrides", None))
        ):
            if self.controller.has_transient_grads:
                self.controller.sync_transient_to_params()
            saved_cap = self.controller.max_grad_norm
            self.controller.max_grad_norm = float(cap)
            try:
                self._last_norm = self.controller.clip_grads()
            finally:
                self.controller.max_grad_norm = saved_cap
            return self._last_norm
        params = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if not params:
            return None
        if hasattr(self.accelerator, "clip_grad_norm_"):
            self._last_norm = self.accelerator.clip_grad_norm_(params, float(cap))
        else:
            self._last_norm = torch.nn.utils.clip_grad_norm_(params, float(cap))
        return self._last_norm

    def after_backward(self) -> None:
        """Fold native grads into transient FP32 buffer on every microstep (incl. sync step)."""
        if self.controller is not None and self.controller.use_transient_fp32_grad:
            self._guard_multiprocess_transient()
            self.controller.accumulate_from_native_grads(
                clear_native_grads=not self.sync_gradients
            )

    def step(self, *, max_norm: float | None = None, set_to_none: bool = True) -> bool:
        """Clip and step optimizer strictly on `sync_gradients=True` boundaries."""
        if not self.sync_gradients:
            return False
        self._guard_multiprocess_transient()
        if self.controller is not None and self.controller.has_transient_grads:
            self.controller.sync_transient_to_params()
        self.clip_grad_norm_(max_norm=max_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=set_to_none)
        if self.controller is not None:
            self.controller.release_transient_grads(clear_native_grads=set_to_none)
        return True
