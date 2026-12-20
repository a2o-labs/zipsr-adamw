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
"""Step controller for gradient accumulation, transient FP32 grads, and `step_in_backward`."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn

DEFAULT_TRANSIENT_FP32_MIN_GA: int = 5


def _is_dtensor(t: torch.Tensor) -> bool:
    return hasattr(t, "device_mesh") and hasattr(t, "placements")


class ZipsrEmb32StepController:
    """Coordinate microstep accumulation, optional transient FP32 grads, and safe backward stepping.

    Key safety invariants:
      - `use_transient_fp32_grad="auto"` activates transient FP32 accumulation strictly when
        `grad_accum >= min_ga` (default `min_ga=5`; `ga <= 4` bypasses allocation).
      - `scale_grads_by_inv_ga` defaults to `False` to match standard `(loss / ga).backward()`
        and prevent `1 / ga^2` double scaling.
      - `step_in_backward=True` fails closed if combined with global `max_grad_norm`, `DTensor`
        parameters, a DDP transient comm-hook controller, or a `GradScaler`.
      - `per_param_clip_norm` clips purely on-device with zero `.item()` synchronization.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        grad_accum: int = 1,
        use_transient_fp32_grad: bool | str = "auto",
        transient_fp32_min_grad_accum: int = DEFAULT_TRANSIENT_FP32_MIN_GA,
        scale_grads_by_inv_ga: bool = False,
        step_in_backward: bool = False,
        max_grad_norm: float | None = None,
        per_param_clip_norm: float | None = None,
        ddp_controller: Any | None = None,
        scaler: Any | None = None,
    ) -> None:
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if use_transient_fp32_grad not in (True, False, "auto"):
            raise ValueError(
                f"use_transient_fp32_grad must be bool or 'auto', got {use_transient_fp32_grad!r}"
            )

        self.model = model
        self.optimizer = optimizer
        self.grad_accum = int(grad_accum)
        self.transient_fp32_min_grad_accum = max(1, int(transient_fp32_min_grad_accum))
        self.use_transient_fp32_grad_setting = use_transient_fp32_grad
        self.scale_grads_by_inv_ga = bool(scale_grads_by_inv_ga)
        self.step_in_backward = bool(step_in_backward)
        self.max_grad_norm = max_grad_norm
        self.per_param_clip_norm = per_param_clip_norm
        self.ddp_controller = ddp_controller
        self.scaler = scaler

        self._params: list[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
        self._params_by_id: dict[int, nn.Parameter] = {id(p): p for p in self._params}
        self._fp32_grads: dict[int, torch.Tensor] = {}
        self._touched_ids: set[int] = set()
        self._hook_handles: list[Any] = []
        self._microstep_idx = 0

        if self.step_in_backward:
            self._validate_step_in_backward()
        if self.use_transient_fp32_grad or self.step_in_backward:
            self.install_backward_hooks()

    def _validate_step_in_backward(self) -> None:
        if self.max_grad_norm is not None:
            raise ValueError(
                "step_in_backward=True is incompatible with global max_grad_norm; "
                "use per_param_clip_norm instead or disable step_in_backward."
            )
        if self.ddp_controller is not None:
            raise ValueError(
                "step_in_backward=True cannot be combined with DDPTransientFP32GradController."
            )
        if self.scaler is not None:
            raise ValueError(
                "step_in_backward=True cannot be combined with GradScaler (requires global unscale)."
            )
        for p in self._params:
            if _is_dtensor(p):
                raise RuntimeError(
                    "step_in_backward=True does not support DTensor / FSDP2 sharded parameters."
                )

    @property
    def use_transient_fp32_grad(self) -> bool:
        """Resolved boolean indicating whether transient FP32 gradient accumulation is active."""
        if self.use_transient_fp32_grad_setting == "auto":
            return self.grad_accum >= self.transient_fp32_min_grad_accum
        return bool(self.use_transient_fp32_grad_setting)

    @property
    def active_transient_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._fp32_grads.values())

    @property
    def has_transient_grads(self) -> bool:
        return bool(self._fp32_grads)

    def _inv_ga(self) -> float:
        return (1.0 / float(self.grad_accum)) if self.scale_grads_by_inv_ga else 1.0

    def _clip_per_param_device(self, grad: torch.Tensor) -> torch.Tensor:
        """Pure device-side L2 clip with zero host `.item()` synchronization."""
        if self.per_param_clip_norm is None:
            return grad
        max_n = float(self.per_param_clip_norm)
        g_norm = torch.linalg.vector_norm(grad.float())
        coef = torch.clamp(max_n / (g_norm + 1e-6), max=1.0)
        return grad.mul(coef.to(device=grad.device, dtype=grad.dtype))

    def _clip_per_param_inplace(self, grad: torch.Tensor) -> None:
        if self.per_param_clip_norm is None:
            return
        max_n = float(self.per_param_clip_norm)
        g_norm = torch.linalg.vector_norm(grad.float())
        coef = torch.clamp(max_n / (g_norm + 1e-6), max=1.0)
        grad.mul_(coef.to(device=grad.device, dtype=grad.dtype))

    def install_backward_hooks(self) -> None:
        """Register post-accumulate gradient hooks for transient FP32 or `step_in_backward`."""
        self.remove_hooks()
        if not (self.use_transient_fp32_grad or self.step_in_backward):
            return
        if self.step_in_backward:
            self._validate_step_in_backward()

        for p in self._params:
            if not hasattr(p, "register_post_accumulate_grad_hook"):
                continue

            def _make_hook(param: nn.Parameter) -> Any:
                pid = id(param)

                def _hook(t: torch.Tensor) -> None:
                    if t.grad is None:
                        return
                    if self.step_in_backward and (self._microstep_idx == self.grad_accum - 1):
                        g_src = t.grad.detach()
                        g_override: torch.Tensor | None = None
                        if self.use_transient_fp32_grad:
                            alpha = self._inv_ga()
                            prev = self._fp32_grads.pop(pid, None)
                            g_f32 = g_src.to(dtype=torch.float32)
                            if alpha != 1.0:
                                g_f32.mul_(alpha)
                            if prev is not None:
                                g_f32.add_(prev)
                            self._clip_per_param_inplace(g_f32)
                            g_override = g_f32
                        else:
                            if self.scale_grads_by_inv_ga:
                                g_src = g_src * self._inv_ga()
                            else:
                                g_src = g_src.clone()
                            self._clip_per_param_inplace(g_src)
                            g_override = g_src
                        t.grad = None
                        if hasattr(self.optimizer, "step_single_param"):
                            self.optimizer.step_single_param(param, grad_override=g_override)
                        self._touched_ids.discard(pid)
                        return

                    if self.use_transient_fp32_grad:
                        alpha = self._inv_ga()
                        g_f32 = t.grad.detach().to(dtype=torch.float32)
                        if alpha != 1.0:
                            g_f32.mul_(alpha)
                        prev = self._fp32_grads.get(pid)
                        if prev is None:
                            self._fp32_grads[pid] = g_f32.clone()
                        else:
                            prev.add_(g_f32)
                        self._touched_ids.add(pid)
                        t.grad = None

                return _hook

            self._hook_handles.append(p.register_post_accumulate_grad_hook(_make_hook(p)))

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Track microstep index for `step_in_backward` and DDP sync gating."""
        prev_idx = self._microstep_idx
        self._microstep_idx = int(microstep_idx)
        if self.ddp_controller is not None:
            self.ddp_controller.set_sync_microstep(microstep_idx == self.grad_accum - 1)
        try:
            yield
        finally:
            self._microstep_idx = prev_idx
            if self.ddp_controller is not None:
                self.ddp_controller.set_sync_microstep(prev_idx == self.grad_accum - 1)

    def accumulate_from_native_grads(self, *, clear_native_grads: bool = True) -> int:
        """Manually fold current `p.grad` tensors into transient FP32 buffers (no hooks needed)."""
        if not self.use_transient_fp32_grad:
            return 0
        alpha = self._inv_ga()
        count = 0
        for p in self._params:
            if p.grad is None:
                continue
            pid = id(p)
            g_f32 = p.grad.detach().to(dtype=torch.float32)
            if alpha != 1.0:
                g_f32.mul_(alpha)
            prev = self._fp32_grads.get(pid)
            if prev is None:
                self._fp32_grads[pid] = g_f32.clone()
            else:
                prev.add_(g_f32)
            self._touched_ids.add(pid)
            if clear_native_grads:
                p.grad = None
            count += 1
        return count

    def get_transient_grad(self, param: torch.Tensor) -> torch.Tensor | None:
        """Return accumulated FP32 transient gradient for `param`, if present."""
        return self._fp32_grads.get(id(param))

    def sync_transient_to_params(self) -> None:
        """Pass transient FP32 gradients cleanly via optimizer override map for BF16 params."""
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        for pid, g_f32 in self._fp32_grads.items():
            p = self._params_by_id.get(pid)
            if p is None:
                continue
            if p.dtype == g_f32.dtype:
                p.grad = g_f32
            elif isinstance(overrides, dict):
                overrides[pid] = g_f32
            else:
                p.grad = g_f32.to(dtype=p.dtype)

    def clip_grads(self) -> torch.Tensor | None:
        """Apply optional per-parameter (device-only) or global L2 gradient clipping."""
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        active_grads: list[torch.Tensor] = []
        for p in self._params:
            g = overrides.get(id(p)) if isinstance(overrides, dict) and id(p) in overrides else p.grad
            if g is not None:
                active_grads.append(g)
        if not active_grads:
            return None
        if self.per_param_clip_norm is not None:
            for g in active_grads:
                self._clip_per_param_inplace(g)
        if self.max_grad_norm is not None:
            sq_sums = torch.stack([(g.float() * g.float()).sum() for g in active_grads])
            total_norm = torch.sqrt(sq_sums.sum())
            coef = torch.clamp(float(self.max_grad_norm) / (total_norm + 1e-6), max=1.0)
            for g in active_grads:
                g.mul_(coef.to(device=g.device, dtype=g.dtype))
            return total_norm
        return None

    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None:
        """Free transient FP32 buffers while respecting `zero_grad(set_to_none=False)`."""
        self._fp32_grads.clear()
        self._touched_ids.clear()
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        if isinstance(overrides, dict):
            overrides.clear()
        if clear_native_grads:
            for p in self._params:
                p.grad = None
        if self.ddp_controller is not None:
            self.ddp_controller.release_transient_grads(clear_native_grads=clear_native_grads)

    def step(
        self,
        *,
        set_to_none: bool = True,
    ) -> dict[str, Any]:
        """Finalize accumulated gradients, clip, step optimizer, and release transient buffers."""
        if self.ddp_controller is not None:
            return self.ddp_controller.step_and_release(
                self.optimizer,
                max_grad_norm=self.max_grad_norm,
                set_to_none=set_to_none,
            )
        if self.step_in_backward:
            if not self._hook_handles:
                raise RuntimeError(
                    "step_in_backward=True requires backward hooks to be installed; "
                    "call install_backward_hooks() before backward()."
                )
            flushed = 0
            # Flush any parameters touched in earlier microsteps (e.g. conditional MoE experts)
            # or holding leftover native p.grad that never fired on microstep grad_accum - 1.
            for pid in list(self._fp32_grads.keys()):
                p = self._params_by_id.get(pid)
                g_f32 = self._fp32_grads.pop(pid, None)
                if p is None or g_f32 is None:
                    continue
                if p.grad is not None:
                    g_src = p.grad.detach().to(dtype=torch.float32)
                    alpha = self._inv_ga()
                    if alpha != 1.0:
                        g_src.mul_(alpha)
                    g_f32.add_(g_src)
                    p.grad = None
                self._clip_per_param_inplace(g_f32)
                if hasattr(self.optimizer, "step_single_param"):
                    self.optimizer.step_single_param(p, grad_override=g_f32)
                self._touched_ids.discard(pid)
                flushed += 1
            for p in self._params:
                if p.grad is None:
                    continue
                g_src = p.grad.detach()
                if self.scale_grads_by_inv_ga:
                    g_src = g_src * self._inv_ga()
                else:
                    g_src = g_src.clone()
                self._clip_per_param_inplace(g_src)
                p.grad = None
                if hasattr(self.optimizer, "step_single_param"):
                    self.optimizer.step_single_param(p, grad_override=g_src)
                self._touched_ids.discard(id(p))
                flushed += 1
            self.release_transient_grads(clear_native_grads=set_to_none)
            return {"step_in_backward": True, "grad_norm": None, "flushed_params": flushed}
        if self.use_transient_fp32_grad and self._fp32_grads:
            self.sync_transient_to_params()
        grad_norm: torch.Tensor | None = None
        try:
            grad_norm = self.clip_grads()
            self.optimizer.step()
        finally:
            self.release_transient_grads(clear_native_grads=set_to_none)
            if not set_to_none:
                for p in self._params:
                    if p.grad is not None:
                        p.grad.zero_()
        return {
            "step_in_backward": False,
            "transient_active": self.use_transient_fp32_grad,
            "grad_norm": float(grad_norm.item()) if grad_norm is not None else None,
        }
