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
import math
import warnings
from collections.abc import Iterable, Iterator
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from ._dtensor import is_dtensor as _is_dtensor

DEFAULT_TRANSIENT_FP32_MIN_GA: int = 5


class ZipsrEmb32StepController:
    """Coordinate microstep accumulation, optional transient FP32 grads, and safe backward stepping.

    Key safety invariants:
      - `use_transient_fp32_grad="auto"` activates transient FP32 accumulation strictly when
        `grad_accum >= min_ga` (default `min_ga=5`; `ga <= 4` bypasses allocation).
      - `scale_grads_by_inv_ga` defaults to `False` to match standard `(loss / ga).backward()`
        and prevent `1 / ga^2` double scaling.
      - `step_in_backward=True` fails closed if combined with global `max_grad_norm` unless
        `lagged_global_clip=True` (zero-host-sync lagged-step global norm clipping), `DTensor`
        parameters, a DDP transient comm-hook controller, or a `GradScaler`.
      - `per_param_clip_norm` clips purely on-device with zero `.item()` synchronization.
      - For sensitive SFT/RLVR `ga=2..4` microbatching, pass `transient_fp32_min_grad_accum=2`
        or `use_transient_fp32_grad=True` (default `min_ga=5` preserved for backward compatibility).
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
        lagged_global_clip: bool = False,
        lagged_clip_ema_beta: float = 0.0,
        ddp_controller: Any | None = None,
        scaler: Any | None = None,
        monitor: Any | None = None,
    ) -> None:
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if use_transient_fp32_grad not in (True, False, "auto"):
            raise ValueError(
                f"use_transient_fp32_grad must be bool or 'auto', got {use_transient_fp32_grad!r}"
            )
        if not (0.0 <= float(lagged_clip_ema_beta) < 1.0):
            raise ValueError(
                f"lagged_clip_ema_beta must be in [0.0, 1.0), got {lagged_clip_ema_beta}"
            )
        if lagged_global_clip and (
            max_grad_norm is None
            or not math.isfinite(float(max_grad_norm))
            or float(max_grad_norm) <= 0.0
        ):
            raise ValueError(
                f"lagged_global_clip=True requires a finite positive max_grad_norm, got {max_grad_norm!r}"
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
        self.lagged_global_clip = bool(lagged_global_clip)
        self.lagged_clip_ema_beta = float(lagged_clip_ema_beta)
        self.ddp_controller = ddp_controller
        self.scaler = scaler
        self.monitor = monitor

        self._params: list[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
        self._params_by_id: dict[int, nn.Parameter] = {id(p): p for p in self._params}
        self._fp32_grads: dict[int, torch.Tensor] = {}
        self._touched_ids: set[int] = set()
        self._hook_handles: list[Any] = []
        self._microstep_idx = 0
        self._warned_ga_scaling_contract: bool = False

        self._clip_device: torch.device = (
            self._params[0].device if self._params else torch.device("cpu")
        )
        self._accum_sq_norm_t: torch.Tensor | None = None
        self._prev_norm_t: torch.Tensor | None = None
        self._lagged_lr_scale_t: torch.Tensor | None = None
        self._step_has_nonfinite_t: torch.Tensor | None = None
        self._has_prev_norm_t: torch.Tensor | None = None
        self._last_lagged_norm_t: torch.Tensor | None = None
        self._has_prev_norm: bool = False
        self._awaiting_step_finalize: bool = False
        self._final_step_touched_pids: set[int] = set()
        # Validate before attaching _step_controller onto base optimizer.
        if self.step_in_backward:
            self._validate_step_in_backward()
        base_opt: Any = getattr(optimizer, "base_optimizer", optimizer)
        base_opt._step_controller = self

        if self.step_in_backward and self.lagged_global_clip:
            self._ensure_lagged_clip_buffers()
        if self.use_transient_fp32_grad or self.step_in_backward:
            self.install_backward_hooks()

    def _validate_step_in_backward(self) -> None:
        base_opt_chk: Any = getattr(self.optimizer, "base_optimizer", self.optimizer)
        for pl in (getattr(base_opt_chk, "_plugins", None) or {}).values():
            if type(pl).__name__ == "NonFiniteGradGuard":
                raise ValueError(
                    "step_in_backward=True is incompatible with NonFiniteGradGuard "
                    "(backward-hook steps bypass ZipSRAdamW.step() and on_step_pre)."
                )
        if self.max_grad_norm is not None and not self.lagged_global_clip:
            raise ValueError(
                "step_in_backward=True is incompatible with global max_grad_norm; "
                "use per_param_clip_norm, pass lagged_global_clip=True, or disable step_in_backward."
            )
        if self.lagged_global_clip and (
            self.max_grad_norm is None
            or not math.isfinite(float(self.max_grad_norm))
            or float(self.max_grad_norm) <= 0.0
        ):
            raise ValueError(
                f"lagged_global_clip=True requires a finite positive max_grad_norm, got {self.max_grad_norm!r}"
            )
        if self.ddp_controller is not None:
            raise ValueError(
                "step_in_backward=True cannot be combined with DDPTransientFP32GradController."
            )
        if self.scaler is not None:
            raise ValueError(
                "step_in_backward=True cannot be combined with GradScaler (requires global unscale)."
            )
        ddp_cls = nn.parallel.DistributedDataParallel
        if isinstance(self.model, ddp_cls) or any(
            isinstance(m, ddp_cls) for m in self.model.modules()
        ):
            raise ValueError(
                "step_in_backward=True is incompatible with DistributedDataParallel (DDP fires "
                "post_accumulate_grad_hook before bucket all-reduce); use "
                "DDPTransientFP32GradController without step_in_backward."
            )
        for p in self._params:
            if _is_dtensor(p):
                raise RuntimeError(
                    "step_in_backward=True does not support DTensor / FSDP2 sharded parameters."
                )
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise ValueError(
                "step_in_backward=True on ZipsrEmb32StepController does not support multi-rank "
                "non-DTensor models (would step on unreduced rank-local gradients and diverge); "
                "use DDPTransientFP32GradController for DDP or FSDP2StepInBackwardController for FSDP2."
            )

    def state_dict(self) -> dict[str, Any]:
        """Serialize lagged clipping buffers and microstep state for checkpoint resume."""
        return {
            "prev_norm_t": (
                self._prev_norm_t.detach().to(device="cpu", dtype=torch.float32).clone()
                if self._prev_norm_t is not None
                else None
            ),
            "lagged_lr_scale_t": (
                self._lagged_lr_scale_t.detach().to(device="cpu", dtype=torch.float32).clone()
                if self._lagged_lr_scale_t is not None
                else None
            ),
            "has_prev_norm_t": (
                self._has_prev_norm_t.detach().to(device="cpu", dtype=torch.bool).clone()
                if self._has_prev_norm_t is not None
                else None
            ),
            "has_prev_norm": bool(self._has_prev_norm),
            "microstep_idx": int(self._microstep_idx),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore lagged clipping buffers and microstep state onto `_clip_device`."""
        if not isinstance(state_dict, dict):
            raise ValueError(
                f"controller state_dict must be a dict, got {type(state_dict).__name__}"
            )
        if self.lagged_global_clip:
            self._ensure_lagged_clip_buffers()
        pn = state_dict.get("prev_norm_t")
        if pn is not None:
            if self._prev_norm_t is None:
                self._ensure_lagged_clip_buffers()
            assert self._prev_norm_t is not None
            self._prev_norm_t.copy_(
                torch.as_tensor(pn, dtype=torch.float32, device=self._clip_device).reshape(())
            )
        ls = state_dict.get("lagged_lr_scale_t")
        if ls is not None:
            if self._lagged_lr_scale_t is None:
                self._ensure_lagged_clip_buffers()
            assert self._lagged_lr_scale_t is not None
            self._lagged_lr_scale_t.copy_(
                torch.as_tensor(ls, dtype=torch.float32, device=self._clip_device).reshape(())
            )
        hp = state_dict.get("has_prev_norm_t")
        if hp is not None:
            if self._has_prev_norm_t is None:
                self._ensure_lagged_clip_buffers()
            assert self._has_prev_norm_t is not None
            self._has_prev_norm_t.copy_(
                torch.as_tensor(hp, dtype=torch.bool, device=self._clip_device).reshape(())
            )
        if "has_prev_norm" in state_dict:
            self._has_prev_norm = bool(state_dict["has_prev_norm"])
        if "microstep_idx" in state_dict:
            self._microstep_idx = int(state_dict["microstep_idx"])
        self._awaiting_step_finalize = False
        self._final_step_touched_pids.clear()

    def _ensure_lagged_clip_buffers(self) -> None:
        if self._accum_sq_norm_t is None:
            self._accum_sq_norm_t = torch.zeros((), dtype=torch.float32, device=self._clip_device)
        if self._prev_norm_t is None:
            self._prev_norm_t = torch.zeros((), dtype=torch.float32, device=self._clip_device)
        if self._lagged_lr_scale_t is None:
            self._lagged_lr_scale_t = torch.ones((), dtype=torch.float32, device=self._clip_device)
        if self._step_has_nonfinite_t is None:
            self._step_has_nonfinite_t = torch.zeros(
                (), dtype=torch.float32, device=self._clip_device
            )
        if self._has_prev_norm_t is None:
            self._has_prev_norm_t = torch.zeros((), dtype=torch.bool, device=self._clip_device)

    def _reset_lagged_accum(self) -> None:
        if self._accum_sq_norm_t is not None:
            self._accum_sq_norm_t.zero_()
        if self._step_has_nonfinite_t is not None:
            self._step_has_nonfinite_t.zero_()
        self._awaiting_step_finalize = False
        self._final_step_touched_pids.clear()

    def _accum_and_get_lagged_lr_scale(self, g_used: torch.Tensor) -> torch.Tensor | None:
        """Accumulate param squared norm on-device and return fused 0-D `lr_scale_t` (zero `.item()`)."""
        if not (self.step_in_backward and self.lagged_global_clip):
            return None
        self._ensure_lagged_clip_buffers()
        assert (
            self._accum_sq_norm_t is not None
            and self._lagged_lr_scale_t is not None
            and self._step_has_nonfinite_t is not None
        )
        g_f32 = g_used if g_used.dtype is torch.float32 else g_used.float()
        p_norm = torch.linalg.vector_norm(g_f32)
        is_fin = torch.isfinite(p_norm)
        nf_f = (~is_fin).to(device=self._step_has_nonfinite_t.device, dtype=torch.float32)
        self._step_has_nonfinite_t.copy_(torch.maximum(self._step_has_nonfinite_t, nf_f))
        p_sq = p_norm * p_norm
        f32_max = torch.full_like(p_sq, torch.finfo(torch.float32).max)
        safe_sq = torch.where(
            is_fin,
            torch.where(torch.isfinite(p_sq), p_sq, f32_max),
            torch.zeros_like(p_sq),
        )
        if safe_sq.device != self._accum_sq_norm_t.device:
            safe_sq = safe_sq.to(device=self._accum_sq_norm_t.device)
        self._accum_sq_norm_t.add_(safe_sq)
        base_scale = self._lagged_lr_scale_t
        if base_scale.device != g_used.device:
            base_scale = base_scale.to(device=g_used.device)
        return base_scale * is_fin.to(device=g_used.device, dtype=torch.float32)

    def _finalize_lagged_clip_step(self) -> bool:
        if not (self.step_in_backward and self.lagged_global_clip):
            return False
        self._ensure_lagged_clip_buffers()
        assert (
            self._accum_sq_norm_t is not None
            and self._prev_norm_t is not None
            and self._lagged_lr_scale_t is not None
            and self._step_has_nonfinite_t is not None
            and self._has_prev_norm_t is not None
            and self.max_grad_norm is not None
        )
        raw_norm = torch.sqrt(torch.clamp(self._accum_sq_norm_t, min=0.0))
        safe_norm = torch.where(torch.isfinite(raw_norm), raw_norm, torch.zeros_like(raw_norm))
        prev_norm_old = self._prev_norm_t
        scale_old = self._lagged_lr_scale_t
        if self.lagged_clip_ema_beta > 0.0:
            beta = self.lagged_clip_ema_beta
            ema_norm = beta * prev_norm_old + (1.0 - beta) * safe_norm
            prev_n = torch.where(self._has_prev_norm_t, ema_norm, safe_norm)
        else:
            prev_n = safe_norm
        has_nf = self._step_has_nonfinite_t > 0.0
        new_scale = torch.clamp(float(self.max_grad_norm) / (prev_n + 1e-6), max=1.0)
        self._prev_norm_t.copy_(torch.where(has_nf, prev_norm_old, prev_n))
        self._lagged_lr_scale_t.copy_(torch.where(has_nf, scale_old, new_scale))
        self._has_prev_norm_t.copy_(
            torch.where(has_nf, self._has_prev_norm_t, torch.ones_like(self._has_prev_norm_t))
        )
        self._has_prev_norm = True
        self._last_lagged_norm_t = self._prev_norm_t.clone()
        from .core.plugin import begin_opt_monitor

        mon = self.monitor if self.monitor is not None else getattr(self.optimizer, "monitor", None)
        if mon is not None and getattr(mon, "enabled", True):
            if not getattr(self.optimizer, "_monitor_step_begun", False):
                begin_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
            mon.record_metrics(
                lagged_clip_triggered=(self._lagged_lr_scale_t < 1.0).to(dtype=torch.float32),
                nonfinite_step_flag=self._step_has_nonfinite_t,
            )
        nf_detected = bool(float(cast(float, self._step_has_nonfinite_t.tolist())) > 0.0)
        self._accum_sq_norm_t.zero_()
        self._step_has_nonfinite_t.zero_()
        return nf_detected

    def _maybe_warn_ga_scaling_contract(self) -> None:
        if (
            not self._warned_ga_scaling_contract
            and self.grad_accum > 1
            and self.use_transient_fp32_grad
        ):
            self._warned_ga_scaling_contract = True
            if self.scale_grads_by_inv_ga:
                contract = (
                    "scale_grads_by_inv_ga=True (pass UNSCALED micro-loss.backward(); "
                    "pre-dividing by grad_accum would cause 1/grad_accum^2 double scaling)"
                )
            else:
                contract = (
                    "scale_grads_by_inv_ga=False (pass pre-divided (loss / grad_accum).backward(); "
                    "unscaled micro-losses would inflate accumulated gradients by grad_accum)"
                )
            warnings.warn(
                f"ZipsrEmb32StepController: transient FP32 grad accumulation is active with "
                f"grad_accum={self.grad_accum} and {contract}.",
                UserWarning,
                stacklevel=3,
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
                        if pid in self._final_step_touched_pids:
                            raise RuntimeError(
                                "step_in_backward=True detected consecutive final microsteps without "
                                "an intervening controller.step(); call controller.step() after each "
                                "optimizer step."
                            )
                        self._final_step_touched_pids.add(pid)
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
                        eff_lr_scale_t = self._accum_and_get_lagged_lr_scale(g_override)
                        t.grad = None
                        if hasattr(self.optimizer, "step_single_param"):
                            if eff_lr_scale_t is not None:
                                self.optimizer.step_single_param(
                                    param, grad_override=g_override, lr_scale=eff_lr_scale_t
                                )
                            else:
                                self.optimizer.step_single_param(param, grad_override=g_override)
                        if hasattr(self.optimizer, "prefetch_param"):
                            # Prefetch the preceding parameter in model order (approximate backward order).
                            try:
                                p_pos = self._params.index(param)
                                if p_pos > 0:
                                    self.optimizer.prefetch_param(self._params[p_pos - 1])
                            except ValueError:
                                pass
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

    def register_params(self, params: Iterable[nn.Parameter]) -> list[nn.Parameter]:
        """Track newly unfrozen parameters and attach backward hooks if already active."""
        existing = {id(p) for p in self._params}
        added: list[nn.Parameter] = []
        for p in params:
            if id(p) in existing or not p.requires_grad:
                continue
            existing.add(id(p))
            self._params.append(p)
            self._params_by_id[id(p)] = p
            added.append(p)
        if added and self._hook_handles:
            self.install_backward_hooks()
        return added

    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Track microstep index for `step_in_backward` and DDP sync gating."""
        self._maybe_warn_ga_scaling_contract()
        is_final_ms = self.step_in_backward and (int(microstep_idx) == self.grad_accum - 1)
        if is_final_ms and self._awaiting_step_finalize:
            raise RuntimeError(
                "step_in_backward=True detected consecutive final microsteps without an "
                "intervening controller.step(); call controller.step() after each optimizer step."
            )
        prev_idx = self._microstep_idx
        self._microstep_idx = int(microstep_idx)
        if self.ddp_controller is not None:
            self.ddp_controller.set_sync_microstep(microstep_idx == self.grad_accum - 1)
        try:
            yield
        except BaseException:
            self._reset_lagged_accum()
            raise
        else:
            if is_final_ms:
                self._awaiting_step_finalize = True
        finally:
            self._microstep_idx = prev_idx
            if self.ddp_controller is not None:
                self.ddp_controller.set_sync_microstep(prev_idx == self.grad_accum - 1)

    def accumulate_from_native_grads(self, *, clear_native_grads: bool = True) -> int:
        """Manually fold current `p.grad` tensors into transient FP32 buffers (no hooks needed)."""
        if not self.use_transient_fp32_grad:
            return 0
        self._maybe_warn_ga_scaling_contract()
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
        clip_fn = getattr(self.optimizer, "clip_grad_norm_", None)
        if self.max_grad_norm is not None and callable(clip_fn):
            if self.per_param_clip_norm is not None:
                overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
                for p in self._params:
                    g = (
                        overrides.get(id(p))
                        if isinstance(overrides, dict) and id(p) in overrides
                        else p.grad
                    )
                    if g is not None:
                        self._clip_per_param_inplace(g)
            return clip_fn(float(self.max_grad_norm))
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        active_grads: list[torch.Tensor] = []
        for p in self._params:
            g = (
                overrides.get(id(p))
                if isinstance(overrides, dict) and id(p) in overrides
                else p.grad
            )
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
        self._maybe_warn_ga_scaling_contract()
        if self.step_in_backward:
            if not self._hook_handles:
                raise RuntimeError(
                    "step_in_backward=True requires backward hooks to be installed; "
                    "call install_backward_hooks() before backward()."
                )
            flushed = 0
            try:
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
                    eff_lr_scale_t = self._accum_and_get_lagged_lr_scale(g_f32)
                    if hasattr(self.optimizer, "step_single_param"):
                        if eff_lr_scale_t is not None:
                            self.optimizer.step_single_param(
                                p, grad_override=g_f32, lr_scale=eff_lr_scale_t
                            )
                        else:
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
                    eff_lr_scale_t = self._accum_and_get_lagged_lr_scale(g_src)
                    p.grad = None
                    if hasattr(self.optimizer, "step_single_param"):
                        if eff_lr_scale_t is not None:
                            self.optimizer.step_single_param(
                                p, grad_override=g_src, lr_scale=eff_lr_scale_t
                            )
                        else:
                            self.optimizer.step_single_param(p, grad_override=g_src)
                    self._touched_ids.discard(id(p))
                    flushed += 1
                nf_detected = self._finalize_lagged_clip_step()
                if hasattr(self.optimizer, "flush_async"):
                    self.optimizer.flush_async()
            except BaseException:
                self._reset_lagged_accum()
                raise
            finally:
                self._awaiting_step_finalize = False
                self._final_step_touched_pids.clear()
                self.release_transient_grads(clear_native_grads=set_to_none)
            if nf_detected:
                warnings.warn(
                    "ZipsrEmb32StepController(step_in_backward=True) detected non-finite gradient(s) "
                    "during this step; affected parameter(s) were fused/skipped while earlier "
                    "parameters in backward may have already stepped (half-model step skew). "
                    "Lagged clip scale was held conservatively.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            from .core.plugin import finish_opt_monitor

            if hasattr(self.optimizer, "_global_step"):
                self.optimizer._global_step = int(getattr(self.optimizer, "_global_step", 0)) + 1
            plugins = getattr(self.optimizer, "_plugins", None)
            if plugins:
                from .core.plugin import StepContext

                s_ctx = StepContext(step=int(getattr(self.optimizer, "_global_step", 0)))
                for _plugin in list(plugins.values()):
                    _plugin.on_step_post(self.optimizer, s_ctx)
            mon_sib = (
                self.monitor
                if self.monitor is not None
                else getattr(self.optimizer, "monitor", None)
            )
            if mon_sib is not None and getattr(mon_sib, "enabled", True):
                if not getattr(self.optimizer, "_monitor_step_begun", False):
                    from .core.plugin import begin_opt_monitor

                    begin_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
                finish_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
            out: dict[str, Any] = {
                "step_in_backward": True,
                "grad_norm": None,
                "flushed_params": flushed,
                "nonfinite_detected": nf_detected,
            }
            if self.lagged_global_clip:
                out["grad_norm_tensor"] = self._last_lagged_norm_t
                out["lagged_lr_scale_tensor"] = self._lagged_lr_scale_t
            return out
        if self.use_transient_fp32_grad and self._fp32_grads:
            self.sync_transient_to_params()
        grad_norm: torch.Tensor | None = None
        from .core.plugin import begin_opt_monitor, finish_opt_monitor

        mon = self.monitor if self.monitor is not None else getattr(self.optimizer, "monitor", None)
        mon_on = mon is not None and getattr(mon, "enabled", True)
        try:
            grad_norm = self.clip_grads()
            if mon is not None and mon_on:
                begin_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
                if grad_norm is not None:
                    clip_t = (
                        (grad_norm > float(self.max_grad_norm)).to(dtype=torch.float32)
                        if self.max_grad_norm is not None
                        else None
                    )
                    mon.record_metrics(
                        lagged_clip_triggered=clip_t,
                        nonfinite_step_flag=(~torch.isfinite(grad_norm)).to(dtype=torch.float32),
                    )
            is_nonfinite = grad_norm is not None and not bool(torch.isfinite(grad_norm).item())
            if is_nonfinite:
                if hasattr(self.optimizer, "_global_step"):
                    self.optimizer._global_step = (
                        int(getattr(self.optimizer, "_global_step", 0)) + 1
                    )
                if mon_on:
                    finish_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
            else:
                self.optimizer.step()
        finally:
            if hasattr(self.optimizer, "_monitor_step_begun"):
                self.optimizer._monitor_step_begun = False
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
