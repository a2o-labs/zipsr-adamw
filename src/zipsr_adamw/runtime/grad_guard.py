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
"""Optional NaN/Inf gradient circuit-breaker plugin for eager `ZipSRAdamW.step()`."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist

from .._dtensor import unwrap_local
from ..core.plugin import ParamStepStats, StepContext

_COMPRESSED_SPARSE_LAYOUTS: tuple[Any, ...] = tuple(
    lay
    for name in ("sparse_csr", "sparse_csc", "sparse_bsr", "sparse_bsc")
    if (lay := getattr(torch, name, None)) is not None
)


def _is_float8_dtype(dt: torch.dtype) -> bool:
    return str(dt).startswith("torch.float8")


def _check_not_capturable(optimizer: Any) -> None:
    """Fail closed on CUDAGraph `capturable=True`, active stream capture, or `step_in_backward=True`."""
    if bool(getattr(optimizer, "capturable", False)):
        raise ValueError(
            "NonFiniteGradGuard is incompatible with capturable=True "
            "(CUDA Graph replay cannot branch on host skip_step)."
        )
    for group in getattr(optimizer, "param_groups", ()):
        if isinstance(group, dict) and bool(group.get("capturable", False)):
            raise ValueError(
                "NonFiniteGradGuard is incompatible with param-group capturable=True "
                "(CUDA Graph replay cannot branch on host skip_step)."
            )
    ctrl = getattr(optimizer, "_step_controller", None)
    if ctrl is not None and (
        bool(getattr(ctrl, "step_in_backward", False))
        or getattr(ctrl, "accum_mode", None) == "step_in_backward"
        or bool(getattr(getattr(ctrl, "_backend", None), "step_in_backward", False))
    ):
        raise ValueError(
            "NonFiniteGradGuard is incompatible with step_in_backward=True "
            "(backward-hook steps bypass ZipSRAdamW.step() and on_step_pre)."
        )
    if torch.cuda.is_available():
        try:
            capturing = bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            capturing = False
        if capturing:
            raise ValueError(
                "NonFiniteGradGuard cannot run during active CUDA Graph stream capture "
                "(host .item() sync is forbidden while capturing)."
            )


def _iter_active_grads(optimizer: Any) -> list[torch.Tensor]:
    overrides: dict[int, torch.Tensor] = getattr(optimizer, "_transient_grad_overrides", {}) or {}
    grads: list[torch.Tensor] = []
    for group in getattr(optimizer, "param_groups", ()):
        for p in group.get("params", ()):
            g = overrides.get(id(p), getattr(p, "grad", None))
            if g is not None:
                grads.append(g)
    return grads


def _loss_is_nonfinite(step_ctx: StepContext) -> bool:
    """Check `raw_loss` safely without crashing on complex, `meta`, or `DTensor` losses."""
    raw_loss = step_ctx.metadata.get("raw_loss", step_ctx.loss)
    if raw_loss is None:
        return False
    if isinstance(raw_loss, (int, float)):
        return not math.isfinite(float(raw_loss))
    if isinstance(raw_loss, torch.Tensor):
        t_loc = unwrap_local(raw_loss).detach()
        if t_loc.device.type == "meta" or t_loc.numel() == 0:
            return False
        if torch.is_complex(t_loc):
            t_loc = torch.view_as_real(t_loc)
        if not t_loc.is_floating_point():
            return False
        if _is_float8_dtype(t_loc.dtype):
            t_loc = t_loc.to(dtype=torch.float32)
        return not bool(torch.isfinite(t_loc).all().item())
    return False


def _grads_all_finite(grads: list[torch.Tensor]) -> bool:
    """Single batched L-inf norm finiteness check per (device, dtype) (handles sparse, complex, FP8)."""
    if not grads:
        return True
    by_dev_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for g in grads:
        g_loc = unwrap_local(g)
        if g_loc.layout == torch.sparse_coo:
            g_chk = g_loc.coalesce().values()
        elif g_loc.layout in _COMPRESSED_SPARSE_LAYOUTS:
            g_chk = g_loc.values()
        elif g_loc.is_sparse:
            g_chk = g_loc.coalesce().values()
        else:
            g_chk = g_loc
        if g_chk.device.type == "meta" or g_chk.numel() == 0:
            continue
        if torch.is_complex(g_chk):
            g_chk = torch.view_as_real(g_chk)
        if not g_chk.is_floating_point():
            continue
        if _is_float8_dtype(g_chk.dtype):
            if not bool(torch.isfinite(g_chk.detach().to(dtype=torch.float32)).all().item()):
                return False
            continue
        by_dev_dtype.setdefault((g_chk.device, g_chk.dtype), []).append(g_chk.detach())

    for bucket_grads in by_dev_dtype.values():
        norms = torch._foreach_norm(bucket_grads, ord=float("inf"))
        stacked = torch.stack([n.reshape(()).to(dtype=torch.float32) for n in norms])
        if not bool(torch.isfinite(stacked).all().item()):
            return False
    return True


def _resolve_sync_device(
    optimizer: Any, grads: list[torch.Tensor], process_group: Any
) -> torch.device:
    try:
        backend = str(dist.get_backend(process_group)).lower()
    except Exception:
        backend = ""
    if "nccl" in backend and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    for g in grads:
        g_loc = unwrap_local(g)
        if g_loc.device.type != "meta":
            return g_loc.device
    for group in getattr(optimizer, "param_groups", ()):
        for p in group.get("params", ()):
            p_loc = unwrap_local(p)
            if p_loc.device.type != "meta":
                return p_loc.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _zero_grads_inplace(grads: list[torch.Tensor]) -> None:
    for g in grads:
        g_loc = unwrap_local(g)
        if g_loc.device.type == "meta":
            continue
        if g_loc.layout in _COMPRESSED_SPARSE_LAYOUTS:
            vals = g_loc.values()
            if vals.numel() > 0:
                vals.zero_()
        elif g_loc.is_sparse:
            if g_loc._values().numel() > 0:
                g_loc._values().zero_()
        else:
            g_loc.zero_()


class NonFiniteGradGuard:
    """`ZipSRPlugin` circuit breaker skipping optimizer updates on NaN/Inf grads or loss.

    Applies to eager `ZipSRAdamW.step()` only (not `step_in_backward=True`).
    """

    def __init__(
        self,
        *,
        zero_poisoned_grads: bool = False,
        max_consecutive_skips: int | None = None,
        sync_distributed: bool = True,
        process_group: Any = None,
        name: str = "nonfinite_grad_guard",
    ) -> None:
        if not name or not isinstance(name, str):
            raise ValueError(f"NonFiniteGradGuard.name must be a non-empty string, got {name!r}")
        if max_consecutive_skips is not None and (
            isinstance(max_consecutive_skips, bool)
            or not isinstance(max_consecutive_skips, int)
            or max_consecutive_skips < 1
        ):
            raise ValueError(
                f"max_consecutive_skips must be a positive int or None, got {max_consecutive_skips!r}"
            )
        self.name: str = name
        self.zero_poisoned_grads: bool = bool(zero_poisoned_grads)
        self.max_consecutive_skips: int | None = max_consecutive_skips
        self.sync_distributed: bool = bool(sync_distributed)
        self.process_group: Any = process_group
        self.checked_steps: int = 0
        self.skipped_steps: int = 0
        self.consecutive_skips: int = 0
        self.last_skipped_step: int | None = None

    def on_attach(self, optimizer: Any) -> None:
        try:
            _check_not_capturable(optimizer)
        except ValueError:
            plugins = getattr(optimizer, "_plugins", None)
            if isinstance(plugins, dict) and plugins.get(self.name) is self:
                plugins.pop(self.name, None)
            raise

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        try:
            _check_not_capturable(optimizer)
        except ValueError:
            if hasattr(optimizer, "_global_step"):
                optimizer._global_step = max(0, int(optimizer._global_step) - 1)
            raise
        self.checked_steps += 1
        loss_nonfinite = _loss_is_nonfinite(step_ctx)
        grads = _iter_active_grads(optimizer)
        grads_nonfinite = False if loss_nonfinite else (not _grads_all_finite(grads))
        any_nonfinite = bool(loss_nonfinite or grads_nonfinite)
        if (
            self.sync_distributed
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(self.process_group) > 1
        ):
            sync_dev = _resolve_sync_device(optimizer, grads, self.process_group)
            flag = torch.tensor([1 if any_nonfinite else 0], dtype=torch.int32, device=sync_dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.process_group)
            any_nonfinite = bool(flag.item())
        if any_nonfinite:
            step_ctx.has_nonfinite = True
            step_ctx.skip_step = True
            self.skipped_steps += 1
            self.consecutive_skips += 1
            self.last_skipped_step = int(step_ctx.step)
            if self.zero_poisoned_grads and grads:
                _zero_grads_inplace(grads)
            if (
                self.max_consecutive_skips is not None
                and self.consecutive_skips >= self.max_consecutive_skips
            ):
                if hasattr(optimizer, "_global_step"):
                    optimizer._global_step = max(0, int(optimizer._global_step) - 1)
                raise FloatingPointError(
                    f"NonFiniteGradGuard abort: {self.consecutive_skips} consecutive non-finite "
                    f"steps reached max_consecutive_skips={self.max_consecutive_skips} "
                    f"(last_skipped_step={self.last_skipped_step})."
                )
            return
        self.consecutive_skips = 0

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx

    def state_dict(self) -> dict[str, Any]:
        return {
            "checked_steps": int(self.checked_steps),
            "skipped_steps": int(self.skipped_steps),
            "consecutive_skips": int(self.consecutive_skips),
            "last_skipped_step": self.last_skipped_step,
            "zero_poisoned_grads": bool(self.zero_poisoned_grads),
            "max_consecutive_skips": self.max_consecutive_skips,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "checked_steps" in state:
            self.checked_steps = max(0, int(state["checked_steps"]))
        if "skipped_steps" in state:
            self.skipped_steps = max(0, int(state["skipped_steps"]))
        if "consecutive_skips" in state:
            self.consecutive_skips = max(0, int(state["consecutive_skips"]))
        if "last_skipped_step" in state:
            ls = state["last_skipped_step"]
            self.last_skipped_step = int(ls) if ls is not None else None
        if "zero_poisoned_grads" in state:
            self.zero_poisoned_grads = bool(state["zero_poisoned_grads"])
        if "max_consecutive_skips" in state:
            mc = state["max_consecutive_skips"]
            if mc is not None and (isinstance(mc, bool) or not isinstance(mc, int) or mc < 1):
                raise ValueError(f"Invalid max_consecutive_skips in state_dict: {mc!r}")
            self.max_consecutive_skips = mc

    def on_detach(self, optimizer: Any) -> None:
        del optimizer


def attach_nonfinite_grad_guard(
    optimizer: Any,
    *,
    zero_poisoned_grads: bool = False,
    max_consecutive_skips: int | None = None,
    sync_distributed: bool = True,
    process_group: Any = None,
    name: str = "nonfinite_grad_guard",
) -> NonFiniteGradGuard:
    """Attach a `NonFiniteGradGuard` plugin to an eager (non-capturable) `ZipSRAdamW` optimizer."""
    _check_not_capturable(optimizer)
    guard = NonFiniteGradGuard(
        zero_poisoned_grads=zero_poisoned_grads,
        max_consecutive_skips=max_consecutive_skips,
        sync_distributed=sync_distributed,
        process_group=process_group,
        name=name,
    )
    optimizer.register_plugin(guard)
    return guard


__all__ = [
    "NonFiniteGradGuard",
    "attach_nonfinite_grad_guard",
]
