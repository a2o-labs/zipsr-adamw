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
"""PyTorch FSDP2 post-reduce-scatter `step_in_backward` controller with zero-sync AGC.

Key invariants:
  - Runs hooks strictly post-reduce-scatter on `post_reduce_stream` (GPU-resident) or with
    explicit `wait_stream` / `record_stream` / `set_post_optim_event` fencing (`CPUOffloadZipSR`).
  - Zero `.item()` host syncs and zero cross-rank collectives inside backward hooks:
    - `clip_mode="agc_row"` is mathematically `Shard(0)`-invariant with zero collectives.
    - `clip_mode="ema_norm"` maintains persistent 0-D device tensors `ema_grad_norm` and
      `ema_norm_step` inside `optimizer.state[param]`, bounded against outlier spikes.
  - Enforces all 10 fail-closed guards against incompatible modes (`torch.compile`,
    enabled `GradScaler`, global `max_grad_norm`, `DDP`, non-FSDP2 module, double CPU offload,
    `Partial` DTensor grads, non-`Shard(0)` under strict `agc_row`, tied weights auto-deferred
    to `finish_step()`, and non-subclass `state_format` on `DTensor`).
  - Runs 1 single scalar `all_reduce(MAX)` inside `finish_step()` to catch rank-local NaN skips.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Iterator
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn

from .._device import get_device_module, is_accelerator_tensor
from .._dtensor import is_dtensor as _is_dtensor
from .._dtensor import unwrap_local as _unwrap_local
from ..runtime.host_dma import create_device_stream
from .cpu_offload import CPUOffloadZipSR

ClipMode = Literal["agc_row", "ema_norm", "per_param_norm", "none"]
NonFinitePolicy = Literal["raise", "warn"]


def _is_partial_placement(pl: Any) -> bool:
    try:
        from torch.distributed.tensor.placement_types import Partial

        if isinstance(pl, Partial):
            return True
    except Exception:
        pass
    return type(pl).__name__ == "Partial"


def _is_non_zero_shard_placement(pl: Any) -> int | None:
    """Return shard dim if `pl` is `Shard(dim)` with `dim != 0`, else None."""
    try:
        from torch.distributed.tensor.placement_types import Shard

        if isinstance(pl, Shard):
            dim = int(pl.dim)
            return dim if dim != 0 else None
    except Exception:
        pass
    if type(pl).__name__ == "Shard" and hasattr(pl, "dim"):
        dim = int(pl.dim)
        return dim if dim != 0 else None
    return None


def _base_optimizer(opt: Any) -> Any:
    return opt.base_optimizer if isinstance(opt, CPUOffloadZipSR) else opt


class ZeroSyncInBackwardClipper:
    """Device-resident, zero-`.item()` per-parameter gradient clipper with NaN fuse."""

    def __init__(
        self,
        *,
        clip_mode: ClipMode = "agc_row",
        agc_clip_factor: float = 0.02,
        agc_eps: float = 1e-3,
        agc_exempt_1d: bool = True,
        ema_beta: float = 0.99,
        ema_clip_mult: float = 3.0,
        ema_warmup_steps: int = 10,
        ema_min_norm: float = 1e-3,
        per_param_clip_norm: float | None = None,
    ) -> None:
        if clip_mode not in ("agc_row", "ema_norm", "per_param_norm", "none"):
            raise ValueError(f"Unsupported clip_mode={clip_mode!r}")
        if clip_mode == "per_param_norm" and (
            per_param_clip_norm is None or float(per_param_clip_norm) <= 0.0
        ):
            raise ValueError("clip_mode='per_param_norm' requires per_param_clip_norm > 0")
        self.clip_mode: ClipMode = clip_mode
        self.agc_clip_factor = float(agc_clip_factor)
        self.agc_eps = float(agc_eps)
        self.agc_exempt_1d = bool(agc_exempt_1d)
        self.ema_beta = float(ema_beta)
        self.ema_clip_mult = float(ema_clip_mult)
        self.ema_warmup_steps = int(ema_warmup_steps)
        self.ema_min_norm = float(ema_min_norm)
        self.per_param_clip_norm = (
            float(per_param_clip_norm) if per_param_clip_norm is not None else None
        )

    def _clip_agc_row(
        self,
        w_local: torch.Tensor,
        g_local: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_f32 = g_local.detach().to(dtype=torch.float32)
        if g_local.ndim <= 1:
            g_norm = torch.linalg.vector_norm(g_f32, ord=2)
            is_fin = torch.isfinite(g_norm)
            if self.agc_exempt_1d:
                safe_g = torch.where(is_fin, g_local.detach(), torch.zeros_like(g_local))
                return safe_g, is_fin
            w_norm = torch.clamp(
                torch.linalg.vector_norm(w_local.detach().to(dtype=torch.float32), ord=2),
                min=self.agc_eps,
            )
            max_norm = self.agc_clip_factor * w_norm
            scale = torch.clamp(max_norm / (g_norm + 1e-6), max=1.0)
            clipped = (g_f32 * scale).to(dtype=g_local.dtype)
            return torch.where(is_fin, clipped, torch.zeros_like(g_local)), is_fin

        dims = tuple(range(1, g_local.ndim))
        w_norm_r = torch.clamp(
            torch.linalg.vector_norm(
                w_local.detach().to(dtype=torch.float32), ord=2, dim=dims, keepdim=True
            ),
            min=self.agc_eps,
        )
        g_norm_r = torch.linalg.vector_norm(g_f32, ord=2, dim=dims, keepdim=True)
        is_fin = torch.isfinite(g_norm_r).all()
        max_norm_r = self.agc_clip_factor * w_norm_r
        scale_r = torch.clamp(max_norm_r / (g_norm_r + 1e-6), max=1.0)
        clipped = (g_f32 * scale_r).to(dtype=g_local.dtype)
        return torch.where(is_fin, clipped, torch.zeros_like(g_local)), is_fin

    def _clip_ema_norm(
        self,
        g_local: torch.Tensor,
        opt_state: dict[str, Any],
        *,
        world_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = g_local.device
        g_f32 = g_local.detach().to(dtype=torch.float32)
        g_norm = torch.linalg.vector_norm(g_f32, ord=2)
        is_fin = torch.isfinite(g_norm)

        ema_slot = opt_state.get("ema_grad_norm")
        step_slot = opt_state.get("ema_norm_step")
        if isinstance(ema_slot, torch.Tensor):
            ema_prev = ema_slot.to(device=dev, dtype=torch.float32)
        else:
            ema_prev = torch.full((), self.ema_min_norm, dtype=torch.float32, device=dev)
            ema_slot = ema_prev
            opt_state["ema_grad_norm"] = ema_slot
        if isinstance(step_slot, torch.Tensor):
            ema_step = step_slot.to(device=dev, dtype=torch.int64)
        else:
            ema_step = torch.zeros((), dtype=torch.int64, device=dev)
            step_slot = ema_step
            opt_state["ema_norm_step"] = step_slot
        eff_ws = (
            int(world_size)
            if world_size is not None
            else (
                int(dist.get_world_size()) if (dist.is_available() and dist.is_initialized()) else 1
            )
        )
        opt_state["ema_world_size"] = eff_ws

        step_inc = is_fin.to(dtype=torch.int64)
        step_next = ema_step + step_inc
        step_slot.copy_(step_next.to(device=step_slot.device, dtype=step_slot.dtype))
        is_step1 = is_fin & (step_next == 1)
        in_warmup = step_next <= self.ema_warmup_steps

        thresh = self.ema_clip_mult * torch.clamp(ema_prev, min=self.ema_min_norm)
        raw_scale = torch.clamp(thresh / (g_norm + 1e-6), max=1.0)
        scale = torch.where(in_warmup, torch.ones_like(g_norm), raw_scale)

        ema_target_warm = torch.where(is_fin, g_norm, ema_prev)
        ema_target_post = torch.where(is_fin, torch.minimum(g_norm, thresh), ema_prev)
        ema_target = torch.where(in_warmup, ema_target_warm, ema_target_post)
        ema_step1 = torch.where(is_fin, g_norm, torch.full_like(g_norm, self.ema_min_norm))
        ema_next_cand = torch.where(
            is_step1,
            ema_step1,
            self.ema_beta * ema_prev + (1.0 - self.ema_beta) * ema_target,
        )
        # Strict IEEE-754 hold on non-finite steps (avoids 0.9*x + 0.1*x 1-ULP drift).
        ema_next = torch.where(is_fin, ema_next_cand, ema_prev)
        ema_slot.copy_(ema_next.to(device=ema_slot.device, dtype=ema_slot.dtype))

        clipped = (g_f32 * scale).to(dtype=g_local.dtype)
        return torch.where(is_fin, clipped, torch.zeros_like(g_local)), is_fin

    def clip(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        *,
        opt_state: dict[str, Any] | None = None,
        mode_override: ClipMode | None = None,
        world_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clip local shard gradient with zero host sync; returns `(clipped_grad, is_finite_0d)`."""
        mode: ClipMode = self.clip_mode if mode_override is None else mode_override
        w_loc = _unwrap_local(param)
        g_loc = _unwrap_local(grad)

        if mode == "agc_row":
            return self._clip_agc_row(w_loc, g_loc)
        if mode == "ema_norm":
            if opt_state is None:
                opt_state = {}
            return self._clip_ema_norm(g_loc, opt_state, world_size=world_size)
        if mode == "per_param_norm":
            assert self.per_param_clip_norm is not None
            g_f32 = g_loc.detach().to(dtype=torch.float32)
            g_norm = torch.linalg.vector_norm(g_f32, ord=2)
            is_fin = torch.isfinite(g_norm)
            scale = torch.clamp(self.per_param_clip_norm / (g_norm + 1e-6), max=1.0)
            clipped = (g_f32 * scale).to(dtype=g_loc.dtype)
            return torch.where(is_fin, clipped, torch.zeros_like(g_loc)), is_fin

        g_norm = torch.linalg.vector_norm(g_loc.detach().to(dtype=torch.float32), ord=2)
        is_fin = torch.isfinite(g_norm)
        safe_g = torch.where(is_fin, g_loc.detach(), torch.zeros_like(g_loc))
        return safe_g, is_fin


def _check_not_compiled(root_module: nn.Module) -> None:
    if (
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    ):
        raise RuntimeError(
            "FSDP2StepInBackwardController is incompatible with torch.compile / compiled_autograd "
            "because in-backward Triton weight mutation and sharded_param.grad=None violate AOTAutograd capture."
        )
    dynamo_mod = getattr(torch, "_dynamo", None)
    if dynamo_mod is not None:
        cfg = getattr(dynamo_mod, "config", None)
        if bool(getattr(cfg, "compiled_autograd", False)):
            raise RuntimeError(
                "FSDP2StepInBackwardController is incompatible with torch.compile / compiled_autograd "
                "because in-backward Triton weight mutation and sharded_param.grad=None violate AOTAutograd capture."
            )
        eval_frame = getattr(dynamo_mod, "eval_frame", None)
        opt_mod_cls = (
            getattr(eval_frame, "OptimizedModule", None) if eval_frame is not None else None
        )
        if opt_mod_cls is not None:
            if isinstance(root_module, opt_mod_cls) or any(
                isinstance(m, opt_mod_cls) for m in root_module.modules()
            ):
                raise RuntimeError(
                    "FSDP2StepInBackwardController is incompatible with torch.compile / compiled_autograd "
                    "because in-backward Triton weight mutation and sharded_param.grad=None violate AOTAutograd capture."
                )


def _is_scaler_enabled(scaler: Any) -> bool:
    if scaler is None:
        return False
    is_en = getattr(scaler, "is_enabled", None)
    if callable(is_en):
        return bool(is_en())
    return bool(is_en)


class FSDP2StepInBackwardController:
    """Post-reduce-scatter `step_in_backward` orchestrator for PyTorch `FSDP2` (`fully_shard`)."""

    def __init__(
        self,
        root_module: nn.Module,
        optimizer: Any,
        *,
        grad_accum: int = 1,
        clip_mode: ClipMode = "agc_row",
        agc_clip_factor: float = 0.02,
        agc_eps: float = 1e-3,
        agc_exempt_1d: bool = True,
        ema_beta: float = 0.99,
        ema_clip_mult: float = 3.0,
        ema_warmup_steps: int = 10,
        ema_min_norm: float = 1e-3,
        per_param_clip_norm: float | None = None,
        strict_shard_invariant: bool = True,
        on_nonfinite: NonFinitePolicy = "raise",
        scaler: Any = None,
        global_max_grad_norm: float | None = None,
        process_group: Any | None = None,
        install_hooks_now: bool = True,
    ) -> None:
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if on_nonfinite not in ("raise", "warn"):
            raise ValueError(f"on_nonfinite must be 'raise' or 'warn', got {on_nonfinite!r}")

        self.root_module = root_module
        self.optimizer = optimizer
        self.grad_accum = int(grad_accum)
        self.strict_shard_invariant = bool(strict_shard_invariant)
        self.on_nonfinite: NonFinitePolicy = on_nonfinite
        self.process_group = process_group
        self.clipper = ZeroSyncInBackwardClipper(
            clip_mode=clip_mode,
            agc_clip_factor=agc_clip_factor,
            agc_eps=agc_eps,
            agc_exempt_1d=agc_exempt_1d,
            ema_beta=ema_beta,
            ema_clip_mult=ema_clip_mult,
            ema_warmup_steps=ema_warmup_steps,
            ema_min_norm=ema_min_norm,
            per_param_clip_norm=per_param_clip_norm,
        )

        # Guards #1 - #6, #10 run eagerly at construction.
        _check_not_compiled(root_module)

        # Guard #2: enabled GradScaler
        opt_scaler = getattr(optimizer, "_grad_scaler", None) or getattr(
            _base_optimizer(optimizer), "_grad_scaler", None
        )
        if _is_scaler_enabled(scaler) or _is_scaler_enabled(opt_scaler):
            raise ValueError(
                "FSDP2 step_in_backward cannot be combined with an enabled GradScaler "
                "(requires global post-backward unscale and inf check). Use BF16 without GradScaler."
            )

        # Guard #3: global max_grad_norm
        if global_max_grad_norm is not None:
            raise ValueError(
                "Global max_grad_norm is incompatible with step_in_backward; "
                "select clip_mode='agc_row' or 'ema_norm'."
            )

        # Reject conflicting optimizer._step_controller (e.g., build_zipsr_adamw with grad_accum >= 5).
        base_opt_pre = _base_optimizer(optimizer)
        if getattr(base_opt_pre, "_step_controller", None) is not None:
            raise ValueError(
                "FSDP2StepInBackwardController cannot be attached when optimizer._step_controller "
                "is already active (causes dual post_accumulate_grad_hook starvation). Pass "
                "create_step_controller=False to build_zipsr_adamw()."
            )

        # Guard #4: DDP
        ddp_cls = nn.parallel.DistributedDataParallel
        if isinstance(root_module, ddp_cls) or any(
            isinstance(m, ddp_cls) for m in root_module.modules()
        ):
            raise ValueError(
                "DDP fires post_accumulate_grad_hook before bucket all-reduce. "
                "Use FSDP2 (fully_shard) or DDPTransientFP32GradController without step_in_backward."
            )

        # Guard #5: must be FSDP2 module
        if not hasattr(root_module, "set_requires_gradient_sync") or not hasattr(
            root_module, "set_post_optim_event"
        ):
            raise TypeError(
                "root_module must be wrapped with PyTorch FSDP2 (torch.distributed.fsdp.fully_shard)."
            )

        # Collect parameters including duplicates for Guard #9 (tied weights)
        all_named = list(root_module.named_parameters(remove_duplicate=False))
        unique_params: list[nn.Parameter] = []
        id_counts: dict[int, int] = {}
        storage_ids: dict[tuple[int, int, str], list[int]] = {}
        for _name, p in all_named:
            if not p.requires_grad:
                continue
            pid = id(p)
            id_counts[pid] = id_counts.get(pid, 0) + 1
            if id_counts[pid] == 1:
                unique_params.append(p)
                p_loc = _unwrap_local(p)
                try:
                    ptr = int(p_loc.untyped_storage().data_ptr())
                    nbytes = int(p_loc.untyped_storage().nbytes())
                    skey = (ptr, nbytes, str(p_loc.device))
                    if nbytes > 0:
                        storage_ids.setdefault(skey, []).append(pid)
                except Exception:
                    pass

        self._all_params: list[nn.Parameter] = unique_params

        # Guard #6: Double CPU offload conflict (allow pure-CPU gloo where params live on CPU natively).
        has_cpu_params = any(_unwrap_local(p).device.type == "cpu" for p in self._all_params)
        is_cpu_mesh = any(
            _is_dtensor(p) and getattr(getattr(p, "device_mesh", None), "device_type", "") == "cpu"
            for p in self._all_params
        )
        is_pure_cpu_gloo = is_cpu_mesh or (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_backend(group=self.process_group) == "gloo"
            and not (
                torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())
            )
        )
        if isinstance(optimizer, CPUOffloadZipSR) and has_cpu_params and not is_pure_cpu_gloo:
            raise ValueError(
                "Cannot combine FSDP2 CPUOffloadPolicy with CPUOffloadZipSR; choose one offload layer."
            )
        if has_cpu_params and not isinstance(optimizer, CPUOffloadZipSR) and not is_pure_cpu_gloo:
            warnings.warn(
                "FSDP2 CPUOffloadPolicy with post_accumulate_grad_hooks forces synchronous "
                "non_blocking=False D2H copies per parameter in PyTorch FSDP2.",
                UserWarning,
                stacklevel=2,
            )

        # Guard #10: state_format != "subclass" on DTensor
        base_opt = base_opt_pre
        has_dtensor = any(_is_dtensor(p) for p in self._all_params)
        if (
            has_dtensor
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(group=self.process_group) > 1
        ):
            non_dt = [p for p in self._all_params if not _is_dtensor(p)]
            if non_dt:
                raise ValueError(
                    f"FSDP2StepInBackwardController found {len(non_dt)} non-DTensor trainable parameter(s) "
                    "on an FSDP2 module (likely ignored_params); unsharded params would step on unreduced local gradients."
                )
        opt_fmt = str(getattr(base_opt, "state_format", ""))
        if has_dtensor and (opt_fmt == "flat" or opt_fmt != "subclass"):
            raise ValueError(
                "FSDP2 DTensor step_in_backward requires state_format='auto' or 'subclass' (ZipSRState4Bit)."
            )

        # Guard #9: Tied weights auto-deferred to finish_step()
        tied_ids: set[int] = {pid for pid, cnt in id_counts.items() if cnt > 1}
        for pids in storage_ids.values():
            if len(pids) > 1:
                tied_ids.update(pids)
        self._tied_param_ids: set[int] = tied_ids

        # Guard #8: Non-Shard(0) placement under agc_row (and 1D Shard(0) when agc_exempt_1d=False)
        self._param_clip_mode: dict[int, ClipMode] = {}
        warned_non_shard0 = False
        for p in self._all_params:
            mode_p: ClipMode = self.clipper.clip_mode
            if mode_p == "agc_row" and _is_dtensor(p):
                if _unwrap_local(p).ndim < 2 and not self.clipper.agc_exempt_1d:
                    has_shard0 = any(
                        getattr(pl, "dim", None) == 0 and type(pl).__name__ == "Shard"
                        for pl in getattr(p, "placements", ())
                    )
                    if has_shard0:
                        if self.strict_shard_invariant:
                            raise ValueError(
                                "clip_mode='agc_row' with agc_exempt_1d=False is not Shard(0)-invariant on 1D DTensor parameters."
                            )
                        mode_p = "ema_norm"
                elif _unwrap_local(p).ndim >= 2:
                    bad_dim: int | None = None
                    for pl in p.placements:  # type: ignore[attr-defined]
                        bd = _is_non_zero_shard_placement(pl)
                        if bd is not None:
                            bad_dim = bd
                            break
                    if bad_dim is not None:
                        if self.strict_shard_invariant:
                            raise ValueError(
                                f"clip_mode='agc_row' requires Shard(0) placement on 2D+ parameters; "
                                f"found Shard({bad_dim}). Use clip_mode='ema_norm' or strict_shard_invariant=False."
                            )
                        if not warned_non_shard0:
                            warned_non_shard0 = True
                            warnings.warn(
                                f"Falling back to clip_mode='ema_norm' for Shard({bad_dim}) parameter "
                                "because strict_shard_invariant=False.",
                                UserWarning,
                                stacklevel=2,
                            )
                        mode_p = "ema_norm"
            self._param_clip_mode[id(p)] = mode_p

        self._hook_handles: list[Any] = []
        self._step_enabled: bool = False
        self._awaiting_finish_step: bool = False
        self._sync_stack: list[bool] = []
        self._stepped_this_iter: set[int] = set()
        self._last_optim_event: Any = None
        self._last_optim_events: dict[tuple[str, int], Any] = {}
        self._optim_streams: dict[tuple[str, int], Any] = {}
        self._local_nonfinite_count: torch.Tensor | None = None
        self._nonfinite_dev: torch.device | None = None

        if install_hooks_now:
            self.install_hooks()

    def _get_nonfinite_counter(self, device: torch.device) -> torch.Tensor:
        if self._local_nonfinite_count is None or self._local_nonfinite_count.device != device:
            self._local_nonfinite_count = torch.zeros((), dtype=torch.int64, device=device)
            self._nonfinite_dev = device
        return self._local_nonfinite_count

    def _get_optim_stream(self, device: torch.device) -> Any:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        st = self._optim_streams.get(key)
        if st is None:
            st = create_device_stream(device)
            self._optim_streams[key] = st
        return st

    def _step_one_sharded_param(self, sharded_param: nn.Parameter) -> None:
        grad = sharded_param.grad
        if grad is None:
            return
        # Guard #7: reject unreduced Partial DTensor gradients
        if _is_dtensor(grad):
            for pl in grad.placements:  # type: ignore[attr-defined]
                if _is_partial_placement(pl):
                    raise RuntimeError(
                        "Received unreduced Partial DTensor gradient in FSDP2 step_in_backward hook."
                    )

        pid = id(sharded_param)
        if pid in self._stepped_this_iter:
            return
        p_loc = _unwrap_local(sharded_param)
        g_loc = _unwrap_local(grad)
        dev = p_loc.device
        mode_p = self._param_clip_mode.get(pid, self.clipper.clip_mode)

        use_separate_stream = isinstance(self.optimizer, CPUOffloadZipSR) and is_accelerator_tensor(
            p_loc
        )
        # Compute per-param Shard(0) degree (supports 2D HSDP (Replicate, Shard(0))).
        eff_ws = 1
        if _is_dtensor(sharded_param):
            mesh = getattr(sharded_param, "device_mesh", None)
            pls = getattr(sharded_param, "placements", ())
            if mesh is not None and pls:
                shard_deg = 1
                for m_dim, pl in enumerate(pls):
                    if type(pl).__name__ == "Shard" and int(pl.dim) == 0:
                        shard_deg *= int(mesh.size(m_dim))
                eff_ws = max(1, shard_deg)
        elif dist.is_available() and dist.is_initialized():
            eff_ws = int(dist.get_world_size(group=self.process_group))
        if use_separate_stream:
            mod = get_device_module(dev)
            rs_stream = mod.current_stream(dev)
            optim_stream = self._get_optim_stream(dev)
            optim_stream.wait_stream(rs_stream)
            if hasattr(g_loc, "record_stream"):
                g_loc.record_stream(optim_stream)
            with mod.stream(optim_stream):
                opt_st = self.optimizer.state.setdefault(sharded_param, {})
                clipped_g, is_fin = self.clipper.clip(
                    sharded_param, grad, opt_state=opt_st, mode_override=mode_p, world_size=eff_ws
                )
                cnt = self._get_nonfinite_counter(dev)
                cnt.add_((~is_fin).to(dtype=torch.int64))
                lr_scale = is_fin.to(dtype=torch.float32)
                self.optimizer.step_single_param(
                    sharded_param, grad_override=clipped_g, lr_scale=lr_scale
                )
                ev = optim_stream.record_event()
                idx = int(dev.index if dev.index is not None else mod.current_device())
                self._last_optim_events[(dev.type, idx)] = ev
                self._last_optim_event = ev
        else:
            # GPU-resident default: run directly on active post_reduce_stream (record_stream protects custom all_reduce_hook).
            if is_accelerator_tensor(p_loc) and hasattr(g_loc, "record_stream"):
                mod = get_device_module(dev)
                g_loc.record_stream(mod.current_stream(dev))
            opt_st = self.optimizer.state.setdefault(sharded_param, {})
            clipped_g, is_fin = self.clipper.clip(
                sharded_param, grad, opt_state=opt_st, mode_override=mode_p, world_size=eff_ws
            )
            cnt = self._get_nonfinite_counter(dev)
            cnt.add_((~is_fin).to(dtype=torch.int64))
            lr_scale = is_fin.to(dtype=torch.float32)
            self.optimizer.step_single_param(
                sharded_param, grad_override=clipped_g, lr_scale=lr_scale
            )

        sharded_param.grad = None
        self._stepped_this_iter.add(pid)

    def _make_fsdp2_hook(self, param: nn.Parameter) -> Any:
        def _hook(p: torch.Tensor) -> None:
            if not self._step_enabled:
                return
            _check_not_compiled(self.root_module)
            self._step_one_sharded_param(param)

        return _hook

    def install_hooks(self) -> None:
        """Install post-reduce-scatter hooks on all non-tied trainable parameters."""
        self.remove_hooks()
        _check_not_compiled(self.root_module)
        for p in self._all_params:
            if id(p) in self._tied_param_ids:
                continue
            if hasattr(p, "register_post_accumulate_grad_hook"):
                self._hook_handles.append(
                    p.register_post_accumulate_grad_hook(self._make_fsdp2_hook(p))
                )

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Toggle FSDP2 `set_requires_gradient_sync` and hook stepping across `grad_accum`."""
        ms_i = int(microstep_idx)
        if not (0 <= ms_i < self.grad_accum):
            raise ValueError(
                f"microstep_idx must be in [0, {self.grad_accum}), got {microstep_idx}"
            )
        is_final = ms_i == (self.grad_accum - 1)
        if is_final and self._awaiting_finish_step:
            raise RuntimeError(
                "FSDP2StepInBackwardController detected consecutive final microsteps without "
                "an intervening finish_step(); call finish_step() after each optimizer step."
            )
        prev_enabled = self._step_enabled
        # Preserve outer requires_gradient_sync state across nested contexts (do not clobber no_sync()).
        prev_sync = self._sync_stack[-1] if self._sync_stack else True
        if not self._sync_stack:
            get_st = getattr(self.root_module, "_get_fsdp_state", None)
            if callable(get_st):
                try:
                    pg = get_st()._fsdp_param_group
                    if pg is not None and hasattr(pg, "reduce_grads"):
                        prev_sync = bool(pg.reduce_grads)
                except Exception:
                    pass
        self._sync_stack.append(is_final)
        self._step_enabled = is_final
        self.root_module.set_requires_gradient_sync(is_final)  # type: ignore[operator]
        try:
            yield
        except BaseException:
            # Clean up unstepped grads and partial backward state so next clean step never corrupts.
            for p in self._all_params:
                if id(p) not in self._stepped_this_iter and p.grad is not None:
                    p.grad = None
            self._stepped_this_iter.clear()
            self._awaiting_finish_step = False
            if self._local_nonfinite_count is not None:
                self._local_nonfinite_count.zero_()
            raise
        else:
            if is_final:
                self._awaiting_finish_step = True
        finally:
            self._step_enabled = prev_enabled
            if self._sync_stack:
                self._sync_stack.pop()
            self.root_module.set_requires_gradient_sync(prev_sync)  # type: ignore[operator]

    def finish_step(self) -> dict[str, Any]:
        """Flush deferred tied params, register post-optim event, and run 1-scalar health check."""
        flushed_deferred = 0
        try:
            for p in self._all_params:
                if id(p) in self._stepped_this_iter:
                    continue
                if p.grad is not None:
                    self._step_one_sharded_param(p)
                    flushed_deferred += 1

            if self._last_optim_events:
                for ev in self._last_optim_events.values():
                    self.root_module.set_post_optim_event(ev)  # type: ignore[operator]
                self._last_optim_events.clear()
                self._last_optim_event = None
            elif self._last_optim_event is not None:
                self.root_module.set_post_optim_event(self._last_optim_event)  # type: ignore[operator]
                self._last_optim_event = None

            global_nonfinite = 0
            if self._local_nonfinite_count is not None:
                cnt_buf = self._local_nonfinite_count.clone()
                if (
                    dist.is_available()
                    and dist.is_initialized()
                    and dist.get_world_size(group=self.process_group) > 1
                ):
                    dist.all_reduce(cnt_buf, op=dist.ReduceOp.MAX, group=self.process_group)
                global_nonfinite = int(cnt_buf.item())
                self._local_nonfinite_count.zero_()

            stepped_count = len(self._stepped_this_iter)
            self._stepped_this_iter.clear()
            self._step_enabled = False
            base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
            if hasattr(self.optimizer, "_global_step"):
                self.optimizer._global_step = int(getattr(self.optimizer, "_global_step", 0)) + 1
            if base_opt is not self.optimizer and hasattr(base_opt, "_global_step"):
                base_opt._global_step = int(getattr(base_opt, "_global_step", 0)) + 1
            if stepped_count > 0:
                from ..core.plugin import finish_opt_monitor

                finish_opt_monitor(
                    base_opt,
                    fallback_monitor=getattr(self.optimizer, "monitor", None),
                )

            lingering = [p for p in self._all_params if p.grad is not None]
            if lingering:
                for p in lingering:
                    p.grad = None
                raise RuntimeError(
                    f"FSDP2StepInBackwardController found {len(lingering)} lingering sharded_param.grad "
                    "references after finish_step()."
                )

            if global_nonfinite > 0:
                msg = (
                    "Non-finite gradient detected during FSDP2 step_in_backward; "
                    "model shards may have diverged across ranks — reload last checkpoint."
                )
                if self.on_nonfinite == "raise":
                    raise RuntimeError(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

            return {
                "stepped_params": stepped_count,
                "deferred_params": flushed_deferred,
                "nonfinite_shards": global_nonfinite,
            }
        finally:
            self._step_enabled = False
            self._awaiting_finish_step = False
            self._stepped_this_iter.clear()
            base_opt_fin = getattr(self.optimizer, "base_optimizer", self.optimizer)
            if hasattr(base_opt_fin, "_monitor_step_begun"):
                base_opt_fin._monitor_step_begun = False
            if base_opt_fin is not self.optimizer and hasattr(
                self.optimizer, "_monitor_step_begun"
            ):
                self.optimizer._monitor_step_begun = False


def validate_or_rescale_ema_norm_for_world_size(
    state_dict: dict[str, Any],
    *,
    target_world_size: int,
    source_world_size: int | None = None,
    mode: Literal["rescale", "reset", "raise"] = "rescale",
) -> dict[str, Any]:
    """Handle shard-local `ema_grad_norm` across FSDP2 DCP resharding world-size changes.

    Because `||g_shard||_2` scales approximately as `sqrt(W_src / W_dst)` under `Shard(0)`,
    resuming an `ema_norm` checkpoint on a different `world_size` rescales `ema_grad_norm`
    by `sqrt(W_src / W_dst)` (or resets/raises per `mode`).
    """
    if int(target_world_size) < 1:
        raise ValueError(f"target_world_size must be >= 1, got {target_world_size}")
    if source_world_size is not None and int(source_world_size) < 1:
        raise ValueError(f"source_world_size must be >= 1, got {source_world_size}")
    if mode not in ("rescale", "reset", "raise"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'rescale', 'reset', or 'raise'.")

    meta = state_dict.get("zipsr_meta")
    state_map = state_dict.get("state", {})
    has_ema = any(isinstance(st, dict) and "ema_grad_norm" in st for st in state_map.values())
    if not has_ema:
        return state_dict

    recorded_ws: int | None = None
    if isinstance(meta, dict) and meta.get("ema_world_size") is not None:
        recorded_ws = int(meta["ema_world_size"])
    per_param_ws = sorted(
        {
            int(st["ema_world_size"])
            for st in state_map.values()
            if isinstance(st, dict)
            and "ema_grad_norm" in st
            and st.get("ema_world_size") is not None
        }
    )
    if recorded_ws is None and len(per_param_ws) == 1:
        recorded_ws = per_param_ws[0]

    # Guard against accidental double-rescaling when caller passes explicit source_world_size twice.
    if (
        source_world_size is not None
        and recorded_ws is not None
        and int(recorded_ws) == int(target_world_size)
        and int(recorded_ws) != int(source_world_size)
    ):
        return state_dict

    src_ws = source_world_size
    if src_ws is None:
        if recorded_ws is not None:
            src_ws = recorded_ws
        elif len(per_param_ws) > 1:
            raise ValueError(
                f"Conflicting per-param ema_world_size values in checkpoint: {per_param_ws}. "
                "Pass source_world_size=... explicitly."
            )
    if src_ws is None:
        if mode == "raise":
            raise ValueError(
                "Checkpoint contains shard-local ema_grad_norm but lacks ema_world_size metadata. "
                "Pass source_world_size=... explicitly or use mode='reset'/'rescale'."
            )
        return state_dict
    if int(src_ws) < 1:
        raise ValueError(f"source_world_size must be >= 1, got {src_ws}")
    if int(src_ws) == int(target_world_size):
        return state_dict

    if mode == "raise":
        raise ValueError(
            f"DCP ema_grad_norm world_size mismatch: checkpoint={src_ws} vs target={target_world_size}. "
            "Pass mode='rescale' or mode='reset' to adapt shard-local EMA gradient norms."
        )

    scale = math.sqrt(float(src_ws) / float(target_world_size))
    for st in state_map.values():
        if not isinstance(st, dict) or "ema_grad_norm" not in st:
            continue
        ema_t = st["ema_grad_norm"]
        if isinstance(ema_t, torch.Tensor):
            if mode == "rescale":
                st["ema_grad_norm"] = ema_t.detach().to(dtype=torch.float32) * scale
                st["ema_world_size"] = int(target_world_size)
            else:
                st.pop("ema_grad_norm", None)
                st.pop("ema_norm_step", None)
                st.pop("ema_world_size", None)
    if isinstance(meta, dict):
        meta["ema_world_size"] = int(target_world_size)
    return state_dict


__all__ = [
    "FSDP2StepInBackwardController",
    "ZeroSyncInBackwardClipper",
    "validate_or_rescale_ema_norm_for_world_size",
]
