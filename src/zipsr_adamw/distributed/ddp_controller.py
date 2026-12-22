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
"""DDP communication hook with transient FP32 gradient accumulation and async all-reduce.

Note: This module intentionally omits `from __future__ import annotations` because
`torch.nn.parallel.DistributedDataParallel.register_comm_hook` inspects live type
annotations (`dist.GradBucket`).
"""

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from .._device import get_device_module, is_accelerator_tensor
from ..runtime.host_dma import create_device_event


def _is_compiling() -> bool:
    return bool(
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    )


def _fp32_transient_bucket_comm_hook(
    state: "DDPTransientFP32GradController",
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    """DDP comm hook folding prior `no_sync()` FP32 grads into a single FP32 `all_reduce`."""
    return state._handle_bucket(bucket)


class DDPTransientFP32GradController:
    """Manage transient FP32 gradient buffers across DDP `no_sync()` microsteps and async buckets.

    - During `with ddp_model.no_sync():` microsteps, per-parameter `post_accumulate_grad_hook`
      folds gradients into `self._fp32_grads[id(p)]` and clears `p.grad = None`.
    - During the final synchronized microstep (when `ddp_model.require_backward_grad_sync`
      is True), the `post_accumulate_grad_hook` leaves `p.grad` intact for the DDP reducer;
      `_fp32_transient_bucket_comm_hook` folds prior `no_sync()` `_fp32_grads` into `fp32_buf`
      BEFORE launching `dist.all_reduce(..., async_op=True).get_future().then(...)`, unpacks
      `fut.value()[0]`, stores averaged FP32 grads into `_fp32_grads`, and returns a Tensor
      matching `bucket.buffer()` shape and dtype.
    - Compatible with frozen parameters and `find_unused_parameters=True` (validates only
      against `self._touched_ids`).
    """

    def __init__(
        self,
        ddp_model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        grad_accum: int = 1,
        scale_grads_by_inv_ga: bool = False,
        async_comm: bool = True,
        process_group: Any | None = None,
        max_grad_norm: float | None = None,
        use_transient_fp32_grad: bool = True,
        transient_fp32_min_grad_accum: int | None = None,
        register_hooks: bool = True,
    ) -> None:
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        self.ddp_model = ddp_model
        self.optimizer = optimizer
        self.grad_accum = int(grad_accum)
        self.scale_grads_by_inv_ga = bool(scale_grads_by_inv_ga)
        self.async_comm = bool(async_comm)
        self.process_group = process_group
        self.max_grad_norm = max_grad_norm
        self.use_transient_fp32_grad = bool(use_transient_fp32_grad)
        self.transient_fp32_min_grad_accum = transient_fp32_min_grad_accum

        self._fp32_grads: dict[int, torch.Tensor] = {}
        self._touched_ids: set[int] = set()
        self._sync_active_ids: set[int] = set()
        self._synced_param_ids: set[int] = set()
        self._pending_events: list[Any] = []
        self._hook_handles: list[Any] = []
        self._comm_hook_registered = False
        self._params_by_id: dict[int, nn.Parameter] = {}
        self._in_sync_microstep = False
        self._bucket_count = 0

        for p in ddp_model.parameters():
            if p.requires_grad:
                self._params_by_id[id(p)] = p

        if register_hooks:
            self.register_hooks()

    def _inv_ga(self) -> float:
        return (1.0 / float(self.grad_accum)) if self.scale_grads_by_inv_ga else 1.0

    def _world_size(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size(group=self.process_group))
        return 1

    def _should_use_transient(self) -> bool:
        if not self.use_transient_fp32_grad:
            return False
        if self.transient_fp32_min_grad_accum is not None:
            return self.grad_accum >= int(self.transient_fp32_min_grad_accum)
        return True

    def register_hooks(self) -> None:
        if self._comm_hook_registered:
            return
        reg_comm_hook = getattr(self.ddp_model, "register_comm_hook", None)
        if callable(reg_comm_hook):
            reg_comm_hook(self, _fp32_transient_bucket_comm_hook)
            self._comm_hook_registered = True
        for p in self._params_by_id.values():
            if hasattr(p, "register_post_accumulate_grad_hook"):
                h = p.register_post_accumulate_grad_hook(self._make_post_accum_hook(p))
                self._hook_handles.append(h)

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def set_sync_microstep(self, is_sync: bool) -> None:
        """Explicitly mark whether the upcoming backward pass synchronizes DDP buckets."""
        self._in_sync_microstep = bool(is_sync)

    def _is_sync_active(self) -> bool:
        if hasattr(self.ddp_model, "require_backward_grad_sync"):
            return bool(self.ddp_model.require_backward_grad_sync)
        return self._in_sync_microstep

    def _make_post_accum_hook(self, param: nn.Parameter) -> Callable[[torch.Tensor], None]:
        pid = id(param)

        def _hook(p: torch.Tensor) -> None:
            if p.grad is None:
                return
            # On the final synchronized DDP microstep, record active status and keep `p.grad`
            # intact for the DDP reducer so truly unused parameters remain skipped (P1-03).
            if self._is_sync_active() and self._comm_hook_registered:
                self._sync_active_ids.add(pid)
                return
            if not self._should_use_transient():
                return
            alpha = self._inv_ga()
            g_f32 = p.grad.detach().to(dtype=torch.float32)
            if alpha != 1.0:
                g_f32 = g_f32 * alpha
            prev = self._fp32_grads.get(pid)
            if prev is None:
                self._fp32_grads[pid] = g_f32.clone()
            else:
                prev.add_(g_f32)
            self._touched_ids.add(pid)
            p.grad = None

        return _hook

    def _compute_param_offsets(
        self, bucket: dist.GradBucket
    ) -> list[tuple[torch.Tensor, int, int]]:
        """Resolve exact parameter slices inside `bucket.buffer()` via `bucket.gradients()`.

        Handles `gradient_as_bucket_view=True` alignment padding without assuming unpadded packing.
        """
        buf = bucket.buffer()
        params = list(bucket.parameters())
        total = int(buf.numel())
        grads = list(bucket.gradients()) if hasattr(bucket, "gradients") else []
        if len(grads) == len(params) and grads:
            buf_storage = buf.untyped_storage().data_ptr()
            buf_offset = int(buf.storage_offset())
            entries: list[tuple[torch.Tensor, int, int]] = []
            exact_ok = True
            for p, g in zip(params, grads, strict=True):
                if (
                    g is None
                    or g.untyped_storage().data_ptr() != buf_storage
                    or not g.is_contiguous()
                ):
                    exact_ok = False
                    break
                start = int(g.storage_offset()) - buf_offset
                end = start + int(p.numel())
                if start < 0 or end > total:
                    exact_ok = False
                    break
                entries.append((p, start, end))
            if exact_ok:
                return entries

        entries_seq: list[tuple[torch.Tensor, int, int]] = []
        offset = 0
        for p in params:
            n = int(p.numel())
            if offset + n > total:
                break
            entries_seq.append((p, offset, offset + n))
            offset += n
        return entries_seq

    def _handle_bucket(self, bucket: dist.GradBucket) -> torch.futures.Future:
        self._bucket_count += 1
        raw_buf = bucket.buffer()
        alpha = self._inv_ga()
        world_size = self._world_size()

        fp32_buf = raw_buf.detach().to(dtype=torch.float32)
        if alpha != 1.0:
            fp32_buf.mul_(alpha)

        slices = self._compute_param_offsets(bucket)
        # Mark every parameter traversing this synchronized bucket, and fold prior `no_sync()`
        # microstep FP32 gradients BEFORE launching all_reduce.
        local_active: list[int] = []
        for p, start, end in slices:
            pid = id(p)
            self._synced_param_ids.add(pid)
            prior = self._fp32_grads.get(pid)
            if prior is not None:
                fp32_buf[start:end].add_(prior.reshape(-1).to(device=fp32_buf.device))
            local_active.append(
                1 if (pid in self._touched_ids or pid in self._sync_active_ids) else 0
            )

        if world_size > 1:
            fp32_buf.div_(float(world_size))
            if local_active:
                # Consensus active-mask ensures conditional params used on only a subset of ranks
                # during no_sync() are stepped identically on ALL ranks, while truly unused params
                # (flag=0 everywhere) remain grad=None with zero state and zero decay (P1-03).
                flags = torch.tensor(local_active, dtype=torch.int32, device=fp32_buf.device)
                dist.all_reduce(
                    flags, op=dist.ReduceOp.MAX, group=self.process_group, async_op=False
                )
                active_mask = [bool(v) for v in flags.tolist()]
            else:
                active_mask = []
        else:
            active_mask = [bool(v) for v in local_active]

        is_acc = is_accelerator_tensor(fp32_buf)
        dev_mod = get_device_module(fp32_buf.device) if is_acc else None
        launch_stream = dev_mod.current_stream(fp32_buf.device) if dev_mod is not None else None

        def _store_and_return(
            reduced_tensor: torch.Tensor, *, record_event: bool = False
        ) -> torch.Tensor:
            if record_event and is_accelerator_tensor(reduced_tensor) and launch_stream is not None:
                r_mod = get_device_module(reduced_tensor.device)
                with r_mod.stream(launch_stream):
                    for (p, start, end), is_act in zip(slices, active_mask, strict=True):
                        if not is_act:
                            continue
                        pid = id(p)
                        shard = reduced_tensor[start:end].reshape(p.shape).clone()
                        self._fp32_grads[pid] = shard
                        self._touched_ids.add(pid)
                    ev = create_device_event(reduced_tensor.device)
                    ev.record(launch_stream)
                    self._pending_events.append((reduced_tensor.device, ev))
            else:
                for (p, start, end), is_act in zip(slices, active_mask, strict=True):
                    # Skip truly unused parameters (flag=0 across all ranks) so they remain
                    # grad=None with zero optimizer state allocation and zero weight decay (P1-03).
                    if not is_act:
                        continue
                    pid = id(p)
                    shard = reduced_tensor[start:end].reshape(p.shape).clone()
                    self._fp32_grads[pid] = shard
                    self._touched_ids.add(pid)
            # Return `raw_buf` verbatim so c10d reducer sees matching shape & dtype.
            return raw_buf

        if _is_compiling() and world_size > 1 and hasattr(dist, "_functional_collectives"):
            pg = self.process_group if self.process_group is not None else dist.group.WORLD
            assert pg is not None
            reduced = dist._functional_collectives.all_reduce(fp32_buf, "sum", pg)
            fut: torch.futures.Future = torch.futures.Future()
            fut.set_result(_store_and_return(reduced))
            return fut

        if world_size > 1:
            if self.async_comm:
                work = dist.all_reduce(fp32_buf, group=self.process_group, async_op=True)
                assert work is not None

                def _on_complete(f: torch.futures.Future) -> torch.Tensor:
                    val = f.value()
                    reduced_t = val[0] if isinstance(val, (list, tuple)) else val
                    return _store_and_return(reduced_t, record_event=True)

                return work.get_future().then(_on_complete)
            dist.all_reduce(fp32_buf, group=self.process_group, async_op=False)

        fut_sync: torch.futures.Future = torch.futures.Future()
        fut_sync.set_result(_store_and_return(fp32_buf))
        return fut_sync

    def sync_into_params(self) -> int:
        """Install accumulated FP32 gradients without violating BF16 `p.grad` dtype checks."""
        overrides = (
            getattr(self.optimizer, "_transient_grad_overrides", None)
            if self.optimizer is not None
            else None
        )
        count = 0
        for pid in sorted(self._touched_ids):
            p = self._params_by_id.get(pid)
            g = self._fp32_grads.get(pid)
            if p is not None and g is not None:
                if p.dtype == g.dtype:
                    p.grad = g
                elif isinstance(overrides, dict):
                    overrides[pid] = g
                else:
                    p.grad = g.to(dtype=p.dtype)
                count += 1
        return count

    def clip_touched_grads(self, max_norm: float | None = None) -> torch.Tensor | None:
        """Clip gradients strictly over parameters touched during this step (frozen-safe)."""
        norm_cap = self.max_grad_norm if max_norm is None else max_norm
        if norm_cap is None:
            return None
        touched_grads = [
            self._fp32_grads[pid] for pid in self._touched_ids if pid in self._fp32_grads
        ]
        if not touched_grads:
            return None
        device = touched_grads[0].device
        sq_sums = torch.stack([(g.float() * g.float()).sum() for g in touched_grads])
        total_norm = torch.sqrt(sq_sums.sum())
        coef = torch.clamp(float(norm_cap) / (total_norm + 1e-6), max=1.0)
        for g in touched_grads:
            g.mul_(coef.to(device=g.device, dtype=g.dtype))
        return total_norm.to(device=device)

    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None:
        """Drop transient FP32 gradient buffers and optionally clear `p.grad`."""
        self._fp32_grads.clear()
        self._touched_ids.clear()
        self._sync_active_ids.clear()
        self._synced_param_ids.clear()
        self._pending_events.clear()
        overrides = (
            getattr(self.optimizer, "_transient_grad_overrides", None)
            if self.optimizer is not None
            else None
        )
        if isinstance(overrides, dict):
            overrides.clear()
        if clear_native_grads:
            for p in self._params_by_id.values():
                p.grad = None

    def step_and_release(
        self,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        max_grad_norm: float | None = None,
        set_to_none: bool = True,
    ) -> dict[str, Any]:
        """Wait for async bucket events, verify sync coverage, apply FP32 grads, and step."""
        opt = self.optimizer if optimizer is None else optimizer
        if opt is None:
            raise ValueError("No optimizer provided to step_and_release()")
        if self._pending_events:
            for item in self._pending_events:
                if isinstance(item, tuple) and len(item) == 2:
                    ev_dev, ev = item
                    if ev_dev.type in ("cuda", "xpu"):
                        get_device_module(ev_dev).current_stream(ev_dev).wait_event(ev)
                elif torch.cuda.is_available():
                    torch.cuda.current_stream().wait_event(item)
            self._pending_events.clear()
        if self._world_size() > 1 and self._comm_hook_registered:
            missing = self._touched_ids - self._synced_param_ids
            if missing:
                self.release_transient_grads(clear_native_grads=set_to_none)
                raise RuntimeError(
                    f"DDP rank-sync violation: {len(missing)} parameter(s) accumulated local "
                    "no_sync() gradients without traversing a synchronized DDP bucket."
                )
        touched_count = len(self._touched_ids)
        total_norm: torch.Tensor | None = None
        try:
            self.sync_into_params()
            total_norm = self.clip_touched_grads(max_norm=max_grad_norm)
            opt.step()
        finally:
            self.release_transient_grads(clear_native_grads=set_to_none)
            if not set_to_none:
                for p in self._params_by_id.values():
                    if p.grad is not None:
                        p.grad.zero_()
        return {
            "touched_params": touched_count,
            "buckets_seen": self._bucket_count,
            "grad_norm": float(total_norm.item()) if total_norm is not None else None,
        }

    @property
    def active_transient_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._fp32_grads.values())

    @property
    def touched_count(self) -> int:
        return len(self._touched_ids)
