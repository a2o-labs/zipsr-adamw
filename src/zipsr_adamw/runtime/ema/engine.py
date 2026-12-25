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
"""2-slot async pinned-host D2H staging engine delegating state ownership to `ShadowAggregator`."""

from __future__ import annotations

import contextlib
import threading
import warnings
import weakref
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
import torch.nn as nn

from ..._device import get_device_module, is_accelerator_tensor
from ..._dtensor import unwrap_local as _unwrap_local
from ...core.plugin import ParamStepStats, StepContext
from ...core.runtime_meta import get_host_weight
from ...grouping import _DIRECT_EMBED_PARAM_TOKENS, _name_matches_patterns
from ..host_dma import create_device_event, create_device_stream, safe_pin_memory
from .aggregators import (
    ExponentialMovingAggregator,
    PolyakWindowAggregator,
    WeightedSWAAggregator,
    _align_up,
    _BaseShadowAggregator,
    create_shadow_aggregator,
)
from .dcp import _HostEMADCPStateful, build_ema_state_dict, load_ema_state_dict
from .schedules import (
    _DEFAULT_UPDATE_EVERY,
    _TAIL_SWA_MODES,
    DecaySchedule,
    EMAMode,
    SWAWeightMode,
    _validate_hparams,
    check_host_ram_for_ema,
    effective_ema_decay,
    resolve_update_weight,
)

_WARN_LARGE_MODEL_BYTES: int = 2 * (1024**3)  # 2 GiB
_SlabEntry = tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]


def _unwrap_live_local(t: torch.Tensor) -> torch.Tensor:
    loc = _unwrap_local(t)
    if loc.numel() == 0:
        hw = get_host_weight(t)
        if isinstance(hw, torch.Tensor) and hw.numel() > 0:
            return _unwrap_local(hw)
    return loc


def _shutdown_executor_box(exec_box: list[ThreadPoolExecutor | None]) -> None:
    ex = exec_box[0]
    exec_box[0] = None
    if ex is not None:
        ex.shutdown(wait=False)


class HostPolyakEMA:
    """Strict 0-byte GPU VRAM pinned-host FP32 EMA / Polyak / SWA engine.

    Owns only the 2-slot async D2H staging pipeline, lifecycle, and model parameter bindings;
    all shadow, window, SWA-span, and CPU FP32 scratch state lives in `self._aggregator`.
    """

    name: str = "host_polyak_ema"

    def __init__(
        self, model: nn.Module, *, decay: float = 0.999, mode: EMAMode = "ema",
        update_every: int | None = None, update_interval: int | None = None,
        warmup_steps: int = 0, window_size: int = 16, pin_shadow: bool = False,
        staging_chunk_mb: int = 64, async_cpu_thread: bool = True, include_buffers: bool = False,
        trainable_only: bool = True, restore_row_rms: bool = False, sigma_rel: float | None = None,
        gamma: float | None = None, decay_schedule: DecaySchedule | None = None,
        inv_gamma: float = 1.0, power: float = 0.75, min_decay: float = 0.0,
        update_after_step: int = 0, swa_weight_mode: SWAWeightMode = "uniform",
    ) -> None:  # fmt: skip
        if update_every is not None and update_interval is not None and int(update_every) != int(update_interval):  # fmt: skip
            raise ValueError(
                f"Conflicting update_every={update_every} and update_interval={update_interval}; "
                "pass only one or matching values."
            )
        eff_ue = int(update_every) if update_every is not None else (int(update_interval) if update_interval is not None else _DEFAULT_UPDATE_EVERY)  # fmt: skip
        (
            mode_v, dec_v, ue_v, ws_v, win_v, sched_v, sigma_rel_v, gamma_v,
            inv_gamma_v, power_v, min_decay_v, ua_v, swa_mode_v,
        ) = _validate_hparams(
            mode=mode, decay=decay, update_every=eff_ue, warmup_steps=warmup_steps,
            window_size=window_size, staging_chunk_mb=staging_chunk_mb, sigma_rel=sigma_rel,
            gamma=gamma, decay_schedule=decay_schedule, inv_gamma=inv_gamma, power=power,
            min_decay=min_decay, update_after_step=update_after_step, swa_weight_mode=swa_weight_mode,
        )  # fmt: skip

        self.model: nn.Module | None = model
        self.mode: EMAMode = mode_v
        self.decay, self.update_every, self.warmup_steps, self.window_size = dec_v, ue_v, ws_v, win_v  # fmt: skip
        self.decay_schedule: DecaySchedule = sched_v
        self.sigma_rel: float | None = sigma_rel_v
        self.gamma: float | None = gamma_v
        self.inv_gamma, self.power, self.min_decay, self.update_after_step = inv_gamma_v, power_v, min_decay_v, ua_v  # fmt: skip
        self.swa_weight_mode: SWAWeightMode = swa_mode_v
        self.staging_chunk_mb, self.async_cpu_thread = int(staging_chunk_mb), bool(async_cpu_thread)  # fmt: skip
        self.include_buffers, self.trainable_only = bool(include_buffers), bool(trainable_only)
        self._aggregator: _BaseShadowAggregator = create_shadow_aggregator(
            mode_v, decay=dec_v, decay_schedule=sched_v, min_decay=min_decay_v, warmup_steps=ws_v,
            update_every=ue_v, update_after_step=ua_v, inv_gamma=inv_gamma_v, power=power_v,
            gamma=gamma_v, window_size=win_v, swa_weight_mode=swa_mode_v,
            pin_shadow=bool(pin_shadow), restore_row_rms=bool(restore_row_rms),
        )  # fmt: skip

        emb_param_ids = {id(ep) for mod in model.modules() if isinstance(mod, nn.Embedding) for ep in mod.parameters(recurse=False)}  # fmt: skip
        self.num_updates, self.call_count, self._last_step = 0, 0, 0
        self._params_by_name: dict[str, torch.Tensor] = {}
        self._has_accelerator, self._max_param_bytes, self._total_acc_bytes = False, 0, 0
        self._swapped_depth = 0
        self._active_swap_backups: dict[str, torch.Tensor] | None = None

        seen_ids: set[int] = set()
        req_shadow_b = sum(int(_unwrap_live_local(p).numel()) * 4 for p in {id(p): p for p in model.parameters() if p.is_floating_point() and (not self.trainable_only or p.requires_grad)}.values())  # fmt: skip
        check_host_ram_for_ema(req_shadow_b)
        for name, p in model.named_parameters():
            if not p.is_floating_point() or (self.trainable_only and not p.requires_grad) or id(p) in seen_ids:  # fmt: skip
                continue
            seen_ids.add(id(p))
            if id(p) in emb_param_ids or any(tok in name.lower() for tok in ("embed", "wte", "wpe")) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):  # fmt: skip
                self._aggregator.emb_param_names.add(name)
            self._register_tensor(name, p)
        if self.include_buffers:
            for name, b in model.named_buffers():
                if not b.is_floating_point() or id(b) in seen_ids:
                    continue
                seen_ids.add(id(b))
                self._register_tensor(f"__buffer__.{name}", b)

        if not self._aggregator.shadows:
            warnings.warn(
                "HostPolyakEMA initialized with 0 tracked floating-point parameters "
                "(check trainable_only=True on frozen models before attaching LoRA/unfreezing).",
                UserWarning,
                stacklevel=2,
            )
        if self._total_acc_bytes >= _WARN_LARGE_MODEL_BYTES and self.update_every == 1:
            warnings.warn(
                f"HostPolyakEMA tracks {float(self._total_acc_bytes) / float(1024**3):.2f} GiB of "
                "accelerator weights with update_every=1; recommend update_every=10..50 (default 10).",
                UserWarning,
                stacklevel=2,
            )

        self._d2h_streams: dict[tuple[str, int], Any] = {}
        self._staging_slabs: list[torch.Tensor] = []
        self._staging_slab_bytes, self._slot_cursor = 0, 0
        self._slot_free = [threading.Event(), threading.Event()]
        for ev in self._slot_free:
            ev.set()
        self._ensure_staging_slabs()
        self._aggregator.ensure_cpu_scratch()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zipsr-host-ema") if self.async_cpu_thread else None  # fmt: skip
        self._exec_box: list[ThreadPoolExecutor | None] = [self._executor]
        self._pending_futures: list[Future[None]] = []
        self._lock, self._closed = threading.Lock(), False
        self._finalizer = weakref.finalize(self, _shutdown_executor_box, self._exec_box)

    @property
    def update_interval(self) -> int:
        return self.update_every

    @property
    def pin_shadow(self) -> bool:
        return self._aggregator.pin_shadow

    @pin_shadow.setter
    def pin_shadow(self, val: bool) -> None:
        self._aggregator.pin_shadow = bool(val)

    @property
    def restore_row_rms(self) -> bool:
        return self._aggregator.restore_row_rms

    @restore_row_rms.setter
    def restore_row_rms(self, val: bool) -> None:
        self._aggregator.restore_row_rms = bool(val)

    @property
    def _shadows(self) -> dict[str, torch.Tensor]:
        return self._aggregator.shadows

    @_shadows.setter
    def _shadows(self, val: dict[str, torch.Tensor]) -> None:
        self._aggregator.shadows = val

    @property
    def _cpu_f32_scratch(self) -> torch.Tensor | None:
        return self._aggregator.cpu_f32_scratch

    @_cpu_f32_scratch.setter
    def _cpu_f32_scratch(self, val: torch.Tensor | None) -> None:
        self._aggregator.cpu_f32_scratch = val

    @property
    def _emb_param_names(self) -> set[str]:
        return self._aggregator.emb_param_names

    @property
    def _window_bufs(self) -> dict[str, deque[torch.Tensor]]:
        return self._aggregator.window_bufs if isinstance(self._aggregator, PolyakWindowAggregator) else {}  # fmt: skip

    @_window_bufs.setter
    def _window_bufs(self, val: dict[str, deque[torch.Tensor]]) -> None:
        if isinstance(self._aggregator, PolyakWindowAggregator):
            self._aggregator.window_bufs = val

    @property
    def _window_sums(self) -> dict[str, torch.Tensor]:
        return self._aggregator.window_sums if isinstance(self._aggregator, PolyakWindowAggregator) else {}  # fmt: skip

    @property
    def _window_inc_steps(self) -> dict[str, int]:
        return self._aggregator.window_inc_steps if isinstance(self._aggregator, PolyakWindowAggregator) else {}  # fmt: skip

    @property
    def _swa_weight_sums(self) -> dict[str, float]:
        return self._aggregator.swa_weight_sums if isinstance(self._aggregator, WeightedSWAAggregator) else {}  # fmt: skip

    @property
    def _swa_weight_spans(self) -> dict[str, list[tuple[int, float]]]:
        return self._aggregator.swa_weight_spans if isinstance(self._aggregator, WeightedSWAAggregator) else {}  # fmt: skip

    def _to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor:
        return self._aggregator.to_f32_chunk(src_1d)

    def _apply_chunk_to_shadow(
        self, name: str, elem_offset: int, sample_1d: torch.Tensor, *, update_idx: int,
        step_count: int | None = None, is_final_chunk: bool, full_shape: tuple[int, ...],
        full_numel: int, sample_weight: float | None = None,
    ) -> None:  # fmt: skip
        eff_step = int(self.call_count if step_count is None else step_count)
        self._aggregator.apply_chunk(
            name, elem_offset, sample_1d, update_idx=update_idx, step_count=eff_step,
            is_final_chunk=is_final_chunk, full_shape=full_shape, full_numel=full_numel,
            sample_weight=sample_weight,
        )  # fmt: skip

    def _eval_shadow_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor:
        return self._aggregator.eval_tensor(name, p_loc)

    def _effective_ema_decay(self, update_idx: int, step_count: int | None = None) -> float:
        s = int(self.call_count if step_count is None else step_count)
        if isinstance(self._aggregator, ExponentialMovingAggregator):
            return self._aggregator.effective_decay(update_idx, s)
        return effective_ema_decay(
            mode=self.mode, decay_schedule=self.decay_schedule, decay=self.decay,
            min_decay=self.min_decay, warmup_steps=self.warmup_steps,
            update_every=self.update_every, update_after_step=self.update_after_step,
            inv_gamma=self.inv_gamma, power=self.power, gamma=self.gamma,
            update_idx=update_idx, step_count=s,
        )  # fmt: skip

    def _ensure_staging_slabs(self) -> None:
        if not (self._has_accelerator and self._total_acc_bytes > 0):
            return
        slab_bytes = max(16, min(self.staging_chunk_mb * 1024 * 1024, _align_up(self._total_acc_bytes, 16)))  # fmt: skip
        if slab_bytes <= self._staging_slab_bytes and len(self._staging_slabs) == 2:
            return
        first_dev = next(
            _unwrap_local(p).device
            for p in self._params_by_name.values()
            if is_accelerator_tensor(_unwrap_local(p))
        )
        self._staging_slabs = [
            safe_pin_memory(torch.empty(slab_bytes, dtype=torch.uint8, device="cpu"), device=first_dev, enabled=True)
            for _ in range(2)
        ]  # fmt: skip
        self._staging_slab_bytes = slab_bytes

    def register_module(
        self,
        module_or_named_params: nn.Module | Iterable[tuple[str, torch.Tensor]],
        *,
        prefix: str = "",
    ) -> list[str]:
        """Register newly unfrozen floating-point parameters (`0 B` GPU VRAM host shadows)."""
        if self._closed:
            raise RuntimeError("HostPolyakEMA.register_module() called after close().")
        self.wait()
        raw_items = (
            module_or_named_params.named_parameters()
            if isinstance(module_or_named_params, nn.Module)
            else module_or_named_params
        )
        existing_ids = {id(p) for p in self._params_by_name.values()}
        added: list[str] = []
        for raw_name, p in raw_items:
            name = f"{prefix}.{raw_name}" if prefix else str(raw_name)
            if not p.is_floating_point() or (self.trainable_only and not p.requires_grad):
                continue
            if name in self._params_by_name or id(p) in existing_ids:
                continue
            existing_ids.add(id(p))
            if any(tok in name.lower() for tok in ("embed", "wte", "wpe")) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):  # fmt: skip
                self._aggregator.emb_param_names.add(name)
            self._register_tensor(name, p)
            added.append(name)
        if added:
            self._ensure_staging_slabs()
            self._aggregator.ensure_cpu_scratch()
        return added

    def refresh_trainable_params(self) -> list[str]:
        return [] if self.model is None else self.register_module(self.model)

    def _register_tensor(self, name: str, t: torch.Tensor) -> None:
        loc = _unwrap_live_local(t)
        is_acc = is_accelerator_tensor(loc)
        nbytes = int(loc.numel() * loc.element_size())
        if is_acc:
            self._has_accelerator = True
            self._total_acc_bytes += _align_up(max(1, nbytes), 16)
        self._max_param_bytes = max(self._max_param_bytes, nbytes)
        self._params_by_name[name] = t
        self._aggregator.register_shadow(name, loc, is_acc=is_acc)

    def _get_d2h_stream(self, device: torch.device) -> Any:
        mod = get_device_module(device)
        key = (device.type, int(device.index if device.index is not None else mod.current_device()))
        st = self._d2h_streams.get(key)
        if st is None:
            st = create_device_stream(device)
            self._d2h_streams[key] = st
        return st

    def _drain_completed_futures(self) -> None:
        with self._lock:
            if not self._pending_futures:
                return
            done_futs = [f for f in self._pending_futures if f.done()]
            self._pending_futures = [f for f in self._pending_futures if not f.done()]
        for fut in done_futs:
            fut.result()

    def _process_packed_slab_cpu(
        self, entries: list[_SlabEntry], *, update_idx: int, step_count: int | None = None,
        ev_read: Any | None = None, slot_idx: int | None = None, sample_weight: float | None = None,
    ) -> None:  # fmt: skip
        try:
            if ev_read is not None:
                ev_read.synchronize()
            for name, elem_offset, sample_1d, is_final, full_shape, full_numel in entries:
                self._apply_chunk_to_shadow(
                    name, elem_offset, sample_1d, update_idx=update_idx, step_count=step_count,
                    is_final_chunk=is_final, full_shape=full_shape, full_numel=full_numel,
                    sample_weight=sample_weight,
                )  # fmt: skip
        finally:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()

    def _dispatch_slab(
        self, entries: list[_SlabEntry], *, update_idx: int, step_count: int | None = None,
        ev_read: Any | None = None, slot_idx: int | None = None, sample_weight: float | None = None,
    ) -> None:  # fmt: skip
        if not entries:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()
            return
        if self._executor is not None and not self._closed:
            fut = self._executor.submit(
                self._process_packed_slab_cpu, entries, update_idx=update_idx, step_count=step_count,
                ev_read=ev_read, slot_idx=slot_idx, sample_weight=sample_weight,
            )  # fmt: skip
            with self._lock:
                self._pending_futures.append(fut)
        else:
            self._process_packed_slab_cpu(
                entries, update_idx=update_idx, step_count=step_count,
                ev_read=ev_read, slot_idx=slot_idx, sample_weight=sample_weight,
            )  # fmt: skip

    def _stage_device_items(
        self, dev: torch.device, items: list[tuple[str, torch.Tensor]],
        *, u_idx: int, step_snap: int, w_f: float | None,
    ) -> None:  # fmt: skip
        mod = get_device_module(dev)
        d2h_stream = self._get_d2h_stream(dev)
        cur_stream = mod.current_stream(dev)
        d2h_stream.wait_stream(cur_stream)
        last_ev: Any = None
        slot_idx = self._slot_cursor & 1
        self._slot_cursor += 1
        self._slot_free[slot_idx].wait()
        self._slot_free[slot_idx].clear()
        slot_held: int | None = slot_idx
        slab_entries: list[_SlabEntry] = []
        cursor_b, slab_cap = 0, self._staging_slab_bytes

        def _commit_and_advance(*, acquire_next: bool) -> None:
            nonlocal slot_idx, slot_held, cursor_b, slab_entries, last_ev
            with mod.stream(d2h_stream):
                ev = create_device_event(dev)
                ev.record(d2h_stream)
            last_ev, handed, slot_held = ev, slot_idx, None
            self._dispatch_slab(
                slab_entries, update_idx=u_idx, step_count=step_snap,
                ev_read=ev, slot_idx=handed, sample_weight=w_f,
            )  # fmt: skip
            slab_entries, cursor_b = [], 0
            if acquire_next:
                nxt = self._slot_cursor & 1
                self._slot_cursor += 1
                self._slot_free[nxt].wait()
                self._slot_free[nxt].clear()
                slot_idx, slot_held = nxt, nxt

        try:
            with mod.stream(d2h_stream):
                for name, p_loc in items:
                    es, p_flat = int(p_loc.element_size()), p_loc.detach().reshape(-1)
                    full_numel, full_shape, elem_off = int(p_flat.numel()), tuple(p_loc.shape), 0
                    while elem_off < full_numel:
                        cursor_b = _align_up(cursor_b, 16)
                        rem_b = slab_cap - cursor_b
                        if rem_b < es:
                            _commit_and_advance(acquire_next=True)
                            rem_b = slab_cap
                        take = min(full_numel - elem_off, rem_b // es)
                        take_b = take * es
                        dst = self._staging_slabs[slot_idx][cursor_b : cursor_b + take_b].view(p_loc.dtype)  # fmt: skip
                        dst.copy_(p_flat[elem_off : elem_off + take], non_blocking=dst.is_pinned())
                        cursor_b += take_b
                        slab_entries.append((name, elem_off, dst, (elem_off + take) >= full_numel, full_shape, full_numel))  # fmt: skip
                        elem_off += take
                    if hasattr(p_loc, "record_stream"):
                        p_loc.record_stream(d2h_stream)
            if slab_entries:
                _commit_and_advance(acquire_next=False)
            elif slot_held is not None:
                self._slot_free[slot_held].set()
                slot_held = None
        finally:
            if slot_held is not None:
                self._slot_free[slot_held].set()
        if last_ev is not None:
            cur_stream.wait_event(last_ev)

    def update(self, step: int | None = None, *, weight: float | None = None, progress: float | None = None, lr: float | None = None, lr_max: float | None = None) -> bool:  # fmt: skip
        """Sample live parameters into host FP32 shadow state with 0 B GPU VRAM allocation."""
        if self._closed:
            raise RuntimeError("HostPolyakEMA.update() called after close().")
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.update() cannot be called inside swap_for_eval().")
        w_f = resolve_update_weight(self.mode, self.swa_weight_mode, weight=weight, progress=progress, lr=lr, lr_max=lr_max, update_idx=self.num_updates + 1)  # fmt: skip
        self._drain_completed_futures()
        if step is not None:
            s_i = int(step)
            if s_i < 1:
                raise ValueError(f"HostPolyakEMA.update(step=...) expects 1-based step >= 1, got {step}")  # fmt: skip
            if self._last_step > 0 and s_i == self._last_step:
                return False
            next_call = s_i
        else:
            next_call = self.call_count + 1
        if w_f == 0.0 or (next_call % self.update_every) != 0:
            if step is not None:
                self._last_step = next_call
            self.call_count = next_call
            return False
        if isinstance(self._aggregator, WeightedSWAAggregator):
            self._aggregator.check_overflow(self.num_updates + 1, w_f)
        if step is not None:
            self._last_step = next_call
        self.call_count = next_call

        self.num_updates += 1
        u_idx, step_snap = self.num_updates, self.call_count
        with torch.no_grad():
            by_dev: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
            cpu_entries: list[_SlabEntry] = []
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_live_local(p)
                if p_loc.numel() == 0:
                    continue
                if is_accelerator_tensor(p_loc):
                    by_dev.setdefault(p_loc.device, []).append((name, p_loc))
                else:
                    src = p_loc.detach().reshape(-1).clone() if (self._executor is not None and not self._closed) else p_loc.detach().reshape(-1)  # fmt: skip
                    cpu_entries.append((name, 0, src, True, tuple(p_loc.shape), int(p_loc.numel())))
            if cpu_entries:
                self._dispatch_slab(cpu_entries, update_idx=u_idx, step_count=step_snap, sample_weight=w_f)  # fmt: skip
            if by_dev and self._staging_slabs:
                for dev, items in by_dev.items():
                    self._stage_device_items(dev, items, u_idx=u_idx, step_snap=step_snap, w_f=w_f)
        return True

    def wait(self) -> None:
        """Join all pending async D2H and background CPU accumulation tasks (idempotent)."""
        while True:
            with self._lock:
                if not self._pending_futures:
                    break
                futs = list(self._pending_futures)
            first_err: BaseException | None = None
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
                finally:
                    with self._lock:
                        while fut in self._pending_futures:
                            self._pending_futures.remove(fut)
            if first_err is not None:
                raise first_err

    @contextlib.contextmanager
    def swap_for_eval(self) -> Iterator[None]:
        """Temporarily swap host FP32 shadow weights into `model` with full partial-copy rollback."""
        self.wait()
        backups: dict[str, torch.Tensor] = {}
        copied_names: list[str] = []
        entered_yield, prev_backups = False, self._active_swap_backups
        try:
            with torch.no_grad():
                for name, p in self._params_by_name.items():
                    p_loc = _unwrap_local(p)
                    if p_loc.numel() == 0:
                        continue
                    backups[name] = p_loc.detach().to(device="cpu").clone()
                    copied_names.append(name)
                    p_loc.copy_(self._eval_shadow_tensor(name, p_loc))
            self._active_swap_backups = backups if prev_backups is None else prev_backups
            self._swapped_depth += 1
            entered_yield = True
            yield
        finally:
            if entered_yield:
                self._swapped_depth -= 1
            self._active_swap_backups = prev_backups
            with torch.no_grad():
                for name in reversed(copied_names):
                    p_orig = self._params_by_name.get(name)
                    if p_orig is not None:
                        _unwrap_local(p_orig).copy_(backups[name])

    def copy_to_model(self) -> None:
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.copy_to_model() cannot be called inside swap_for_eval().")  # fmt: skip
        self.wait()
        with torch.no_grad():
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_live_local(p)
                if p_loc.numel() != 0:
                    p_loc.copy_(self._eval_shadow_tensor(name, p_loc))

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        self.wait()
        with torch.no_grad():
            return {
                name: (
                    self._aggregator.shadows[name].detach().cpu().clone()
                    if _unwrap_local(p).numel() == 0
                    else self._eval_shadow_tensor(name, _unwrap_local(p)).detach().cpu().clone()
                )
                for name, p in self._params_by_name.items()
            }

    def get_shadow(self, name: str) -> torch.Tensor:
        self.wait()
        return self._aggregator.shadows[name]

    def state_dict(self) -> dict[str, Any]:
        return build_ema_state_dict(self)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        load_ema_state_dict(self, state_dict)

    def as_dcp_stateful(self) -> _HostEMADCPStateful:
        return _HostEMADCPStateful(self)

    def report_memory_bytes(self) -> dict[str, int]:
        self.wait()
        m, st_b = self._aggregator.memory_bytes(), int(sum(s.numel() * s.element_size() for s in self._staging_slabs))  # fmt: skip
        return {
            "gpu_persistent_bytes": 0, "gpu_scratch_bytes": 0,
            "host_shadow_bytes": m["host_shadow_bytes"], "host_staging_bytes": st_b,
            "host_scratch_bytes": m["host_scratch_bytes"], "host_window_bytes": m["host_window_bytes"],
            "host_total_bytes": int(sum(m.values()) + st_b),
            "num_tracked_tensors": len(self._aggregator.shadows),
        }  # fmt: skip

    def on_attach(self, optimizer: Any) -> None:
        del optimizer
        if self.mode == "swa" and self.swa_weight_mode in _TAIL_SWA_MODES:
            raise ValueError(f"HostPolyakEMA(swa_weight_mode={self.swa_weight_mode!r}) has no progress/lr source as an optimizer plugin; call ema.update(progress=..., lr=..., lr_max=...) directly.")  # fmt: skip

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None: del optimizer, step_ctx  # noqa: E701  # fmt: skip

    def on_param_post_step(self, optimizer: Any, param: Any, group: dict[str, Any], stats: ParamStepStats | None) -> None: del optimizer, param, group, stats  # noqa: E701  # fmt: skip

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer
        if not self._closed and self._swapped_depth == 0:
            self.update(step=step_ctx.step if step_ctx.step >= 1 else None)

    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        if not self._closed:
            self.wait()

    def close(self) -> None:
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.close() cannot be called while inside swap_for_eval().")  # fmt: skip
        if self._closed:
            return
        try:
            self.wait()
        finally:
            self._closed = True
            self._finalizer.detach()
            ex = self._exec_box[0]
            self._exec_box[0] = None
            if ex is not None:
                ex.shutdown(wait=True)
            self._executor = None
            self.model = None
            self._params_by_name.clear()
            self._aggregator.clear()
            self._staging_slabs.clear()
            self._d2h_streams.clear()


__all__ = ["HostPolyakEMA", "_WARN_LARGE_MODEL_BYTES", "_shutdown_executor_box", "_unwrap_live_local"]  # fmt: skip
