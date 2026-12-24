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
"""2-slot async pinned-host D2H staging engine and lifecycle for `HostPolyakEMA`."""

from __future__ import annotations

import contextlib
import math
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
from . import aggregators as _agg
from .aggregators import (
    _align_up,
    apply_chunk_to_shadow,
    build_validated_window_bufs,
    ensure_swa_weight_spans,
    eval_shadow_tensor,
    parse_swa_weight_spans,
    parse_swa_weight_sums,
    rebuild_window_sums,
    to_f32_chunk,
)
from .dcp import _HostEMADCPStateful, build_ema_state_dict, load_ema_state_dict
from .schedules import (
    _DEFAULT_UPDATE_EVERY,
    DecaySchedule,
    EMAMode,
    SWAWeightMode,
    _validate_hparams,
    effective_ema_decay,
    swa_effective_weight,
)

_WARN_LARGE_MODEL_BYTES: int = 2 * (1024**3)  # 2 GiB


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
    """Strict 0-byte GPU VRAM pinned-host FP32 EMA / Polyak / SWA parameter averager.

    Args:
        model: Target `nn.Module` (plain, DDP, or FSDP2/`DTensor`).
        decay: Exponential moving average decay in `[0.0, 1.0)` (used for `mode='ema'`).
        mode: Averaging rule: `'ema'`, `'polyak_window'`, or `'swa'`.
        update_every: Apply an update once every `update_every` calls to `update()` (default `10`
            to amortize host D2H sync wait ~10x on `3B+` models).
        update_interval: Alias for `update_every`. Raises `ValueError` if both are explicitly
            passed and disagree.
        warmup_steps: Linearly ramp EMA decay using `min(decay, (1 + u) / (10 + u))`
            during the first `warmup_steps` updates (`mode='ema'`).
        window_size: Rolling window length for `mode='polyak_window'`.
        pin_shadow: Pin persistent host FP32 shadows (default `False`; only the two
            reusable staging slabs are pinned on accelerators).
        staging_chunk_mb: Size of each of the two double-buffered staging slabs (MiB).
        async_cpu_thread: Overlap CPU FP32 accumulation on a single background worker.
        include_buffers: Also track floating-point registered buffers when `True`.
        trainable_only: Skip frozen (`requires_grad=False`) parameters when `True` (default).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        mode: EMAMode = "ema",
        update_every: int | None = None,
        update_interval: int | None = None,
        warmup_steps: int = 0,
        window_size: int = 16,
        pin_shadow: bool = False,
        staging_chunk_mb: int = 64,
        async_cpu_thread: bool = True,
        include_buffers: bool = False,
        trainable_only: bool = True,
        restore_row_rms: bool = False,
        sigma_rel: float | None = None,
        gamma: float | None = None,
        decay_schedule: DecaySchedule | None = None,
        inv_gamma: float = 1.0,
        power: float = 0.75,
        min_decay: float = 0.0,
        update_after_step: int = 0,
        swa_weight_mode: SWAWeightMode = "uniform",
    ) -> None:
        if update_every is not None and update_interval is not None:
            if int(update_every) != int(update_interval):
                raise ValueError(
                    f"Conflicting update_every={update_every} and update_interval={update_interval}; "
                    "pass only one or matching values."
                )
        eff_update_every = (
            int(update_every)
            if update_every is not None
            else (int(update_interval) if update_interval is not None else _DEFAULT_UPDATE_EVERY)
        )
        (
            mode_v,
            dec_v,
            ue_v,
            ws_v,
            win_v,
            sched_v,
            sigma_rel_v,
            gamma_v,
            inv_gamma_v,
            power_v,
            min_decay_v,
            ua_v,
            swa_mode_v,
        ) = _validate_hparams(
            mode=mode,
            decay=decay,
            update_every=eff_update_every,
            warmup_steps=warmup_steps,
            window_size=window_size,
            staging_chunk_mb=staging_chunk_mb,
            sigma_rel=sigma_rel,
            gamma=gamma,
            decay_schedule=decay_schedule,
            inv_gamma=inv_gamma,
            power=power,
            min_decay=min_decay,
            update_after_step=update_after_step,
            swa_weight_mode=swa_weight_mode,
        )

        self.model: nn.Module | None = model
        self.mode: EMAMode = mode_v
        self.decay = dec_v
        self.update_every = ue_v
        self.warmup_steps = ws_v
        self.window_size = win_v
        self.decay_schedule: DecaySchedule = sched_v
        self.sigma_rel: float | None = sigma_rel_v
        self.gamma: float | None = gamma_v
        self.inv_gamma: float = inv_gamma_v
        self.power: float = power_v
        self.min_decay: float = min_decay_v
        self.update_after_step: int = ua_v
        self.swa_weight_mode: SWAWeightMode = swa_mode_v
        self.pin_shadow = bool(pin_shadow)
        self.staging_chunk_mb = int(staging_chunk_mb)
        self.async_cpu_thread = bool(async_cpu_thread)
        self.include_buffers = bool(include_buffers)
        self.trainable_only = bool(trainable_only)
        self.restore_row_rms = bool(restore_row_rms)
        self._emb_param_names: set[str] = set()
        emb_param_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, nn.Embedding):
                for ep in mod.parameters(recurse=False):
                    emb_param_ids.add(id(ep))

        self.num_updates: int = 0
        self.call_count: int = 0
        self._last_step: int = 0

        self._params_by_name: dict[str, torch.Tensor] = {}
        self._shadows: dict[str, torch.Tensor] = {}
        self._window_bufs: dict[str, deque[torch.Tensor]] = {}
        self._window_sums: dict[str, torch.Tensor] = {}
        self._window_inc_steps: dict[str, int] = {}
        self._window_partials: dict[str, torch.Tensor] = {}
        self._window_nonfinite: set[str] = set()
        self._swa_weight_sums: dict[str, float] = {}
        self._swa_weight_spans: dict[str, list[tuple[int, float]]] = {}
        self._has_accelerator: bool = False
        self._max_param_bytes: int = 0
        self._total_acc_bytes: int = 0
        self._max_param_numel: int = 0
        self._needs_f32_scratch: bool = False
        self._swapped_depth: int = 0
        self._active_swap_backups: dict[str, torch.Tensor] | None = None

        seen_ids: set[int] = set()
        for name, p in model.named_parameters():
            if not p.is_floating_point():
                continue
            if self.trainable_only and not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            if (
                pid in emb_param_ids
                or any(tok in name.lower() for tok in ("embed", "wte", "wpe"))
                or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS)
            ):
                self._emb_param_names.add(name)
            self._register_tensor(name, p)
        if self.include_buffers:
            for name, b in model.named_buffers():
                if not b.is_floating_point():
                    continue
                bid = id(b)
                if bid in seen_ids:
                    continue
                seen_ids.add(bid)
                self._register_tensor(f"__buffer__.{name}", b)

        if not self._shadows:
            warnings.warn(
                "HostPolyakEMA initialized with 0 tracked floating-point parameters "
                "(check trainable_only=True on frozen models before attaching LoRA/unfreezing).",
                UserWarning,
                stacklevel=2,
            )

        if self._total_acc_bytes >= _WARN_LARGE_MODEL_BYTES and self.update_every == 1:
            gib = float(self._total_acc_bytes) / float(1024**3)
            warnings.warn(
                f"HostPolyakEMA tracks {gib:.2f} GiB of accelerator weights with update_every=1; "
                "ring-buffered D2H transfers and host FP32 accumulation can stall each training step. "
                "Recommend update_every=10..50 (default is 10) on 3B+ models.",
                UserWarning,
                stacklevel=2,
            )

        self._d2h_streams: dict[tuple[str, int], Any] = {}
        self._staging_slabs: list[torch.Tensor] = []
        self._staging_slab_bytes: int = 0
        self._slot_free: list[threading.Event] = [threading.Event(), threading.Event()]
        self._slot_free[0].set()
        self._slot_free[1].set()
        self._slot_cursor: int = 0

        self._ensure_staging_slabs()

        scratch_elems = min(self._max_param_numel, _agg._MAX_SCRATCH_F32_ELEMS)
        self._cpu_f32_scratch: torch.Tensor | None = (
            torch.empty(scratch_elems, dtype=torch.float32, device="cpu")
            if (self._needs_f32_scratch and scratch_elems > 0)
            else None
        )
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="zipsr-host-ema")
            if self.async_cpu_thread
            else None
        )
        self._exec_box: list[ThreadPoolExecutor | None] = [self._executor]
        self._pending_futures: list[Future[None]] = []
        self._lock = threading.Lock()
        self._closed = False
        self._finalizer = weakref.finalize(self, _shutdown_executor_box, self._exec_box)

    @property
    def update_interval(self) -> int:
        """Read-only alias for `update_every`."""
        return self.update_every

    def _ensure_staging_slabs(self) -> None:
        if not (self._has_accelerator and self._total_acc_bytes > 0):
            return
        req_bytes = self.staging_chunk_mb * 1024 * 1024
        slab_bytes = max(16, min(req_bytes, _align_up(self._total_acc_bytes, 16)))
        if slab_bytes <= self._staging_slab_bytes and len(self._staging_slabs) == 2:
            return
        first_dev = next(
            _unwrap_local(p).device
            for p in self._params_by_name.values()
            if is_accelerator_tensor(_unwrap_local(p))
        )
        self._staging_slabs = [
            safe_pin_memory(
                torch.empty(slab_bytes, dtype=torch.uint8, device="cpu"),
                device=first_dev,
                enabled=True,
            )
            for _ in range(2)
        ]
        self._staging_slab_bytes = slab_bytes

    def _ensure_cpu_scratch(self) -> None:
        if not self._needs_f32_scratch:
            return
        scratch_elems = min(self._max_param_numel, _agg._MAX_SCRATCH_F32_ELEMS)
        cur_elems = int(self._cpu_f32_scratch.numel()) if self._cpu_f32_scratch is not None else 0
        if scratch_elems > cur_elems:
            self._cpu_f32_scratch = torch.empty(scratch_elems, dtype=torch.float32, device="cpu")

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
        if isinstance(module_or_named_params, nn.Module):
            items: list[tuple[str, torch.Tensor]] = [
                (f"{prefix}.{n}" if prefix else n, p)
                for n, p in module_or_named_params.named_parameters()
            ]
        else:
            items = [(f"{prefix}.{n}" if prefix else str(n), p) for n, p in module_or_named_params]
        existing_ids = {id(p) for p in self._params_by_name.values()}
        added: list[str] = []
        for name, p in items:
            if not p.is_floating_point():
                continue
            if self.trainable_only and not p.requires_grad:
                continue
            if name in self._params_by_name or id(p) in existing_ids:
                continue
            existing_ids.add(id(p))
            if any(
                tok in name.lower() for tok in ("embed", "wte", "wpe")
            ) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):
                self._emb_param_names.add(name)
            self._register_tensor(name, p)
            added.append(name)
        if added:
            self._ensure_staging_slabs()
            self._ensure_cpu_scratch()
        return added

    def refresh_trainable_params(self) -> list[str]:
        """Scan `self.model` for newly `requires_grad=True` floating-point params and track them."""
        if self.model is None:
            return []
        return self.register_module(self.model)

    def _register_tensor(self, name: str, t: torch.Tensor) -> None:
        loc = _unwrap_live_local(t)
        is_acc = is_accelerator_tensor(loc)
        nbytes = int(loc.numel() * loc.element_size())
        if is_acc:
            self._has_accelerator = True
            self._total_acc_bytes += _align_up(max(1, nbytes), 16)
        self._max_param_bytes = max(self._max_param_bytes, nbytes)
        self._max_param_numel = max(self._max_param_numel, int(loc.numel()))
        if loc.dtype is not torch.float32:
            self._needs_f32_scratch = True
        self._params_by_name[name] = t
        shadow = loc.detach().to(device="cpu", dtype=torch.float32).clone()
        shadow = safe_pin_memory(
            shadow,
            device=loc.device if is_acc else None,
            enabled=self.pin_shadow and is_acc,
        )
        self._shadows[name] = shadow
        if self.mode == "polyak_window":
            self._window_bufs[name] = deque(maxlen=self.window_size)

    def _build_validated_window_bufs(
        self,
        raw_wb: Any,
        *,
        window_valid_len: Any = None,
        target_mode: EMAMode,
        target_window_size: int,
        expected_shadows: dict[str, torch.Tensor],
    ) -> dict[str, deque[torch.Tensor]]:
        return build_validated_window_bufs(
            raw_wb,
            window_valid_len=window_valid_len,
            target_mode=target_mode,
            target_window_size=target_window_size,
            expected_shadows=expected_shadows,
        )

    def _rebuild_window_sums(self) -> None:
        rebuild_window_sums(self)

    def _swa_effective_weight(self, update_idx: int, sample_weight: float | None) -> float:
        return swa_effective_weight(self.swa_weight_mode, update_idx, sample_weight)

    def _ensure_swa_weight_spans(self, name: str, full_numel: int) -> list[tuple[int, float]]:
        return ensure_swa_weight_spans(self, name, full_numel)

    def _parse_swa_weight_sums(
        self,
        raw_ws: Any,
        *,
        target_mode: EMAMode,
        num_updates: int,
        expected_shadows: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        return parse_swa_weight_sums(
            raw_ws,
            target_mode=target_mode,
            num_updates=num_updates,
            expected_shadows=expected_shadows,
        )

    def _parse_swa_weight_spans(
        self,
        raw_sp: Any,
        *,
        target_mode: EMAMode,
        swa_weight_sums: dict[str, float],
        expected_shadows: dict[str, torch.Tensor],
    ) -> dict[str, list[tuple[int, float]]]:
        return parse_swa_weight_spans(
            raw_sp,
            target_mode=target_mode,
            swa_weight_sums=swa_weight_sums,
            expected_shadows=expected_shadows,
        )

    def _rebuild_window_bufs(self, raw_wb: Any = None, window_valid_len: Any = None) -> None:
        self._window_partials.clear()
        self._window_nonfinite.clear()
        self._window_bufs = build_validated_window_bufs(
            raw_wb,
            window_valid_len=window_valid_len,
            target_mode=self.mode,
            target_window_size=self.window_size,
            expected_shadows=self._shadows,
        )
        rebuild_window_sums(self)

    def _get_d2h_stream(self, device: torch.device) -> Any:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        st = self._d2h_streams.get(key)
        if st is None:
            st = create_device_stream(device)
            self._d2h_streams[key] = st
        return st

    def _effective_ema_decay(self, update_idx: int, step_count: int | None = None) -> float:
        s = int(self.call_count if step_count is None else step_count)
        return effective_ema_decay(
            mode=self.mode,
            decay_schedule=self.decay_schedule,
            decay=self.decay,
            min_decay=self.min_decay,
            warmup_steps=self.warmup_steps,
            update_every=self.update_every,
            update_after_step=self.update_after_step,
            inv_gamma=self.inv_gamma,
            power=self.power,
            gamma=self.gamma,
            update_idx=update_idx,
            step_count=s,
        )

    def _drain_completed_futures(self) -> None:
        """Pop completed worker futures and re-raise any background exception promptly."""
        done_futs: list[Future[None]] = []
        with self._lock:
            if not self._pending_futures:
                return
            keep: list[Future[None]] = []
            for fut in self._pending_futures:
                if fut.done():
                    done_futs.append(fut)
                else:
                    keep.append(fut)
            self._pending_futures = keep
        for fut in done_futs:
            fut.result()

    def _to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor:
        return to_f32_chunk(self, src_1d)

    def _apply_chunk_to_shadow(
        self,
        name: str,
        elem_offset: int,
        sample_1d: torch.Tensor,
        *,
        update_idx: int,
        step_count: int | None = None,
        is_final_chunk: bool,
        full_shape: tuple[int, ...],
        full_numel: int,
        sample_weight: float | None = None,
    ) -> None:
        apply_chunk_to_shadow(
            self,
            name,
            elem_offset,
            sample_1d,
            update_idx=update_idx,
            step_count=step_count,
            is_final_chunk=is_final_chunk,
            full_shape=full_shape,
            full_numel=full_numel,
            sample_weight=sample_weight,
        )

    def _process_packed_slab_cpu(
        self,
        entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]],
        *,
        update_idx: int,
        step_count: int | None = None,
        ev_read: Any | None = None,
        slot_idx: int | None = None,
        sample_weight: float | None = None,
    ) -> None:
        try:
            if ev_read is not None:
                ev_read.synchronize()
            for name, elem_offset, sample_1d, is_final, full_shape, full_numel in entries:
                self._apply_chunk_to_shadow(
                    name,
                    elem_offset,
                    sample_1d,
                    update_idx=update_idx,
                    step_count=step_count,
                    is_final_chunk=is_final,
                    full_shape=full_shape,
                    full_numel=full_numel,
                    sample_weight=sample_weight,
                )
        finally:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()

    def _dispatch_slab(
        self,
        entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]],
        *,
        update_idx: int,
        step_count: int | None = None,
        ev_read: Any | None = None,
        slot_idx: int | None = None,
        sample_weight: float | None = None,
    ) -> None:
        if not entries:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()
            return
        if self._executor is not None and not self._closed:
            fut = self._executor.submit(
                self._process_packed_slab_cpu,
                entries,
                update_idx=update_idx,
                step_count=step_count,
                ev_read=ev_read,
                slot_idx=slot_idx,
                sample_weight=sample_weight,
            )
            with self._lock:
                self._pending_futures.append(fut)
        else:
            self._process_packed_slab_cpu(
                entries,
                update_idx=update_idx,
                step_count=step_count,
                ev_read=ev_read,
                slot_idx=slot_idx,
                sample_weight=sample_weight,
            )

    def update(self, step: int | None = None, *, weight: float | None = None) -> bool:
        """Sample live parameters into host FP32 shadow state with 0 B GPU VRAM allocation."""
        if self._closed:
            raise RuntimeError("HostPolyakEMA.update() called after close().")
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.update() cannot be called inside swap_for_eval().")
        if weight is not None:
            if isinstance(weight, bool):
                raise TypeError(
                    f"HostPolyakEMA.update(weight=...) must be a positive finite float, got bool {weight!r}"
                )
            if self.mode != "swa":
                raise ValueError(
                    f"HostPolyakEMA.update(weight=...) is supported only in mode='swa', got mode={self.mode!r}"
                )
            w_f = float(weight)
            if not math.isfinite(w_f) or w_f <= 0.0:
                raise ValueError(
                    f"HostPolyakEMA.update(weight=...) must be finite and > 0.0, got {weight!r}"
                )
        else:
            w_f = None
        self._drain_completed_futures()

        if step is not None:
            s_i = int(step)
            if s_i < 1:
                raise ValueError(
                    f"HostPolyakEMA.update(step=...) expects 1-based step >= 1, got {step}"
                )
            if self._last_step > 0 and s_i == self._last_step:
                return False
            next_call = s_i
        else:
            next_call = self.call_count + 1
        if self.mode == "swa" and (next_call % self.update_every) == 0:
            chk_w = self._swa_effective_weight(self.num_updates + 1, w_f)
            for pname in self._shadows:
                sp = self._swa_weight_spans.get(pname)
                max_w = (
                    max((w for _, w in sp), default=0.0)
                    if sp
                    else float(self._swa_weight_sums.get(pname, 0.0))
                )
                if not math.isfinite(max_w + chk_w):
                    raise OverflowError(
                        f"HostPolyakEMA SWA weight sum overflowed for {pname!r}: "
                        f"prev={max_w!r} + weight={chk_w!r}"
                    )
        if step is not None:
            self._last_step = next_call
            self.call_count = next_call
        else:
            self.call_count = next_call
        if (self.call_count % self.update_every) != 0:
            return False

        self.num_updates += 1
        u_idx = self.num_updates
        step_snap = self.call_count
        with torch.no_grad():
            acc_items: list[tuple[str, torch.Tensor]] = []
            cpu_entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]] = []
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_live_local(p)
                if p_loc.numel() == 0:
                    continue
                if is_accelerator_tensor(p_loc):
                    acc_items.append((name, p_loc))
                else:
                    src = (
                        p_loc.detach().reshape(-1).clone()
                        if self._executor is not None and not self._closed
                        else p_loc.detach().reshape(-1)
                    )
                    cpu_entries.append((name, 0, src, True, tuple(p_loc.shape), int(p_loc.numel())))

            if cpu_entries:
                self._dispatch_slab(
                    cpu_entries, update_idx=u_idx, step_count=step_snap, sample_weight=w_f
                )

            if acc_items and self._staging_slabs:
                by_dev: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
                for name, p_loc in acc_items:
                    by_dev.setdefault(p_loc.device, []).append((name, p_loc))

                for dev, items in by_dev.items():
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
                    cursor_b = 0
                    slab_entries: list[
                        tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]
                    ] = []
                    slab_cap = self._staging_slab_bytes

                    def _flush_active_slab(
                        _mod: Any = mod,
                        _d2h_stream: Any = d2h_stream,
                        _dev: torch.device = dev,
                    ) -> None:
                        nonlocal slot_idx, slot_held, cursor_b, slab_entries, last_ev
                        if not slab_entries:
                            return
                        with _mod.stream(_d2h_stream):
                            ev = create_device_event(_dev)
                            ev.record(_d2h_stream)
                        last_ev = ev
                        handed_slot = slot_idx
                        slot_held = None
                        self._dispatch_slab(
                            slab_entries,
                            update_idx=u_idx,
                            step_count=step_snap,
                            ev_read=ev,
                            slot_idx=handed_slot,
                            sample_weight=w_f,
                        )
                        slab_entries = []
                        cursor_b = 0
                        next_slot = self._slot_cursor & 1
                        self._slot_cursor += 1
                        self._slot_free[next_slot].wait()
                        self._slot_free[next_slot].clear()
                        slot_idx = next_slot
                        slot_held = next_slot

                    try:
                        with mod.stream(d2h_stream):
                            for name, p_loc in items:
                                es = int(p_loc.element_size())
                                p_flat = p_loc.detach().reshape(-1)
                                full_numel = int(p_flat.numel())
                                full_shape = tuple(p_loc.shape)
                                elem_off = 0
                                while elem_off < full_numel:
                                    cursor_b = _align_up(cursor_b, 16)
                                    rem_b = slab_cap - cursor_b
                                    if rem_b < es:
                                        _flush_active_slab()
                                        rem_b = slab_cap
                                    take_elems = min(full_numel - elem_off, rem_b // es)
                                    take_b = take_elems * es
                                    dst_view = self._staging_slabs[slot_idx][
                                        cursor_b : cursor_b + take_b
                                    ].view(p_loc.dtype)
                                    src_view = p_flat[elem_off : elem_off + take_elems]
                                    dst_view.copy_(src_view, non_blocking=dst_view.is_pinned())
                                    cursor_b += take_b
                                    is_final = (elem_off + take_elems) >= full_numel
                                    slab_entries.append(
                                        (name, elem_off, dst_view, is_final, full_shape, full_numel)
                                    )
                                    elem_off += take_elems
                                if hasattr(p_loc, "record_stream"):
                                    p_loc.record_stream(d2h_stream)

                        if slab_entries:
                            with mod.stream(d2h_stream):
                                ev = create_device_event(dev)
                                ev.record(d2h_stream)
                            last_ev = ev
                            handed_slot = slot_idx
                            slot_held = None
                            self._dispatch_slab(
                                slab_entries,
                                update_idx=u_idx,
                                step_count=step_snap,
                                ev_read=ev,
                                slot_idx=handed_slot,
                                sample_weight=w_f,
                            )
                        elif slot_held is not None:
                            self._slot_free[slot_held].set()
                            slot_held = None
                    finally:
                        if slot_held is not None:
                            self._slot_free[slot_held].set()
                            slot_held = None

                    if last_ev is not None:
                        cur_stream.wait_event(last_ev)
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

    def _eval_shadow_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor:
        return eval_shadow_tensor(self, name, p_loc)

    @contextlib.contextmanager
    def swap_for_eval(self) -> Iterator[None]:
        """Temporarily swap host FP32 shadow weights into `model` with full partial-copy rollback."""
        self.wait()
        backups: dict[str, torch.Tensor] = {}
        copied_names: list[str] = []
        entered_yield = False
        prev_backups = self._active_swap_backups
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
        """Permanently copy host FP32 shadow values into live model parameters (e.g., export)."""
        if self._swapped_depth > 0:
            raise RuntimeError(
                "HostPolyakEMA.copy_to_model() cannot be called inside swap_for_eval()."
            )
        self.wait()
        with torch.no_grad():
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_live_local(p)
                if p_loc.numel() == 0:
                    continue
                p_loc.copy_(self._eval_shadow_tensor(name, p_loc))

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        """Export evaluation weights on CPU (applying `restore_row_rms` when enabled)."""
        self.wait()
        out: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_local(p)
                if p_loc.numel() == 0:
                    out[name] = self._shadows[name].detach().cpu().clone()
                else:
                    out[name] = self._eval_shadow_tensor(name, p_loc).detach().cpu().clone()
        return out

    def get_shadow(self, name: str) -> torch.Tensor:
        """Wait for pending updates and return the CPU FP32 shadow tensor for `name`."""
        self.wait()
        return self._shadows[name]

    def state_dict(self) -> dict[str, Any]:
        """Serialize checkpoint state compatible with `torch.save` and `accelerate`."""
        return build_ema_state_dict(self)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore host FP32 shadow state, config, and counters with strict validation."""
        load_ema_state_dict(self, state_dict)

    def as_dcp_stateful(self) -> _HostEMADCPStateful:
        """Return a TorchTitan-style DCP `Stateful` adapter with CPU-mirror `DTensor` wrapping."""
        return _HostEMADCPStateful(self)

    def report_memory_bytes(self) -> dict[str, int]:
        """Report persistent and staging byte usage (`gpu_persistent_bytes` is strictly `0`)."""
        self.wait()
        shadow_bytes = sum(t.numel() * t.element_size() for t in self._shadows.values())
        staging_bytes = sum(s.numel() * s.element_size() for s in self._staging_slabs)
        scratch_bytes = (
            int(self._cpu_f32_scratch.numel() * self._cpu_f32_scratch.element_size())
            if self._cpu_f32_scratch is not None
            else 0
        )
        window_bytes = sum(
            item.numel() * item.element_size() for dq in self._window_bufs.values() for item in dq
        ) + sum(t.numel() * t.element_size() for t in self._window_sums.values())
        return {
            "gpu_persistent_bytes": 0,
            "gpu_scratch_bytes": 0,
            "host_shadow_bytes": int(shadow_bytes),
            "host_staging_bytes": int(staging_bytes),
            "host_scratch_bytes": int(scratch_bytes),
            "host_window_bytes": int(window_bytes),
            "host_total_bytes": int(shadow_bytes + staging_bytes + scratch_bytes + window_bytes),
            "num_tracked_tensors": len(self._shadows),
        }

    name: str = "host_polyak_ema"

    def on_attach(self, optimizer: Any) -> None:
        del optimizer

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer
        if not self._closed and self._swapped_depth == 0:
            self.update(step=step_ctx.step if step_ctx.step >= 1 else None)

    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        if not self._closed:
            self.wait()

    def close(self) -> None:
        """Flush pending tasks, shut down worker thread, and release model/host references."""
        if self._swapped_depth > 0:
            raise RuntimeError(
                "HostPolyakEMA.close() cannot be called while inside swap_for_eval()."
            )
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
            self._shadows.clear()
            self._window_bufs.clear()
            self._window_sums.clear()
            self._window_inc_steps.clear()
            self._window_partials.clear()
            self._window_nonfinite.clear()
            self._swa_weight_sums.clear()
            self._swa_weight_spans.clear()
            self._staging_slabs.clear()
            self._cpu_f32_scratch = None
            self._d2h_streams.clear()


__all__ = [
    "HostPolyakEMA",
    "_WARN_LARGE_MODEL_BYTES",
    "_shutdown_executor_box",
    "_unwrap_live_local",
]
