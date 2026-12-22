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
"""Zero-sync GPU-resident `ZipSRMonitor` ring buffer and lazy telemetry sinks (`M3.4`).

Invariants:
  - Fixed `[ring_capacity, 16]` FP32 ring (`16,384` bytes at default `ring_capacity=256`).
  - Slots `0..7` preserve 100% backward compatibility; slot `8` tracks
    `zipsr/step_weight_flip_ratio`, slots `9..10` reserve async-RL delta/anchor metrics,
    and slots `11..15` are reserved.
  - Zero `.item()`, zero host sync, and zero optional-framework top-level imports during
    `begin_step`, `record_metrics`, and `record_step_stats_from_tensors`.
  - Periodic `non_blocking=True` D2H flush on CUDA (with Event fence) and synchronous copy
    on CPU. Missing optional sink packages (`wandb`, `prometheus_client`, `opentelemetry`)
    are ignored cleanly unless `strict=True`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from typing import Any

import torch

from ._device import get_device_module
from .core.plugin import (
    ParamStepStats,
    StepContext,
    get_active_monitor_provider,
    set_active_monitor_provider,
)
from .runtime.host_dma import create_device_event, safe_pin_memory

MONITOR_NUM_METRICS: int = 16

MONITOR_METRIC_KEYS: tuple[str, ...] = (
    "zipsr/sub_ulp_update_ratio",
    "zipsr/cautious_active_rate",
    "zipsr/m_scale_log_mean",
    "zipsr/v_scale_log_mean",
    "zipsr/lagged_clip_triggered",
    "zipsr/hsdp_hash_drift_flag",
    "zipsr/cold_expert_skip_ratio",
    "zipsr/nonfinite_step_flag",
    "zipsr/step_weight_flip_ratio",
    "zipsr/delta_overflow_block_ratio",
    "zipsr/anchor_staleness_lambda",
    "zipsr/reserved_slot_11",
    "zipsr/reserved_slot_12",
    "zipsr/reserved_slot_13",
    "zipsr/reserved_slot_14",
    "zipsr/reserved_slot_15",
)

_METRIC_NAME_TO_IDX: dict[str, int] = {}
for _idx, _full_key in enumerate(MONITOR_METRIC_KEYS):
    _METRIC_NAME_TO_IDX[_full_key] = _idx
    _METRIC_NAME_TO_IDX[_full_key.split("/", 1)[1]] = _idx


def _is_rocm_build() -> bool:
    return getattr(torch.version, "hip", None) is not None


class CallbackSink:
    """Invoke a user callback `fn(row, step=step_id)` for each flushed telemetry row."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        if not callable(fn):
            raise TypeError(f"CallbackSink expects a callable, got {type(fn).__name__}")
        self.fn = fn

    def emit(self, row: dict[str, float], step: int) -> None:
        self.fn(row, step=step)


class WandBSink:
    """Lazy Weights & Biases sink (`import wandb` runs inside `emit()` only)."""

    def __init__(
        self,
        project: str | None = None,
        *,
        prefix: str = "",
        strict: bool = False,
        **init_kwargs: Any,
    ) -> None:
        self.project = project
        self.prefix = str(prefix)
        self.strict = bool(strict)
        self.init_kwargs = dict(init_kwargs)
        self.dropped_rows: int = 0
        self.emitted_rows: int = 0

    def emit(self, row: dict[str, float], step: int) -> None:
        try:
            import wandb
        except ImportError:
            self.dropped_rows += 1
            if self.strict:
                raise
            return
        if self.project is not None and getattr(wandb, "run", None) is None:
            wandb.init(project=self.project, **self.init_kwargs)
        payload = {f"{self.prefix}{k}": float(v) for k, v in row.items() if k != "step"}
        wandb.log(payload, step=int(step))
        self.emitted_rows += 1


class PrometheusOTelSink:
    """Lazy Prometheus / OpenTelemetry sink (zero top-level framework imports)."""

    def __init__(
        self,
        namespace: str = "zipsr",
        *,
        mode: str = "auto",
        strict: bool = False,
    ) -> None:
        if mode not in ("auto", "prometheus", "otel"):
            raise ValueError(
                f"PrometheusOTelSink mode must be 'auto', 'prometheus', or 'otel', got {mode!r}"
            )
        self.namespace = str(namespace)
        self.mode = mode
        self.strict = bool(strict)
        self.last_values: dict[str, float] = {}
        self.dropped_rows: int = 0
        self.emitted_rows: int = 0
        self.active_backend: str | None = None
        self._prom_gauges: dict[str, Any] = {}
        self._otel_meter: Any = None
        self._otel_gauges: dict[str, Any] = {}

    def _metric_name(self, key: str) -> str:
        short = key.split("/", 1)[1] if "/" in key else key
        return f"{self.namespace}_{short}" if self.namespace else short

    def _try_emit_prometheus(self, row: dict[str, float]) -> bool:
        try:
            import prometheus_client
        except ImportError:
            return False
        gauge_cls = prometheus_client.Gauge
        for key, val in row.items():
            if key == "step":
                continue
            mname = self._metric_name(key)
            g = self._prom_gauges.get(mname)
            if g is None:
                g = gauge_cls(mname, f"ZipSR telemetry metric {key}")
                self._prom_gauges[mname] = g
            g.set(float(val))
        self.active_backend = "prometheus"
        return True

    def _try_emit_otel(self, row: dict[str, float]) -> bool:
        try:
            import opentelemetry.metrics as otel_metrics
        except ImportError:
            return False
        if self._otel_meter is None:
            self._otel_meter = otel_metrics.get_meter(self.namespace or "zipsr")
        for key, val in row.items():
            if key == "step":
                continue
            mname = self._metric_name(key)
            if hasattr(self._otel_meter, "create_gauge"):
                g = self._otel_gauges.get(mname)
                if g is None:
                    g = self._otel_meter.create_gauge(mname)
                    self._otel_gauges[mname] = g
                g.set(float(val))
            elif mname not in self._otel_gauges and hasattr(
                self._otel_meter, "create_observable_gauge"
            ):

                def _make_cb(metric_key: str) -> Callable[[Any], Any]:
                    def _cb(_options: Any) -> list[Any]:
                        return [otel_metrics.Observation(self.last_values.get(metric_key, 0.0))]

                    return _cb

                self._otel_gauges[mname] = self._otel_meter.create_observable_gauge(
                    mname, callbacks=[_make_cb(key)]
                )
        self.active_backend = "otel"
        return True

    def emit(self, row: dict[str, float], step: int) -> None:
        del step
        for key, val in row.items():
            if key != "step":
                self.last_values[key] = float(val)

        emitted = False
        if self.mode in ("auto", "prometheus"):
            emitted = self._try_emit_prometheus(row)
        if not emitted and self.mode in ("auto", "otel"):
            emitted = self._try_emit_otel(row)

        if emitted:
            self.emitted_rows += 1
            return
        self.dropped_rows += 1
        if self.strict:
            raise ImportError(
                f"PrometheusOTelSink(mode={self.mode!r}, strict=True) could not import "
                "prometheus_client or opentelemetry.metrics."
            )


class ZipSRMonitor:
    """Fixed-size GPU-resident ring buffer telemetry with zero per-step `.item()` sync."""

    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        ring_capacity: int = 256,
        flush_every: int = 50,
        enabled: bool = True,
        sinks: Iterable[Any] | None = None,
    ) -> None:
        if int(ring_capacity) < 1:
            raise ValueError(f"ring_capacity must be >= 1, got {ring_capacity}")
        if int(flush_every) < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every}")

        self.device = torch.device(device)
        self.ring_capacity = int(ring_capacity)
        self.flush_every = int(flush_every)
        self.enabled = bool(enabled)
        self.sinks: list[Any] = list(sinks) if sinks is not None else []

        # Fixed device-resident ring storage: [256, 16] FP32 == 16,384 bytes (1 cacheline/row).
        self.ring = torch.zeros(
            (self.ring_capacity, MONITOR_NUM_METRICS),
            dtype=torch.float32,
            device=self.device,
        )
        self.counts = torch.zeros(
            (self.ring_capacity, MONITOR_NUM_METRICS),
            dtype=torch.float32,
            device=self.device,
        )
        self.step_ids = torch.full(
            (self.ring_capacity,),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self.cursor = torch.zeros((1,), dtype=torch.int64, device=self.device)

        # Preallocated device constants avoid allocations inside CUDAGraph capture.
        self._one_f32 = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._one_i64 = torch.ones((1,), dtype=torch.int64, device=self.device)
        self._zero_f32 = torch.zeros((), dtype=torch.float32, device=self.device)
        self._zero_f32_1d = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._scratch_f32_1d = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._active_slot_idx_1d = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._active_slot_int: int | None = None

        # Preallocated host staging mirror (pinned only on non-ROCm CUDA devices).
        use_pin = self.device.type == "cuda" and not _is_rocm_build()
        self._host_ring = safe_pin_memory(
            torch.zeros((self.ring_capacity, MONITOR_NUM_METRICS), dtype=torch.float32),
            device=self.device,
            enabled=use_pin,
        )
        self._host_counts = safe_pin_memory(
            torch.zeros((self.ring_capacity, MONITOR_NUM_METRICS), dtype=torch.float32),
            device=self.device,
            enabled=use_pin,
        )
        self._host_step_ids = safe_pin_memory(
            torch.full((self.ring_capacity,), -1, dtype=torch.int64),
            device=self.device,
            enabled=use_pin,
        )
        self._pending_event: Any = None
        self._last_flushed_step: int = -1
        self._unflushed_steps: int = 0
        self._flush_count: int = 0
        self._sink_history: list[dict[str, float]] = []
        if get_active_monitor_provider() is None:
            set_active_monitor_provider(_MONITOR_HOOK_PROVIDER)

    name: str = "monitor"

    def on_attach(self, optimizer: Any) -> None:
        del optimizer
        if get_active_monitor_provider() is None:
            set_active_monitor_provider(_MONITOR_HOOK_PROVIDER)

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        if not self.enabled:
            return
        if not getattr(optimizer, "_monitor_step_begun", False):
            self.begin_step(step_ctx.step)

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group
        if not self.enabled or stats is None or stats.total_elems <= 0:
            return
        denom = float(stats.total_elems)
        self.record_metrics(
            sub_ulp_update_ratio=float(stats.sub_ulp_hits) / denom,
            cautious_active_rate=float(stats.cautious_active) / denom,
        )

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        if not self.enabled:
            return
        if not bool(getattr(optimizer, "capturable", False)):
            self.maybe_flush(step_ctx.step)

    def state_dict(self) -> dict[str, Any]:
        return {
            "ring_capacity": self.ring_capacity,
            "flush_every": self.flush_every,
            "enabled": self.enabled,
            "last_flushed_step": self._last_flushed_step,
            "unflushed_steps": self._unflushed_steps,
            "flush_count": self._flush_count,
            "ring": self.ring.detach().cpu().clone(),
            "counts": self.counts.detach().cpu().clone(),
            "step_ids": self.step_ids.detach().cpu().clone(),
            "cursor": self.cursor.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "enabled" in state:
            self.enabled = bool(state["enabled"])
        if "flush_every" in state:
            self.flush_every = int(state["flush_every"])
        if "last_flushed_step" in state:
            self._last_flushed_step = int(state["last_flushed_step"])
        if "unflushed_steps" in state:
            self._unflushed_steps = int(state["unflushed_steps"])
        if "flush_count" in state:
            self._flush_count = int(state["flush_count"])
        if "ring" in state and isinstance(state["ring"], torch.Tensor):
            src_r = state["ring"].to(device=self.device, dtype=self.ring.dtype)
            if (
                src_r.ndim == 2
                and src_r.shape[0] == self.ring.shape[0]
                and src_r.shape[1] < self.ring.shape[1]
            ):
                self.ring.zero_()
                self.ring[:, : src_r.shape[1]].copy_(src_r)
            else:
                self.ring.copy_(src_r)
        if "counts" in state and isinstance(state["counts"], torch.Tensor):
            src_c = state["counts"].to(device=self.device, dtype=self.counts.dtype)
            if (
                src_c.ndim == 2
                and src_c.shape[0] == self.counts.shape[0]
                and src_c.shape[1] < self.counts.shape[1]
            ):
                self.counts.zero_()
                self.counts[:, : src_c.shape[1]].copy_(src_c)
            else:
                self.counts.copy_(src_c)
        if "step_ids" in state and isinstance(state["step_ids"], torch.Tensor):
            self.step_ids.copy_(state["step_ids"].to(device=self.device, dtype=self.step_ids.dtype))
        if "cursor" in state and isinstance(state["cursor"], torch.Tensor):
            self.cursor.copy_(state["cursor"].to(device=self.device, dtype=self.cursor.dtype))

    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        if self.enabled:
            self.drain()

    def add_sink(self, sink: Any) -> None:
        self.sinks.append(sink)

    def ring_nbytes(self) -> int:
        return int(self.ring.numel() * self.ring.element_size())

    def reset(self) -> None:
        """Clear device ring buffers, host mirror, and flush watermark."""
        if self._pending_event is not None:
            try:
                self._pending_event.synchronize()
            except Exception:
                pass
            self._pending_event = None
        self.ring.zero_()
        self.counts.zero_()
        self.step_ids.fill_(-1)
        self.cursor.zero_()
        self._active_slot_idx_1d.zero_()
        self._active_slot_int = None
        self._host_ring.zero_()
        self._host_counts.zero_()
        self._host_step_ids.fill_(-1)
        self._last_flushed_step = -1
        self._unflushed_steps = 0
        self._flush_count = 0

    def slot_tensors(
        self, step: int | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(ring, counts, slot_idx_0d)` purely on device with zero `.item()` sync."""
        if isinstance(step, torch.Tensor):
            step_i64 = step.detach().to(device=self.device, dtype=torch.int64).reshape(())
            slot_t = torch.remainder(step_i64, self.ring_capacity)
        else:
            slot_t = torch.full(
                (), int(step) % self.ring_capacity, dtype=torch.int64, device=self.device
            )
        return self.ring, self.counts, slot_t

    def begin_step(self, step: int | torch.Tensor) -> None:
        """Zero target ring slot, record `step_id`, and advance cursor purely on device."""
        if not self.enabled:
            return
        if isinstance(step, torch.Tensor):
            step_i64 = step.detach().to(device=self.device, dtype=torch.int64).reshape(())
            slot_1d = torch.remainder(step_i64, self.ring_capacity).reshape(1)
            self.ring.index_fill_(0, slot_1d, 0.0)
            self.counts.index_fill_(0, slot_1d, 0.0)
            self.step_ids.index_copy_(0, slot_1d, step_i64.reshape(1))
            self._active_slot_idx_1d.copy_(slot_1d)
            self._active_slot_int = None
        else:
            s_int = int(step)
            slot = s_int % self.ring_capacity
            self.ring[slot].zero_()
            self.counts[slot].zero_()
            self.step_ids[slot].fill_(s_int)
            self._active_slot_idx_1d.fill_(slot)
            self._active_slot_int = slot
        self.cursor.add_(self._one_i64)
        self._unflushed_steps += 1

    def _resolve_slot_1d(self, step: int | torch.Tensor | None) -> tuple[int | None, torch.Tensor]:
        if step is None:
            return self._active_slot_int, self._active_slot_idx_1d
        if isinstance(step, torch.Tensor):
            step_i64 = step.detach().to(device=self.device, dtype=torch.int64).reshape(())
            return None, torch.remainder(step_i64, self.ring_capacity).reshape(1)
        slot = int(step) % self.ring_capacity
        self._active_slot_idx_1d.fill_(slot)
        return slot, self._active_slot_idx_1d

    def _to_1d_f32(self, value: torch.Tensor | float, *, use_scratch: bool = True) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=self.device, dtype=torch.float32).reshape(1)
        fv = float(value)
        if fv == 0.0:
            return self._zero_f32_1d
        if fv == 1.0:
            return self._one_f32
        if use_scratch:
            self._scratch_f32_1d.fill_(fv)
            return self._scratch_f32_1d
        return torch.tensor([fv], dtype=torch.float32, device=self.device)

    def record_metrics(
        self,
        metrics: dict[str, torch.Tensor | float] | None = None,
        *,
        step: int | torch.Tensor | None = None,
        sub_ulp_update_ratio: torch.Tensor | float | None = None,
        cautious_active_rate: torch.Tensor | float | None = None,
        m_scale_log_mean: torch.Tensor | float | None = None,
        v_scale_log_mean: torch.Tensor | float | None = None,
        lagged_clip_triggered: torch.Tensor | float | None = None,
        hsdp_hash_drift_flag: torch.Tensor | float | None = None,
        cold_expert_skip_ratio: torch.Tensor | float | None = None,
        nonfinite_step_flag: torch.Tensor | float | None = None,
        step_weight_flip_ratio: torch.Tensor | float | None = None,
        delta_overflow_block_ratio: torch.Tensor | float | None = None,
        anchor_staleness_lambda: torch.Tensor | float | None = None,
        weight: torch.Tensor | float | None = None,
    ) -> None:
        """Accumulate any subset of the 16 telemetry metrics purely on device (zero `.item()`)."""
        if not self.enabled:
            return
        slot_int, slot_1d = self._resolve_slot_1d(step)
        w_is_t = isinstance(weight, torch.Tensor)
        w_val_f = 1.0 if weight is None else (0.0 if w_is_t else float(weight))
        w_1d = self._one_f32 if weight is None else self._to_1d_f32(weight, use_scratch=False)

        updates: dict[int, torch.Tensor | float] = {}
        if metrics:
            for k, v in metrics.items():
                col = _METRIC_NAME_TO_IDX.get(k)
                if col is None:
                    raise KeyError(
                        f"Unknown ZipSRMonitor metric key {k!r}; expected one of {MONITOR_METRIC_KEYS}"
                    )
                updates[col] = v

        named = (
            (0, sub_ulp_update_ratio),
            (1, cautious_active_rate),
            (2, m_scale_log_mean),
            (3, v_scale_log_mean),
            (4, lagged_clip_triggered),
            (5, hsdp_hash_drift_flag),
            (6, cold_expert_skip_ratio),
            (7, nonfinite_step_flag),
            (8, step_weight_flip_ratio),
            (9, delta_overflow_block_ratio),
            (10, anchor_staleness_lambda),
        )
        for col, val in named:
            if val is not None:
                updates[col] = val

        if not updates:
            return

        for col, val in updates.items():
            if slot_int is not None:
                if isinstance(val, torch.Tensor):
                    self.ring[slot_int, col].add_(
                        val.detach().to(device=self.device, dtype=torch.float32).reshape(())
                    )
                else:
                    self.ring[slot_int, col].add_(float(val))
                if w_is_t:
                    self.counts[slot_int, col].add_(w_1d.reshape(()))
                else:
                    self.counts[slot_int, col].add_(w_val_f)
            else:
                v_1d = self._to_1d_f32(val)
                self.ring.select(1, col).index_add_(0, slot_1d, v_1d)
                self.counts.select(1, col).index_add_(0, slot_1d, w_1d)

    def record_step_stats_from_tensors(
        self,
        *,
        step: int | torch.Tensor | None = None,
        m_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
        sub_ulp_update_ratio: torch.Tensor | None = None,
        cautious_active_rate: torch.Tensor | None = None,
        hsdp_hash_drift_flag: torch.Tensor | float | None = None,
        step_weight_flip_ratio: torch.Tensor | None = None,
    ) -> None:
        """Compute and accumulate device-only health metrics with zero `.item()` sync."""
        if not self.enabled:
            return
        kwargs: dict[str, torch.Tensor | float] = {}
        if sub_ulp_update_ratio is not None:
            kwargs["sub_ulp_update_ratio"] = sub_ulp_update_ratio
        if cautious_active_rate is not None:
            kwargs["cautious_active_rate"] = cautious_active_rate
        if hsdp_hash_drift_flag is not None:
            kwargs["hsdp_hash_drift_flag"] = hsdp_hash_drift_flag
        if step_weight_flip_ratio is not None:
            kwargs["step_weight_flip_ratio"] = step_weight_flip_ratio
        if m_scale is not None and m_scale.numel() > 0:
            ms_f = m_scale.detach().to(device=self.device, dtype=torch.float32)
            kwargs["m_scale_log_mean"] = torch.log10(torch.clamp(ms_f, min=1e-30)).mean()
        if v_scale is not None and v_scale.numel() > 0:
            vs_f = v_scale.detach().to(device=self.device, dtype=torch.float32)
            kwargs["v_scale_log_mean"] = torch.log10(torch.clamp(vs_f, min=1e-30)).mean()
        if active_mask is not None and active_mask.numel() > 0:
            am_f = active_mask.detach().to(device=self.device, dtype=torch.float32)
            kwargs["cold_expert_skip_ratio"] = 1.0 - am_f.mean()
        if lr_scale is not None:
            ls_f = lr_scale.detach().to(device=self.device, dtype=torch.float32).reshape(())
            kwargs["lagged_clip_triggered"] = (ls_f < 1.0).to(dtype=torch.float32)
            kwargs["nonfinite_step_flag"] = (~torch.isfinite(ls_f)).to(dtype=torch.float32)
        self.record_metrics(step=step, metrics=kwargs)

    def _emit_from_host_mirror(self) -> list[dict[str, float]]:
        step_ids_list = self._host_step_ids.tolist()
        ring_cpu = self._host_ring
        cnt_cpu = self._host_counts

        candidates: list[tuple[int, int]] = []
        for slot_i, sid in enumerate(step_ids_list):
            if sid >= 0 and sid > self._last_flushed_step:
                candidates.append((int(sid), slot_i))
        candidates.sort(key=lambda pair: pair[0])

        rows: list[dict[str, float]] = []
        for sid, slot_i in candidates:
            denom = torch.clamp(cnt_cpu[slot_i], min=1.0)
            vals = (ring_cpu[slot_i] / denom).tolist()
            row: dict[str, float] = {"step": float(sid)}
            for col, key in enumerate(MONITOR_METRIC_KEYS):
                row[key] = float(vals[col])
            rows.append(row)
            self._last_flushed_step = sid
            for sink in self.sinks:
                try:
                    sink.emit(row, step=sid)
                except Exception as exc:
                    if getattr(sink, "strict", False):
                        raise
                    if hasattr(sink, "dropped_rows"):
                        sink.dropped_rows = int(sink.dropped_rows) + 1
                    warnings.warn(
                        f"ZipSRMonitor sink {type(sink).__name__}.emit() failed at step={sid} "
                        f"(strict=False, row dropped): {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        return rows

    def _copy_to_host(self, *, non_blocking: bool) -> list[dict[str, float]]:
        emitted: list[dict[str, float]] = []
        if self.device.type == "cuda":
            mod = get_device_module(self.device)
            if self._pending_event is not None:
                self._pending_event.synchronize()
                emitted.extend(self._emit_from_host_mirror())
                self._pending_event = None
            can_nb = bool(non_blocking and self._host_ring.is_pinned())
            self._host_ring.copy_(self.ring, non_blocking=can_nb)
            self._host_counts.copy_(self.counts, non_blocking=can_nb)
            self._host_step_ids.copy_(self.step_ids, non_blocking=can_nb)
            ev = create_device_event(self.device)
            ev.record(mod.current_stream(self.device))
            if can_nb:
                self._pending_event = ev
                self._flush_count += 1
                self._unflushed_steps = 0
                return emitted
            ev.synchronize()
            emitted.extend(self._emit_from_host_mirror())
            self._flush_count += 1
            self._unflushed_steps = 0
            return emitted

        # CPU (or non-CUDA fallback): synchronous copy directly into preallocated host mirror.
        self._host_ring.copy_(self.ring)
        self._host_counts.copy_(self.counts)
        self._host_step_ids.copy_(self.step_ids)
        emitted.extend(self._emit_from_host_mirror())
        self._flush_count += 1
        self._unflushed_steps = 0
        return emitted

    def maybe_flush(self, step: int, *, force: bool = False) -> list[dict[str, float]]:
        """Flush buffered ring rows every `flush_every` steps (or immediately when `force=True`)."""
        if not self.enabled:
            return []
        if not force and self._unflushed_steps < self.flush_every:
            return []
        return self._copy_to_host(non_blocking=not force)

    def drain(self) -> list[dict[str, float]]:
        """Synchronously flush all pending ring rows and emit them to registered sinks."""
        if not self.enabled:
            return []
        rows = self._copy_to_host(non_blocking=False)
        if self._pending_event is not None:
            self._pending_event.synchronize()
            rows.extend(self._emit_from_host_mirror())
            self._pending_event = None
        return rows


def record_optimizer_step_stats(
    monitor: ZipSRMonitor | None,
    *,
    step: int | torch.Tensor,
    st: dict[str, Any] | None = None,
    lr_scale: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
) -> None:
    """Lightweight helper invoked by `ZipSRAdamW` without bloating `optim.py`."""
    if monitor is None or not monitor.enabled:
        return
    m_scale = st.get("m_scale") if st is not None else None
    v_scale = st.get("v_scale") if st is not None else None
    if m_scale is None and st is not None and "exp_avg" in st:
        m_obj = st["exp_avg"]
        m_scale = getattr(m_obj, "scale", None)
    if v_scale is None and st is not None and "exp_avg_sq" in st:
        v_obj = st["exp_avg_sq"]
        v_scale = getattr(v_obj, "scale", None)
    monitor.record_step_stats_from_tensors(
        step=step,
        m_scale=m_scale,
        v_scale=v_scale,
        active_mask=active_mask,
        lr_scale=lr_scale,
    )


def active_monitor_step(optimizer: Any) -> int | torch.Tensor:
    """Return the active monitor step cursor (device Tensor when `capturable=True`)."""
    st_t = getattr(optimizer, "_monitor_step_t", None)
    if isinstance(st_t, torch.Tensor):
        return st_t
    return int(getattr(optimizer, "_monitor_step_idx", 0))


def begin_opt_monitor(optimizer: Any, *, fallback_monitor: ZipSRMonitor | None = None) -> None:
    """Start a monitor step once per optimizer step, using a device Tensor when `capturable=True`."""
    opt_mon = getattr(optimizer, "monitor", None)
    mon = opt_mon if opt_mon is not None else fallback_monitor
    if mon is None or not getattr(mon, "enabled", True):
        return
    if getattr(optimizer, "_monitor_step_begun", False):
        return
    eff_cap = bool(
        getattr(optimizer, "capturable", False)
        or any(bool(g.get("capturable", False)) for g in getattr(optimizer, "param_groups", ()))
    )
    if eff_cap and hasattr(optimizer, "_monitor_step_t"):
        st_t = getattr(optimizer, "_monitor_step_t", None)
        if not isinstance(st_t, torch.Tensor) or st_t.device != mon.device:
            st_t = torch.zeros((), dtype=torch.int64, device=mon.device)
            optimizer._monitor_step_t = st_t
        st_t.add_(1)
        mon.begin_step(st_t)
    else:
        nxt = int(getattr(optimizer, "_monitor_step_idx", 0)) + 1
        if hasattr(optimizer, "_monitor_step_idx"):
            optimizer._monitor_step_idx = nxt
        mon.begin_step(nxt)
    if hasattr(optimizer, "_monitor_step_begun"):
        optimizer._monitor_step_begun = True


def finish_opt_monitor(
    optimizer: Any,
    use_flush: bool = True,
    *,
    fallback_monitor: ZipSRMonitor | None = None,
) -> None:
    """Close the active monitor step and trigger non-blocking flush when not capturable."""
    opt_mon = getattr(optimizer, "monitor", None)
    mon = opt_mon if opt_mon is not None else fallback_monitor
    if hasattr(optimizer, "_monitor_step_begun"):
        optimizer._monitor_step_begun = False
    if (
        mon is not None
        and getattr(mon, "enabled", True)
        and use_flush
        and not bool(getattr(optimizer, "capturable", False))
    ):
        mon.maybe_flush(int(getattr(optimizer, "_monitor_step_idx", 0)))


class _MonitorHookProvider:
    """Default `MonitorHookProtocol` implementation registered by `zipsr_adamw.monitor`."""

    def active_monitor_step(self, optimizer: Any) -> int | torch.Tensor:
        return active_monitor_step(optimizer)

    def begin_opt_monitor(self, optimizer: Any, *, fallback_monitor: Any = None) -> None:
        begin_opt_monitor(optimizer, fallback_monitor=fallback_monitor)

    def finish_opt_monitor(
        self,
        optimizer: Any,
        use_flush: bool = True,
        *,
        fallback_monitor: Any = None,
    ) -> None:
        finish_opt_monitor(optimizer, use_flush=use_flush, fallback_monitor=fallback_monitor)

    def record_optimizer_step_stats(
        self,
        monitor: Any,
        *,
        step: int | Any,
        st: dict[str, Any] | None = None,
        lr_scale: Any = None,
        active_mask: Any = None,
    ) -> None:
        record_optimizer_step_stats(
            monitor,
            step=step,
            st=st,
            lr_scale=lr_scale,
            active_mask=active_mask,
        )


_MONITOR_HOOK_PROVIDER = _MonitorHookProvider()
set_active_monitor_provider(_MONITOR_HOOK_PROVIDER)


__all__ = [
    "MONITOR_METRIC_KEYS",
    "MONITOR_NUM_METRICS",
    "CallbackSink",
    "PrometheusOTelSink",
    "WandBSink",
    "ZipSRMonitor",
    "active_monitor_step",
    "begin_opt_monitor",
    "finish_opt_monitor",
    "record_optimizer_step_stats",
]
