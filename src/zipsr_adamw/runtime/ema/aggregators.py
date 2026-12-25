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
"""Stateful `ShadowAggregator` hierarchy (`ema`, `O(N)` `polyak_window`, span-merged `swa`)."""

from __future__ import annotations

import math
import warnings
from collections import deque
from typing import Any, Protocol, runtime_checkable

import torch

from ..._dtensor import unwrap_local as _unwrap_local
from ..host_dma import safe_pin_memory
from .schedules import (
    DecaySchedule,
    EMAMode,
    SWAWeightMode,
    effective_ema_decay,
    swa_effective_weight,
)

_MAX_SCRATCH_F32_ELEMS: int = 16 * 1024 * 1024  # 64 MiB max reusable CPU FP32 scratch


@runtime_checkable
class ShadowAggregator(Protocol):
    """Chunked host-FP32 shadow state owner shared by EMA, Polyak-window, and SWA engines."""

    mode: EMAMode
    shadows: dict[str, torch.Tensor]
    cpu_f32_scratch: torch.Tensor | None
    max_param_numel: int
    needs_f32_scratch: bool
    pin_shadow: bool
    restore_row_rms: bool
    emb_param_names: set[str]

    def register_shadow(self, name: str, loc: torch.Tensor, *, is_acc: bool) -> torch.Tensor: ...

    def ensure_cpu_scratch(self) -> None: ...

    def to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor: ...

    def apply_chunk(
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
    ) -> None: ...

    def eval_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor: ...

    def memory_bytes(self) -> dict[str, int]: ...

    def clear(self) -> None: ...


def _align_up(val: int, align: int = 16) -> int:
    return ((val + align - 1) // align) * align


def _merge_weight_spans(spans: list[tuple[int, float]]) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for end_idx, w in spans:
        if out and out[-1][1] == w:
            out[-1] = (end_idx, w)
        else:
            out.append((end_idx, w))
    return out


def build_validated_window_bufs(
    raw_wb: Any,
    *,
    window_valid_len: Any = None,
    target_mode: EMAMode,
    target_window_size: int,
    expected_shadows: dict[str, torch.Tensor],
) -> dict[str, deque[torch.Tensor]]:
    if target_mode != "polyak_window":
        return {}
    if not isinstance(raw_wb, dict):
        return {k: deque(maxlen=target_window_size) for k in expected_shadows}
    out: dict[str, deque[torch.Tensor]] = {}
    wl_map = window_valid_len if isinstance(window_valid_len, dict) else {}
    for k, exp_sh in expected_shadows.items():
        entry = raw_wb.get(k)
        dq: deque[torch.Tensor] = deque(maxlen=target_window_size)
        if entry is None:
            out[k] = dq
            continue
        if isinstance(entry, torch.Tensor):
            loc = _unwrap_local(entry).detach().to(device="cpu")
            if loc.ndim != exp_sh.ndim + 1 or tuple(loc.shape[1:]) != tuple(exp_sh.shape):
                raise ValueError(
                    f"EMA window_bufs shape mismatch for {k!r}: got {tuple(loc.shape)}, "
                    f"expected (W, {', '.join(str(d) for d in exp_sh.shape)})"
                )
            n_valid_raw = wl_map.get(k, int(loc.shape[0]))
            n_valid = max(0, min(int(n_valid_raw), int(loc.shape[0]), target_window_size))
            for i in range(n_valid):
                dq.append(loc[i].contiguous().clone())
        elif isinstance(entry, (list, tuple, deque)):
            for item in entry:
                if not isinstance(item, torch.Tensor):
                    raise TypeError(
                        f"Expected Tensor in window_bufs[{k!r}], got {type(item).__name__}"
                    )
                loc = _unwrap_local(item).detach().to(device="cpu")
                if tuple(loc.shape) != tuple(exp_sh.shape):
                    raise ValueError(
                        f"EMA window_bufs shape mismatch for {k!r}: "
                        f"got {tuple(loc.shape)}, expected {tuple(exp_sh.shape)}"
                    )
                dq.append(loc.contiguous().clone())
        else:
            raise TypeError(f"Unsupported window_bufs entry type for {k!r}: {type(entry).__name__}")
        out[k] = dq
    return out


def parse_swa_weight_sums(
    raw_ws: Any,
    *,
    target_mode: EMAMode,
    num_updates: int,
    expected_shadows: dict[str, torch.Tensor],
) -> dict[str, float]:
    if target_mode != "swa":
        return {}
    if raw_ws is None:
        return {k: float(num_updates) for k in expected_shadows} if num_updates > 0 else {}
    if not isinstance(raw_ws, dict):
        raise TypeError(f"EMA swa_weight_sums must be a dict or None, got {type(raw_ws).__name__}")
    out: dict[str, float] = {}
    for k, v in raw_ws.items():
        if k not in expected_shadows:
            continue
        if isinstance(v, bool):
            raise TypeError(f"EMA swa_weight_sums[{k!r}] must be float, got bool {v!r}")
        vf = float(v)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"EMA swa_weight_sums[{k!r}] must be finite and >= 0.0, got {v!r}")
        if vf > 0.0:
            out[k] = vf
    return out


def parse_swa_weight_spans(
    raw_sp: Any,
    *,
    target_mode: EMAMode,
    swa_weight_sums: dict[str, float],
    expected_shadows: dict[str, torch.Tensor],
) -> dict[str, list[tuple[int, float]]]:
    if target_mode != "swa" or raw_sp is None:
        return {}
    if not isinstance(raw_sp, dict):
        raise TypeError(f"EMA swa_weight_spans must be a dict or None, got {type(raw_sp).__name__}")
    out: dict[str, list[tuple[int, float]]] = {}
    for k, vals in raw_sp.items():
        if k not in expected_shadows:
            continue
        full_numel = int(expected_shadows[k].numel())
        if full_numel == 0:
            continue
        if not isinstance(vals, (list, tuple)) or len(vals) == 0:
            raise TypeError(
                f"EMA swa_weight_spans[{k!r}] must be a non-empty list/tuple of (end_idx, weight)"
            )
        parsed: list[tuple[int, float]] = []
        prev_end = 0
        for item in vals:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise TypeError(
                    f"EMA swa_weight_spans[{k!r}] entries must be 2-element (end_idx, weight)"
                )
            end_idx, w = item
            if isinstance(end_idx, bool) or not isinstance(end_idx, int):
                raise TypeError(
                    f"EMA swa_weight_spans[{k!r}] endpoint must be int, got {end_idx!r}"
                )
            if not (prev_end < end_idx <= full_numel):
                raise ValueError(
                    f"EMA swa_weight_spans[{k!r}] endpoints must be strictly increasing in "
                    f"(0, {full_numel}], got {end_idx} after {prev_end}"
                )
            if isinstance(w, bool):
                raise TypeError(f"EMA swa_weight_spans[{k!r}] weight must be float, got bool")
            vf = float(w)
            if not math.isfinite(vf) or vf < 0.0:
                raise ValueError(
                    f"EMA swa_weight_spans[{k!r}] weights must be finite and >= 0.0, got {w!r}"
                )
            parsed.append((end_idx, vf))
            prev_end = end_idx
        if prev_end != full_numel:
            raise ValueError(
                f"EMA swa_weight_spans[{k!r}] must end at full_numel={full_numel}, got {prev_end}"
            )
        merged = _merge_weight_spans(parsed)
        out[k] = merged
        max_w = max(w for _, w in merged)
        if max_w > 0.0:
            swa_weight_sums[k] = max_w
        else:
            swa_weight_sums.pop(k, None)
    return out


class _BaseShadowAggregator:
    """Owns persistent host-FP32 shadow tensors, reusable CPU FP32 scratch, and row-RMS scaling."""

    def __init__(
        self,
        *,
        mode: EMAMode,
        pin_shadow: bool = False,
        restore_row_rms: bool = False,
        shadows: dict[str, torch.Tensor] | None = None,
        cpu_f32_scratch: torch.Tensor | None = None,
        max_param_numel: int = 0,
        needs_f32_scratch: bool = False,
        emb_param_names: set[str] | None = None,
    ) -> None:
        self.mode: EMAMode = mode
        self.pin_shadow = bool(pin_shadow)
        self.restore_row_rms = bool(restore_row_rms)
        self.shadows: dict[str, torch.Tensor] = {} if shadows is None else shadows
        self.cpu_f32_scratch: torch.Tensor | None = cpu_f32_scratch
        self.max_param_numel: int = int(max_param_numel)
        self.needs_f32_scratch: bool = bool(needs_f32_scratch)
        self.emb_param_names: set[str] = set() if emb_param_names is None else emb_param_names

    def register_shadow(self, name: str, loc: torch.Tensor, *, is_acc: bool) -> torch.Tensor:
        """Register one host-FP32 shadow copy (strictly pinned via `runtime/host_dma.py`)."""
        self.max_param_numel = max(self.max_param_numel, int(loc.numel()))
        if loc.dtype is not torch.float32:
            self.needs_f32_scratch = True
        shadow = loc.detach().to(device="cpu", dtype=torch.float32).clone()
        shadow = safe_pin_memory(
            shadow,
            device=loc.device if is_acc else None,
            enabled=self.pin_shadow and is_acc,
        )
        self.shadows[name] = shadow
        return shadow

    def ensure_cpu_scratch(self) -> None:
        """Allocate or grow the reusable CPU FP32 scratch buffer up to `_MAX_SCRATCH_F32_ELEMS`."""
        if not self.needs_f32_scratch:
            return
        scratch_elems = min(self.max_param_numel, _MAX_SCRATCH_F32_ELEMS)
        cur_elems = int(self.cpu_f32_scratch.numel()) if self.cpu_f32_scratch is not None else 0
        if scratch_elems > cur_elems:
            self.cpu_f32_scratch = torch.empty(scratch_elems, dtype=torch.float32, device="cpu")

    def to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor:
        if src_1d.dtype is torch.float32:
            return src_1d
        n = int(src_1d.numel())
        if self.cpu_f32_scratch is None or self.cpu_f32_scratch.numel() < n:
            cap = max(n, min(self.max_param_numel, _MAX_SCRATCH_F32_ELEMS))
            self.cpu_f32_scratch = torch.empty(cap, dtype=torch.float32, device="cpu")
        x_f32 = self.cpu_f32_scratch[:n]
        x_f32.copy_(src_1d)
        return x_f32

    def eval_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor:
        """Return CPU FP32 shadow, optionally restoring live `theta_T` row L2 norms."""
        shadow = self.shadows[name]
        if (
            not self.restore_row_rms
            or p_loc.ndim != 2
            or name in self.emb_param_names
            or name.startswith("__buffer__.")
        ):
            return shadow
        live_norm = p_loc.detach().to(device="cpu", dtype=torch.float32).norm(dim=-1, keepdim=True)
        avg_norm = shadow.norm(dim=-1, keepdim=True)
        scale = torch.where(
            torch.isfinite(live_norm) & (avg_norm > 1e-12),
            live_norm / avg_norm.clamp_min(1e-12),
            torch.ones_like(avg_norm),
        )
        return shadow * scale

    def apply_chunk(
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
        raise NotImplementedError

    def memory_bytes(self) -> dict[str, int]:
        shadow_bytes = sum(t.numel() * t.element_size() for t in self.shadows.values())
        scratch_bytes = (
            int(self.cpu_f32_scratch.numel() * self.cpu_f32_scratch.element_size())
            if self.cpu_f32_scratch is not None
            else 0
        )
        return {
            "host_shadow_bytes": int(shadow_bytes),
            "host_scratch_bytes": int(scratch_bytes),
            "host_window_bytes": 0,
        }

    def clear(self) -> None:
        self.shadows.clear()
        self.cpu_f32_scratch = None


class ExponentialMovingAggregator(_BaseShadowAggregator):
    """Stateful exponential moving average aggregator (`mode='ema'` or `'edm2_power'`)."""

    def __init__(
        self,
        *,
        mode: EMAMode = "ema",
        decay: float = 0.999,
        decay_schedule: DecaySchedule = "linear_warmup",
        min_decay: float = 0.0,
        warmup_steps: int = 0,
        update_every: int = 10,
        update_after_step: int = 0,
        inv_gamma: float = 1.0,
        power: float = 0.75,
        gamma: float | None = None,
        **base_kw: Any,
    ) -> None:
        super().__init__(mode=mode, **base_kw)
        self.decay = float(decay)
        self.decay_schedule: DecaySchedule = decay_schedule
        self.min_decay = float(min_decay)
        self.warmup_steps = int(warmup_steps)
        self.update_every = int(update_every)
        self.update_after_step = int(update_after_step)
        self.inv_gamma = float(inv_gamma)
        self.power = float(power)
        self.gamma: float | None = gamma

    def effective_decay(self, update_idx: int, step_count: int) -> float:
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
            step_count=step_count,
        )

    def apply_chunk(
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
        del is_final_chunk, full_shape, full_numel, sample_weight
        shadow_flat = self.shadows[name].view(-1)
        total_n = int(sample_1d.numel())
        step_elems = _MAX_SCRATCH_F32_ELEMS
        d = self.effective_decay(update_idx, int(update_idx if step_count is None else step_count))
        one_m_d = 1.0 - d
        for start in range(0, total_n, step_elems):
            end = min(start + step_elems, total_n)
            x_sl = self.to_f32_chunk(sample_1d[start:end])
            if not bool(torch.isfinite(x_sl).all().item()):
                warnings.warn(
                    f"ExponentialMovingAggregator skipped non-finite chunk for {name!r} at update={update_idx}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            s_sl = shadow_flat[elem_offset + start : elem_offset + end]
            if d == 0.0:
                s_sl.copy_(x_sl)
            else:
                s_sl.mul_(d).add_(x_sl, alpha=one_m_d)


class PolyakWindowAggregator(_BaseShadowAggregator):
    """Stateful `O(N)` incremental rolling-window Polyak aggregator (`mode='polyak_window'`)."""

    def __init__(
        self,
        *,
        window_size: int = 16,
        window_bufs: dict[str, deque[torch.Tensor]] | None = None,
        **base_kw: Any,
    ) -> None:
        super().__init__(mode="polyak_window", **base_kw)
        self.window_size = int(window_size)
        self.window_bufs: dict[str, deque[torch.Tensor]] = (
            {} if window_bufs is None else window_bufs
        )
        self.window_sums: dict[str, torch.Tensor] = {}
        self.window_inc_steps: dict[str, int] = {}
        self.window_partials: dict[str, torch.Tensor] = {}
        self.window_nonfinite: set[str] = set()
        if self.window_bufs:
            self.rebuild_window_sums()

    def register_shadow(self, name: str, loc: torch.Tensor, *, is_acc: bool) -> torch.Tensor:
        shadow = super().register_shadow(name, loc, is_acc=is_acc)
        self.window_bufs[name] = deque(maxlen=self.window_size)
        return shadow

    def rebuild_window_sums(self) -> None:
        self.window_sums.clear()
        self.window_inc_steps.clear()
        if self.window_size == 1:
            return
        for name, dq in self.window_bufs.items():
            if len(dq) == 0 or name not in self.shadows:
                continue
            shadow_flat = self.shadows[name].reshape(-1)
            full_numel = int(shadow_flat.numel())
            wsum = torch.zeros_like(shadow_flat, dtype=torch.float32)
            for item in dq:
                item_flat = item.reshape(-1)
                for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                    end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                    wsum[start:end].add_(self.to_f32_chunk(item_flat[start:end]))
            self.window_sums[name] = wsum
            self.window_inc_steps[name] = 0

    def rebuild_window_bufs(self, raw_wb: Any = None, window_valid_len: Any = None) -> None:
        self.window_partials.clear()
        self.window_nonfinite.clear()
        self.window_bufs = build_validated_window_bufs(
            raw_wb,
            window_valid_len=window_valid_len,
            target_mode="polyak_window",
            target_window_size=self.window_size,
            expected_shadows=self.shadows,
        )
        self.rebuild_window_sums()

    def apply_chunk(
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
        del step_count, sample_weight
        shadow_flat = self.shadows[name].view(-1)
        total_n = int(sample_1d.numel())
        chunk_finite = bool(torch.isfinite(sample_1d).all().item())
        if not chunk_finite:
            self.window_nonfinite.add(name)
            warnings.warn(
                f"PolyakWindowAggregator skipped non-finite chunk for {name!r} at update={update_idx}.",
                RuntimeWarning,
                stacklevel=2,
            )
        if elem_offset == 0 and is_final_chunk:
            if name in self.window_nonfinite:
                self.window_nonfinite.discard(name)
                return
            snap = (
                sample_1d.detach().to(device="cpu", dtype=sample_1d.dtype).view(full_shape).clone()
            )
        else:
            partial = self.window_partials.get(name)
            if partial is None or partial.numel() != full_numel or partial.dtype != sample_1d.dtype:
                partial = torch.empty(full_numel, dtype=sample_1d.dtype, device="cpu")
                self.window_partials[name] = partial
            if chunk_finite:
                partial[elem_offset : elem_offset + total_n].copy_(sample_1d.detach())
            if not is_final_chunk:
                return
            snap = self.window_partials.pop(name).view(full_shape)
            if name in self.window_nonfinite:
                self.window_nonfinite.discard(name)
                return
        buf = self.window_bufs.setdefault(name, deque(maxlen=self.window_size))
        evicted = buf.popleft() if len(buf) >= self.window_size else None
        buf.append(snap)
        if self.window_size == 1:
            self.window_sums.pop(name, None)
            self.window_inc_steps.pop(name, None)
            shadow_flat.copy_(snap.reshape(-1))
            return
        wsum = self.window_sums.get(name)
        inc = self.window_inc_steps.get(name, 0)
        need_recompute = (
            wsum is None
            or wsum.shape != shadow_flat.shape
            or wsum.dtype != torch.float32
            or inc >= self.window_size
        )
        if not need_recompute:
            assert wsum is not None
            snap_flat = snap.reshape(-1)
            evicted_flat = evicted.reshape(-1) if evicted is not None else None
            for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                sl = wsum[start:end]
                if evicted_flat is not None:
                    sl.sub_(self.to_f32_chunk(evicted_flat[start:end]))
                sl.add_(self.to_f32_chunk(snap_flat[start:end]))
                if not bool(torch.isfinite(sl).all().item()):
                    need_recompute = True
                    break
            if not need_recompute:
                self.window_inc_steps[name] = inc + 1
        if need_recompute:
            if wsum is None or wsum.shape != shadow_flat.shape or wsum.dtype != torch.float32:
                wsum = torch.empty_like(shadow_flat, dtype=torch.float32)
                self.window_sums[name] = wsum
            wsum.zero_()
            for item in buf:
                item_flat = item.reshape(-1)
                for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                    end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                    wsum[start:end].add_(self.to_f32_chunk(item_flat[start:end]))
            self.window_inc_steps[name] = 0
        assert wsum is not None
        torch.div(wsum, float(len(buf)), out=shadow_flat)

    def memory_bytes(self) -> dict[str, int]:
        rep = super().memory_bytes()
        rep["host_window_bytes"] = int(
            sum(
                item.numel() * item.element_size()
                for dq in self.window_bufs.values()
                for item in dq
            )
            + sum(t.numel() * t.element_size() for t in self.window_sums.values())
        )
        return rep

    def clear(self) -> None:
        super().clear()
        self.window_bufs.clear()
        self.window_sums.clear()
        self.window_inc_steps.clear()
        self.window_partials.clear()
        self.window_nonfinite.clear()


class WeightedSWAAggregator(_BaseShadowAggregator):
    """Stateful span-merged weighted Stochastic Weight Averaging aggregator (`mode='swa'`)."""

    def __init__(
        self,
        *,
        swa_weight_mode: SWAWeightMode = "uniform",
        swa_start_step: int = 0,
        swa_weight_sums: dict[str, float] | None = None,
        swa_weight_spans: dict[str, list[tuple[int, float]]] | None = None,
        **base_kw: Any,
    ) -> None:
        super().__init__(mode="swa", **base_kw)
        self.swa_weight_mode: SWAWeightMode = swa_weight_mode
        self.swa_start_step = int(swa_start_step)
        self.swa_weight_sums: dict[str, float] = {} if swa_weight_sums is None else swa_weight_sums
        self.swa_weight_spans: dict[str, list[tuple[int, float]]] = (
            {} if swa_weight_spans is None else swa_weight_spans
        )

    def effective_weight(self, update_idx: int, sample_weight: float | None) -> float:
        return swa_effective_weight(self.swa_weight_mode, update_idx, sample_weight)

    def ensure_spans(self, name: str, full_numel: int) -> list[tuple[int, float]]:
        spans = self.swa_weight_spans.get(name)
        if not spans or spans[-1][0] != full_numel:
            init_w = float(self.swa_weight_sums.get(name, 0.0))
            spans = [(full_numel, init_w)]
            self.swa_weight_spans[name] = spans
        return spans

    def check_overflow(self, next_update_idx: int, sample_weight: float | None) -> None:
        chk_w = self.effective_weight(next_update_idx, sample_weight)
        for pname in self.shadows:
            sp = self.swa_weight_spans.get(pname)
            max_w = (
                max((w for _, w in sp), default=0.0)
                if sp
                else float(self.swa_weight_sums.get(pname, 0.0))
            )
            if not math.isfinite(max_w + chk_w):
                raise OverflowError(
                    f"WeightedSWAAggregator SWA weight sum overflowed for {pname!r}: "
                    f"prev={max_w!r} + weight={chk_w!r}"
                )

    def apply_chunk(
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
        del step_count, full_shape
        shadow_flat = self.shadows[name].view(-1)
        total_n = int(sample_1d.numel())
        eff_w = self.effective_weight(update_idx, sample_weight)
        if eff_w == 0.0:
            return
        spans = self.ensure_spans(name, full_numel)
        for _end_idx, cw_v in spans:
            if not math.isfinite(cw_v + eff_w):
                raise OverflowError(
                    f"WeightedSWAAggregator SWA weight sum overflowed for {name!r}: "
                    f"prev={cw_v!r} + weight={eff_w!r}"
                )
        step_elems = _MAX_SCRATCH_F32_ELEMS
        for start in range(0, total_n, step_elems):
            end = min(start + step_elems, total_n)
            abs_pos, abs_end = elem_offset + start, elem_offset + end
            x_sl = self.to_f32_chunk(sample_1d[start:end])
            if not bool(torch.isfinite(x_sl).all().item()):
                warnings.warn(
                    f"WeightedSWAAggregator skipped non-finite chunk for {name!r} at update={update_idx}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            new_spans: list[tuple[int, float]] = []
            seg_start = 0
            for span_end, prev_cw in spans:
                if span_end <= abs_pos or seg_start >= abs_end:
                    new_spans.append((span_end, prev_cw))
                else:
                    if seg_start < abs_pos:
                        new_spans.append((abs_pos, prev_cw))
                    ov_s, ov_e = max(seg_start, abs_pos), min(span_end, abs_end)
                    x_seg = x_sl[ov_s - abs_pos : ov_e - abs_pos]
                    s_seg = shadow_flat[ov_s:ov_e]
                    new_cw = prev_cw + eff_w
                    if prev_cw <= 0.0:
                        s_seg.copy_(x_seg)
                    else:
                        s_seg.add_(x_seg - s_seg, alpha=eff_w / new_cw)
                    new_spans.append((ov_e, new_cw))
                    if ov_e < span_end:
                        new_spans.append((span_end, prev_cw))
                seg_start = span_end
            spans = _merge_weight_spans(new_spans)
            self.swa_weight_spans[name] = spans
        if is_final_chunk:
            self.swa_weight_sums[name] = max((w for _, w in spans), default=0.0)

    def clear(self) -> None:
        super().clear()
        self.swa_weight_sums.clear()
        self.swa_weight_spans.clear()


def create_shadow_aggregator(
    mode: EMAMode,
    *,
    decay: float = 0.999,
    decay_schedule: DecaySchedule = "linear_warmup",
    min_decay: float = 0.0,
    warmup_steps: int = 0,
    update_every: int = 10,
    update_after_step: int = 0,
    inv_gamma: float = 1.0,
    power: float = 0.75,
    gamma: float | None = None,
    window_size: int = 16,
    swa_weight_mode: SWAWeightMode = "uniform",
    pin_shadow: bool = False,
    restore_row_rms: bool = False,
    shadows: dict[str, torch.Tensor] | None = None,
    cpu_f32_scratch: torch.Tensor | None = None,
    max_param_numel: int = 0,
    needs_f32_scratch: bool = False,
    emb_param_names: set[str] | None = None,
    window_bufs: dict[str, deque[torch.Tensor]] | None = None,
    swa_weight_sums: dict[str, float] | None = None,
    swa_weight_spans: dict[str, list[tuple[int, float]]] | None = None,
) -> _BaseShadowAggregator:
    """Instantiate the concrete stateful `ShadowAggregator` matching `mode`."""
    base_kw: dict[str, Any] = {
        "pin_shadow": pin_shadow,
        "restore_row_rms": restore_row_rms,
        "shadows": shadows,
        "cpu_f32_scratch": cpu_f32_scratch,
        "max_param_numel": max_param_numel,
        "needs_f32_scratch": needs_f32_scratch,
        "emb_param_names": emb_param_names,
    }
    if mode == "polyak_window":
        return PolyakWindowAggregator(window_size=window_size, window_bufs=window_bufs, **base_kw)
    if mode == "swa":
        return WeightedSWAAggregator(
            swa_weight_mode=swa_weight_mode,
            swa_start_step=update_after_step,
            swa_weight_sums=swa_weight_sums,
            swa_weight_spans=swa_weight_spans,
            **base_kw,
        )
    return ExponentialMovingAggregator(
        mode=mode,
        decay=decay,
        decay_schedule=decay_schedule,
        min_decay=min_decay,
        warmup_steps=warmup_steps,
        update_every=update_every,
        update_after_step=update_after_step,
        inv_gamma=inv_gamma,
        power=power,
        gamma=gamma,
        **base_kw,
    )


__all__ = [
    "ExponentialMovingAggregator",
    "PolyakWindowAggregator",
    "ShadowAggregator",
    "WeightedSWAAggregator",
    "_BaseShadowAggregator",
    "_MAX_SCRATCH_F32_ELEMS",
    "_align_up",
    "_merge_weight_spans",
    "build_validated_window_bufs",
    "create_shadow_aggregator",
    "parse_swa_weight_spans",
    "parse_swa_weight_sums",
]
