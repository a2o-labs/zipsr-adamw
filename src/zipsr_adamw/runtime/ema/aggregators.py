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
"""Shadow aggregators (`ema`, O(N) `polyak_window`, span-merged `swa`, `HostEDM2MultiEMA`)."""

from __future__ import annotations

import contextlib
import math
import warnings
from collections import deque
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
import torch.nn as nn

from ..._dtensor import unwrap_local as _unwrap_local
from .schedules import _DEFAULT_UPDATE_EVERY, EMAMode, effective_ema_decay, swa_effective_weight

if TYPE_CHECKING:
    from .engine import HostPolyakEMA

_MAX_SCRATCH_F32_ELEMS: int = 16 * 1024 * 1024  # 64 MiB max reusable CPU FP32 scratch


@runtime_checkable
class ShadowAggregator(Protocol):
    """Chunked host-FP32 shadow update protocol shared by EMA/Polyak/SWA aggregators."""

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


def to_f32_chunk(ema: HostPolyakEMA, src_1d: torch.Tensor) -> torch.Tensor:
    if src_1d.dtype is torch.float32:
        return src_1d
    n = int(src_1d.numel())
    if ema._cpu_f32_scratch is None or ema._cpu_f32_scratch.numel() < n:
        cap = max(n, min(ema._max_param_numel, _MAX_SCRATCH_F32_ELEMS))
        ema._cpu_f32_scratch = torch.empty(cap, dtype=torch.float32, device="cpu")
    x_f32 = ema._cpu_f32_scratch[:n]
    x_f32.copy_(src_1d)
    return x_f32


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


def rebuild_window_sums(ema: HostPolyakEMA) -> None:
    ema._window_sums.clear()
    ema._window_inc_steps.clear()
    if ema.mode != "polyak_window" or ema.window_size == 1:
        return
    for name, dq in ema._window_bufs.items():
        if len(dq) == 0 or name not in ema._shadows:
            continue
        shadow_flat = ema._shadows[name].reshape(-1)
        full_numel = int(shadow_flat.numel())
        wsum = torch.zeros_like(shadow_flat, dtype=torch.float32)
        for item in dq:
            item_flat = item.reshape(-1)
            for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                wsum[start:end].add_(to_f32_chunk(ema, item_flat[start:end]))
        ema._window_sums[name] = wsum
        ema._window_inc_steps[name] = 0


def ensure_swa_weight_spans(
    ema: HostPolyakEMA, name: str, full_numel: int
) -> list[tuple[int, float]]:
    spans = ema._swa_weight_spans.get(name)
    if not spans or spans[-1][0] != full_numel:
        init_w = float(ema._swa_weight_sums.get(name, 0.0))
        spans = [(full_numel, init_w)]
        ema._swa_weight_spans[name] = spans
    return spans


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


def apply_chunk_to_shadow(
    ema: HostPolyakEMA,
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
    """Apply one staged chunk into `ema._shadows[name]` (`ema`, `polyak_window`, or `swa`)."""
    shadow_flat = ema._shadows[name].view(-1)
    total_n = int(sample_1d.numel())
    if ema.mode == "polyak_window":
        chunk_finite = bool(torch.isfinite(sample_1d).all().item())
        if not chunk_finite:
            ema._window_nonfinite.add(name)
            warnings.warn(
                f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
                RuntimeWarning,
                stacklevel=2,
            )
        if elem_offset == 0 and is_final_chunk:
            if name in ema._window_nonfinite:
                ema._window_nonfinite.discard(name)
                return
            snap = (
                sample_1d.detach().to(device="cpu", dtype=sample_1d.dtype).view(full_shape).clone()
            )
        else:
            partial = ema._window_partials.get(name)
            if partial is None or partial.numel() != full_numel or partial.dtype != sample_1d.dtype:
                partial = torch.empty(full_numel, dtype=sample_1d.dtype, device="cpu")
                ema._window_partials[name] = partial
            if chunk_finite:
                partial[elem_offset : elem_offset + total_n].copy_(sample_1d.detach())
            if not is_final_chunk:
                return
            snap = ema._window_partials.pop(name).view(full_shape)
            if name in ema._window_nonfinite:
                ema._window_nonfinite.discard(name)
                return
        buf = ema._window_bufs.setdefault(name, deque(maxlen=ema.window_size))
        evicted = buf.popleft() if len(buf) >= ema.window_size else None
        buf.append(snap)
        if ema.window_size == 1:
            ema._window_sums.pop(name, None)
            ema._window_inc_steps.pop(name, None)
            shadow_flat.copy_(snap.reshape(-1))
            return
        wsum = ema._window_sums.get(name)
        inc = ema._window_inc_steps.get(name, 0)
        need_recompute = (
            wsum is None
            or wsum.shape != shadow_flat.shape
            or wsum.dtype != torch.float32
            or inc >= ema.window_size
        )
        if not need_recompute:
            assert wsum is not None
            snap_flat = snap.reshape(-1)
            evicted_flat = evicted.reshape(-1) if evicted is not None else None
            for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                sl = wsum[start:end]
                if evicted_flat is not None:
                    sl.sub_(to_f32_chunk(ema, evicted_flat[start:end]))
                sl.add_(to_f32_chunk(ema, snap_flat[start:end]))
                if not bool(torch.isfinite(sl).all().item()):
                    need_recompute = True
                    break
            if not need_recompute:
                ema._window_inc_steps[name] = inc + 1
        if need_recompute:
            if wsum is None or wsum.shape != shadow_flat.shape or wsum.dtype != torch.float32:
                wsum = torch.empty_like(shadow_flat, dtype=torch.float32)
                ema._window_sums[name] = wsum
            wsum.zero_()
            for item in buf:
                item_flat = item.reshape(-1)
                for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                    end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                    wsum[start:end].add_(to_f32_chunk(ema, item_flat[start:end]))
            ema._window_inc_steps[name] = 0
        assert wsum is not None
        torch.div(wsum, float(len(buf)), out=shadow_flat)
        return

    step_elems = _MAX_SCRATCH_F32_ELEMS
    if ema.mode in ("ema", "edm2_power"):
        s_cnt = int(ema.call_count if step_count is None else step_count)
        d = effective_ema_decay(
            mode=ema.mode,
            decay_schedule=ema.decay_schedule,
            decay=ema.decay,
            min_decay=ema.min_decay,
            warmup_steps=ema.warmup_steps,
            update_every=ema.update_every,
            update_after_step=ema.update_after_step,
            inv_gamma=ema.inv_gamma,
            power=ema.power,
            gamma=ema.gamma,
            update_idx=update_idx,
            step_count=s_cnt,
        )
        one_m_d = 1.0 - d
        for start in range(0, total_n, step_elems):
            end = min(start + step_elems, total_n)
            x_sl = to_f32_chunk(ema, sample_1d[start:end])
            if not bool(torch.isfinite(x_sl).all().item()):
                warnings.warn(
                    f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            s_sl = shadow_flat[elem_offset + start : elem_offset + end]
            if d == 0.0:
                s_sl.copy_(x_sl)
            else:
                s_sl.mul_(d).add_(x_sl, alpha=one_m_d)
    else:  # swa
        eff_w = swa_effective_weight(ema.swa_weight_mode, update_idx, sample_weight)
        spans = ensure_swa_weight_spans(ema, name, full_numel)
        for _end_idx, cw_v in spans:
            if not math.isfinite(cw_v + eff_w):
                raise OverflowError(
                    f"HostPolyakEMA SWA weight sum overflowed for {name!r}: "
                    f"prev={cw_v!r} + weight={eff_w!r}"
                )
        for start in range(0, total_n, step_elems):
            end = min(start + step_elems, total_n)
            abs_pos, abs_end = elem_offset + start, elem_offset + end
            x_sl = to_f32_chunk(ema, sample_1d[start:end])
            if not bool(torch.isfinite(x_sl).all().item()):
                warnings.warn(
                    f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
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
            ema._swa_weight_spans[name] = spans
        if is_final_chunk:
            ema._swa_weight_sums[name] = max((w for _, w in spans), default=0.0)


def eval_shadow_tensor(ema: HostPolyakEMA, name: str, p_loc: torch.Tensor) -> torch.Tensor:
    """Return CPU FP32 shadow, optionally restoring live `theta_T` row L2 norms (zero-v RMS-T)."""
    shadow = ema._shadows[name]
    if (
        not ema.restore_row_rms
        or p_loc.ndim != 2
        or name in ema._emb_param_names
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


class HostEDM2MultiEMA:
    """Clean-room `0 B` GPU VRAM multi-profile EDM2 Power-Function EMA wrapper.

    Manages multiple `sigma_rel` profiles (default `(0.05, 0.10)`) while sharing the primary
    profile's pinned D2H staging slabs on accelerators so only one D2H copy runs per update.
    Apache-2.0 clean-room utility (no `numpy`, no code copied from `CC-BY-NC-SA-4.0` sources).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        stds: Iterable[float] = (0.05, 0.10),
        update_every: int = _DEFAULT_UPDATE_EVERY,
        update_after_step: int = 0,
        pin_shadow: bool = False,
        staging_chunk_mb: int = 64,
        async_cpu_thread: bool = True,
        include_buffers: bool = False,
        trainable_only: bool = True,
        restore_row_rms: bool = False,
    ) -> None:
        from .engine import HostPolyakEMA as _HostPolyakEMA

        parsed: list[float] = [float(s) for s in stds]
        if not parsed:
            raise ValueError("HostEDM2MultiEMA requires at least one sigma_rel in `stds`.")
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"HostEDM2MultiEMA `stds` must be unique, got {parsed!r}.")
        self.profiles: tuple[float, ...] = tuple(parsed)
        self.emas: dict[float, HostPolyakEMA] = {}
        self._ema_list: list[HostPolyakEMA] = []
        for idx, s_rel in enumerate(self.profiles):
            ema = _HostPolyakEMA(
                model,
                mode="edm2_power",
                sigma_rel=s_rel,
                update_every=update_every,
                update_after_step=update_after_step,
                pin_shadow=pin_shadow,
                staging_chunk_mb=staging_chunk_mb,
                async_cpu_thread=async_cpu_thread if idx == 0 else False,
                include_buffers=include_buffers,
                trainable_only=trainable_only,
                restore_row_rms=restore_row_rms,
            )
            if idx > 0:
                ema._staging_slabs.clear()
                ema._staging_slab_bytes = 0
            self.emas[s_rel] = ema
            self._ema_list.append(ema)
        self._primary: HostPolyakEMA = self._ema_list[0]
        self._secondaries: list[HostPolyakEMA] = self._ema_list[1:]
        self._orig_process_slab = self._primary._process_packed_slab_cpu
        if self._secondaries:

            def _fanout_process_slab(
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
                        for ema_i in self._ema_list:
                            ema_i._apply_chunk_to_shadow(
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
                        self._primary._slot_free[slot_idx].set()

            self._primary._process_packed_slab_cpu = _fanout_process_slab  # type: ignore[method-assign]

    def get_ema(self, sigma_rel: float) -> HostPolyakEMA:
        return self.emas[float(sigma_rel)]

    def update(self, step: int | None = None) -> bool:
        """Advance all EDM2 profiles using a single D2H pass on accelerators."""
        prev_updates = self._primary.num_updates
        did_update = self._primary.update(step=step)
        if did_update:
            for sec in self._secondaries:
                sec.call_count = self._primary.call_count
                sec._last_step = self._primary._last_step
                sec.num_updates = self._primary.num_updates
        elif self._primary.num_updates == prev_updates:
            for sec in self._secondaries:
                sec.call_count = self._primary.call_count
                sec._last_step = self._primary._last_step
        return did_update

    def wait(self) -> None:
        for ema in self._ema_list:
            ema.wait()

    def register_module(
        self,
        module_or_named_params: nn.Module | Iterable[tuple[str, torch.Tensor]],
        *,
        prefix: str = "",
    ) -> list[str]:
        added = self._primary.register_module(module_or_named_params, prefix=prefix)
        for sec in self._secondaries:
            sec.register_module(module_or_named_params, prefix=prefix)
            sec._staging_slabs.clear()
            sec._staging_slab_bytes = 0
        return added

    def refresh_trainable_params(self) -> list[str]:
        added = self._primary.refresh_trainable_params()
        for sec in self._secondaries:
            sec.refresh_trainable_params()
            sec._staging_slabs.clear()
            sec._staging_slab_bytes = 0
        return added

    @contextlib.contextmanager
    def swap_for_eval(self, sigma_rel: float | None = None) -> Iterator[None]:
        key = self.profiles[0] if sigma_rel is None else float(sigma_rel)
        self.wait()
        with self.emas[key].swap_for_eval():
            yield

    def copy_to_model(self, sigma_rel: float | None = None) -> None:
        key = self.profiles[0] if sigma_rel is None else float(sigma_rel)
        self.wait()
        self.emas[key].copy_to_model()

    def export_state_dict(self, sigma_rel: float | None = None) -> dict[str, torch.Tensor]:
        key = self.profiles[0] if sigma_rel is None else float(sigma_rel)
        self.wait()
        return self.emas[key].export_state_dict()

    def report_memory_bytes(self) -> dict[str, int]:
        self.wait()
        reps = [ema.report_memory_bytes() for ema in self._ema_list]
        return {
            "gpu_persistent_bytes": 0,
            "gpu_scratch_bytes": 0,
            "host_shadow_bytes": sum(r["host_shadow_bytes"] for r in reps),
            "host_staging_bytes": sum(r["host_staging_bytes"] for r in reps),
            "host_scratch_bytes": sum(r["host_scratch_bytes"] for r in reps),
            "host_window_bytes": sum(r["host_window_bytes"] for r in reps),
            "host_total_bytes": sum(r["host_total_bytes"] for r in reps),
            "num_profiles": len(self._ema_list),
            "num_tracked_tensors": reps[0]["num_tracked_tensors"] if reps else 0,
        }

    def state_dict(self) -> dict[str, Any]:
        self.wait()
        return {
            "profiles": [float(s) for s in self.profiles],
            "emas": {f"{s:.12g}": self.emas[s].state_dict() for s in self.profiles},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.wait()
        if "profiles" not in state_dict or "emas" not in state_dict:
            raise ValueError("HostEDM2MultiEMA state_dict missing 'profiles' or 'emas' key.")
        in_profiles = [float(s) for s in state_dict["profiles"]]
        if len(in_profiles) != len(self.profiles) or not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
            for a, b in zip(in_profiles, self.profiles, strict=True)
        ):
            raise ValueError(
                f"HostEDM2MultiEMA profiles mismatch: got {in_profiles}, expected {list(self.profiles)}"
            )
        in_emas = state_dict["emas"]
        for s in self.profiles:
            k = f"{s:.12g}"
            if k not in in_emas:
                raise ValueError(f"HostEDM2MultiEMA state_dict missing profile {k!r}.")
            self.emas[s].load_state_dict(in_emas[k])

    def close(self) -> None:
        self.wait()
        for ema in self._ema_list:
            ema.close()


__all__ = [
    "HostEDM2MultiEMA",
    "ShadowAggregator",
    "_MAX_SCRATCH_F32_ELEMS",
    "_align_up",
    "_merge_weight_spans",
    "apply_chunk_to_shadow",
    "build_validated_window_bufs",
    "ensure_swa_weight_spans",
    "eval_shadow_tensor",
    "parse_swa_weight_spans",
    "parse_swa_weight_sums",
    "rebuild_window_sums",
    "to_f32_chunk",
]
