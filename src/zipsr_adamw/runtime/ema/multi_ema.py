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
"""Multi-profile EDM2 Power-Function EMA wrapper sharing one pinned D2H staging pass."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator
from typing import Any

import torch
import torch.nn as nn

from .engine import HostPolyakEMA
from .schedules import _DEFAULT_UPDATE_EVERY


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
        parsed: list[float] = [float(s) for s in stds]
        if not parsed:
            raise ValueError("HostEDM2MultiEMA requires at least one sigma_rel in `stds`.")
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"HostEDM2MultiEMA `stds` must be unique, got {parsed!r}.")
        self.profiles: tuple[float, ...] = tuple(parsed)
        self.emas: dict[float, HostPolyakEMA] = {}
        self._ema_list: list[HostPolyakEMA] = []
        for idx, s_rel in enumerate(self.profiles):
            ema = HostPolyakEMA(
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


__all__ = ["HostEDM2MultiEMA"]
