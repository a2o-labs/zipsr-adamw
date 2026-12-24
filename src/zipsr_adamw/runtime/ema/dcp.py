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
"""DCP / `DTensor` serialization and plain `state_dict` load/save helpers via `ema._aggregator`."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

import torch

from ..._device import contiguous_stride, cpu_mirror_mesh
from ..._dtensor import is_dtensor as _is_dtensor
from ..._dtensor import unwrap_local as _unwrap_local
from ..host_dma import safe_pin_memory
from .aggregators import (
    PolyakWindowAggregator,
    WeightedSWAAggregator,
    build_validated_window_bufs,
    create_shadow_aggregator,
    parse_swa_weight_spans,
    parse_swa_weight_sums,
)
from .schedules import _validate_hparams

if TYPE_CHECKING:
    from .engine import HostPolyakEMA

try:
    from torch.distributed.checkpoint.stateful import Stateful as _DCPStatefulBase
except Exception:  # pragma: no cover - older PyTorch fallback

    class _DCPStatefulBase:  # type: ignore[no-redef]
        pass


def _materialize_dtensor(template: torch.Tensor, local_cpu: torch.Tensor) -> torch.Tensor:
    """Return a strictly CPU-resident `0 B`-VRAM tensor (CPU-mirror `DTensor` when FSDP2/DTensor)."""
    local_f32 = local_cpu.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    if not _is_dtensor(template):
        return local_f32
    mesh = getattr(template, "device_mesh", None)
    cpu_mesh = cpu_mirror_mesh(mesh)
    if cpu_mesh is None:
        return local_f32
    from torch.distributed.tensor import DTensor

    g_shape = tuple(int(s) for s in template.shape)
    return DTensor.from_local(
        local_f32,
        device_mesh=cpu_mesh,
        placements=template.placements,  # type: ignore[attr-defined]
        run_check=False,
        shape=torch.Size(g_shape),
        stride=contiguous_stride(g_shape),
    )


def _shift_placements_for_window_dim(placements: Any) -> tuple[Any, ...]:
    """Shift `Shard(d)` placements to `Shard(d + 1)` for stacked `[window_size, *shape]` tensors."""
    from torch.distributed.tensor.placement_types import Shard

    return tuple(Shard(int(pl.dim) + 1) if isinstance(pl, Shard) else pl for pl in placements)


def _materialize_window_stack(
    template: torch.Tensor,
    dq: deque[torch.Tensor],
    *,
    window_size: int,
    local_shape: tuple[int, ...],
) -> torch.Tensor:
    """Serialize `polyak_window` snapshots as a fixed `[window_size, *local_shape]` CPU tensor/DTensor."""
    ref_loc = _unwrap_local(template)
    snap_dtype = dq[-1].dtype if len(dq) > 0 else ref_loc.dtype
    stacked = torch.zeros((int(window_size),) + tuple(local_shape), dtype=snap_dtype, device="cpu")
    items = list(dq)[-int(window_size) :]
    for i, item in enumerate(items):
        item_loc = _unwrap_local(item).detach().to(device="cpu", dtype=snap_dtype)
        if tuple(item_loc.shape) != tuple(local_shape):
            raise ValueError(
                f"EMA window snapshot shape mismatch: got {tuple(item_loc.shape)}, expected {tuple(local_shape)}"
            )
        stacked[i].copy_(item_loc)
    if not _is_dtensor(template):
        return stacked
    mesh = getattr(template, "device_mesh", None)
    cpu_mesh = cpu_mirror_mesh(mesh)
    if cpu_mesh is None:
        return stacked
    from torch.distributed.tensor import DTensor

    g_shape = (int(window_size),) + tuple(int(s) for s in template.shape)
    shifted_pls = _shift_placements_for_window_dim(template.placements)  # type: ignore[attr-defined]
    return DTensor.from_local(
        stacked,
        device_mesh=cpu_mesh,
        placements=shifted_pls,
        run_check=False,
        shape=torch.Size(g_shape),
        stride=contiguous_stride(g_shape),
    )


def _serialize_ema_meta(ema: HostPolyakEMA) -> dict[str, Any]:
    agg = ema._aggregator
    swa_sums = agg.swa_weight_sums if isinstance(agg, WeightedSWAAggregator) else {}
    swa_spans = agg.swa_weight_spans if isinstance(agg, WeightedSWAAggregator) else {}
    return {
        "mode": ema.mode,
        "decay": ema.decay,
        "update_every": ema.update_every,
        "warmup_steps": ema.warmup_steps,
        "window_size": ema.window_size,
        "num_updates": ema.num_updates,
        "call_count": ema.call_count,
        "last_step": int(ema._last_step),
        "restore_row_rms": bool(agg.restore_row_rms),
        "sigma_rel": ema.sigma_rel,
        "gamma": ema.gamma,
        "decay_schedule": ema.decay_schedule,
        "inv_gamma": ema.inv_gamma,
        "power": ema.power,
        "min_decay": ema.min_decay,
        "update_after_step": ema.update_after_step,
        "swa_weight_mode": ema.swa_weight_mode,
        "swa_weight_sums": {k: float(v) for k, v in swa_sums.items()},
        "swa_weight_spans": {k: [[int(e), float(w)] for e, w in sp] for k, sp in swa_spans.items()},
    }


def build_ema_state_dict(ema: HostPolyakEMA) -> dict[str, Any]:
    """Serialize checkpoint state compatible with `torch.save` and `accelerate`."""
    ema.wait()
    agg = ema._aggregator
    out = _serialize_ema_meta(ema)
    out["shadows"] = {k: v.detach().cpu().clone() for k, v in agg.shadows.items()}
    wbufs = agg.window_bufs if isinstance(agg, PolyakWindowAggregator) else {}
    out["window_bufs"] = {
        k: [item.detach().cpu().clone() for item in dq] for k, dq in wbufs.items()
    }
    return out


def _apply_loaded_state(ema: HostPolyakEMA, state_dict: dict[str, Any], *, is_dcp: bool) -> None:
    label = "HostPolyakEMA DCP" if is_dcp else "HostPolyakEMA"
    ema.wait()
    if "shadows" not in state_dict:
        raise ValueError(f"{label} state_dict missing 'shadows' key.")
    in_mode = state_dict.get("mode", ema.mode)
    in_sched = state_dict.get(
        "decay_schedule", "edm2_power" if in_mode == "edm2_power" else "linear_warmup"
    )
    (
        mode,
        decay,
        update_every,
        warmup_steps,
        window_size,
        decay_schedule,
        sigma_rel,
        gamma,
        inv_gamma,
        power,
        min_decay,
        update_after_step,
        swa_weight_mode,
    ) = _validate_hparams(
        mode=in_mode,
        decay=state_dict.get("decay", ema.decay),
        update_every=state_dict.get("update_every", ema.update_every),
        warmup_steps=state_dict.get("warmup_steps", ema.warmup_steps),
        window_size=state_dict.get("window_size", ema.window_size),
        sigma_rel=state_dict.get("sigma_rel", None),
        gamma=state_dict.get("gamma", None),
        decay_schedule=in_sched,
        inv_gamma=state_dict.get("inv_gamma", 1.0),
        power=state_dict.get("power", 0.75),
        min_decay=state_dict.get("min_decay", 0.0),
        update_after_step=state_dict.get("update_after_step", 0),
        swa_weight_mode=state_dict.get("swa_weight_mode", "uniform"),
    )
    old_agg = ema._aggregator
    incoming = state_dict["shadows"]
    if set(incoming.keys()) != set(old_agg.shadows.keys()):
        raise ValueError(
            f"{label} shadow keys mismatch: "
            f"got {sorted(incoming.keys())}, expected {sorted(old_agg.shadows.keys())}"
        )
    new_shadows: dict[str, torch.Tensor] = {}
    for name, val in incoming.items():
        if is_dcp and not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected Tensor for EMA shadow {name!r}, got {type(val).__name__}")
        loc = _unwrap_local(val).detach().to(device="cpu", dtype=torch.float32)
        if is_dcp:
            loc = loc.clone()
        expected = old_agg.shadows[name]
        if loc.shape != expected.shape:
            raise ValueError(
                f"EMA shadow shape mismatch for {name!r}: got {tuple(loc.shape)}, expected {tuple(expected.shape)}"
            )
        if is_dcp:
            target_dev = _unwrap_local(ema._params_by_name[name]).device
            new_shadows[name] = safe_pin_memory(
                loc,
                device=target_dev if target_dev.type != "cpu" else None,
                enabled=old_agg.pin_shadow and target_dev.type != "cpu",
            )
        else:
            new_shadows[name] = loc
    # Validate window_bufs & SWA spans BEFORE mutating live EMA/aggregator state.
    rebuilt_wb = build_validated_window_bufs(
        state_dict.get("window_bufs"),
        window_valid_len=state_dict.get("window_valid_len"),
        target_mode=mode,
        target_window_size=window_size,
        expected_shadows=new_shadows,
    )
    default_updates = ema.num_updates if is_dcp else 0
    new_num_updates = int(state_dict.get("num_updates", default_updates))
    rebuilt_swa_ws = parse_swa_weight_sums(
        state_dict.get("swa_weight_sums"),
        target_mode=mode,
        num_updates=new_num_updates,
        expected_shadows=new_shadows,
    )
    rebuilt_swa_sp = parse_swa_weight_spans(
        state_dict.get("swa_weight_spans"),
        target_mode=mode,
        swa_weight_sums=rebuilt_swa_ws,
        expected_shadows=new_shadows,
    )
    if is_dcp:
        commit_shadows = new_shadows
    else:
        for name, loc in new_shadows.items():
            old_agg.shadows[name].copy_(loc)
        commit_shadows = old_agg.shadows
    eff_restore = (
        bool(state_dict["restore_row_rms"])
        if "restore_row_rms" in state_dict
        else old_agg.restore_row_rms
    )
    ema._aggregator = create_shadow_aggregator(
        mode,
        decay=decay,
        decay_schedule=decay_schedule,
        min_decay=min_decay,
        warmup_steps=warmup_steps,
        update_every=update_every,
        update_after_step=update_after_step,
        inv_gamma=inv_gamma,
        power=power,
        gamma=gamma,
        window_size=window_size,
        swa_weight_mode=swa_weight_mode,
        pin_shadow=old_agg.pin_shadow,
        restore_row_rms=eff_restore,
        shadows=commit_shadows,
        cpu_f32_scratch=old_agg.cpu_f32_scratch,
        max_param_numel=old_agg.max_param_numel,
        needs_f32_scratch=old_agg.needs_f32_scratch,
        emb_param_names=old_agg.emb_param_names,
        window_bufs=rebuilt_wb,
        swa_weight_sums=rebuilt_swa_ws,
        swa_weight_spans=rebuilt_swa_sp,
    )
    ema.mode = mode
    ema.decay = decay
    ema.update_every = update_every
    ema.warmup_steps = warmup_steps
    ema.window_size = window_size
    ema.decay_schedule = decay_schedule
    ema.sigma_rel = sigma_rel
    ema.gamma = gamma
    ema.inv_gamma = inv_gamma
    ema.power = power
    ema.min_decay = min_decay
    ema.update_after_step = update_after_step
    ema.swa_weight_mode = swa_weight_mode
    ema.num_updates = new_num_updates
    ema.call_count = int(state_dict.get("call_count", ema.call_count if is_dcp else 0))
    ema._last_step = int(state_dict.get("last_step", 0))


def load_ema_state_dict(ema: HostPolyakEMA, state_dict: dict[str, Any]) -> None:
    """Restore host FP32 shadow state, config, and counters with strict validation."""
    _apply_loaded_state(ema, state_dict, is_dcp=False)


class _HostEMADCPStateful(_DCPStatefulBase):
    """TorchTitan-style DCP `Stateful` adapter with CPU-mirror `DTensor`s and fixed-slot windows."""

    def __init__(self, ema: HostPolyakEMA) -> None:
        self._ema = ema

    def state_dict(self) -> dict[str, Any]:
        self._ema.wait()
        agg = self._ema._aggregator
        shadows_out: dict[str, torch.Tensor] = {}
        window_bufs_out: dict[str, torch.Tensor] = {}
        window_valid_len: dict[str, int] = {}
        wbufs = agg.window_bufs if isinstance(agg, PolyakWindowAggregator) else {}
        for name, shadow_cpu in agg.shadows.items():
            param = self._ema._params_by_name[name]
            shadows_out[name] = (
                _materialize_dtensor(param, shadow_cpu)
                if _is_dtensor(param)
                else shadow_cpu.detach().clone()
            )
            if isinstance(agg, PolyakWindowAggregator):
                dq = wbufs.get(name, deque(maxlen=self._ema.window_size))
                window_bufs_out[name] = _materialize_window_stack(
                    param,
                    dq,
                    window_size=self._ema.window_size,
                    local_shape=tuple(shadow_cpu.shape),
                )
                window_valid_len[name] = min(len(dq), self._ema.window_size)
        out = _serialize_ema_meta(self._ema)
        out["shadows"] = shadows_out
        out["window_bufs"] = window_bufs_out
        out["window_valid_len"] = window_valid_len
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        _apply_loaded_state(self._ema, state_dict, is_dcp=True)


__all__ = [
    "_HostEMADCPStateful",
    "_materialize_dtensor",
    "_materialize_window_stack",
    "_shift_placements_for_window_dim",
    "_unwrap_local",
    "build_ema_state_dict",
    "load_ema_state_dict",
]
