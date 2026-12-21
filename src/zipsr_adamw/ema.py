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
"""Strict 0-byte GPU VRAM pinned-host FP32 EMA / Polyak / SWA averager.

Design highlights:
  - GPU VRAM overhead: strictly `0 B` persistent and `0 B` scratch pool (no GPU shadow
    buffers, no GPU lerp chunks, and CPU-mirror `DTensor` checkpoint materialization).
  - Default `update_every=10` (alias `update_interval`) amortizes host D2H sync wait ~10x on
    `3B+` models while preserving `0 B` GPU VRAM.
  - Accelerator updates pack multiple small tensors into two preallocated fixed-size
    pinned-host staging slabs (`staging_chunk_mb`, default `64` MiB) on a dedicated copy
    stream, then run chunked FP32 accumulation on a background CPU thread.
  - Uses `weakref.finalize` (never strong `atexit` bound-method retention) so `close()`
    deterministically releases model/shadow references (rejecting `close()` inside `swap_for_eval()`).
  - Supports `mode in {"ema", "polyak_window", "swa"}`, exception-rollback `swap_for_eval()`,
    non-finite chunk skipping, `step=` deduplication, validated `state_dict()` / `load_state_dict()`,
    and TorchTitan-style `as_dcp_stateful()` with fixed-slot stacked `window_bufs` for real DCP.
"""

from __future__ import annotations

import contextlib
import threading
import warnings
import weakref
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

import torch
import torch.nn as nn

from ._device import (
    contiguous_stride,
    cpu_mirror_mesh,
    get_device_module,
    is_accelerator_tensor,
    safe_pin_memory,
)
from ._dtensor import is_dtensor as _is_dtensor
from ._dtensor import unwrap_local as _unwrap_local
from .grouping import _DIRECT_EMBED_PARAM_TOKENS, _name_matches_patterns

EMAMode = Literal["ema", "polyak_window", "swa"]

_MAX_SCRATCH_F32_ELEMS: int = 16 * 1024 * 1024  # 64 MiB max reusable CPU FP32 scratch
_DEFAULT_UPDATE_EVERY: int = 10
_WARN_LARGE_MODEL_BYTES: int = 2 * (1024**3)  # 2 GiB

try:
    from torch.distributed.checkpoint.stateful import Stateful as _DCPStatefulBase
except Exception:  # pragma: no cover - older PyTorch fallback

    class _DCPStatefulBase:  # type: ignore[no-redef]
        pass


def _align_up(val: int, align: int = 16) -> int:
    return ((val + align - 1) // align) * align


def _shutdown_executor_box(exec_box: list[ThreadPoolExecutor | None]) -> None:
    ex = exec_box[0]
    exec_box[0] = None
    if ex is not None:
        ex.shutdown(wait=False)


def _validate_hparams(
    *,
    mode: Any,
    decay: Any,
    update_every: Any,
    warmup_steps: Any,
    window_size: Any,
    staging_chunk_mb: int | None = None,
) -> tuple[EMAMode, float, int, int, int]:
    if mode not in ("ema", "polyak_window", "swa"):
        raise ValueError(
            f"Unsupported HostPolyakEMA mode={mode!r}; expected 'ema', 'polyak_window', or 'swa'."
        )
    dec_f = float(decay)
    if not (0.0 <= dec_f < 1.0):
        raise ValueError(f"decay must be in [0.0, 1.0), got {decay}")
    ue_i = int(update_every)
    if ue_i < 1:
        raise ValueError(f"update_every must be >= 1, got {update_every}")
    ws_i = int(warmup_steps)
    if ws_i < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    win_i = int(window_size)
    if win_i < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if staging_chunk_mb is not None and int(staging_chunk_mb) < 1:
        raise ValueError(f"staging_chunk_mb must be >= 1, got {staging_chunk_mb}")
    return mode, dec_f, ue_i, ws_i, win_i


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

    out: list[Any] = []
    for pl in placements:
        if isinstance(pl, Shard):
            out.append(Shard(int(pl.dim) + 1))
        else:
            out.append(pl)
    return tuple(out)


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


class _HostEMADCPStateful(_DCPStatefulBase):
    """TorchTitan-style DCP `Stateful` adapter with CPU-mirror `DTensor`s and fixed-slot windows."""

    def __init__(self, ema: HostPolyakEMA) -> None:
        self._ema = ema

    def state_dict(self) -> dict[str, Any]:
        self._ema.wait()
        shadows_out: dict[str, torch.Tensor] = {}
        window_bufs_out: dict[str, torch.Tensor] = {}
        window_valid_len: dict[str, int] = {}
        for name, shadow_cpu in self._ema._shadows.items():
            param = self._ema._params_by_name[name]
            shadows_out[name] = (
                _materialize_dtensor(param, shadow_cpu)
                if _is_dtensor(param)
                else shadow_cpu.detach().clone()
            )
            if self._ema.mode == "polyak_window":
                dq = self._ema._window_bufs.get(name, deque(maxlen=self._ema.window_size))
                window_bufs_out[name] = _materialize_window_stack(
                    param,
                    dq,
                    window_size=self._ema.window_size,
                    local_shape=tuple(shadow_cpu.shape),
                )
                window_valid_len[name] = min(len(dq), self._ema.window_size)
        return {
            "mode": self._ema.mode,
            "decay": self._ema.decay,
            "update_every": self._ema.update_every,
            "warmup_steps": self._ema.warmup_steps,
            "window_size": self._ema.window_size,
            "num_updates": self._ema.num_updates,
            "call_count": self._ema.call_count,
            "last_step": int(self._ema._last_step),
            "restore_row_rms": bool(self._ema.restore_row_rms),
            "shadows": shadows_out,
            "window_bufs": window_bufs_out,
            "window_valid_len": window_valid_len,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._ema.wait()
        if "shadows" not in state_dict:
            raise ValueError("HostPolyakEMA DCP state_dict missing 'shadows' key.")
        mode, decay, update_every, warmup_steps, window_size = _validate_hparams(
            mode=state_dict.get("mode", self._ema.mode),
            decay=state_dict.get("decay", self._ema.decay),
            update_every=state_dict.get("update_every", self._ema.update_every),
            warmup_steps=state_dict.get("warmup_steps", self._ema.warmup_steps),
            window_size=state_dict.get("window_size", self._ema.window_size),
        )
        incoming = state_dict["shadows"]
        if set(incoming.keys()) != set(self._ema._shadows.keys()):
            raise ValueError(
                f"HostPolyakEMA DCP shadow keys mismatch: "
                f"got {sorted(incoming.keys())}, expected {sorted(self._ema._shadows.keys())}"
            )
        new_shadows: dict[str, torch.Tensor] = {}
        for name, val in incoming.items():
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"Expected Tensor for EMA shadow {name!r}, got {type(val).__name__}"
                )
            loc = _unwrap_local(val).detach().to(device="cpu", dtype=torch.float32).clone()
            expected = self._ema._shadows[name]
            if loc.shape != expected.shape:
                raise ValueError(
                    f"EMA shadow shape mismatch for {name!r}: got {tuple(loc.shape)}, expected {tuple(expected.shape)}"
                )
            target_dev = _unwrap_local(self._ema._params_by_name[name]).device
            new_shadows[name] = safe_pin_memory(
                loc,
                device=target_dev if target_dev.type != "cpu" else None,
                enabled=self._ema.pin_shadow and target_dev.type != "cpu",
            )
        # Validate window_bufs shapes BEFORE mutating live EMA state.
        raw_wb = state_dict.get("window_bufs")
        raw_wl = state_dict.get("window_valid_len")
        rebuilt_wb = self._ema._build_validated_window_bufs(
            raw_wb,
            window_valid_len=raw_wl,
            target_mode=mode,
            target_window_size=window_size,
            expected_shadows=new_shadows,
        )
        self._ema._shadows = new_shadows
        self._ema.mode = mode
        self._ema.decay = decay
        self._ema.update_every = update_every
        self._ema.warmup_steps = warmup_steps
        self._ema.window_size = window_size
        self._ema.num_updates = int(state_dict.get("num_updates", self._ema.num_updates))
        self._ema.call_count = int(state_dict.get("call_count", self._ema.call_count))
        self._ema._last_step = int(state_dict.get("last_step", 0))
        if "restore_row_rms" in state_dict:
            self._ema.restore_row_rms = bool(state_dict["restore_row_rms"])
        self._ema._window_partials.clear()
        self._ema._window_nonfinite.clear()
        self._ema._window_bufs = rebuilt_wb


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
        mode_v, dec_v, ue_v, ws_v, win_v = _validate_hparams(
            mode=mode,
            decay=decay,
            update_every=eff_update_every,
            warmup_steps=warmup_steps,
            window_size=window_size,
            staging_chunk_mb=staging_chunk_mb,
        )

        self.model: nn.Module | None = model
        self.mode: EMAMode = mode_v
        self.decay = dec_v
        self.update_every = ue_v
        self.warmup_steps = ws_v
        self.window_size = win_v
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
        self._window_partials: dict[str, torch.Tensor] = {}
        self._window_nonfinite: set[str] = set()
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

        if self._has_accelerator and self._total_acc_bytes > 0:
            req_bytes = self.staging_chunk_mb * 1024 * 1024
            slab_bytes = max(16, min(req_bytes, _align_up(self._total_acc_bytes, 16)))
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

        scratch_elems = min(self._max_param_numel, _MAX_SCRATCH_F32_ELEMS)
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

    def _register_tensor(self, name: str, t: torch.Tensor) -> None:
        loc = _unwrap_local(t)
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
                    dq.append(loc[i].clone())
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
                    dq.append(loc.clone())
            else:
                raise TypeError(
                    f"Unsupported window_bufs entry type for {k!r}: {type(entry).__name__}"
                )
            out[k] = dq
        return out

    def _rebuild_window_bufs(self, raw_wb: Any = None, window_valid_len: Any = None) -> None:
        self._window_partials.clear()
        self._window_nonfinite.clear()
        self._window_bufs = self._build_validated_window_bufs(
            raw_wb,
            window_valid_len=window_valid_len,
            target_mode=self.mode,
            target_window_size=self.window_size,
            expected_shadows=self._shadows,
        )

    def _get_d2h_stream(self, device: torch.device) -> Any:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        st = self._d2h_streams.get(key)
        if st is None:
            st = mod.Stream(device=device)
            self._d2h_streams[key] = st
        return st

    def _effective_ema_decay(self, update_idx: int) -> float:
        if self.warmup_steps > 0 and update_idx <= self.warmup_steps:
            return min(self.decay, (1.0 + float(update_idx)) / (10.0 + float(update_idx)))
        return self.decay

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
        if src_1d.dtype is torch.float32:
            return src_1d
        n = int(src_1d.numel())
        if self._cpu_f32_scratch is None or self._cpu_f32_scratch.numel() < n:
            cap = max(n, min(self._max_param_numel, _MAX_SCRATCH_F32_ELEMS))
            self._cpu_f32_scratch = torch.empty(cap, dtype=torch.float32, device="cpu")
        x_f32 = self._cpu_f32_scratch[:n]
        x_f32.copy_(src_1d)
        return x_f32

    def _apply_chunk_to_shadow(
        self,
        name: str,
        elem_offset: int,
        sample_1d: torch.Tensor,
        *,
        update_idx: int,
        is_final_chunk: bool,
        full_shape: tuple[int, ...],
        full_numel: int,
    ) -> None:
        shadow_flat = self._shadows[name].view(-1)
        total_n = int(sample_1d.numel())
        if self.mode == "polyak_window":
            chunk_finite = bool(torch.isfinite(sample_1d).all().item())
            if not chunk_finite:
                self._window_nonfinite.add(name)
                warnings.warn(
                    f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if elem_offset == 0 and is_final_chunk:
                if name in self._window_nonfinite:
                    self._window_nonfinite.discard(name)
                    return
                snap = (
                    sample_1d.detach()
                    .to(device="cpu", dtype=sample_1d.dtype)
                    .view(full_shape)
                    .clone()
                )
            else:
                partial = self._window_partials.get(name)
                if (
                    partial is None
                    or partial.numel() != full_numel
                    or partial.dtype != sample_1d.dtype
                ):
                    partial = torch.empty(full_numel, dtype=sample_1d.dtype, device="cpu")
                    self._window_partials[name] = partial
                if chunk_finite:
                    partial[elem_offset : elem_offset + total_n].copy_(sample_1d.detach())
                if not is_final_chunk:
                    return
                snap = self._window_partials.pop(name).view(full_shape)
                if name in self._window_nonfinite:
                    self._window_nonfinite.discard(name)
                    return
            buf = self._window_bufs.setdefault(name, deque(maxlen=self.window_size))
            buf.append(snap)
            acc = torch.zeros_like(shadow_flat)
            for item in buf:
                item_flat = item.view(-1)
                for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                    end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                    acc[start:end].add_(self._to_f32_chunk(item_flat[start:end]))
            shadow_flat.copy_(acc.div_(float(len(buf))))
            return

        step_elems = _MAX_SCRATCH_F32_ELEMS
        if self.mode == "ema":
            d = self._effective_ema_decay(update_idx)
            one_m_d = 1.0 - d
            for start in range(0, total_n, step_elems):
                end = min(start + step_elems, total_n)
                x_sl = self._to_f32_chunk(sample_1d[start:end])
                if not bool(torch.isfinite(x_sl).all().item()):
                    warnings.warn(
                        f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                s_sl = shadow_flat[elem_offset + start : elem_offset + end]
                s_sl.mul_(d).add_(x_sl, alpha=one_m_d)
        else:  # swa
            if update_idx <= 1:
                for start in range(0, total_n, step_elems):
                    end = min(start + step_elems, total_n)
                    x_sl = self._to_f32_chunk(sample_1d[start:end])
                    if not bool(torch.isfinite(x_sl).all().item()):
                        warnings.warn(
                            f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        continue
                    s_sl = shadow_flat[elem_offset + start : elem_offset + end]
                    s_sl.copy_(x_sl)
            else:
                alpha = 1.0 / float(update_idx)
                for start in range(0, total_n, step_elems):
                    end = min(start + step_elems, total_n)
                    x_sl = self._to_f32_chunk(sample_1d[start:end])
                    if not bool(torch.isfinite(x_sl).all().item()):
                        warnings.warn(
                            f"HostPolyakEMA skipped non-finite chunk for {name!r} at update={update_idx}.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        continue
                    s_sl = shadow_flat[elem_offset + start : elem_offset + end]
                    s_sl.add_(x_sl - s_sl, alpha=alpha)

    def _process_packed_slab_cpu(
        self,
        entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]],
        *,
        update_idx: int,
        ev_read: Any | None = None,
        slot_idx: int | None = None,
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
                    is_final_chunk=is_final,
                    full_shape=full_shape,
                    full_numel=full_numel,
                )
        finally:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()

    def _dispatch_slab(
        self,
        entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]],
        *,
        update_idx: int,
        ev_read: Any | None = None,
        slot_idx: int | None = None,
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
                ev_read=ev_read,
                slot_idx=slot_idx,
            )
            with self._lock:
                self._pending_futures.append(fut)
        else:
            self._process_packed_slab_cpu(
                entries,
                update_idx=update_idx,
                ev_read=ev_read,
                slot_idx=slot_idx,
            )

    def update(self, step: int | None = None) -> bool:
        """Sample live parameters into host FP32 shadow state with 0 B GPU VRAM allocation.

        Args:
            step: Optional **1-based** training step counter (`step=1` is the first step,
                matching HF/PyTorch `global_step`). Repeated identical `step` values are
                deduplicated and return `False`. Raises `ValueError` if `step < 1`.

        Returns `True` if an update ran on this call, or `False` if skipped.
        """
        if self._closed:
            raise RuntimeError("HostPolyakEMA.update() called after close().")
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.update() cannot be called inside swap_for_eval().")
        self._drain_completed_futures()

        if step is not None:
            s_i = int(step)
            if s_i < 1:
                raise ValueError(
                    f"HostPolyakEMA.update(step=...) expects 1-based step >= 1, got {step}"
                )
            if self._last_step > 0 and s_i == self._last_step:
                return False
            self._last_step = s_i
            self.call_count = s_i
        else:
            self.call_count += 1
        if (self.call_count % self.update_every) != 0:
            return False

        self.num_updates += 1
        u_idx = self.num_updates
        with torch.no_grad():
            acc_items: list[tuple[str, torch.Tensor]] = []
            cpu_entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]] = []
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_local(p)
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
                self._dispatch_slab(cpu_entries, update_idx=u_idx)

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

                    def _flush_active_slab(_mod: Any = mod, _d2h_stream: Any = d2h_stream) -> None:
                        nonlocal slot_idx, slot_held, cursor_b, slab_entries, last_ev
                        if not slab_entries:
                            return
                        with _mod.stream(_d2h_stream):
                            ev = _mod.Event()
                            ev.record(_d2h_stream)
                        last_ev = ev
                        handed_slot = slot_idx
                        slot_held = None
                        self._dispatch_slab(
                            slab_entries,
                            update_idx=u_idx,
                            ev_read=ev,
                            slot_idx=handed_slot,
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
                                ev = mod.Event()
                                ev.record(d2h_stream)
                            last_ev = ev
                            handed_slot = slot_idx
                            slot_held = None
                            self._dispatch_slab(
                                slab_entries,
                                update_idx=u_idx,
                                ev_read=ev,
                                slot_idx=handed_slot,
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
                self._pending_futures.clear()
            for fut in futs:
                fut.result()

    def _eval_shadow_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor:
        """Return CPU FP32 shadow, optionally restoring live `theta_T` row L2 norms (zero-v RMS-T)."""
        shadow = self._shadows[name]
        if (
            not self.restore_row_rms
            or p_loc.ndim != 2
            or name in self._emb_param_names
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
                    p = self._params_by_name.get(name)
                    if p is not None:
                        _unwrap_local(p).copy_(backups[name])

    def copy_to_model(self) -> None:
        """Permanently copy host FP32 shadow values into live model parameters (e.g., export)."""
        if self._swapped_depth > 0:
            raise RuntimeError(
                "HostPolyakEMA.copy_to_model() cannot be called inside swap_for_eval()."
            )
        self.wait()
        with torch.no_grad():
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_local(p)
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
        self.wait()
        return {
            "mode": self.mode,
            "decay": self.decay,
            "update_every": self.update_every,
            "warmup_steps": self.warmup_steps,
            "window_size": self.window_size,
            "num_updates": self.num_updates,
            "call_count": self.call_count,
            "last_step": int(self._last_step),
            "restore_row_rms": bool(self.restore_row_rms),
            "shadows": {k: v.detach().cpu().clone() for k, v in self._shadows.items()},
            "window_bufs": {
                k: [item.detach().cpu().clone() for item in dq]
                for k, dq in self._window_bufs.items()
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore host FP32 shadow state, config, and counters with strict validation."""
        self.wait()
        if "shadows" not in state_dict:
            raise ValueError("HostPolyakEMA state_dict missing 'shadows' key.")
        mode, decay, update_every, warmup_steps, window_size = _validate_hparams(
            mode=state_dict.get("mode", self.mode),
            decay=state_dict.get("decay", self.decay),
            update_every=state_dict.get("update_every", self.update_every),
            warmup_steps=state_dict.get("warmup_steps", self.warmup_steps),
            window_size=state_dict.get("window_size", self.window_size),
        )
        incoming = state_dict["shadows"]
        if set(incoming.keys()) != set(self._shadows.keys()):
            raise ValueError(
                f"HostPolyakEMA shadow keys mismatch: "
                f"got {sorted(incoming.keys())}, expected {sorted(self._shadows.keys())}"
            )
        staged_shadows: dict[str, torch.Tensor] = {}
        for name, val in incoming.items():
            loc = _unwrap_local(val).detach().to(device="cpu", dtype=torch.float32)
            if loc.shape != self._shadows[name].shape:
                raise ValueError(
                    f"EMA shadow shape mismatch for {name!r}: "
                    f"got {tuple(loc.shape)}, expected {tuple(self._shadows[name].shape)}"
                )
            staged_shadows[name] = loc
        rebuilt_wb = self._build_validated_window_bufs(
            state_dict.get("window_bufs"),
            window_valid_len=state_dict.get("window_valid_len"),
            target_mode=mode,
            target_window_size=window_size,
            expected_shadows=staged_shadows,
        )
        for name, loc in staged_shadows.items():
            self._shadows[name].copy_(loc)
        self.mode = mode
        self.decay = decay
        self.update_every = update_every
        self.warmup_steps = warmup_steps
        self.window_size = window_size
        self.num_updates = int(state_dict.get("num_updates", 0))
        self.call_count = int(state_dict.get("call_count", 0))
        self._last_step = int(state_dict.get("last_step", 0))
        if "restore_row_rms" in state_dict:
            self.restore_row_rms = bool(state_dict["restore_row_rms"])
        self._window_partials.clear()
        self._window_nonfinite.clear()
        self._window_bufs = rebuilt_wb

    def as_dcp_stateful(self) -> _HostEMADCPStateful:
        """Return a TorchTitan-style DCP `Stateful` adapter with CPU-mirror `DTensor` wrapping."""
        return _HostEMADCPStateful(self)

    def report_memory_bytes(self) -> dict[str, int]:
        """Report persistent and staging byte usage (`gpu_persistent_bytes` is strictly `0`)."""
        shadow_bytes = sum(t.numel() * t.element_size() for t in self._shadows.values())
        staging_bytes = sum(s.numel() * s.element_size() for s in self._staging_slabs)
        scratch_bytes = (
            int(self._cpu_f32_scratch.numel() * self._cpu_f32_scratch.element_size())
            if self._cpu_f32_scratch is not None
            else 0
        )
        window_bytes = sum(
            item.numel() * item.element_size() for dq in self._window_bufs.values() for item in dq
        )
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
            self._window_partials.clear()
            self._window_nonfinite.clear()
            self._staging_slabs.clear()
            self._cpu_f32_scratch = None
            self._d2h_streams.clear()
