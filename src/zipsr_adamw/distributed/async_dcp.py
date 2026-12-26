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
"""Zero-stall double-buffered async DCP checkpointing & `N -> N-k` elastic shrink (`M3.2`).

Mitigates all 3 PyTorch `DefaultStager` hazards:
  - H1: Flattens every `ZipSRState4Bit` subclass into plain contiguous row-aligned
        `(codes_u8, scale_f32)` tensors + explicit plain-dict metadata (`kind`, `block_size`,
        `param_shape`, `is_moe_grouped`, `num_experts_global`, `ema_world_size`, `philox_rounds`).
  - H2: Stages via a dedicated `d2h_stream` + `ev_stage` + 1-shot `register_step_pre_hook`
        GPU-side fence on accelerators (or synchronous private slab copy on CPU) so concurrent
        `opt.step()` on step `t+1` cannot tear step `t`'s checkpoint.
  - H3: Calls `ema.wait()` and deep-copies `HostPolyakEMA` `shadows` and `window_bufs` into the
        immutable snapshot slot so subsequent `ema.update()` cannot corrupt in-flight disk I/O.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn

from .._device import (
    contiguous_stride,
    cpu_mirror_mesh,
    get_device_module,
    is_accelerator_tensor,
)
from .._dtensor import is_dtensor, unwrap_local
from ..core.runtime_meta import get_logical_shape
from ..core.state_subclass import ZipSRState4Bit, wrap_local_state_for_dtensor
from ..runtime.host_dma import (
    SLAB_ALIGNMENT_BYTES,
    PinnedSlabArena,
    create_device_event,
    create_device_stream,
    safe_pin_memory,
)
from ..runtime.host_dma import SlabSlot as _SlabSlot
from ..runtime.host_dma import align_up as _align_up
from ..runtime.host_dma import is_rocm_build as _is_rocm_build

logger = logging.getLogger(__name__)
_READER_FDP_KEYS: tuple[str, ...] = (
    "prefer_iouring",
    "prefer_odirect",
    "chunk_bytes",
    "ring_entries",
    "io_alignment_bytes",
)
_WRITER_FDP_KEYS: tuple[str, ...] = (
    "prefer_iouring",
    "prefer_odirect",
    "chunk_bytes",
    "staging_buffer_bytes",
    "ring_entries",
    "io_alignment_bytes",
)


def _wrap_cpu_mirror_dtensor(
    local_cpu: torch.Tensor,
    ref_tensor: torch.Tensor,
    *,
    global_shape: tuple[int, ...] | None = None,
    placements: Any = None,
) -> torch.Tensor:
    mesh = getattr(ref_tensor, "device_mesh", None)
    pls = getattr(ref_tensor, "placements", None) if placements is None else placements
    if mesh is None or pls is None:
        return local_cpu
    cpu_mesh = cpu_mirror_mesh(mesh)
    if cpu_mesh is None:
        return local_cpu
    from torch.distributed.tensor import DTensor

    g_shape = tuple(int(s) for s in (ref_tensor.shape if global_shape is None else global_shape))
    return DTensor.from_local(
        local_cpu,
        device_mesh=cpu_mesh,
        placements=pls,
        run_check=False,
        shape=torch.Size(g_shape),
        stride=contiguous_stride(g_shape),
    )


def _is_sharded_dim0(ref_tensor: torch.Tensor) -> bool:
    if not is_dtensor(ref_tensor):
        return False
    return any(
        type(pl).__name__ == "Shard" and int(pl.dim) == 0
        for pl in getattr(ref_tensor, "placements", ())
    )


def _param_shard_degree(p: torch.Tensor) -> int:
    """Return product of mesh sizes over `Shard` axes (1 for plain/replicated tensors)."""
    if not is_dtensor(p):
        return 1
    mesh = getattr(p, "device_mesh", None)
    pls = tuple(getattr(p, "placements", ()))
    if mesh is None or not pls:
        return 1
    deg = 1
    for ax, pl in enumerate(pls):
        if type(pl).__name__ == "Shard":
            try:
                deg *= int(mesh.size(ax))
            except Exception:
                pass
    return max(1, deg)


def _read_logical_param_tensor(p: nn.Parameter, optimizer: Any) -> tuple[torch.Tensor, bool]:
    """Return `(tensor, from_host_weights)` resolving `(0,)` dual/layer-paged params."""
    pl = unwrap_local(p)
    if pl.numel() > 0:
        return pl, False
    hw_map = getattr(optimizer, "host_weights", None)
    if isinstance(hw_map, dict):
        hw = hw_map.get(p)
        if isinstance(hw, torch.Tensor) and hw.numel() > 0:
            return unwrap_local(hw), True
    return pl, False


def _resolve_opt_state_map(optimizer: Any) -> dict[Any, Any]:
    """Return authoritative optimizer state dict (`host_state` for offload/pager wrappers)."""
    hs = getattr(optimizer, "host_state", None)
    if isinstance(hs, dict):
        return hs
    st = getattr(optimizer, "state", None)
    return st if isinstance(st, dict) else {}


def _maybe_ema_swap_backup(ema: Any, name: str) -> torch.Tensor | None:
    """Return live pre-eval weight backup when saving inside `ema.swap_for_eval()` (`RT021-08`)."""
    if ema is not None and int(getattr(ema, "_swapped_depth", 0)) > 0:
        bks = getattr(ema, "_active_swap_backups", None)
        if isinstance(bks, dict) and name in bks:
            return bks[name]
    return None


def _subclass_flat_spec(
    ref_t: torch.Tensor,
    loc_shape: tuple[int, ...],
    g_shape: tuple[int, ...],
    block_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], Any]:
    """Compute consistent `(c_loc_sh, s_loc_sh, c_glob_sh, s_glob_sh, placements)` for DCP.

    Preserves 2D/ND trailing-block-aligned shapes and original `Shard(dim)` placements (e.g.
    TP `Shard(1)` `(R, C_loc // 2)` / `(R, C_loc // 128)`) so `N -> N-k` and `N -> 1` resharding
    never scrambles 4-bit moments (`RT021-02`).
    """
    pls = getattr(ref_t, "placements", None)
    if not is_dtensor(ref_t) or not pls:
        row_ok = len(loc_shape) >= 2 and (math.prod(loc_shape[1:]) % block_size == 0)
        c_l, s_l = _flat_codes_scale_shapes(loc_shape, block_size, require_row_aligned=False)
        c_g, s_g = _flat_codes_scale_shapes(g_shape, block_size, require_row_aligned=False)
        if row_ok and len(g_shape) >= 2 and (math.prod(g_shape[1:]) % block_size == 0):
            return c_l, s_l, c_g, s_g, pls
        l_tot = math.prod(loc_shape) if loc_shape else 0
        g_tot = math.prod(g_shape) if g_shape else 0
        return (l_tot // 2,), (l_tot // block_size,), (g_tot // 2,), (g_tot // block_size,), pls

    shard_dims = [int(pl.dim) for pl in pls if type(pl).__name__ == "Shard"]
    has_non0_shard = any(d != 0 for d in shard_dims)
    req_row0 = 0 in shard_dims and not has_non0_shard
    if req_row0:
        c_l, s_l = _flat_codes_scale_shapes(loc_shape, block_size, require_row_aligned=True)
        c_g, s_g = _flat_codes_scale_shapes(g_shape, block_size, require_row_aligned=True)
        return c_l, s_l, c_g, s_g, pls

    # Non-dim0 shard (e.g. TP Shard(1)): preserve ND shape and original placement without remapping to Shard(0).
    if (
        len(loc_shape) >= 2
        and len(loc_shape) == len(g_shape)
        and int(loc_shape[-1]) % block_size == 0
        and int(g_shape[-1]) % block_size == 0
    ):
        c_l = loc_shape[:-1] + (int(loc_shape[-1]) // 2,)
        s_l = loc_shape[:-1] + (int(loc_shape[-1]) // block_size,)
        c_g = g_shape[:-1] + (int(g_shape[-1]) // 2,)
        s_g = g_shape[:-1] + (int(g_shape[-1]) // block_size,)
        return c_l, s_l, c_g, s_g, pls
    raise ValueError(
        f"TP/non-dim0 Shard 4-bit state requires ND tensor with local and global trailing dim "
        f"divisible by block_size={block_size}, got loc_shape={loc_shape}, g_shape={g_shape}, "
        f"placements={pls!r}."
    )


def _flat_codes_scale_shapes(
    logical_shape: tuple[int, ...],
    block_size: int,
    *,
    require_row_aligned: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return row-aligned `(codes_shape, scale_shape)` for lossless `Shard(0)` DCP resharding."""
    if not logical_shape:
        return (0,), (0,)
    row0 = int(logical_shape[0])
    row_stride = math.prod(int(d) for d in logical_shape[1:]) if len(logical_shape) > 1 else 1
    if len(logical_shape) >= 2 and row_stride % block_size == 0:
        return (row0, row_stride // 2), (row0, row_stride // block_size)
    if require_row_aligned:
        raise ValueError(
            f"Lossless Shard(0) elastic resharding requires trailing row width divisible by "
            f"block_size={block_size}, got logical_shape={logical_shape} (row_stride={row_stride})."
        )
    total = row0 * row_stride
    return (total // 2,), (total // block_size,)


class _DoubleBufferedSlabPool(PinnedSlabArena):
    """Two-slot 4096-byte aligned host snapshot pool backed by `PinnedSlabArena`."""

    def __init__(self, *, use_pinned_mem: bool = True) -> None:
        super().__init__(num_slabs=2, use_pinned_mem=use_pinned_mem, owner="async_dcp")
        self._cursor: int = 0
        self.slots: tuple[_SlabSlot, _SlabSlot] = (_SlabSlot(slot_id=0), _SlabSlot(slot_id=1))

    def acquire(self, needed_bytes: int, *, device: torch.device) -> _SlabSlot:  # type: ignore[override]
        slot = self.slots[self._cursor]
        self._cursor = 1 - self._cursor
        if slot.future is not None:
            fut = slot.future
            slot.future = None
            fut.result()
        slot.wait_and_drain()
        use_pin = self.use_pinned_mem and device.type == "cuda" and not _is_rocm_build()
        slot.ensure_capacity(needed_bytes, device=device, use_pin=use_pin)
        slot.reset_cursor()
        return slot

    def wait_all(self) -> None:
        first_err: BaseException | None = None
        for slot in self.slots:
            if slot.future is not None:
                fut = slot.future
                slot.future = None
                try:
                    fut.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            slot.wait_and_drain()
        if first_err is not None:
            raise first_err

    def close(self) -> None:
        try:
            self.wait_all()
        finally:
            for slot in self.slots:
                slot.release()
            super().close()


class AsyncSaveHandle:
    """Handle returned by `AsyncZipSRCheckpointAdapter.async_save(...)`."""

    def __init__(
        self,
        future: Future[Any],
        slot: _SlabSlot,
        *,
        backend: str,
        telemetry: dict[str, Any],
    ) -> None:
        self._future = future
        self._slot = slot
        self.backend = backend
        self.slot_id = slot.slot_id
        self.telemetry = dict(telemetry)

    def done(self) -> bool:
        return self._future.done()

    def result(self, timeout: float | None = None) -> Any:
        out = self._future.result(timeout=timeout)
        if self._slot.future is self._future:
            self._slot.future = None
        return out


class _PreStagedAsyncStager:
    """`AsyncStager` shim returning an already-snapshotted immutable dict (bypasses `DefaultStager`)."""

    def __init__(
        self,
        snapshot: dict[str, Any],
        event: Any = None,
        wait_executor: ThreadPoolExecutor | None = None,
        *,
        events: list[Any] | tuple[Any, ...] | None = None,
    ) -> None:
        self._snapshot = snapshot
        if events is not None:
            self._events: list[Any] = [ev for ev in events if ev is not None]
        elif event is not None:
            self._events = [event]
        else:
            self._events = []
        self._event = self._events[-1] if self._events else None
        self._wait_executor = wait_executor
        self._synchronize_after_execute = False

    @property
    def should_synchronize_after_execute(self) -> bool:
        return self._synchronize_after_execute

    def _sync_all_events(self) -> None:
        for ev in self._events:
            ev.synchronize()

    def stage(self, state_dict: dict[str, Any], **kwargs: Any) -> Future[dict[str, Any]]:
        del state_dict, kwargs
        if self._events and self._wait_executor is not None:
            evs = list(self._events)
            snap = self._snapshot

            def _wait_and_return() -> dict[str, Any]:
                for ev in evs:
                    ev.synchronize()
                return snap

            return self._wait_executor.submit(_wait_and_return)
        if self._events:
            self._sync_all_events()
        fut: Future[dict[str, Any]] = Future()
        fut.set_result(self._snapshot)
        return fut

    def stage_data(self, state_dict: dict[str, Any]) -> Future[dict[str, Any]]:
        return self.stage(state_dict)

    def synchronize_staging(self) -> None:
        if self._events:
            self._sync_all_events()

    def close(self) -> None:
        self._events = []
        self._event = None


def estimate_checkpoint_compression_vs_fp32(
    model: nn.Module,
    optimizer: Any,
) -> tuple[int, int, float]:
    """Return `(zipsr_bytes, fp32_adamw_bytes, ratio)` against the `12.0 B/p` FP32 AdamW baseline."""
    zipsr_param_bytes = 0
    total_params = 0
    seen_p: set[int] = set()
    for p in model.parameters():
        if id(p) in seen_p:
            continue
        seen_p.add(id(p))
        pl = unwrap_local(p)
        total_params += int(pl.numel())
        zipsr_param_bytes += int(pl.numel() * pl.element_size())

    zipsr_state_bytes = 0
    state_map = getattr(optimizer, "state", {})
    for st in state_map.values():
        if not isinstance(st, dict):
            continue
        for k, v in st.items():
            if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                continue
            loc = unwrap_local(v)
            if isinstance(loc, ZipSRState4Bit):
                zipsr_state_bytes += int(loc.codes.numel() * loc.codes.element_size())
                zipsr_state_bytes += int(loc.scale.numel() * loc.scale.element_size())
            elif isinstance(loc, torch.Tensor):
                zipsr_state_bytes += int(loc.numel() * loc.element_size())

    zipsr_bytes = zipsr_param_bytes + zipsr_state_bytes
    fp32_adamw_bytes = total_params * 12
    ratio = float(fp32_adamw_bytes) / float(max(zipsr_bytes, 1))
    return int(zipsr_bytes), int(fp32_adamw_bytes), ratio


def _estimate_tensor_copy_bytes(tensors: Iterable[torch.Tensor]) -> int:
    total = 0
    for t in tensors:
        nbytes = int(t.numel() * t.element_size())
        total += _align_up(max(nbytes, 0), 16) or 16
    return max(total, SLAB_ALIGNMENT_BYTES)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


class AsyncZipSRCheckpointAdapter:
    """`Stateful` double-buffered async DCP checkpoint adapter for `ZipSRAdamW` + MoE3D + EMA."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Any,
        *,
        ema: Any | None = None,
        num_experts_global: int | None = None,
        world_size: int | None = None,
        thread_count: int = 4,
        single_file_per_rank: bool = True,
        use_pinned_mem: bool = True,
        process_group: Any | None = None,
        storage_backend: Literal["posix", "iouring_fdp"] = "posix",
        fdp_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if storage_backend not in ("posix", "iouring_fdp"):
            raise ValueError(
                f"storage_backend must be 'posix' or 'iouring_fdp', got {storage_backend!r}"
            )
        self.storage_backend: Literal["posix", "iouring_fdp"] = storage_backend
        fkw = dict(fdp_kwargs) if fdp_kwargs is not None else {}
        bad_keys = sorted(set(fkw) - set(_WRITER_FDP_KEYS))
        if bad_keys:
            raise ValueError(
                f"Unknown fdp_kwargs key(s): {bad_keys}; allowed={list(_WRITER_FDP_KEYS)}"
            )
        if "ring_entries" in fkw:
            re_val = fkw["ring_entries"]
            if (
                isinstance(re_val, bool)
                or not isinstance(re_val, int)
                or re_val < 1
                or (re_val & (re_val - 1)) != 0
            ):
                raise ValueError(
                    f"fdp_kwargs['ring_entries'] must be a positive power-of-2 int, got {re_val!r}"
                )
        if "io_alignment_bytes" in fkw:
            ia_val = fkw["io_alignment_bytes"]
            if ia_val != "auto":
                from .iouring_fdp import validate_io_alignment

                validate_io_alignment(ia_val)
        self._fdp_kwargs: dict[str, Any] = fkw
        self.model = model
        self.optimizer = optimizer
        self.ema = ema
        self.num_experts_global = (
            int(num_experts_global) if num_experts_global is not None else None
        )
        if world_size is not None:
            self.world_size = int(world_size)
        elif dist.is_available() and dist.is_initialized():
            self.world_size = int(dist.get_world_size())
        else:
            self.world_size = 1
        self.thread_count = max(1, int(thread_count))
        self.single_file_per_rank = bool(single_file_per_rank)
        self.use_pinned_mem = bool(use_pinned_mem)

        self._ckpt_pg: Any | None = None
        self._owns_ckpt_pg: bool = False
        if process_group is not None:
            self._ckpt_pg = process_group
        elif self.world_size > 1 and dist.is_available() and dist.is_initialized():
            # RT030-13: isolate background DCP collectives from foreground dist.group.WORLD.
            self._ckpt_pg = dist.new_group(backend="gloo")
            self._owns_ckpt_pg = True

        self._pool: _DoubleBufferedSlabPool | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._d2h_streams: dict[tuple[str, int | None], Any] = {}
        self._pending_fences: list[tuple[torch.device, Any]] = []
        self._pre_step_hook_handle: Any | None = None
        self._fence_cb_ref: Any | None = None
        self._last_backend: str | None = None
        self._load_present_opt_names: set[str] | None = None
        self._load_fp32_names: set[str] = set()
        self._load_packed_names: set[str] = set()
        self._closed: bool = False
        try:
            self._pool = _DoubleBufferedSlabPool(use_pinned_mem=self.use_pinned_mem)
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zipsr-async-dcp")
            self._param_names: list[tuple[str, nn.Parameter]] = self._collect_named_params()
            self._param_to_name: dict[int, str] = {id(p): name for name, p in self._param_names}
        except BaseException:
            self.close()
            raise

    def _collect_named_params(self) -> list[tuple[str, nn.Parameter]]:
        out: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()
        for name, p in self.model.named_parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                out.append((str(name), p))
        return out

    def _detect_primary_device(self) -> torch.device:
        for _name, p in self._param_names:
            pl, _from_hw = _read_logical_param_tensor(p, self.optimizer)
            if pl.numel() > 0:
                return pl.device
        return torch.device("cpu")

    def _get_or_create_d2h_stream(self, device: torch.device) -> Any:
        key = (device.type, device.index)
        s = self._d2h_streams.get(key)
        if s is None:
            s = create_device_stream(device)
            self._d2h_streams[key] = s
        return s

    def _clear_pre_step_hook(self) -> None:
        if self._pre_step_hook_handle is not None:
            try:
                self._pre_step_hook_handle.remove()
            except Exception:
                pass
            self._pre_step_hook_handle = None
        old_cb = self._fence_cb_ref
        if old_cb is not None:
            q = getattr(self.optimizer, "_pending_step_fences", None)
            if isinstance(q, list) and old_cb in q:
                q.remove(old_cb)
            base_opt = getattr(self.optimizer, "base_optimizer", None)
            if base_opt is not None and base_opt is not self.optimizer:
                bq = getattr(base_opt, "_pending_step_fences", None)
                if isinstance(bq, list) and old_cb in bq:
                    bq.remove(old_cb)
            self._fence_cb_ref = None

    def _drain_pending_fences(self) -> None:
        if not self._pending_fences:
            return
        pending = list(self._pending_fences)
        first_err: BaseException | None = None
        remaining: list[tuple[torch.device, Any]] = []
        try:
            for dev, ev in pending:
                try:
                    mod = get_device_module(dev)
                    mod.current_stream(dev).wait_event(ev)
                except BaseException as exc:
                    remaining.append((dev, ev))
                    if first_err is None:
                        first_err = exc
            self._pending_fences = remaining
        finally:
            if not self._pending_fences:
                self._clear_pre_step_hook()
        if first_err is not None:
            raise first_err

    def _install_one_shot_step_fence(self, events: list[tuple[torch.device, Any]]) -> None:
        if not events:
            return
        self._pending_fences.extend(events)
        if self._fence_cb_ref is not None:
            return

        def _fence(_opt: Any = None, _args: Any = None, _kwargs: Any = None) -> None:
            self._drain_pending_fences()

        self._fence_cb_ref = _fence
        q = getattr(self.optimizer, "_pending_step_fences", None)
        if isinstance(q, list):
            q.append(_fence)
        base_opt = getattr(self.optimizer, "base_optimizer", None)
        if base_opt is not None and base_opt is not self.optimizer:
            bq = getattr(base_opt, "_pending_step_fences", None)
            if isinstance(bq, list) and _fence not in bq:
                bq.append(_fence)
        if hasattr(self.optimizer, "register_step_pre_hook"):
            self._pre_step_hook_handle = self.optimizer.register_step_pre_hook(_fence)

    def _param_is_moe_grouped(self, p: nn.Parameter) -> bool:
        cache = getattr(self.optimizer, "_param_index_cache", {})
        info = cache.get(id(p))
        if info is not None:
            group = info[0]
            if "is_moe_grouped" in group:
                return bool(group["is_moe_grouped"])
        pl, _ = _read_logical_param_tensor(p, self.optimizer)
        return pl.ndim in (3, 4)

    def _global_shape_for_param(self, p: nn.Parameter) -> tuple[int, ...]:
        sh = tuple(int(d) for d in p.shape)
        if not sh or sh == (0,):
            ls = get_logical_shape(p)
            if ls is not None and tuple(int(d) for d in ls) != (0,):
                return tuple(int(d) for d in ls)
            pl, from_hw = _read_logical_param_tensor(p, self.optimizer)
            if from_hw and pl.numel() > 0:
                return tuple(int(d) for d in pl.shape)
            raise ValueError(f"Parameter has invalid empty sentinel shape {sh} (RT20RC3-01).")
        return sh

    def _collect_copy_leaves(
        self,
        *,
        include_ema: bool = True,
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """Gather all source tensors to size the 4KB-aligned snapshot slab accurately."""
        leaves: list[torch.Tensor] = []
        for _name, p in self._param_names:
            pl, _ = _read_logical_param_tensor(p, self.optimizer)
            leaves.append(pl)
        state_map = _resolve_opt_state_map(self.optimizer)
        for _name, p in self._param_names:
            st = state_map.get(p)
            if not isinstance(st, dict):
                continue
            for k, v in st.items():
                if k in ("ema_grad_norm", "ema_norm_step", "ema_world_size"):
                    continue
                if k == "step":
                    leaves.append(torch.zeros((1,), dtype=torch.int64, device="cpu"))
                    continue
                loc = unwrap_local(v)
                if isinstance(loc, ZipSRState4Bit):
                    leaves.append(loc.codes)
                    leaves.append(loc.scale)
                elif isinstance(loc, torch.Tensor):
                    leaves.append(loc)
        ema_sd: dict[str, Any] = {}
        if include_ema and self.ema is not None:
            self.ema.wait()
            if hasattr(self.ema, "as_dcp_stateful"):
                ema_sd = self.ema.as_dcp_stateful().state_dict()
                for sh_t in ema_sd.get("shadows", {}).values():
                    leaves.append(unwrap_local(sh_t))
                for wb_t in ema_sd.get("window_bufs", {}).values():
                    leaves.append(unwrap_local(wb_t))
        return leaves, ema_sd

    def _stage_tensor_into_slot(
        self,
        src: torch.Tensor,
        slot: _SlabSlot,
        *,
        shape_override: tuple[int, ...] | None = None,
        non_blocking: bool,
        dev_streams: dict[tuple[str, int | None], Any] | None = None,
    ) -> torch.Tensor:
        is_accel = is_accelerator_tensor(src)
        d2h_s = (
            dev_streams.get((src.device.type, src.device.index))
            if (dev_streams is not None and is_accel)
            else None
        )
        if d2h_s is not None:
            with get_device_module(src.device).stream(d2h_s):
                src_contig = src if src.is_contiguous() else src.contiguous()
                target_shape = (
                    tuple(int(d) for d in src_contig.shape)
                    if shape_override is None
                    else shape_override
                )
                dst = slot.alloc_view(src_contig.dtype, target_shape)
                if dst.numel() > 0:
                    src_view = (
                        src_contig.view(target_shape) if shape_override is not None else src_contig
                    )
                    dst.copy_(
                        src_view,
                        non_blocking=bool(
                            non_blocking and slot.pinned and src_contig.device.type == "cuda"
                        ),
                    )
                    if hasattr(src_view, "record_stream"):
                        src_view.record_stream(d2h_s)
            return dst
        src_contig = src if src.is_contiguous() else src.contiguous()
        target_shape = (
            tuple(int(d) for d in src_contig.shape) if shape_override is None else shape_override
        )
        dst = slot.alloc_view(src_contig.dtype, target_shape)
        if dst.numel() > 0:
            src_view = src_contig.view(target_shape) if shape_override is not None else src_contig
            dst.copy_(
                src_view,
                non_blocking=bool(
                    non_blocking and slot.pinned and src_contig.device.type == "cuda"
                ),
            )
        return dst

    def snapshot_to_slot(self) -> tuple[dict[str, Any], _SlabSlot, dict[str, Any]]:
        """Copy model, flattened optimizer states, and deep-copied EMA into an immutable 4KB slab slot."""
        if self._closed:
            raise RuntimeError("AsyncZipSRCheckpointAdapter is closed.")
        t0 = time.perf_counter()
        if self.ema is not None:
            self.ema.wait()  # H3: quiesce background EMA thread before snapshotting.

        primary_dev = self._detect_primary_device()
        leaves, ema_sd = self._collect_copy_leaves(include_ema=True)
        need_bytes = _estimate_tensor_copy_bytes(leaves)
        assert self._pool is not None
        slot = self._pool.acquire(need_bytes, device=primary_dev)

        accel_devs: list[torch.device] = []
        seen_devs: set[tuple[str, int | None]] = set()
        for t in leaves:
            if is_accelerator_tensor(t):
                dk = (t.device.type, t.device.index)
                if dk not in seen_devs:
                    seen_devs.add(dk)
                    accel_devs.append(t.device)
        is_cuda = bool(accel_devs)
        dev_streams: dict[tuple[str, int | None], Any] = {}
        for dev in accel_devs:
            mod = get_device_module(dev)
            cur_stream = mod.current_stream(dev)
            d2h_stream = self._get_or_create_d2h_stream(dev)
            d2h_stream.wait_stream(cur_stream)
            dev_streams[(dev.type, dev.index)] = d2h_stream

        flattened_subclass_count = 0
        ema_copied = 0
        params_out: dict[str, torch.Tensor] = {}
        opt_out: dict[str, dict[str, Any]] = {}
        meta_out: dict[str, dict[str, Any]] = {}
        philox_rounds = int(getattr(self.optimizer, "philox_rounds", 7))
        m_codebook = str(getattr(getattr(self.optimizer, "base_optimizer", self.optimizer), "m_codebook", "nf4"))  # fmt: skip
        state_map = _resolve_opt_state_map(self.optimizer)

        for name, p in self._param_names:
            ema_bk = _maybe_ema_swap_backup(self.ema, name)
            if ema_bk is not None:
                pl, from_hw = ema_bk, True
            else:
                pl, from_hw = _read_logical_param_tensor(p, self.optimizer)
            g_shape = self._global_shape_for_param(p)
            is_moe = self._param_is_moe_grouped(p)
            p_is_accel = (not from_hw) and is_accelerator_tensor(pl)
            p_cpu = self._stage_tensor_into_slot(
                pl, slot, non_blocking=p_is_accel, dev_streams=dev_streams
            )
            params_out[name] = _wrap_cpu_mirror_dtensor(p_cpu, p, global_shape=g_shape)

            p_meta: dict[str, Any] = {
                "param_shape": g_shape,
                "is_moe_grouped": bool(is_moe),
                "num_experts_global": (
                    self.num_experts_global
                    if (is_moe and self.num_experts_global is not None)
                    else (int(g_shape[0]) if is_moe else 0)
                ),
                "ema_grad_norm": None,
                "ema_norm_step": None,
                "ema_world_size": int(self.world_size),
                "ema_shard_degree": int(_param_shard_degree(p)),
                "step_is_tensor": False,
                "philox_rounds": philox_rounds,
                "m_codebook": m_codebook,
                "subclasses": {},
            }
            st = state_map.get(p)
            if isinstance(st, dict) and st:
                entry: dict[str, Any] = {}
                for k, v in st.items():
                    if k == "ema_grad_norm":
                        p_meta["ema_grad_norm"] = float(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "ema_norm_step":
                        p_meta["ema_norm_step"] = int(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "ema_world_size":
                        p_meta["ema_world_size"] = int(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "step":
                        # RT030-14: always emit 1-elem int64 CPU tensor for capturable <-> non-capturable parity.
                        step_val = int(unwrap_local(v).item() if isinstance(v, torch.Tensor) else v)
                        p_meta["step_is_tensor"] = isinstance(v, torch.Tensor)
                        s_dst = slot.alloc_view(torch.int64, (1,))
                        s_dst.fill_(step_val)
                        entry["step"] = s_dst
                        continue
                    loc = unwrap_local(v)
                    if isinstance(loc, ZipSRState4Bit):
                        flattened_subclass_count += 1
                        ref_t = v if is_dtensor(v) else p
                        loc_shape = tuple(int(d) for d in loc._shape)
                        c_loc_sh, s_loc_sh, c_glob_sh, s_glob_sh, flat_pls = _subclass_flat_spec(
                            ref_t, loc_shape, g_shape, loc.block_size
                        )
                        c_cpu = self._stage_tensor_into_slot(
                            loc.codes,
                            slot,
                            shape_override=c_loc_sh,
                            non_blocking=is_cuda,
                            dev_streams=dev_streams,
                        )
                        s_cpu = self._stage_tensor_into_slot(
                            loc.scale,
                            slot,
                            shape_override=s_loc_sh,
                            non_blocking=is_cuda,
                            dev_streams=dev_streams,
                        )
                        entry[f"{k}__codes"] = _wrap_cpu_mirror_dtensor(
                            c_cpu, ref_t, global_shape=c_glob_sh, placements=flat_pls
                        )
                        entry[f"{k}__scale"] = _wrap_cpu_mirror_dtensor(
                            s_cpu, ref_t, global_shape=s_glob_sh, placements=flat_pls
                        )
                        p_meta["subclasses"][k] = {
                            "kind": str(loc.kind),
                            "block_size": int(loc.block_size),
                            "param_shape": g_shape,
                            "dtype": str(loc.dtype).replace("torch.", ""),
                            "is_moe_grouped": bool(is_moe),
                            "num_experts_global": p_meta["num_experts_global"],
                            "ema_world_size": int(self.world_size),
                            "philox_rounds": philox_rounds,
                        }
                    elif isinstance(loc, torch.Tensor):
                        t_cpu = self._stage_tensor_into_slot(
                            loc, slot, non_blocking=is_cuda, dev_streams=dev_streams
                        )
                        ref_t = v if is_dtensor(v) else p
                        if k in ("expert_steps", "expert_log_decay_acc"):
                            e_glob = int(p_meta["num_experts_global"] or loc.shape[0])
                            if is_dtensor(p):
                                from torch.distributed.tensor import Shard

                                t_pls = (
                                    tuple(getattr(v, "placements", ()))
                                    if is_dtensor(v)
                                    else (Shard(0),)
                                )
                                entry[k] = _wrap_cpu_mirror_dtensor(
                                    t_cpu, ref_t, global_shape=(e_glob,), placements=t_pls
                                )
                            else:
                                entry[k] = t_cpu
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale", "kahan_i8")
                            and is_moe
                            and is_dtensor(p)
                        ):
                            e_glob = int(p_meta["num_experts_global"] or g_shape[0])
                            g_st_sh = (e_glob,) + tuple(int(d) for d in loc.shape[1:])
                            entry[k] = _wrap_cpu_mirror_dtensor(t_cpu, ref_t, global_shape=g_st_sh)
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale")
                            and not is_moe
                            and is_dtensor(p)
                        ):
                            blk_sz = int(getattr(self.optimizer, "block_size", 128))
                            c_ls, s_ls, c_gs, s_gs, flat_pls = _subclass_flat_spec(
                                ref_t, tuple(int(d) for d in pl.shape), g_shape, blk_sz
                            )
                            tgt_ls, tgt_gs = (c_ls, c_gs) if k in ("m_q", "v_q") else (s_ls, s_gs)
                            entry[k] = _wrap_cpu_mirror_dtensor(
                                t_cpu.view(tgt_ls), ref_t, global_shape=tgt_gs, placements=flat_pls
                            )
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale")
                            and not is_moe
                            and not is_dtensor(p)
                            and pl.ndim >= 2
                            and int(pl.shape[-1]) % int(getattr(self.optimizer, "block_size", 128))
                            == 0
                        ):
                            blk_sz = int(getattr(self.optimizer, "block_size", 128))
                            tgt_ls = pl.shape[:-1] + (
                                int(pl.shape[-1]) // 2
                                if k in ("m_q", "v_q")
                                else int(pl.shape[-1]) // blk_sz,
                            )
                            entry[k] = t_cpu.view(tgt_ls)
                        elif (
                            is_dtensor(ref_t)
                            and tuple(ref_t.shape) == tuple(g_shape)
                            and loc.ndim == len(g_shape)
                        ):
                            entry[k] = _wrap_cpu_mirror_dtensor(t_cpu, ref_t, global_shape=g_shape)
                        else:
                            entry[k] = t_cpu
                opt_out[name] = entry
            meta_out[name] = p_meta

        ema_out: dict[str, Any] = {}
        if ema_sd:
            shadows_snap: dict[str, torch.Tensor] = {}
            for e_name, sh_t in ema_sd.get("shadows", {}).items():
                sh_cpu = self._stage_tensor_into_slot(unwrap_local(sh_t), slot, non_blocking=False)
                shadows_snap[e_name] = _wrap_cpu_mirror_dtensor(sh_cpu, sh_t)
                ema_copied += 1
            windows_snap: dict[str, torch.Tensor] = {}
            for e_name, wb_t in ema_sd.get("window_bufs", {}).items():
                wb_cpu = self._stage_tensor_into_slot(unwrap_local(wb_t), slot, non_blocking=False)
                windows_snap[e_name] = _wrap_cpu_mirror_dtensor(wb_cpu, wb_t)
                ema_copied += 1
            ema_out = {k: v for k, v in ema_sd.items() if k not in ("shadows", "window_bufs")}
            ema_out["shadows"] = shadows_snap
            ema_out["window_bufs"] = windows_snap

        recorded_fences: list[tuple[torch.device, Any]] = []
        for dev in accel_devs:
            mod = get_device_module(dev)
            d2h_s = dev_streams[(dev.type, dev.index)]
            ev_stage = create_device_event(dev)
            ev_stage.record(d2h_s)
            slot.events.append(ev_stage)
            slot.event = ev_stage
            recorded_fences.append((dev, ev_stage))
        if recorded_fences:
            self._install_one_shot_step_fence(recorded_fences)

        stage_ms = (time.perf_counter() - t0) * 1000.0
        snapshot: dict[str, Any] = {
            "params": params_out,
            "opt_state": opt_out,
            "meta": meta_out,
            "ema": ema_out,
            "world_size": int(self.world_size),
        }
        telemetry = {
            "stage_ms": stage_ms,
            "snapshot_bytes": int(slot.cursor),
            "slot_id": int(slot.slot_id),
            "pinned": bool(slot.pinned),
            "ema_copied": int(ema_copied),
            "flattened_subclass_count": int(flattened_subclass_count),
        }
        return snapshot, slot, telemetry

    def _ensure_opt_state_initialized(self) -> None:
        base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
        init_fn = getattr(base_opt, "_init_param_state", None)
        use_fp32_fn = getattr(base_opt, "_should_use_fp32_state", None)
        idx_cache = getattr(base_opt, "_param_index_cache", {})
        if not callable(init_fn) or not callable(use_fp32_fn):
            return
        if not idx_cache and hasattr(base_opt, "_rebuild_param_index_cache"):
            base_opt._rebuild_param_index_cache()
            idx_cache = getattr(base_opt, "_param_index_cache", {})
        state_map = _resolve_opt_state_map(self.optimizer)
        is_host_offload = isinstance(getattr(self.optimizer, "host_state", None), dict)
        use_pin = bool(getattr(self.optimizer, "use_pin_memory", False))
        hw_map = getattr(self.optimizer, "host_weights", None)
        present_names = self._load_present_opt_names
        for name, p in self._param_names:
            if present_names is not None and name not in present_names:
                continue
            if p in state_map and len(state_map[p]) > 0:
                continue
            info = idx_cache.get(id(p))
            if info is None:
                continue
            group = info[0]
            init_ref = (
                hw_map[p]
                if (unwrap_local(p).numel() == 0 and isinstance(hw_map, dict) and p in hw_map)
                else p
            )
            init_ref_loc = unwrap_local(init_ref)
            if is_host_offload and init_ref_loc.device.type != "cpu":
                init_arg: Any = torch.empty(
                    init_ref_loc.shape, dtype=init_ref_loc.dtype, device="cpu"
                )
                cap = False
            else:
                init_arg = init_ref
                cap = bool(group.get("capturable", getattr(base_opt, "capturable", False)))
            if name in self._load_fp32_names:
                use_fp32 = True
            elif name in self._load_packed_names:
                use_fp32 = False
            else:
                use_fp32 = bool(use_fp32_fn(init_arg, group))
            new_st = init_fn(init_arg, group, use_fp32_state=use_fp32, capturable=cap)
            if is_host_offload and use_pin:
                for sk, sv in list(new_st.items()):
                    if isinstance(sv, ZipSRState4Bit):
                        new_st[sk] = ZipSRState4Bit(
                            safe_pin_memory(sv.codes, device=init_ref_loc.device, enabled=True),
                            safe_pin_memory(sv.scale, device=init_ref_loc.device, enabled=True),
                            kind=sv.kind,
                            shape=sv._shape,
                            block_size=sv.block_size,
                            dtype=sv.dtype,
                        )
                    elif isinstance(sv, torch.Tensor) and sv.device.type == "cpu":
                        new_st[sk] = safe_pin_memory(sv, device=init_ref_loc.device, enabled=True)
            state_map[p] = new_st

    def state_dict(self) -> dict[str, Any]:
        """`Stateful` protocol returning destination templates for `dcp.load` / `dcp.save`."""
        self._ensure_opt_state_initialized()
        params_out: dict[str, torch.Tensor] = {}
        opt_out: dict[str, dict[str, Any]] = {}
        meta_out: dict[str, dict[str, Any]] = {}
        philox_rounds = int(getattr(self.optimizer, "philox_rounds", 7))
        m_codebook = str(getattr(getattr(self.optimizer, "base_optimizer", self.optimizer), "m_codebook", "nf4"))  # fmt: skip
        state_map = _resolve_opt_state_map(self.optimizer)
        present_names = self._load_present_opt_names

        for name, p in self._param_names:
            ema_bk = _maybe_ema_swap_backup(self.ema, name)
            if ema_bk is not None:
                pl, _from_hw = ema_bk, True
            else:
                pl, _from_hw = _read_logical_param_tensor(p, self.optimizer)
            g_shape = self._global_shape_for_param(p)
            is_moe = self._param_is_moe_grouped(p)
            params_out[name] = (
                _wrap_cpu_mirror_dtensor(
                    pl.detach().to(device="cpu").clone(), p, global_shape=g_shape
                )
                if is_dtensor(p)
                else pl.detach().to(device="cpu").clone()
            )
            p_meta: dict[str, Any] = {
                "param_shape": g_shape,
                "is_moe_grouped": bool(is_moe),
                "num_experts_global": (
                    self.num_experts_global
                    if (is_moe and self.num_experts_global is not None)
                    else (int(g_shape[0]) if is_moe else 0)
                ),
                "ema_grad_norm": None,
                "ema_norm_step": None,
                "ema_world_size": int(self.world_size),
                "ema_shard_degree": int(_param_shard_degree(p)),
                "step_is_tensor": False,
                "philox_rounds": philox_rounds,
                "m_codebook": m_codebook,
                "subclasses": {},
            }
            st = state_map.get(p) if (present_names is None or name in present_names) else None
            if isinstance(st, dict) and st:
                entry: dict[str, Any] = {}
                for k, v in st.items():
                    if k == "ema_grad_norm":
                        p_meta["ema_grad_norm"] = float(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "ema_norm_step":
                        p_meta["ema_norm_step"] = int(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "ema_world_size":
                        p_meta["ema_world_size"] = int(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "step":
                        step_val = int(unwrap_local(v).item() if isinstance(v, torch.Tensor) else v)
                        p_meta["step_is_tensor"] = isinstance(v, torch.Tensor)
                        entry["step"] = torch.tensor([step_val], dtype=torch.int64, device="cpu")
                        continue
                    loc = unwrap_local(v)
                    if isinstance(loc, ZipSRState4Bit):
                        ref_t = v if is_dtensor(v) else p
                        loc_shape = tuple(int(d) for d in loc._shape)
                        c_loc_sh, s_loc_sh, c_glob_sh, s_glob_sh, flat_pls = _subclass_flat_spec(
                            ref_t, loc_shape, g_shape, loc.block_size
                        )
                        c_dst = (
                            loc.codes.detach().to(device="cpu").contiguous().view(c_loc_sh).clone()
                        )
                        s_dst = (
                            loc.scale.detach().to(device="cpu").contiguous().view(s_loc_sh).clone()
                        )
                        entry[f"{k}__codes"] = _wrap_cpu_mirror_dtensor(
                            c_dst, ref_t, global_shape=c_glob_sh, placements=flat_pls
                        )
                        entry[f"{k}__scale"] = _wrap_cpu_mirror_dtensor(
                            s_dst, ref_t, global_shape=s_glob_sh, placements=flat_pls
                        )
                        p_meta["subclasses"][k] = {
                            "kind": str(loc.kind),
                            "block_size": int(loc.block_size),
                            "param_shape": g_shape,
                            "dtype": str(loc.dtype).replace("torch.", ""),
                            "is_moe_grouped": bool(is_moe),
                            "num_experts_global": p_meta["num_experts_global"],
                            "ema_world_size": int(self.world_size),
                            "philox_rounds": philox_rounds,
                        }
                    elif isinstance(loc, torch.Tensor):
                        t_dst = loc.detach().to(device="cpu").clone()
                        ref_t = v if is_dtensor(v) else p
                        if k in ("expert_steps", "expert_log_decay_acc") and is_dtensor(p):
                            from torch.distributed.tensor import Shard

                            e_glob = int(p_meta["num_experts_global"] or loc.shape[0])
                            t_pls = (
                                tuple(getattr(v, "placements", ()))
                                if is_dtensor(v)
                                else (Shard(0),)
                            )
                            entry[k] = _wrap_cpu_mirror_dtensor(
                                t_dst, ref_t, global_shape=(e_glob,), placements=t_pls
                            )
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale", "kahan_i8")
                            and is_moe
                            and is_dtensor(p)
                        ):
                            e_glob = int(p_meta["num_experts_global"] or g_shape[0])
                            g_st_sh = (e_glob,) + tuple(int(d) for d in loc.shape[1:])
                            entry[k] = _wrap_cpu_mirror_dtensor(t_dst, ref_t, global_shape=g_st_sh)
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale")
                            and not is_moe
                            and is_dtensor(p)
                        ):
                            blk_sz = int(getattr(self.optimizer, "block_size", 128))
                            c_ls, s_ls, c_gs, s_gs, flat_pls = _subclass_flat_spec(
                                ref_t, tuple(int(d) for d in pl.shape), g_shape, blk_sz
                            )
                            tgt_ls, tgt_gs = (c_ls, c_gs) if k in ("m_q", "v_q") else (s_ls, s_gs)
                            entry[k] = _wrap_cpu_mirror_dtensor(
                                t_dst.view(tgt_ls), ref_t, global_shape=tgt_gs, placements=flat_pls
                            )
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale")
                            and not is_moe
                            and not is_dtensor(p)
                            and pl.ndim >= 2
                            and int(pl.shape[-1]) % int(getattr(self.optimizer, "block_size", 128))
                            == 0
                        ):
                            blk_sz = int(getattr(self.optimizer, "block_size", 128))
                            tgt_ls = pl.shape[:-1] + (
                                int(pl.shape[-1]) // 2
                                if k in ("m_q", "v_q")
                                else int(pl.shape[-1]) // blk_sz,
                            )
                            entry[k] = t_dst.view(tgt_ls)
                        elif (
                            is_dtensor(ref_t)
                            and tuple(ref_t.shape) == tuple(g_shape)
                            and loc.ndim == len(g_shape)
                        ):
                            entry[k] = _wrap_cpu_mirror_dtensor(t_dst, ref_t, global_shape=g_shape)
                        else:
                            entry[k] = t_dst
                opt_out[name] = entry
            meta_out[name] = p_meta

        ema_out = (
            self.ema.as_dcp_stateful().state_dict()
            if (self.ema is not None and hasattr(self.ema, "as_dcp_stateful"))
            else {}
        )
        return {
            "params": params_out,
            "opt_state": opt_out,
            "meta": meta_out,
            "ema": ema_out,
            "world_size": int(self.world_size),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Reconstruct live weights, `ZipSRState4Bit` subclasses, MoE states, and EMA from DCP."""
        saved_ws = int(state_dict.get("world_size", self.world_size))
        params_in = state_dict.get("params", {})
        opt_in = state_dict.get("opt_state", {})
        meta_in = state_dict.get("meta", {})
        base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
        state_map = _resolve_opt_state_map(self.optimizer)
        idx_cache = getattr(base_opt, "_param_index_cache", {})
        hw_map = getattr(self.optimizer, "host_weights", None)
        live_cb = str(getattr(base_opt, "m_codebook", "nf4"))
        for _nm, _pm in meta_in.items():
            if not isinstance(_pm, dict):
                continue
            _saved_cb = str(_pm.get("m_codebook", "nf4"))
            if _saved_cb != live_cb:
                raise ValueError(
                    f"AsyncDCP m_codebook mismatch on {_nm!r}: checkpoint={_saved_cb!r} vs optimizer={live_cb!r}"
                )
            for _sk, _sm in (_pm.get("subclasses") or {}).items():
                if _sk == "m_q" and isinstance(_sm, dict):
                    _skind = str(_sm.get("kind", "nf4"))
                    if _skind != live_cb:
                        raise ValueError(
                            f"AsyncDCP subclass kind mismatch on {_nm!r}[{_sk}]: checkpoint={_skind!r} vs optimizer={live_cb!r}"
                        )
        lru_cleared = False

        with torch.no_grad():
            for name, p in self._param_names:
                pl_live = unwrap_local(p)
                if name in params_in:
                    src_p = unwrap_local(params_in[name])
                    if pl_live.numel() == 0 and isinstance(hw_map, dict) and p in hw_map:
                        hw_dst = unwrap_local(hw_map[p])
                        hw_dst.copy_(src_p.to(device=hw_dst.device, dtype=hw_dst.dtype))
                        if not lru_cleared:
                            for opt_obj in (self.optimizer, base_opt):
                                lru = (
                                    getattr(opt_obj, "_lru_cache", None)
                                    if opt_obj is not None
                                    else None
                                )
                                if lru is not None and hasattr(lru, "clear"):
                                    lru.clear()
                            lru_cleared = True
                    else:
                        pl_live.copy_(src_p.to(device=pl_live.device, dtype=pl_live.dtype))
                        if not lru_cleared:
                            for opt_obj in (self.optimizer, base_opt):
                                lru = (
                                    getattr(opt_obj, "_lru_cache", None)
                                    if opt_obj is not None
                                    else None
                                )
                                if lru is not None and hasattr(lru, "clear"):
                                    lru.clear()
                            lru_cleared = True

                entry = opt_in.get(name)
                if not isinstance(entry, dict):
                    continue
                p_meta = meta_in.get(name, {})
                sub_meta = p_meta.get("subclasses", {})
                st = state_map.setdefault(p, {})
                is_host_offload = isinstance(getattr(self.optimizer, "host_state", None), dict)
                use_pin_load = is_host_offload and bool(
                    getattr(self.optimizer, "use_pin_memory", False)
                )
                dst_dev = torch.device("cpu") if is_host_offload else pl_live.device
                pin_tgt_dev = pl_live.device if pl_live.device.type != "cpu" else None
                info = idx_cache.get(id(p))
                live_group = info[0] if info is not None else {}
                want_cap = bool(
                    live_group.get("capturable", getattr(base_opt, "capturable", False))
                    or isinstance(st.get("step"), torch.Tensor)
                )
                if "step" in entry:
                    raw_s = unwrap_local(entry["step"])
                    s_int = int(raw_s.item() if isinstance(raw_s, torch.Tensor) else raw_s)
                    if want_cap:
                        st_t = torch.tensor(float(s_int), dtype=torch.float32, device=dst_dev)
                        st["step"] = (
                            safe_pin_memory(st_t, device=pin_tgt_dev, enabled=True)
                            if use_pin_load
                            else st_t
                        )
                    else:
                        st["step"] = s_int
                    for opt_obj in (self.optimizer, base_opt):
                        hm = (
                            getattr(opt_obj, "_param_step_host", None)
                            if opt_obj is not None
                            else None
                        )
                        if isinstance(hm, dict):
                            hm[id(p)] = s_int

                loc_ref, _from_hw = _read_logical_param_tensor(p, self.optimizer)
                loc_shape = tuple(int(d) for d in loc_ref.shape)
                for sub_k, sm in sub_meta.items():
                    c_key = f"{sub_k}__codes"
                    s_key = f"{sub_k}__scale"
                    if c_key not in entry or s_key not in entry:
                        continue
                    codes_loc = unwrap_local(entry[c_key]).detach().contiguous().reshape(-1)
                    scale_loc = unwrap_local(entry[s_key]).detach().contiguous().reshape(-1)
                    codes_dev = codes_loc.to(device=dst_dev, dtype=torch.uint8).clone()
                    scale_dev = scale_loc.to(device=dst_dev, dtype=torch.float32).clone()
                    if use_pin_load:
                        codes_dev = safe_pin_memory(codes_dev, device=pin_tgt_dev, enabled=True)
                        scale_dev = safe_pin_memory(scale_dev, device=pin_tgt_dev, enabled=True)
                    dt_str = str(sm.get("dtype", "float32"))
                    app_dt = getattr(torch, dt_str, torch.float32)
                    sub_obj = ZipSRState4Bit(
                        codes_dev,
                        scale_dev,
                        kind=str(sm["kind"]),
                        shape=loc_shape,
                        block_size=int(sm["block_size"]),
                        dtype=app_dt,
                    )
                    st[sub_k] = (
                        wrap_local_state_for_dtensor(sub_obj, p) if is_dtensor(p) else sub_obj
                    )

                skip_keys = {
                    "step",
                    "step_is_tensor",
                    "ema_grad_norm",
                    "ema_norm_step",
                    "ema_world_size",
                }
                for sub_k in sub_meta:
                    skip_keys.add(f"{sub_k}__codes")
                    skip_keys.add(f"{sub_k}__scale")
                for k, v in entry.items():
                    if k in skip_keys:
                        continue
                    src_t = unwrap_local(v)
                    dst_existing = st.get(k)
                    if isinstance(dst_existing, torch.Tensor):
                        dst_loc = unwrap_local(dst_existing)
                        src_fit = (
                            src_t.reshape(dst_loc.shape)
                            if src_t.shape != dst_loc.shape and src_t.numel() == dst_loc.numel()
                            else src_t
                        )
                        if is_host_offload and dst_loc.device.type != "cpu":
                            cpu_t = src_fit.detach().to(device="cpu", dtype=dst_loc.dtype).clone()
                            st[k] = (
                                safe_pin_memory(cpu_t, device=pin_tgt_dev, enabled=True)
                                if use_pin_load
                                else cpu_t
                            )
                        else:
                            dst_loc.copy_(src_fit.to(device=dst_loc.device, dtype=dst_loc.dtype))
                    else:
                        new_t = src_t.detach().to(device=dst_dev).clone()
                        st[k] = (
                            safe_pin_memory(new_t, device=pin_tgt_dev, enabled=True)
                            if use_pin_load
                            else new_t
                        )

                # RT030-01: restore ema_grad_norm from metadata (or legacy dict key) with per-param shard degree rescaling.
                has_ema_meta = p_meta.get("ema_grad_norm") is not None
                has_ema_entry = "ema_grad_norm" in entry
                if has_ema_meta or has_ema_entry:
                    raw_ema = (
                        float(p_meta["ema_grad_norm"])
                        if has_ema_meta
                        else float(
                            unwrap_local(entry["ema_grad_norm"]).item()
                            if isinstance(entry["ema_grad_norm"], torch.Tensor)
                            else entry["ema_grad_norm"]
                        )
                    )
                    cur_deg = _param_shard_degree(p)
                    default_saved_deg = saved_ws if cur_deg > 1 else 1
                    saved_deg = int(p_meta.get("ema_shard_degree", default_saved_deg))
                    if cur_deg == 1 and "ema_shard_degree" not in p_meta:
                        saved_deg = 1
                    scale_fac = (
                        math.sqrt(float(saved_deg) / float(cur_deg))
                        if (saved_deg > 0 and cur_deg > 0 and saved_deg != cur_deg)
                        else 1.0
                    )
                    st["ema_grad_norm"] = torch.tensor(
                        raw_ema * scale_fac, dtype=torch.float32, device=dst_dev
                    )
                    if p_meta.get("ema_norm_step") is not None:
                        st["ema_norm_step"] = int(p_meta["ema_norm_step"])
                    st["ema_world_size"] = int(self.world_size)

        # RT030-14: invalidate any registered FP8/MXFP8 epilogue caches after loading weights.
        fp8_reg = getattr(self.optimizer, "_fp8_epilogue_targets", None)
        if isinstance(fp8_reg, dict):
            for _tgt in fp8_reg.values():
                _tgt.invalidate()

        ema_in = state_dict.get("ema")
        if (
            self.ema is not None
            and isinstance(ema_in, dict)
            and ema_in
            and hasattr(self.ema, "as_dcp_stateful")
        ):
            self.ema.as_dcp_stateful().load_state_dict(ema_in)

    def async_save(
        self,
        checkpoint_id: str | Path,
        *,
        executor_mode: str = "thread",
        extra_state: dict[str, Any] | None = None,
        planner: Any | None = None,
        storage_writer: Any | None = None,
        process_group: Any | None = None,
    ) -> AsyncSaveHandle:
        """Snapshot to an immutable 4KB slab slot and write via DCP asynchronously."""
        if self._closed:
            raise RuntimeError("AsyncZipSRCheckpointAdapter is closed.")
        if executor_mode != "thread":
            raise ValueError(
                f"executor_mode={executor_mode!r} is disabled (use 'thread' to avoid pickling live GPU storages)."
            )
        ckpt_dir = str(checkpoint_id)
        snapshot, slot, telemetry = self.snapshot_to_slot()
        payload: dict[str, Any] = {"app": snapshot}
        if extra_state:
            payload["extra_state"] = extra_state

        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        telemetry["storage_backend"] = self.storage_backend
        owns_writer = False
        if storage_writer is not None:
            writer: Any = storage_writer
        elif self.storage_backend == "iouring_fdp":
            from .dcp_fdp_writer import ZipSRIOUringFDPStorageWriter

            writer = ZipSRIOUringFDPStorageWriter(ckpt_dir, **self._fdp_kwargs)
            owns_writer = True
            telemetry["fdp_stats"] = writer.stats
        else:
            writer = FileSystemWriter(
                ckpt_dir,
                single_file_per_rank=self.single_file_per_rank,
                thread_count=self.thread_count,
            )

        def _close_writer(_f: Any) -> None:
            try:
                writer.close()
            except Exception as close_exc:
                logger.warning("FDP writer close failed (save result preserved): %s", close_exc)

        ev_stages = list(slot.events)
        ev_stage = ev_stages[-1] if ev_stages else slot.event
        eff_pg = process_group if process_group is not None else self._ckpt_pg
        use_dcp_async = (
            hasattr(dcp, "async_save")
            and hasattr(dcp, "state_dict_saver")
            and hasattr(dcp.state_dict_saver, "AsyncCheckpointerType")
        )
        # On multi-rank gloo or older PyTorch versions where Background async_save lacks
        # pre-staged stager support, fall back explicitly to our thread-pool dcp.save worker
        # on the isolated checkpoint ProcessGroup (never dist.group.WORLD).
        backend = "dcp_async_save_thread"
        dist_ready = dist.is_available() and dist.is_initialized()
        in_dist = (eff_pg is not None or self.world_size > 1) and dist_ready
        if not in_dist:
            eff_pg = None
        if use_dcp_async and not dist_ready:
            try:
                stager = _PreStagedAsyncStager(
                    payload,
                    event=ev_stage,
                    events=ev_stages,
                    wait_executor=self._executor,
                )
                raw_fut = dcp.async_save(
                    payload,
                    checkpoint_id=ckpt_dir,
                    storage_writer=writer,
                    planner=planner,
                    process_group=eff_pg,
                    async_checkpointer_type=dcp.state_dict_saver.AsyncCheckpointerType.THREAD,
                    async_stager=stager,
                    no_dist=True,
                )
                fut: Future[Any] = (
                    raw_fut.upload_completion if hasattr(raw_fut, "upload_completion") else raw_fut
                )
                if owns_writer:
                    fut.add_done_callback(_close_writer)
                slot.future = fut
                self._last_backend = backend
                telemetry["backend"] = backend
                logger.debug("async_save using backend=%s ckpt=%s", backend, ckpt_dir)
                return AsyncSaveHandle(fut, slot, backend=backend, telemetry=telemetry)
            except (TypeError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "dcp.async_save unavailable (%s); falling back to thread_pool_dcp_save_fallback",
                    exc,
                )

        backend = "thread_pool_dcp_save_fallback"
        self._last_backend = backend
        telemetry["backend"] = backend

        def _bg_save() -> Any:
            try:
                for ev in ev_stages:
                    ev.synchronize()
                return dcp.save(
                    payload,
                    checkpoint_id=ckpt_dir,
                    storage_writer=writer,
                    planner=planner,
                    process_group=eff_pg,
                    no_dist=not in_dist,
                )
            finally:
                if owns_writer:
                    try:
                        writer.close()
                    except Exception as close_exc:
                        logger.warning(
                            "FDP writer close failed in _bg_save (save result preserved): %s",
                            close_exc,
                        )

        assert self._executor is not None
        try:
            fut_bg = self._executor.submit(_bg_save)
        except BaseException:
            if owns_writer:
                writer.close()
            raise
        if owns_writer:
            fut_bg.add_done_callback(_close_writer)
        slot.future = fut_bg
        logger.debug("async_save using backend=%s ckpt=%s", backend, ckpt_dir)
        return AsyncSaveHandle(fut_bg, slot, backend=backend, telemetry=telemetry)

    def load(
        self,
        checkpoint_id: str | Path,
        *,
        storage_reader: Any | None = None,
        no_dist: bool = False,
        process_group: Any | None = None,
    ) -> None:
        """Load checkpoint via `dcp.load` into `self` with lossless `N -> N-k` resharding."""
        if self._closed:
            raise RuntimeError("AsyncZipSRCheckpointAdapter is closed.")
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        owns_reader = False
        if storage_reader is not None:
            reader: Any = storage_reader
        elif self.storage_backend == "iouring_fdp":
            from .dcp_fdp_writer import ZipSRIOUringFDPStorageReader

            reader_kw = {k: v for k, v in self._fdp_kwargs.items() if k in _READER_FDP_KEYS}
            reader = ZipSRIOUringFDPStorageReader(str(checkpoint_id), **reader_kw)
            owns_reader = True
        else:
            reader = FileSystemReader(str(checkpoint_id))
        eff_no_dist = bool(
            no_dist
            or not (dist.is_available() and dist.is_initialized())
            or (process_group is None and self._ckpt_pg is None and self.world_size <= 1)
        )
        eff_pg = (
            None if eff_no_dist else (process_group if process_group is not None else self._ckpt_pg)
        )
        try:
            present_opt: set[str] | None = None
            fp32_opt: set[str] = set()
            packed_opt: set[str] = set()
            try:
                ckpt_meta = reader.read_metadata()
                prefix = "app.opt_state."
                sd_meta = getattr(ckpt_meta, "state_dict_metadata", {})
                present_opt = set()
                fields_by_param: dict[str, set[str]] = {}
                for key in sd_meta.keys():
                    if isinstance(key, str) and key.startswith(prefix):
                        rem = key[len(prefix) :]
                        if "." in rem:
                            pname, fld = rem.rsplit(".", 1)
                            present_opt.add(pname)
                            fields_by_param.setdefault(pname, set()).add(fld)
                for pname, flds in fields_by_param.items():
                    if "exp_avg" in flds and "exp_avg__codes" not in flds:
                        fp32_opt.add(pname)
                    elif "m_q" in flds or "exp_avg__codes" in flds:
                        packed_opt.add(pname)
            except Exception:
                present_opt = None
                fp32_opt = set()
                packed_opt = set()
            self._load_present_opt_names = present_opt
            self._load_fp32_names = fp32_opt
            self._load_packed_names = packed_opt
            try:
                dcp.load(
                    {"app": self},
                    checkpoint_id=str(checkpoint_id),
                    storage_reader=reader,
                    process_group=eff_pg,
                    no_dist=eff_no_dist,
                )
            finally:
                self._load_present_opt_names = None
                self._load_fp32_names = set()
                self._load_packed_names = set()
        finally:
            if owns_reader:
                try:
                    reader.close()
                except Exception as close_exc:
                    logger.warning("FDP reader close failed (load result preserved): %s", close_exc)

    def wait_all(self) -> None:
        if self._pool is not None:
            self._pool.wait_all()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_err: BaseException | None = None
        try:
            if self._pool is not None:
                self._pool.close()
        except BaseException as exc:
            first_err = exc
        finally:
            try:
                self._clear_pre_step_hook()
                self._pending_fences.clear()
                self._d2h_streams.clear()
            finally:
                try:
                    if self._executor is not None:
                        self._executor.shutdown(wait=True)
                        self._executor = None
                finally:
                    if (
                        self._owns_ckpt_pg
                        and self._ckpt_pg is not None
                        and dist.is_available()
                        and dist.is_initialized()
                    ):
                        try:
                            dist.destroy_process_group(self._ckpt_pg)
                        except Exception:
                            pass
                    self._ckpt_pg = None
                    self._owns_ckpt_pg = False
        if first_err is not None:
            raise first_err

    def __enter__(self) -> AsyncZipSRCheckpointAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()


__all__ = [
    "AsyncSaveHandle",
    "AsyncZipSRCheckpointAdapter",
    "estimate_checkpoint_compression_vs_fp32",
]
