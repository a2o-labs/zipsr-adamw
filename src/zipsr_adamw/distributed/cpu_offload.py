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
"""Pinned host-RAM offload wrapper for `ZipSRAdamW` with 4096-byte aligned slab pooling.

Aligns with ROCm/CUDA/XPU-safe pinned host offload semantics:
  - 4-bit optimizer states (`m_q`/`m_scale`/`v_q`/`v_scale`, optional `kahan_i8`, or
    `exp_avg`/`exp_avg_sq` FP32 / `ZipSRState4Bit` subclass tensors) live persistently
    in host CPU RAM (`pin_memory=True` when an accelerator is active; plain CPU tensors on CPU),
    keeping CPU-mirror `DTensor` wrappers on FSDP2 parameters for `2->1`/`2->4` DCP resharding.
  - Subclasses `torch.optim.Optimizer` (delegating `param_groups`, `defaults`, and `state`
    without re-splitting parameters) so PyTorch `LRScheduler` and `get_optimizer_state_dict`
    work natively.
  - GPU execution uses a reusable 4096-byte aligned contiguous `_AlignedSlabPool` with bounded
    ring-buffered async double-buffering (`max(2, prefetch_depth)` slots), coalescing small
    tensor H2D/D2H transfers into single DMA bursts and supporting `prefetch_param()`,
    `flush_async()`, and `clear_staging_cache()`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

import torch

from .._device import (
    get_device_module,
    is_accelerator_tensor,
    safe_pin_memory,
    wrap_host_tensor_for_dtensor,
)
from .._dtensor import unwrap_local as _unwrap_local
from ..optim import ZipSRAdamW
from .state_subclass import ZipSRState4Bit

SLAB_ALIGNMENT_BYTES: int = 4096

_DTYPE_ITEMSIZE: dict[torch.dtype, int] = {
    torch.uint8: 1,
    torch.int8: 1,
    torch.bool: 1,
    torch.int16: 2,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}


def _dtype_size(dtype: torch.dtype) -> int:
    sz = _DTYPE_ITEMSIZE.get(dtype)
    if sz is not None:
        return sz
    return int(torch.empty((), dtype=dtype).element_size())


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return int(n)
    return ((int(n) + align - 1) // align) * align


class _AlignedSlabSlot:
    """One 4096-byte aligned contiguous `uint8` staging slab with bump-allocated typed views."""

    def __init__(
        self,
        cap_bytes: int,
        device: torch.device,
        *,
        pin_memory: bool = False,
        pin_target_device: torch.device | None = None,
    ) -> None:
        req = max(int(cap_bytes), SLAB_ALIGNMENT_BYTES)
        raw = torch.empty(req + SLAB_ALIGNMENT_BYTES, dtype=torch.uint8, device=device)
        if device.type == "cpu" and pin_memory:
            # Pin BEFORE computing alignment slice so data_ptr() reflects the pinned allocation.
            raw = safe_pin_memory(raw, device=pin_target_device, enabled=True)
        offset = (
            SLAB_ALIGNMENT_BYTES - (int(raw.data_ptr()) % SLAB_ALIGNMENT_BYTES)
        ) % SLAB_ALIGNMENT_BYTES
        self.raw: torch.Tensor = raw
        self.buf: torch.Tensor = raw[offset : offset + req]
        self.cap_bytes: int = req
        self.device: torch.device = device
        self.cursor: int = 0
        self.event: Any = None
        self.pending_callbacks: list[Callable[[], None]] = []

    @property
    def alloc_bytes(self) -> int:
        return int(self.raw.numel())

    @property
    def is_pinned(self) -> bool:
        return self.device.type == "cpu" and bool(self.raw.is_pinned())

    def reset(self) -> None:
        self.cursor = 0

    def wait_and_drain(self) -> None:
        if self.event is not None:
            ev = self.event
            self.event = None
            ev.synchronize()
        if self.pending_callbacks:
            cbs = self.pending_callbacks
            self.pending_callbacks = []
            for cb in cbs:
                cb()

    def view(
        self,
        dtype: torch.dtype,
        shape: tuple[int, ...] | torch.Size,
        *,
        align: int = 256,
    ) -> torch.Tensor:
        """Allocate a contiguous typed tensor view from the slab at an aligned byte offset."""
        sh = tuple(int(s) for s in shape)
        numel = math.prod(sh) if sh else 1
        elem_sz = _dtype_size(dtype)
        eff_align = max(int(align), elem_sz)
        off = _align_up(self.cursor, eff_align)
        nbytes = numel * elem_sz
        if off + nbytes > self.cap_bytes:
            raise BufferError(
                f"Aligned slab overflow: need {off + nbytes} B (off={off}, nbytes={nbytes}) "
                f"exceeds cap_bytes={self.cap_bytes}"
            )
        self.cursor = off + nbytes
        if nbytes == 0:
            return torch.empty(sh, dtype=dtype, device=self.device)
        return self.buf[off : off + nbytes].view(dtype).reshape(sh)

    alloc_view = view

    def used_slice(self) -> torch.Tensor:
        return self.buf[: self.cursor]


class _AlignedSlabPool:
    """Reusable ring-buffered pool of 4096-byte aligned host/device contiguous staging slabs."""

    def __init__(self, *, prefetch_depth: int = 2) -> None:
        self.n_slots: int = max(2, int(prefetch_depth))
        self._rings: dict[
            tuple[str, int], list[tuple[_AlignedSlabSlot, _AlignedSlabSlot | None]]
        ] = {}
        self._next_idx: dict[tuple[str, int], int] = {}

    @staticmethod
    def _dev_key(device: torch.device) -> tuple[str, int]:
        if device.type == "cpu":
            return ("cpu", -1)
        if device.index is not None:
            return (device.type, int(device.index))
        mod = get_device_module(device)
        return (device.type, int(mod.current_device()))

    @staticmethod
    def estimate_packed_bytes(
        specs: Iterable[tuple[torch.dtype, tuple[int, ...] | torch.Size]],
        *,
        align: int = 256,
    ) -> int:
        total = 0
        for dtype, shape in specs:
            sh = tuple(int(s) for s in shape)
            numel = math.prod(sh) if sh else 1
            elem_sz = _dtype_size(dtype)
            eff_align = max(int(align), elem_sz)
            total = _align_up(total, eff_align) + numel * elem_sz
        return _align_up(total, SLAB_ALIGNMENT_BYTES)

    def _ensure_ring(
        self,
        device: torch.device,
        min_bytes: int,
        *,
        need_device: bool,
        use_pin_memory: bool,
        pinned_slots: set[int] | None = None,
    ) -> tuple[tuple[str, int], list[tuple[_AlignedSlabSlot, _AlignedSlabSlot | None]]]:
        key = self._dev_key(device)
        ring = self._rings.get(key)
        req = _align_up(max(int(min_bytes), SLAB_ALIGNMENT_BYTES), SLAB_ALIGNMENT_BYTES)
        pin_target = device if device.type != "cpu" else None
        if ring is None:
            ring = []
            for _ in range(self.n_slots):
                h_slot = _AlignedSlabSlot(
                    req,
                    torch.device("cpu"),
                    pin_memory=use_pin_memory,
                    pin_target_device=pin_target,
                )
                d_slot = (
                    _AlignedSlabSlot(req, device)
                    if (need_device and device.type != "cpu")
                    else None
                )
                ring.append((h_slot, d_slot))
            self._rings[key] = ring
            self._next_idx[key] = 0
            return key, ring
        protected = pinned_slots or set()
        for idx, (h_slot, d_slot) in enumerate(ring):
            if idx in protected:
                # Never reallocate or orphan a slot currently held by an unconsumed prefetch!
                continue
            need_h = h_slot.cap_bytes < req
            need_d = (
                need_device and device.type != "cpu" and (d_slot is None or d_slot.cap_bytes < req)
            )
            if need_h or need_d:
                h_slot.wait_and_drain()
                if d_slot is not None:
                    d_slot.wait_and_drain()
                new_cap = max(req, h_slot.cap_bytes, d_slot.cap_bytes if d_slot is not None else 0)
                if need_h:
                    h_slot = _AlignedSlabSlot(
                        new_cap,
                        torch.device("cpu"),
                        pin_memory=use_pin_memory,
                        pin_target_device=pin_target,
                    )
                if need_d:
                    d_slot = _AlignedSlabSlot(new_cap, device)
                ring[idx] = (h_slot, d_slot)
        return key, ring

    def acquire_slot(
        self,
        device: torch.device,
        min_bytes: int,
        *,
        slot_idx: int | None = None,
        need_device: bool = True,
        use_pin_memory: bool = True,
        pinned_slots: set[int] | None = None,
    ) -> tuple[int, _AlignedSlabSlot, _AlignedSlabSlot | None]:
        protected = pinned_slots or set()
        key, ring = self._ensure_ring(
            device,
            min_bytes,
            need_device=need_device,
            use_pin_memory=use_pin_memory,
            pinned_slots=protected,
        )
        n_ring = len(ring)
        chosen: int | None = None
        if slot_idx is None:
            start = self._next_idx[key] % n_ring
            for off in range(n_ring):
                cand = (start + off) % n_ring
                if cand not in protected:
                    chosen = cand
                    self._next_idx[key] = (cand + 1) % n_ring
                    break
        else:
            cand0 = int(slot_idx) % n_ring
            if cand0 not in protected:
                chosen = cand0
            else:
                for off in range(1, n_ring):
                    cand = (cand0 + off) % n_ring
                    if cand not in protected:
                        chosen = cand
                        break
        if chosen is None:
            # Every existing slot is pinned by an in-flight prefetch -> grow ring with a fresh slot.
            req = _align_up(max(int(min_bytes), SLAB_ALIGNMENT_BYTES), SLAB_ALIGNMENT_BYTES)
            pin_target = device if device.type != "cpu" else None
            h_new = _AlignedSlabSlot(
                req, torch.device("cpu"), pin_memory=use_pin_memory, pin_target_device=pin_target
            )
            d_new = (
                _AlignedSlabSlot(req, device) if (need_device and device.type != "cpu") else None
            )
            chosen = len(ring)
            ring.append((h_new, d_new))
            self._next_idx[key] = (chosen + 1) % len(ring)
        idx = chosen
        h_slot, d_slot = ring[idx]
        # Wait only when reusing this ring slot (no global per-parameter sync).
        h_slot.wait_and_drain()
        if d_slot is not None:
            d_slot.wait_and_drain()
        h_slot.reset()
        if d_slot is not None:
            d_slot.reset()
        return idx, h_slot, d_slot

    def get_slot(
        self, device: torch.device, slot_idx: int
    ) -> tuple[_AlignedSlabSlot, _AlignedSlabSlot | None] | None:
        key = self._dev_key(device)
        ring = self._rings.get(key)
        if ring is None:
            return None
        return ring[int(slot_idx) % len(ring)]

    def flush_async(self) -> None:
        for ring in self._rings.values():
            for h_slot, d_slot in ring:
                h_slot.wait_and_drain()
                if d_slot is not None:
                    d_slot.wait_and_drain()

    def host_bytes(self) -> int:
        return sum(h_slot.alloc_bytes for ring in self._rings.values() for h_slot, _d_slot in ring)

    def pinned_host_bytes(self) -> int:
        return sum(
            h_slot.alloc_bytes
            for ring in self._rings.values()
            for h_slot, _d_slot in ring
            if h_slot.is_pinned
        )

    def device_bytes(self) -> int:
        return sum(
            d_slot.alloc_bytes
            for ring in self._rings.values()
            for _h_slot, d_slot in ring
            if d_slot is not None
        )

    def clear(self) -> None:
        self.flush_async()
        self._rings.clear()
        self._next_idx.clear()


def _pin_if_possible(
    t: torch.Tensor,
    *,
    use_pin_memory: bool,
    target_device: torch.device | None = None,
) -> torch.Tensor:
    if t.device.type != "cpu":
        t = t.detach().to(device="cpu")
    return safe_pin_memory(t, device=target_device, enabled=use_pin_memory)


def _state_item_to_host(
    val: Any,
    *,
    use_pin_memory: bool,
    dst_existing: Any = None,
    target_device: torch.device | None = None,
    ref_param: torch.Tensor | None = None,
    global_shape: tuple[int, ...] | torch.Size | None = None,
) -> Any:
    if isinstance(val, ZipSRState4Bit):
        if isinstance(dst_existing, ZipSRState4Bit) and dst_existing._shape == val._shape:
            nb_c = is_accelerator_tensor(val.codes) and dst_existing.codes.is_pinned()
            nb_s = is_accelerator_tensor(val.scale) and dst_existing.scale.is_pinned()
            dst_existing.codes.copy_(val.codes.detach(), non_blocking=nb_c)
            dst_existing.scale.copy_(val.scale.detach(), non_blocking=nb_s)
            return dst_existing
        codes_cpu = _pin_if_possible(
            val.codes.detach().to(device="cpu").clone(),
            use_pin_memory=use_pin_memory,
            target_device=target_device,
        )
        scale_cpu = _pin_if_possible(
            val.scale.detach().to(device="cpu").clone(),
            use_pin_memory=use_pin_memory,
            target_device=target_device,
        )
        sub_cpu = ZipSRState4Bit(
            codes_cpu,
            scale_cpu,
            kind=val.kind,
            shape=val._shape,
            block_size=val.block_size,
            dtype=val.dtype,
        )
        if (
            ref_param is not None
            and hasattr(ref_param, "device_mesh")
            and hasattr(ref_param, "placements")
        ):
            return wrap_host_tensor_for_dtensor(sub_cpu, ref_param, global_shape=global_shape)
        return sub_cpu
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val)
        if isinstance(v_loc, ZipSRState4Bit):
            dst_loc = (
                _unwrap_local(dst_existing)
                if isinstance(dst_existing, torch.Tensor)
                else dst_existing
            )
            if isinstance(dst_loc, ZipSRState4Bit) and dst_loc._shape == v_loc._shape:
                nb_c = is_accelerator_tensor(v_loc.codes) and dst_loc.codes.is_pinned()
                nb_s = is_accelerator_tensor(v_loc.scale) and dst_loc.scale.is_pinned()
                dst_loc.codes.copy_(v_loc.codes.detach(), non_blocking=nb_c)
                dst_loc.scale.copy_(v_loc.scale.detach(), non_blocking=nb_s)
                return dst_existing
            return _state_item_to_host(
                v_loc,
                use_pin_memory=use_pin_memory,
                target_device=target_device,
                ref_param=ref_param,
                global_shape=global_shape,
            )
        if isinstance(dst_existing, torch.Tensor):
            dst_loc = _unwrap_local(dst_existing)
            if dst_loc.shape == v_loc.shape and dst_loc.dtype == v_loc.dtype:
                dst_loc.copy_(
                    v_loc.detach(),
                    non_blocking=is_accelerator_tensor(v_loc) and dst_loc.is_pinned(),
                )
                return dst_existing
        cpu_t = _pin_if_possible(
            v_loc.detach().to(device="cpu").clone(),
            use_pin_memory=use_pin_memory,
            target_device=target_device,
        )
        if (
            ref_param is not None
            and hasattr(ref_param, "device_mesh")
            and hasattr(ref_param, "placements")
        ):
            return wrap_host_tensor_for_dtensor(cpu_t, ref_param, global_shape=global_shape)
        return cpu_t
    return val


def _dtensor_global_shape_for_key(
    key: str,
    val: Any,
    ref_param: torch.Tensor | None,
    *,
    is_moe_st: bool = False,
) -> tuple[int, ...] | None:
    if ref_param is None or not (
        hasattr(ref_param, "device_mesh") and hasattr(ref_param, "placements")
    ):
        return None
    if key in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
        return None
    v_loc = _unwrap_local(val) if isinstance(val, torch.Tensor) else val
    if is_moe_st and key in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8"):
        if isinstance(v_loc, torch.Tensor):
            return (int(ref_param.shape[0]),) + tuple(int(s) for s in v_loc.shape[1:])
        return None
    if key in ("exp_avg", "exp_avg_sq", "kahan_i8"):
        return tuple(int(s) for s in ref_param.shape)
    return None


def _state_dict_to_host(
    st: dict[str, Any],
    *,
    use_pin_memory: bool,
    existing: dict[str, Any] | None = None,
    target_device: torch.device | None = None,
    ref_param: torch.Tensor | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_moe_st = "expert_steps" in st
    for k, v in st.items():
        if k == "step":
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().to(device="cpu").clone()
            else:
                out[k] = int(v)
            continue
        if k in ("ema_grad_norm", "ema_norm_step"):
            if isinstance(v, torch.Tensor):
                out[k] = _unwrap_local(v).detach().to(device="cpu").clone()
            else:
                out[k] = v
            continue
        prev = existing.get(k) if existing is not None else None
        g_shape = _dtensor_global_shape_for_key(k, v, ref_param, is_moe_st=is_moe_st)
        wrap_ref = ref_param if g_shape is not None else None
        out[k] = _state_item_to_host(
            v,
            use_pin_memory=use_pin_memory,
            dst_existing=prev,
            target_device=target_device,
            ref_param=wrap_ref,
            global_shape=g_shape,
        )
    return out


def _state_dict_to_device(
    host_st: dict[str, Any],
    device: torch.device,
    *,
    capturable: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in host_st.items():
        if k == "step":
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True).reshape(())
            elif capturable:
                out[k] = torch.tensor(float(v), dtype=torch.float32, device=device)
            else:
                out[k] = int(v)
            continue
        v_loc = _unwrap_local(v) if isinstance(v, torch.Tensor) else v
        if isinstance(v_loc, ZipSRState4Bit):
            out[k] = ZipSRState4Bit(
                v_loc.codes.to(device=device, non_blocking=True),
                v_loc.scale.to(device=device, non_blocking=True),
                kind=v_loc.kind,
                shape=v_loc._shape,
                block_size=v_loc.block_size,
                dtype=v_loc.dtype,
            )
            continue
        if isinstance(v_loc, torch.Tensor):
            out[k] = v_loc.to(device=device, non_blocking=True)
            continue
        out[k] = v
    return out


def _tensor_bytes_and_pinned(val: Any) -> tuple[int, int]:
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val)
        if isinstance(v_loc, ZipSRState4Bit):
            n_bytes = (
                v_loc.codes.numel() * v_loc.codes.element_size()
                + v_loc.scale.numel() * v_loc.scale.element_size()
            )
            pinned = n_bytes if (v_loc.codes.is_pinned() and v_loc.scale.is_pinned()) else 0
            return n_bytes, pinned
        n_bytes = v_loc.numel() * v_loc.element_size()
        pinned = n_bytes if (v_loc.device.type == "cpu" and v_loc.is_pinned()) else 0
        return n_bytes, pinned
    return 0, 0


class CPUOffloadZipSR(torch.optim.Optimizer):
    """Host-offloaded `ZipSRAdamW` keeping 4-bit optimizer states in (pinned) CPU RAM.

    - Subclasses `torch.optim.Optimizer` without re-splitting parameters so PyTorch
      `LRScheduler` and `get_optimizer_state_dict` work natively.
    - On CUDA/ROCm/XPU: uses a 4096-byte aligned contiguous `_AlignedSlabPool` with bounded
      ring-buffered async double-buffering for overlapped H2D prefetch, compute, and D2H writeback.
    - On CPU: runs synchronous zero-copy passthrough directly on `self.host_state`.
    """

    def __init__(
        self,
        params_or_optimizer: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | ZipSRAdamW,
        *,
        pin_memory: bool = True,
        double_buffer: bool = True,
        prefetch_depth: int = 2,
        **optimizer_kwargs: Any,
    ) -> None:
        if isinstance(params_or_optimizer, ZipSRAdamW):
            self.base_optimizer = params_or_optimizer
        else:
            self.base_optimizer = ZipSRAdamW(params_or_optimizer, **optimizer_kwargs)

        # Initialize Optimizer hook registries directly without re-running add_param_group().
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._zero_grad_profile_name = f"Optimizer.zero_grad#{self.__class__.__name__}.zero_grad"
        self._step_supports_amp_scaling = False
        if hasattr(self, "_patch_step_function"):
            self._patch_step_function()

        self.use_pin_memory = bool(pin_memory)
        self.double_buffer = bool(double_buffer)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.host_state: dict[torch.Tensor, dict[str, Any]] = {}
        self._copy_streams: dict[tuple[str, int], list[Any]] = {}
        self._slab_pool = _AlignedSlabPool(prefetch_depth=max(2, self.prefetch_depth))
        self._prefetched_params: dict[
            int, tuple[torch.device, int, dict[str, Any], dict[str, Any], Any]
        ] = {}

        # Offload any pre-existing state on the wrapped optimizer immediately.
        if self.base_optimizer.state:
            for p, st in list(self.base_optimizer.state.items()):
                p_dev = _unwrap_local(p).device
                self.host_state[p] = _state_dict_to_host(
                    st,
                    use_pin_memory=self.use_pin_memory,
                    target_device=p_dev if p_dev.type != "cpu" else None,
                    ref_param=p,
                )
            self.base_optimizer.state.clear()
            self.base_optimizer._mt_cache.clear()

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value: list[dict[str, Any]]) -> None:
        self.base_optimizer.param_groups = value

    @property
    def defaults(self) -> dict[str, Any]:
        return self.base_optimizer.defaults

    @defaults.setter
    def defaults(self, value: dict[str, Any]) -> None:
        self.base_optimizer.defaults = value

    @property
    def state(self) -> dict[torch.Tensor, dict[str, Any]]:  # type: ignore[override]
        return self.host_state

    @state.setter
    def state(self, value: dict[torch.Tensor, dict[str, Any]]) -> None:
        self.host_state = value

    @property
    def _transient_grad_overrides(self) -> dict[int, torch.Tensor]:
        return self.base_optimizer._transient_grad_overrides

    def _get_copy_streams(self, device: torch.device) -> list[Any]:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        streams = self._copy_streams.get(key)
        n_streams = max(2, self.prefetch_depth)
        if streams is None:
            streams = [mod.Stream(device=device) for _ in range(n_streams)]
            self._copy_streams[key] = streams
        return streams

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self.base_optimizer.add_param_group(param_group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def flush_async(self) -> None:
        """Wait for all in-flight ring-buffered H2D/D2H slab events and apply pending callbacks."""
        self._slab_pool.flush_async()
        self._prefetched_params.clear()

    def clear_staging_cache(self) -> None:
        """Drain async transfers and release all pooled host/device staging slabs."""
        self.flush_async()
        self._slab_pool.clear()

    def _ensure_host_state(
        self, p: torch.Tensor, group: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Ensure host state exists for `p`; preserves CPU-mirror `DTensor` wrapping."""
        host_st = self.host_state.get(p)
        if host_st is not None and (
            "step" in host_st
            or "exp_avg" in host_st
            or "m_q" in host_st
            or "expert_steps" in host_st
        ):
            return host_st, False
        p_local = _unwrap_local(p)
        use_fp32 = self.base_optimizer._should_use_fp32_state(p, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        # Materialize directly on CPU host RAM (never allocating persistent GPU state).
        p_cpu_view = (
            p_local if p_local.device.type == "cpu" else torch.empty_like(p_local, device="cpu")
        )
        raw_st = self.base_optimizer._init_param_state(
            p_cpu_view, group, use_fp32_state=use_fp32, capturable=capturable
        )
        new_host = _state_dict_to_host(
            raw_st,
            use_pin_memory=self.use_pin_memory,
            target_device=p_local.device if p_local.device.type != "cpu" else None,
            ref_param=p,
        )
        if host_st is not None:
            for ek, ev in host_st.items():
                if ek not in new_host:
                    new_host[ek] = (
                        _unwrap_local(ev).detach().to(device="cpu").clone()
                        if isinstance(ev, torch.Tensor)
                        else ev
                    )
        self.host_state[p] = new_host
        return new_host, True

    @staticmethod
    def _group_lr_is_zero(group: dict[str, Any]) -> bool:
        lr = group["lr"]
        return float(lr.item() if isinstance(lr, torch.Tensor) else lr) == 0.0

    def _pack_tensor_state_to_slab(
        self,
        host_st: dict[str, Any],
        device: torch.device,
        *,
        slot_idx: int | None = None,
        capturable: bool,
    ) -> (
        tuple[
            int,
            _AlignedSlabSlot,
            _AlignedSlabSlot,
            dict[str, Any],
            list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]],
        ]
        | None
    ):
        """Pack plain tensor state entries into one 4KB-aligned contiguous slab slot."""
        keys_and_tensors: list[tuple[str, torch.Tensor]] = []
        for k, v in host_st.items():
            if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                continue
            if not isinstance(v, torch.Tensor):
                continue
            v_loc = _unwrap_local(v)
            if isinstance(v_loc, ZipSRState4Bit):
                return None
            keys_and_tensors.append((k, v_loc))
        if not keys_and_tensors:
            return None
        need_bytes = self._slab_pool.estimate_packed_bytes(
            [(t.dtype, t.shape) for _k, t in keys_and_tensors]
        )
        dev_key = self._slab_pool._dev_key(device)
        pinned_slots = {
            int(pf[1])
            for pf in self._prefetched_params.values()
            if self._slab_pool._dev_key(pf[0]) == dev_key
        }
        s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
            device,
            need_bytes,
            slot_idx=slot_idx,
            need_device=True,
            use_pin_memory=self.use_pin_memory,
            pinned_slots=pinned_slots,
        )
        assert d_slot is not None
        dev_st: dict[str, Any] = {}
        transfers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for k, t_host in keys_and_tensors:
            h_view = h_slot.view(t_host.dtype, t_host.shape)
            h_view.copy_(t_host)
            d_view = d_slot.view(t_host.dtype, t_host.shape)
            dev_st[k] = d_view
            transfers.append((k, t_host, h_view, d_view))
        for k, v in host_st.items():
            if k == "step":
                if isinstance(v, torch.Tensor):
                    dev_st[k] = v.to(device=device, dtype=torch.float32, non_blocking=True).reshape(
                        ()
                    )
                elif capturable:
                    dev_st[k] = torch.tensor(float(v), dtype=torch.float32, device=device)
                else:
                    dev_st[k] = int(v)
            elif k not in dev_st:
                dev_st[k] = v
        return s_idx, h_slot, d_slot, dev_st, transfers

    def prefetch_param(self, param: torch.Tensor) -> bool:
        """Enqueue async H2D prefetch for `param` onto the ring transfer stream."""
        p_loc = _unwrap_local(param)
        if not is_accelerator_tensor(p_loc):
            return False
        pid = id(param)
        if pid in self._prefetched_params:
            return True
        info = self.base_optimizer._param_index_cache.get(pid)
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(pid)
        if info is None:
            return False
        group, _li, _gi = info
        host_st, newly_init = self._ensure_host_state(param, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        if newly_init and not capturable and self._group_lr_is_zero(group):
            return False
        dev = p_loc.device
        mod = get_device_module(dev)
        streams = self._get_copy_streams(dev)
        packed = self._pack_tensor_state_to_slab(host_st, dev, capturable=capturable)
        if packed is None:
            return False
        s_idx, h_slot, d_slot, dev_st, transfers = packed
        st_stream = streams[s_idx % len(streams)]
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_h2d = mod.Event()
            ev_h2d.record(st_stream)
        self._prefetched_params[pid] = (dev, s_idx, host_st, dev_st, (ev_h2d, transfers))
        return True

    def _step_param_cpu(
        self,
        p: torch.Tensor,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        host_st, newly_init = self._ensure_host_state(p, group)
        if newly_init and not capturable and self._group_lr_is_zero(group):
            return
        self.base_optimizer.state[p] = host_st
        try:
            self.base_optimizer._step_one_param(
                p, group, local_idx, global_idx, grad_override=grad_override, lr_scale=lr_scale
            )
            self.host_state[p] = self.base_optimizer.state[p]
        finally:
            self.base_optimizer.state.pop(p, None)

    def _step_params_device(
        self,
        work_items: list[
            tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        ],
    ) -> None:
        if not work_items:
            return
        by_device: dict[
            tuple[str, int | None],
            list[
                tuple[
                    dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None
                ]
            ],
        ] = {}
        for item in work_items:
            d = _unwrap_local(item[3]).device
            by_device.setdefault((d.type, d.index), []).append(item)
        if len(by_device) > 1:
            for dev_bucket in by_device.values():
                self._step_params_device(dev_bucket)
            return

        first_dev = _unwrap_local(work_items[0][3]).device
        mod = get_device_module(first_dev)
        streams = self._get_copy_streams(first_dev)
        cur_stream = mod.current_stream(first_dev)

        for slot_i, (group, local_idx, global_idx, p, g_ovr, lr_sc) in enumerate(work_items):
            p_dev = _unwrap_local(p).device
            capturable = bool(group.get("capturable", self.base_optimizer.capturable))
            prefetched = self._prefetched_params.pop(id(p), None)
            if prefetched is not None:
                _pf_dev, s_idx, host_st, dev_st, (ev_h2d, transfers) = prefetched
                st_stream = streams[s_idx % len(streams)]
                pair = self._slab_pool.get_slot(p_dev, s_idx)
                assert pair is not None
                h_slot, d_slot = pair
                assert d_slot is not None
                cur_stream.wait_event(ev_h2d)
            else:
                host_st, newly_init = self._ensure_host_state(p, group)
                if newly_init and not capturable and self._group_lr_is_zero(group):
                    continue
                packed = self._pack_tensor_state_to_slab(
                    host_st,
                    p_dev,
                    slot_idx=slot_i if self.double_buffer else 0,
                    capturable=capturable,
                )
                if packed is None:
                    # Subclass ZipSRState4Bit fallback (keeps existing DTensor/subclass semantics).
                    s0 = streams[0]
                    with mod.stream(s0):
                        dev_st = _state_dict_to_device(host_st, p_dev, capturable=capturable)
                        ev_h2d = mod.Event()
                        ev_h2d.record(s0)
                    cur_stream.wait_event(ev_h2d)
                    self.base_optimizer.state[p] = dev_st
                    try:
                        self.base_optimizer._step_one_param(
                            p, group, local_idx, global_idx, grad_override=g_ovr, lr_scale=lr_sc
                        )
                        ev_cmp = mod.Event()
                        ev_cmp.record(cur_stream)
                        s0.wait_event(ev_cmp)
                        with mod.stream(s0):
                            self.host_state[p] = _state_dict_to_host(
                                dev_st,
                                use_pin_memory=self.use_pin_memory,
                                existing=host_st,
                                target_device=p_dev,
                                ref_param=p,
                            )
                            ev_d2h = mod.Event()
                            ev_d2h.record(s0)
                        ev_d2h.synchronize()
                    finally:
                        self.base_optimizer.state.pop(p, None)
                        self.base_optimizer._mt_cache.clear()
                    continue

                s_idx, h_slot, d_slot, dev_st, transfers = packed
                st_stream = streams[s_idx % len(streams)]
                with mod.stream(st_stream):
                    d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
                    ev_h2d = mod.Event()
                    ev_h2d.record(st_stream)
                cur_stream.wait_event(ev_h2d)

            self.base_optimizer.state[p] = dev_st
            try:
                self.base_optimizer._step_one_param(
                    p, group, local_idx, global_idx, grad_override=g_ovr, lr_scale=lr_sc
                )
                step_val = dev_st.get("step")
                extra_keys = {
                    k: v
                    for k, v in dev_st.items()
                    if k not in ("step",) and k not in {tk for tk, _th, _hv, _dv in transfers}
                }
                ev_cmp = mod.Event()
                ev_cmp.record(cur_stream)
                st_stream.wait_event(ev_cmp)
                with mod.stream(st_stream):
                    h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
                    ev_d2h = mod.Event()
                    ev_d2h.record(st_stream)
                h_slot.event = ev_d2h
                d_slot.event = ev_d2h

                def _commit_wb(
                    _hst: dict[str, Any] = host_st,
                    _tr: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = transfers,
                    _sv: Any = step_val,
                    _ex: dict[str, Any] = extra_keys,
                    _p: torch.Tensor = p,
                    _pdev: torch.device = p_dev,
                ) -> None:
                    for _k, t_host, h_view, _dv in _tr:
                        t_host.copy_(h_view)
                    if _sv is not None:
                        _hst["step"] = (
                            _sv.detach().to(device="cpu").clone()
                            if isinstance(_sv, torch.Tensor)
                            else int(_sv)
                        )
                    for ek, ev in _ex.items():
                        _hst[ek] = (
                            _unwrap_local(ev).detach().to(device="cpu").clone()
                            if isinstance(ev, torch.Tensor)
                            else ev
                        )

                h_slot.pending_callbacks.append(_commit_wb)
            finally:
                self.base_optimizer.state.pop(p, None)
                self.base_optimizer._mt_cache.clear()

    _step_params_cuda = _step_params_device

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single parameter with ring-buffered slab transfer (`step_in_backward`)."""
        info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        g = (
            grad_override
            if grad_override is not None
            else self._transient_grad_overrides.get(id(param), param.grad)
        )
        if g is None:
            return
        with torch.no_grad():
            if is_accelerator_tensor(_unwrap_local(param)):
                self._step_params_device(
                    [(group, local_idx, global_idx, param, grad_override, lr_scale)]
                )
            else:
                self._step_param_cpu(
                    param,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=grad_override,
                    lr_scale=lr_scale,
                )

    def step(
        self,
        closure: Callable[[], Any] | None = None,
        *,
        lr_scale: torch.Tensor | float | None = 1.0,
    ) -> Any:
        """Run one optimizer step while keeping persistent states off-device in CPU RAM."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if lr_scale is None:
            scale_val = 1.0
            lr_sc_t: torch.Tensor | None = None
        elif isinstance(lr_scale, torch.Tensor):
            scale_val = float(lr_scale.item())
            lr_sc_t = lr_scale
        else:
            scale_val = float(lr_scale)
            lr_sc_t = None if scale_val == 1.0 else torch.tensor(scale_val, dtype=torch.float32)

        if scale_val == 0.0:
            return loss

        cpu_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
        dev_items: list[
            tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        ] = []
        with torch.no_grad():
            global_idx = 0
            for group in self.base_optimizer.param_groups:
                for local_idx, p in enumerate(group["params"]):
                    g = self._transient_grad_overrides.get(id(p), p.grad)
                    if g is not None:
                        if is_accelerator_tensor(_unwrap_local(p)):
                            dev_items.append((group, local_idx, global_idx, p, None, lr_sc_t))
                        else:
                            cpu_items.append((group, local_idx, global_idx, p))
                    global_idx += 1

            for group, local_idx, global_idx, p in cpu_items:
                self._step_param_cpu(p, group, local_idx, global_idx, lr_scale=lr_sc_t)
            if dev_items:
                self._step_params_device(dev_items)
                self.flush_async()
        return loss

    def state_dict(self) -> dict[str, Any]:
        """Serialize Schema v2 `state_dict` directly from host-resident state."""
        self.flush_async()
        saved_dev = self.base_optimizer.state
        self.base_optimizer.state = self.host_state  # type: ignore[assignment]
        try:
            return self.base_optimizer.state_dict()
        finally:
            self.base_optimizer.state = saved_dev

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
        allow_dcp_stripped: bool = True,
    ) -> None:
        """Load Schema v2 `state_dict` strictly into host CPU RAM (0 B transient GPU allocation)."""
        self.flush_async()
        self.base_optimizer.load_state_dict(
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=torch.device("cpu"),
        )
        new_host: dict[torch.Tensor, dict[str, Any]] = {}
        for p, st in self.base_optimizer.state.items():
            p_dev = _unwrap_local(p).device
            new_host[p] = _state_dict_to_host(
                st,
                use_pin_memory=self.use_pin_memory,
                target_device=p_dev if p_dev.type != "cpu" else None,
                ref_param=p,
            )
        self.host_state = new_host
        self.base_optimizer.state.clear()
        self.base_optimizer._mt_cache.clear()

    def report_device_vs_host_bytes(self) -> dict[str, int]:
        """Return exact byte accounting split between device memory and host CPU RAM."""
        param_dev = 0
        param_host = 0
        seen: set[int] = set()
        for group in self.base_optimizer.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                p_loc = _unwrap_local(p)
                nb = p_loc.numel() * p_loc.element_size()
                if p_loc.device.type == "cpu":
                    param_host += nb
                else:
                    param_dev += nb

        dev_slab_bytes = int(self._slab_pool.device_bytes())
        host_slab_bytes = int(self._slab_pool.host_bytes())
        pinned_slab_bytes = int(self._slab_pool.pinned_host_bytes())

        state_dev = dev_slab_bytes
        for st in self.base_optimizer.state.values():
            for k, v in st.items():
                if k == "step":
                    continue
                nb, _ = _tensor_bytes_and_pinned(v)
                state_dev += nb

        state_host = host_slab_bytes
        state_pinned = pinned_slab_bytes
        for st in self.host_state.values():
            for k, v in st.items():
                if k == "step":
                    if isinstance(v, torch.Tensor):
                        nb, pin = _tensor_bytes_and_pinned(v)
                        state_host += nb
                        state_pinned += pin
                    continue
                nb, pin = _tensor_bytes_and_pinned(v)
                state_host += nb
                state_pinned += pin

        return {
            "param_device_bytes": int(param_dev),
            "param_host_bytes": int(param_host),
            "device_slab_bytes": int(dev_slab_bytes),
            "host_slab_bytes": int(host_slab_bytes),
            "state_device_bytes": int(state_dev),
            "state_host_bytes": int(state_host),
            "state_pinned_host_bytes": int(state_pinned),
            "device_total_bytes": int(param_dev + state_dev),
            "host_total_bytes": int(param_host + state_host),
            "total_bytes": int(param_dev + param_host + state_dev + state_host),
            "num_host_state_params": len(self.host_state),
        }

    @staticmethod
    def estimate_offload_bytes(
        n_params: int,
        *,
        weight_bpp: float = 2.0,
        state_bpp: float = 1.0625,
    ) -> dict[str, float]:
        """Analytical device vs host memory estimate for `n_params` (e.g., 7B class)."""
        wt_bytes = float(n_params) * float(weight_bpp)
        st_bytes = float(n_params) * float(state_bpp)
        gib = 1024.0**3
        return {
            "n_params": float(n_params),
            "weight_device_gib": wt_bytes / gib,
            "state_host_gib": st_bytes / gib,
            "state_device_gib": 0.0,
            "weight_device_gb": wt_bytes / 1e9,
            "state_host_gb": st_bytes / 1e9,
        }
