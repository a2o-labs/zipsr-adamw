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
"""Pinned host-RAM offload wrapper for `ZipSRAdamW` (v0.2 preview).

Aligns with ROCm/CUDA-safe pinned host offload semantics:
  - 4-bit optimizer states (`m_q`/`m_scale`/`v_q`/`v_scale`, optional `kahan_i8`, or
    `exp_avg`/`exp_avg_sq` FP32 / `ZipSRState4Bit` subclass tensors) live persistently
    in host CPU RAM (`pin_memory=True` when CUDA/ROCm is active; plain CPU tensors on CPU).
  - GPU execution uses double-buffered asynchronous H2D/D2H copy streams so transfer of
    parameter `i+1` overlaps with compute on parameter `i` while parameter `i-1` writes back.
  - Pure CPU execution uses zero-copy synchronous passthrough with zero staging overhead.
  - Exposes `step()`, `step_single_param()`, `zero_grad()`, `state_dict()`,
    `load_state_dict()`, and `report_device_vs_host_bytes()`, compatible with
    `step_in_backward=True` layer-by-layer stepping.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from .._device import (
    get_device_module,
    is_accelerator_tensor,
    safe_pin_memory,
)
from ..optim import ZipSRAdamW, _unwrap_local
from .state_subclass import ZipSRState4Bit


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
        return ZipSRState4Bit(
            codes_cpu,
            scale_cpu,
            kind=val.kind,
            shape=val._shape,
            block_size=val.block_size,
            dtype=val.dtype,
        )
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val)
        if isinstance(dst_existing, torch.Tensor) and dst_existing.shape == v_loc.shape and dst_existing.dtype == v_loc.dtype:
            dst_existing.copy_(v_loc.detach(), non_blocking=is_accelerator_tensor(v_loc) and dst_existing.is_pinned())
            return dst_existing
        return _pin_if_possible(
            v_loc.detach().to(device="cpu").clone(),
            use_pin_memory=use_pin_memory,
            target_device=target_device,
        )
    return val


def _state_dict_to_host(
    st: dict[str, Any],
    *,
    use_pin_memory: bool,
    existing: dict[str, Any] | None = None,
    target_device: torch.device | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in st.items():
        if k == "step":
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().to(device="cpu").clone()
            else:
                out[k] = int(v)
            continue
        prev = existing.get(k) if existing is not None else None
        out[k] = _state_item_to_host(
            v,
            use_pin_memory=use_pin_memory,
            dst_existing=prev,
            target_device=target_device,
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
        if isinstance(v, ZipSRState4Bit):
            out[k] = ZipSRState4Bit(
                v.codes.to(device=device, non_blocking=True),
                v.scale.to(device=device, non_blocking=True),
                kind=v.kind,
                shape=v._shape,
                block_size=v.block_size,
                dtype=v.dtype,
            )
            continue
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=True)
            continue
        out[k] = v
    return out


def _tensor_bytes_and_pinned(val: Any) -> tuple[int, int]:
    if isinstance(val, ZipSRState4Bit):
        n_bytes = (
            val.codes.numel() * val.codes.element_size()
            + val.scale.numel() * val.scale.element_size()
        )
        pinned = n_bytes if (val.codes.is_pinned() and val.scale.is_pinned()) else 0
        return n_bytes, pinned
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val)
        n_bytes = v_loc.numel() * v_loc.element_size()
        pinned = n_bytes if (v_loc.device.type == "cpu" and v_loc.is_pinned()) else 0
        return n_bytes, pinned
    return 0, 0


class CPUOffloadZipSR:
    """Host-offloaded `ZipSRAdamW` keeping 4-bit optimizer states in (pinned) CPU RAM.

    - On CUDA/ROCm: uses two copy streams (`double buffering`) for overlapped H2D prefetch,
      in-place parameter update on the compute stream, and async D2H writeback so zero
      persistent optimizer state tensors remain on the device between steps.
    - On CPU: runs synchronous zero-copy passthrough directly on `self.host_state`.
    """

    def __init__(
        self,
        params_or_optimizer: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | ZipSRAdamW,
        *,
        pin_memory: bool = True,
        double_buffer: bool = True,
        **optimizer_kwargs: Any,
    ) -> None:
        if isinstance(params_or_optimizer, ZipSRAdamW):
            self.base_optimizer = params_or_optimizer
        else:
            self.base_optimizer = ZipSRAdamW(params_or_optimizer, **optimizer_kwargs)

        self.use_pin_memory = bool(pin_memory)
        self.double_buffer = bool(double_buffer)
        self.host_state: dict[torch.Tensor, dict[str, Any]] = {}
        self._copy_streams: dict[tuple[str, int], tuple[Any, Any]] = {}

        # Offload any pre-existing state on the wrapped optimizer immediately.
        if self.base_optimizer.state:
            for p, st in list(self.base_optimizer.state.items()):
                p_dev = _unwrap_local(p).device
                self.host_state[p] = _state_dict_to_host(
                    st,
                    use_pin_memory=self.use_pin_memory,
                    target_device=p_dev if p_dev.type != "cpu" else None,
                )
            self.base_optimizer.state.clear()
            self.base_optimizer._mt_cache.clear()

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_optimizer.param_groups

    @property
    def defaults(self) -> dict[str, Any]:
        return self.base_optimizer.defaults

    @property
    def state(self) -> dict[torch.Tensor, dict[str, Any]]:
        return self.host_state

    @property
    def _transient_grad_overrides(self) -> dict[int, torch.Tensor]:
        return self.base_optimizer._transient_grad_overrides

    def _get_copy_streams(self, device: torch.device) -> tuple[Any, Any]:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        pair = self._copy_streams.get(key)
        if pair is None:
            pair = (mod.Stream(device=device), mod.Stream(device=device))
            self._copy_streams[key] = pair
        return pair

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self.base_optimizer.add_param_group(param_group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def _ensure_host_state(self, p: torch.Tensor, group: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Ensure host state exists for `p`; returns `(host_st, newly_initialized)`."""
        host_st = self.host_state.get(p)
        if host_st is not None and len(host_st) > 0:
            return host_st, False
        p_local = _unwrap_local(p)
        use_fp32 = self.base_optimizer._should_use_fp32_state(p, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        # Materialize directly on CPU host RAM (never allocating persistent GPU state).
        p_cpu_view = p_local if p_local.device.type == "cpu" else torch.empty_like(p_local, device="cpu")
        raw_st = self.base_optimizer._init_param_state(
            p_cpu_view, group, use_fp32_state=use_fp32, capturable=capturable
        )
        host_st = _state_dict_to_host(
            raw_st,
            use_pin_memory=self.use_pin_memory,
            target_device=p_local.device if p_local.device.type != "cpu" else None,
        )
        self.host_state[p] = host_st
        return host_st, True

    @staticmethod
    def _group_lr_is_zero(group: dict[str, Any]) -> bool:
        lr = group["lr"]
        return float(lr.item() if isinstance(lr, torch.Tensor) else lr) == 0.0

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
        work_items: list[tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
    ) -> None:
        if not work_items:
            return
        # Partition by device so double-buffered streams/events never cross devices.
        by_device: dict[tuple[str, int | None], list[tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]] = {}
        for item in work_items:
            d = _unwrap_local(item[3]).device
            by_device.setdefault((d.type, d.index), []).append(item)
        if len(by_device) > 1:
            for dev_bucket in by_device.values():
                self._step_params_device(dev_bucket)
            return

        if not self.double_buffer or len(work_items) == 1:
            for group, local_idx, global_idx, p, g_ovr, lr_sc in work_items:
                p_dev = _unwrap_local(p).device
                mod = get_device_module(p_dev)
                capturable = bool(group.get("capturable", self.base_optimizer.capturable))
                host_st, newly_init = self._ensure_host_state(p, group)
                if newly_init and not capturable and self._group_lr_is_zero(group):
                    continue
                s0, _ = self._get_copy_streams(p_dev)
                cur_stream = mod.current_stream(p_dev)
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
                        )
                        ev_d2h = mod.Event()
                        ev_d2h.record(s0)
                    cur_stream.wait_event(ev_d2h)
                finally:
                    self.base_optimizer.state.pop(p, None)
                    self.base_optimizer._mt_cache.clear()
            return

        # Filter zero-LR newly-initialized params before double-buffered prefetch.
        active_items: list[tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]] = []
        for grp, li, gi, param, govr, lrsc in work_items:
            cap = bool(grp.get("capturable", self.base_optimizer.capturable))
            h_st, newly_init = self._ensure_host_state(param, grp)
            if newly_init and not cap and self._group_lr_is_zero(grp):
                continue
            active_items.append((grp, li, gi, param, govr, lrsc, h_st))
        if not active_items:
            return
        if len(active_items) == 1:
            g0, l0, gl0, p0, go0, ls0, _h0 = active_items[0]
            self._step_params_device([(g0, l0, gl0, p0, go0, ls0)])
            return

        # Double-buffered ping-pong H2D prefetch / compute / D2H writeback (single device).
        first_dev = _unwrap_local(active_items[0][3]).device
        mod = get_device_module(first_dev)
        streams = self._get_copy_streams(first_dev)
        cur_stream = mod.current_stream(first_dev)
        pending_d2h: list[Any] = [None, None]
        staged: list[tuple[dict[str, Any], dict[str, Any], Any] | None] = [None, None]

        def _enqueue_prefetch(idx: int) -> None:
            grp, _li, _gi, param, _govr, _lrsc, h_st = active_items[idx]
            slot = idx & 1
            st_stream = streams[slot]
            p_dev = _unwrap_local(param).device
            p_mod = get_device_module(p_dev)
            cap = bool(grp.get("capturable", self.base_optimizer.capturable))
            if pending_d2h[slot] is not None:
                st_stream.wait_event(pending_d2h[slot])
            with p_mod.stream(st_stream):
                d_st = _state_dict_to_device(h_st, p_dev, capturable=cap)
                ev_in = p_mod.Event()
                ev_in.record(st_stream)
            staged[slot] = (h_st, d_st, ev_in)

        _enqueue_prefetch(0)
        for idx, (group, local_idx, global_idx, p, g_ovr, lr_sc, _h_st) in enumerate(active_items):
            slot = idx & 1
            item = staged[slot]
            assert item is not None
            host_st, dev_st, ev_h2d = item
            staged[slot] = None

            p_dev = _unwrap_local(p).device
            p_mod = get_device_module(p_dev)
            cur_stream.wait_event(ev_h2d)
            if idx + 1 < len(active_items):
                _enqueue_prefetch(idx + 1)

            self.base_optimizer.state[p] = dev_st
            try:
                self.base_optimizer._step_one_param(
                    p, group, local_idx, global_idx, grad_override=g_ovr, lr_scale=lr_sc
                )
                ev_cmp = p_mod.Event()
                ev_cmp.record(cur_stream)
                wb_stream = streams[slot]
                wb_stream.wait_event(ev_cmp)
                with p_mod.stream(wb_stream):
                    self.host_state[p] = _state_dict_to_host(
                        dev_st,
                        use_pin_memory=self.use_pin_memory,
                        existing=host_st,
                        target_device=p_dev,
                    )
                    ev_out = p_mod.Event()
                    ev_out.record(wb_stream)
                    pending_d2h[slot] = ev_out
            finally:
                self.base_optimizer.state.pop(p, None)

        for ev in pending_d2h:
            if ev is not None:
                ev.synchronize()
        self.base_optimizer._mt_cache.clear()

    _step_params_cuda = _step_params_device

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single parameter with immediate host->device->host cycle (`step_in_backward`)."""
        info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        g = grad_override if grad_override is not None else self._transient_grad_overrides.get(id(param), param.grad)
        if g is None:
            return
        with torch.no_grad():
            if is_accelerator_tensor(_unwrap_local(param)):
                self._step_params_device([(group, local_idx, global_idx, param, grad_override, lr_scale)])
            else:
                self._step_param_cpu(
                    param, group, local_idx, global_idx, grad_override=grad_override, lr_scale=lr_scale
                )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        """Run one optimizer step while keeping persistent states off-device in CPU RAM."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        cpu_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
        dev_items: list[tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
        with torch.no_grad():
            global_idx = 0
            for group in self.base_optimizer.param_groups:
                for local_idx, p in enumerate(group["params"]):
                    g = self._transient_grad_overrides.get(id(p), p.grad)
                    if g is not None:
                        if is_accelerator_tensor(_unwrap_local(p)):
                            dev_items.append((group, local_idx, global_idx, p, None, None))
                        else:
                            cpu_items.append((group, local_idx, global_idx, p))
                    global_idx += 1

            for group, local_idx, global_idx, p in cpu_items:
                self._step_param_cpu(p, group, local_idx, global_idx)
            if dev_items:
                self._step_params_device(dev_items)
        return loss

    def state_dict(self) -> dict[str, Any]:
        """Serialize Schema v2 `state_dict` directly from host-resident state."""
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
    ) -> None:
        """Load Schema v2 `state_dict` strictly into host CPU RAM (pinned when CUDA)."""
        self.base_optimizer.load_state_dict(
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
        )
        new_host: dict[torch.Tensor, dict[str, Any]] = {}
        for p, st in self.base_optimizer.state.items():
            p_dev = _unwrap_local(p).device
            new_host[p] = _state_dict_to_host(
                st,
                use_pin_memory=self.use_pin_memory,
                target_device=p_dev if p_dev.type != "cpu" else None,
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

        state_dev = 0
        for st in self.base_optimizer.state.values():
            for k, v in st.items():
                if k == "step":
                    continue
                nb, _ = _tensor_bytes_and_pinned(v)
                state_dev += nb

        state_host = 0
        state_pinned = 0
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
        gib = 1024.0 ** 3
        return {
            "n_params": float(n_params),
            "weight_device_gib": wt_bytes / gib,
            "state_host_gib": st_bytes / gib,
            "state_device_gib": 0.0,
            "weight_device_gb": wt_bytes / 1e9,
            "state_host_gb": st_bytes / 1e9,
        }
