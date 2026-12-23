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
"""Reversible router-aware dual-paging hooks for 3D/4D MoE expert weights (`M2.1`).

Key invariants:
  - Relocates ONLY grouped 3D/4D `is_moe_grouped` expert weights (`gate_up_proj`/`down_proj`
    or `w13`/`w2`) into 4096-byte aligned pinned host memory (`pager.host_weights[p]`),
    replacing `p.data` with a `0`-element device sentinel.
  - Non-expert trunk (`embed_tokens`, `lm_head`, attention, norms, router, `shared_expert`)
    remains GPU-resident.
  - `_PagedMoEExpertsFn` NEVER saves full `[E, *inner]` weights or `d_w_view` inside `ctx`,
    computes compact sparse `dW_active` (`[n_active, *inner]`), supports `grad_ckpt=True`
    single-layer double-forward weight reuse (`<= 1` pinned layer), spare-VRAM LRU caching,
    and `grad_accum > 1` sparse gradient accumulation before stepping on microstep `ga - 1`.
  - Registers `state_dict` / `load_state_dict` hooks substituting real full `[E, *inner]`
    host weights for `0`-element sentinels during checkpoint save/load.
  - Cold experts (`e not in active_idx_cpu`) see `0` H2D/D2H, `0` WD drift, and untouched
    `expert_steps[e]` and `host_weights[p][e]`.
"""

from __future__ import annotations

import math
import sys
import types
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._device import get_device_module, is_accelerator_tensor
from .._dtensor import unwrap_local as _unwrap_local
from ..core.runtime_meta import (
    clear_expert_pager,
    clear_host_weight,
    clear_logical_shape,
    set_expert_pager,
    set_host_weight,
    set_logical_shape,
)
from ..kernels.triton_moe3d import launch_zipsr_moe3d_step, moe_expert_state_geometry
from ..runtime.host_dma import (
    SLAB_ALIGNMENT_BYTES,
    allocate_aligned_host_tensor,
    create_device_event,
)


def allocate_aligned_host_weight(
    param: torch.Tensor,
    *,
    pin_memory: bool = True,
    target_device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy `param` into a 4096-byte aligned (pinned when possible) host tensor."""
    return allocate_aligned_host_tensor(
        param,
        pin_memory=pin_memory,
        target_device=target_device,
        align_bytes=SLAB_ALIGNMENT_BYTES,
        owner="moe_weight",
    )


class ExpertLRUCache:
    """Bounded per-layer LRU cache for hot `[e]` BF16/FP32 expert weight slices."""

    def __init__(self, *, max_experts: int = 0, max_mb: int = 0) -> None:
        self.max_experts = max(0, int(max_experts))
        self.max_bytes = max(0, int(max_mb)) * 1024 * 1024
        self._entries: OrderedDict[tuple[int, int, int], torch.Tensor] = OrderedDict()
        self.cur_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0

    @property
    def enabled(self) -> bool:
        return self.max_experts > 0 or self.max_bytes > 0

    def get(self, key: tuple[int, int, int]) -> torch.Tensor | None:
        if not self.enabled:
            return None
        val = self._entries.get(key)
        if val is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return val

    def put(self, key: tuple[int, int, int], slice_tensor: torch.Tensor) -> None:
        if not self.enabled:
            return
        nbytes = int(slice_tensor.numel() * slice_tensor.element_size())
        if self.max_bytes > 0 and nbytes > self.max_bytes:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self.cur_bytes -= int(old.numel() * old.element_size())
        while (
            (self.max_experts > 0 and len(self._entries) >= self.max_experts)
            or (self.max_bytes > 0 and self.cur_bytes + nbytes > self.max_bytes)
        ) and self._entries:
            _k, ev = self._entries.popitem(last=False)
            self.cur_bytes -= int(ev.numel() * ev.element_size())
        stored = slice_tensor.detach().clone()
        self._entries[key] = stored
        self.cur_bytes += nbytes

    def update_if_present(self, key: tuple[int, int, int], new_slice: torch.Tensor) -> None:
        if key in self._entries:
            old = self._entries[key]
            old.copy_(new_slice.detach().to(device=old.device, dtype=old.dtype))
            self._entries.move_to_end(key)

    def evict_param(self, layer_id: int, param_idx: int) -> int:
        """Evict all cached expert slices belonging to `(layer_id, param_idx, *)` (`RT021-03`)."""
        keys = [k for k in self._entries if k[0] == layer_id and k[1] == param_idx]
        for k in keys:
            ev = self._entries.pop(k)
            self.cur_bytes -= int(ev.numel() * ev.element_size())
        return len(keys)

    def clear(self) -> None:
        self._entries.clear()
        self.cur_bytes = 0


def _detect_expert_pair(module: nn.Module) -> tuple[str, str, bool] | None:
    """Detect `(gate_up_attr, down_attr, is_w13_w2)` on common HF & TorchTitan MoE modules."""
    if hasattr(module, "gate_up_proj") and hasattr(module, "down_proj"):
        gu = module.gate_up_proj
        dn = module.down_proj
        if (
            isinstance(gu, nn.Parameter)
            and isinstance(dn, nn.Parameter)
            and gu.ndim in (3, 4)
            and dn.ndim == 3
        ):
            return "gate_up_proj", "down_proj", False
    if hasattr(module, "w13") and hasattr(module, "w2"):
        w13_m = module.w13
        w2_m = module.w2
        gu_w: Any = getattr(w13_m, "weight", None)
        dn_w: Any = getattr(w2_m, "weight", None)
        if (
            isinstance(gu_w, nn.Parameter)
            and isinstance(dn_w, nn.Parameter)
            and gu_w.ndim in (3, 4)
            and dn_w.ndim == 3
        ):
            return "w13.weight", "w2.weight", True
    return None


def _get_param_by_path(module: nn.Module, path: str) -> nn.Parameter:
    cur: Any = module
    for seg in path.split("."):
        cur = getattr(cur, seg)
    return cur


def _is_inside_checkpoint_forward(max_depth: int = 24) -> bool:
    """Return True only when invoked under `torch.utils.checkpoint` (avoids `no_grad` eval poisoning)."""
    try:
        frame: types.FrameType | None = sys._getframe(1)
    except Exception:
        return False
    depth = 0
    while frame is not None and depth < max_depth:
        fn = frame.f_code.co_filename.replace("\\", "/")
        if fn.endswith("torch/utils/checkpoint.py") and frame.f_code.co_name in (
            "forward",
            "_checkpoint_impl",
        ):
            return True
        frame = frame.f_back
        depth += 1
    return False


def _sync_host_weight_dtype_and_pin(
    pager: Any,
    param: torch.Tensor,
    target_device: torch.device,
) -> torch.Tensor:
    """Keep `pager.host_weights[param]` aligned with sentinel `.dtype` and lazily pin on GPU."""
    host_w: torch.Tensor = pager.host_weights[param]
    is_accel = is_accelerator_tensor(torch.empty(0, device=target_device))
    want_dtype = param.dtype
    need_dtype_cast = host_w.dtype != want_dtype
    need_lazy_pin = (
        bool(pager.use_pin_memory)
        and is_accel
        and not bool(pager._host_weight_pinned.get(param, False))
        and not host_w.is_pinned()
    )
    if need_dtype_cast or need_lazy_pin:
        src = host_w.to(dtype=want_dtype) if need_dtype_cast else host_w
        new_hw, new_raw = allocate_aligned_host_weight(
            src,
            pin_memory=bool(pager.use_pin_memory),
            target_device=(target_device if is_accel else None),
        )
        pager.host_weights[param] = new_hw
        pager._host_weight_raws[param] = new_raw
        pager._host_weight_pinned[param] = bool(new_hw.is_pinned())
        set_host_weight(param, new_hw)
        if need_dtype_cast:
            pager._lru_cache.clear()
        host_w = new_hw
    return host_w


def _fetch_active_weight_slice(
    pager: Any,
    layer_id: int,
    param_idx: int,
    param: nn.Parameter,
    active_idx_cpu: torch.Tensor,
    target_device: torch.device,
    *,
    slot_idx: int = 0,
) -> torch.Tensor:
    """Gather `[n_active, *inner]` from LRU cache or aligned host weight slab."""
    host_w = _sync_host_weight_dtype_and_pin(pager, param, target_device)
    logical_shape = tuple(int(d) for d in host_w.shape)
    num_e = logical_shape[0]
    inner_shape = logical_shape[1:]
    inner_numel = math.prod(inner_shape)
    elem_sz = int(host_w.element_size())
    idx_list = [int(x) for x in active_idx_cpu.tolist()]
    n_active = len(idx_list)
    n_cold = num_e - n_active
    pager.weight_bytes_skipped += 2 * n_cold * inner_numel * elem_sz
    if n_active == 0:
        return torch.empty((0, *inner_shape), dtype=host_w.dtype, device=target_device)

    lru: ExpertLRUCache = pager._lru_cache
    if not lru.enabled:
        pager.weight_bytes_transferred += n_active * inner_numel * elem_sz
        if not is_accelerator_tensor(torch.empty(0, device=target_device)):
            return torch.index_select(host_w, 0, active_idx_cpu).contiguous()
        need_bytes = pager._slab_pool.estimate_packed_bytes(
            [(host_w.dtype, (n_active, *inner_shape))]
        )
        s_idx, h_slot, d_slot = pager._slab_pool.acquire_slot(
            target_device,
            need_bytes,
            slot_idx=slot_idx,
            need_device=True,
            use_pin_memory=pager.use_pin_memory,
        )
        assert d_slot is not None
        h_v = h_slot.view(host_w.dtype, (n_active, *inner_shape))
        d_v = d_slot.view(host_w.dtype, (n_active, *inner_shape))
        torch.index_select(host_w, 0, active_idx_cpu, out=h_v)
        mod = get_device_module(target_device)
        st_stream = pager._get_copy_streams(target_device)[
            s_idx % len(pager._get_copy_streams(target_device))
        ]
        cur_stream = mod.current_stream(target_device)
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev = create_device_event(target_device)
            ev.record(st_stream)
        h_slot.event = ev
        d_slot.event = ev
        cur_stream.wait_event(ev)
        return d_v.clone()

    # Check spare-VRAM LRU cache per expert; DMA only cache misses.
    rows: list[torch.Tensor] = [torch.empty(0)] * n_active
    miss_pos: list[int] = []
    miss_eids: list[int] = []
    for pos, eid in enumerate(idx_list):
        hit = lru.get((layer_id, param_idx, eid))
        if hit is not None:
            rows[pos] = hit
        else:
            miss_pos.append(pos)
            miss_eids.append(eid)

    if miss_eids:
        miss_idx_cpu = torch.tensor(miss_eids, dtype=torch.int64, device="cpu")
        if is_accelerator_tensor(torch.empty(0, device=target_device)):
            need_bytes = pager._slab_pool.estimate_packed_bytes(
                [(host_w.dtype, (len(miss_eids), *inner_shape))]
            )
            s_idx, h_slot, d_slot = pager._slab_pool.acquire_slot(
                target_device,
                need_bytes,
                slot_idx=slot_idx,
                need_device=True,
                use_pin_memory=pager.use_pin_memory,
            )
            assert d_slot is not None
            h_v = h_slot.view(host_w.dtype, (len(miss_eids), *inner_shape))
            d_v = d_slot.view(host_w.dtype, (len(miss_eids), *inner_shape))
            torch.index_select(host_w, 0, miss_idx_cpu, out=h_v)
            mod = get_device_module(target_device)
            st_stream = pager._get_copy_streams(target_device)[
                s_idx % len(pager._get_copy_streams(target_device))
            ]
            cur_stream = mod.current_stream(target_device)
            with mod.stream(st_stream):
                d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
                ev = create_device_event(target_device)
                ev.record(st_stream)
            h_slot.event = ev
            d_slot.event = ev
            cur_stream.wait_event(ev)
            gathered = d_v.clone()
        else:
            gathered = torch.index_select(host_w, 0, miss_idx_cpu).contiguous()
        pager.weight_bytes_transferred += len(miss_eids) * inner_numel * elem_sz
        for m_i, (pos, eid) in enumerate(zip(miss_pos, miss_eids, strict=True)):
            sl = gathered[m_i]
            lru.put((layer_id, param_idx, eid), sl)
            rows[pos] = sl
    return torch.stack(rows, dim=0).contiguous()


def _writeback_active_weight_slice(
    pager: Any,
    layer_id: int,
    param_idx: int,
    param: torch.Tensor,
    active_idx_cpu: torch.Tensor,
    updated_active: torch.Tensor,
) -> None:
    """Scatter updated active expert weights back to `pager.host_weights[param]` and refresh LRU."""
    host_w: torch.Tensor = pager.host_weights[param]
    elem_sz = int(host_w.element_size())
    inner_numel = math.prod(host_w.shape[1:])
    pager.weight_bytes_transferred += int(active_idx_cpu.numel()) * inner_numel * elem_sz
    host_updated = updated_active.detach().to(device="cpu", dtype=host_w.dtype)
    host_w.index_copy_(0, active_idx_cpu, host_updated)
    lru: ExpertLRUCache = pager._lru_cache
    if lru.enabled:
        for pos, eid in enumerate(active_idx_cpu.tolist()):
            lru.update_if_present((layer_id, param_idx, int(eid)), updated_active[pos])


def _accumulate_pending_sparse_grad(
    pager: Any,
    param: torch.Tensor,
    active_idx_cpu: torch.Tensor,
    d_active: torch.Tensor,
    *,
    layer_id: int,
    param_idx: int,
) -> None:
    """Queue sparse FP32 expert gradients into `pager._pending_sparse_grads[param]` (deferred to `step()`)."""
    if int(active_idx_cpu.numel()) == 0:
        return
    buf_map: dict[int, torch.Tensor] = pager._pending_sparse_grads.setdefault(param, {})
    pager._pending_sparse_meta[param] = (int(layer_id), int(param_idx))
    d_cpu = d_active.detach().to(device="cpu", dtype=torch.float32)
    for pos, eid_t in enumerate(active_idx_cpu.tolist()):
        eid = int(eid_t)
        if eid < 0:
            continue
        if eid in buf_map:
            buf_map[eid].add_(d_cpu[pos])
        else:
            buf_map[eid] = d_cpu[pos].clone()


def commit_pending_sparse_grad(
    pager: Any,
    param: torch.Tensor,
    *,
    lr_scale: torch.Tensor | float | None = None,
) -> None:
    """Step compact active experts from deferred `pager._pending_sparse_grads[param]`."""
    buf_map = pager._pending_sparse_grads.pop(param, None)
    layer_id, param_idx = pager._pending_sparse_meta.pop(param, (0, 0))
    pager._grad_accum_bufs.pop(id(param), None)
    if not buf_map:
        return

    all_eids = sorted(buf_map.keys())
    if not all_eids:
        return
    if lr_scale is not None:
        scale_val = float(lr_scale.item() if isinstance(lr_scale, torch.Tensor) else lr_scale)
        if scale_val == 0.0:
            return
    else:
        scale_val = 1.0

    info = pager.base_optimizer._param_index_cache.get(id(param))
    if info is None:
        pager.base_optimizer._rebuild_param_index_cache()
        info = pager.base_optimizer._param_index_cache.get(id(param))
    if info is None:
        return
    group, local_idx, global_idx = info
    dev = param.device
    host_w = _sync_host_weight_dtype_and_pin(pager, param, dev)
    host_st, _newly = pager._ensure_moe_host_state(param)

    eff_idx_cpu = torch.tensor(all_eids, dtype=torch.int64, device="cpu")
    # Preserve FP32 accumulated precision (avoid unnecessary RTN BF16 downcast before MoE kernel).
    eff_grad = torch.stack([buf_map[eid] for eid in all_eids], dim=0).to(
        device=dev, dtype=torch.float32
    )

    n_active = int(eff_idx_cpu.numel())
    num_e, expert_numel, blocks_per_expert = moe_expert_state_geometry(host_w.shape)
    n_cold = num_e - n_active
    has_kahan = "kahan_i8" in host_st
    bytes_per_expert_state = (
        blocks_per_expert * (64 + 64 + 4 + 4) + 8 + (expert_numel if has_kahan else 0)
    )
    pager.experts_total_seen += num_e
    pager.experts_active_transferred += n_active
    pager.experts_cold_skipped += n_cold
    pager.bytes_transferred_estimate += 2 * n_active * bytes_per_expert_state
    pager.bytes_skipped_estimate += 2 * n_cold * bytes_per_expert_state

    w_active = torch.index_select(host_w, 0, eff_idx_cpu).to(device=dev)
    keys = ("m_q", "m_scale", "v_q", "v_scale", "expert_steps") + (
        ("kahan_i8",) if has_kahan else ()
    )
    sub_st: dict[str, Any] = {"step": int(host_st.get("step", 0))}
    for mk in keys:
        sub_st[mk] = torch.index_select(_unwrap_local(host_st[mk]), 0, eff_idx_cpu).to(device=dev)

    eff_idx_dev = eff_idx_cpu.to(device=dev, dtype=torch.int64)
    base_seed = pager.base_optimizer._derive_seed(param, group, local_idx, global_idx, 0)
    eff_mode = pager.base_optimizer._effective_weight_mode(host_w)
    use_cautious = pager.base_optimizer._should_apply_cautious(param, group)
    lr_f = float(group["lr"]) * scale_val
    b1, b2 = group["betas"]
    eps = float(group["eps"])
    wd = float(group["weight_decay"])

    launch_zipsr_moe3d_step(
        w_active,
        eff_grad,
        sub_st,
        lr=lr_f,
        beta1=float(b1),
        beta2=float(b2),
        eps=eps,
        weight_decay=wd,
        eco_ef_gain=pager.base_optimizer.eco_ef_gain,
        eco_ef_cap=pager.base_optimizer.eco_ef_cap,
        base_seed=base_seed,
        weight_mode=eff_mode,
        use_cautious=use_cautious,
        m_stochastic=pager.base_optimizer.m_nf4_sr,
        m_codebook=getattr(pager.base_optimizer, "m_codebook", "nf4"),
        use_l1_lut=pager.base_optimizer.use_l1_lut,
        lazy_expert_step=False,
        expert_id_map=eff_idx_dev,
        sparse_pg_indexing=False,
        philox_rounds=pager.base_optimizer.philox_rounds,
        num_warps=pager.base_optimizer.triton_num_warps,
        num_stages=pager.base_optimizer.triton_num_stages,
        maxnreg=pager.base_optimizer.triton_maxnreg,
        waves_per_eu=pager.base_optimizer.triton_waves_per_eu,
        use_triton=(pager.base_optimizer.use_triton and is_accelerator_tensor(w_active)),
    )

    host_st["step"] = int(sub_st.get("step", host_st.get("step", 0)))
    for mk in keys:
        _unwrap_local(host_st[mk]).index_copy_(0, eff_idx_cpu, sub_st[mk].detach().to(device="cpu"))
    _writeback_active_weight_slice(pager, layer_id, param_idx, param, eff_idx_cpu, w_active)


def _routed_swiglu_fwd(
    hidden_2d: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gu_active: torch.Tensor,
    dn_active: torch.Tensor,
    active_idx_cpu: torch.Tensor,
) -> torch.Tensor:
    """Exact routed SwiGLU forward using compact `[n_active, 2F, D]` & `[n_active, D, F]` slices."""
    num_t, d_model = hidden_2d.shape
    out = torch.zeros((num_t, d_model), dtype=torch.float32, device=hidden_2d.device)
    if active_idx_cpu.numel() == 0:
        return out.to(dtype=hidden_2d.dtype)
    two_f = gu_active.shape[1]
    half_f = two_f // 2
    idx_list = active_idx_cpu.tolist()
    for pos, eid in enumerate(idx_list):
        hit = top_k_index == int(eid)
        t_idx, k_idx = torch.nonzero(hit, as_tuple=True)
        if t_idx.numel() == 0:
            continue
        x_e = hidden_2d[t_idx].to(dtype=torch.float32)
        gu_i = gu_active[pos].to(dtype=torch.float32)
        dn_i = dn_active[pos].to(dtype=torch.float32)
        gate_up = x_e @ gu_i.t()
        g = gate_up[:, :half_f]
        u = gate_up[:, half_f:]
        h = F.silu(g) * u
        y_e = h @ dn_i.t()
        w_e = top_k_weights[t_idx, k_idx].to(dtype=torch.float32).unsqueeze(-1)
        out.index_add_(0, t_idx, w_e * y_e)
    return out.to(dtype=hidden_2d.dtype)


def _routed_swiglu_bwd(
    grad_out_2d: torch.Tensor,
    hidden_2d: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gu_active: torch.Tensor,
    dn_active: torch.Tensor,
    active_idx_cpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact backward returning `(grad_hidden, grad_weights, d_gu_active, d_dn_active)`."""
    grad_h = torch.zeros_like(hidden_2d, dtype=torch.float32)
    grad_w = torch.zeros_like(top_k_weights, dtype=torch.float32)
    d_gu = torch.zeros_like(gu_active, dtype=torch.float32)
    d_dn = torch.zeros_like(dn_active, dtype=torch.float32)
    two_f = gu_active.shape[1]
    half_f = two_f // 2
    for pos, eid in enumerate(active_idx_cpu.tolist()):
        hit = top_k_index == int(eid)
        t_idx, k_idx = torch.nonzero(hit, as_tuple=True)
        if t_idx.numel() == 0:
            continue
        x_e = hidden_2d[t_idx].to(dtype=torch.float32)
        go_e = grad_out_2d[t_idx].to(dtype=torch.float32)
        w_e = top_k_weights[t_idx, k_idx].to(dtype=torch.float32)
        gu_i = gu_active[pos].to(dtype=torch.float32)
        dn_i = dn_active[pos].to(dtype=torch.float32)

        gate_up = x_e @ gu_i.t()
        g = gate_up[:, :half_f]
        u = gate_up[:, half_f:]
        sig_g = torch.sigmoid(g)
        silu_g = g * sig_g
        h = silu_g * u
        y_e = h @ dn_i.t()

        grad_w[t_idx, k_idx] += (go_e * y_e).sum(dim=-1)
        d_y_e = go_e * w_e.unsqueeze(-1)
        d_dn[pos] = d_y_e.t() @ h
        d_h = d_y_e @ dn_i
        d_u = d_h * silu_g
        d_silu_g = d_h * u
        d_g = d_silu_g * (sig_g * (1.0 + g * (1.0 - sig_g)))
        d_gu_act = torch.cat((d_g, d_u), dim=-1)
        d_gu[pos] = d_gu_act.t() @ x_e
        grad_h.index_add_(0, t_idx, d_gu_act @ gu_i)

    return (
        grad_h.to(dtype=hidden_2d.dtype),
        grad_w.to(dtype=top_k_weights.dtype),
        d_gu,
        d_dn,
    )


class _PagedMoEExpertsFn(torch.autograd.Function):
    """Router-aware autograd function that never saves full `[E, *inner]` expert weights in `ctx`."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gu_sentinel: torch.Tensor,
        dn_sentinel: torch.Tensor,
        pager: Any,
        layer_id: int,
        gu_param: nn.Parameter,
        dn_param: nn.Parameter,
        grad_enabled_outer: bool,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_model = orig_shape[-1]
        h_2d = hidden_states.detach().reshape(-1, d_model)
        tk_idx = top_k_index.detach().reshape(-1, top_k_index.shape[-1])
        tk_w = top_k_weights.detach().reshape(-1, top_k_weights.shape[-1])

        raw_unique = torch.unique(tk_idx.to(device="cpu", dtype=torch.int64), sorted=True).reshape(
            -1
        )
        active_idx_cpu = raw_unique[raw_unique >= 0]
        dev = hidden_states.device
        gu_active_raw = _fetch_active_weight_slice(
            pager, layer_id, 0, gu_param, active_idx_cpu, dev, slot_idx=0
        )
        dn_active_raw = _fetch_active_weight_slice(
            pager, layer_id, 1, dn_param, active_idx_cpu, dev, slot_idx=1
        )

        gu_logical = pager.host_weights[gu_param].shape
        gu_2d_view = (
            gu_active_raw.view(active_idx_cpu.numel(), -1, gu_logical[-1])
            if gu_active_raw.ndim == 4
            else gu_active_raw
        )

        out_2d = _routed_swiglu_fwd(h_2d, tk_idx, tk_w, gu_2d_view, dn_active_raw, active_idx_cpu)

        # Support BOTH use_reentrant=True and use_reentrant=False checkpoint recompute
        # (2x PCIe instead of 3x; <= 1 pinned layer) while ignoring torch.no_grad() eval passes.
        if not grad_enabled_outer:
            if _is_inside_checkpoint_forward():
                pager._ckpt_layers.add(layer_id)
        elif layer_id in pager._ckpt_layers or layer_id in pager._fwd_seen_layers:
            pager._bwd_weight_pin.clear()
            pager._bwd_weight_pin[layer_id] = (gu_active_raw, dn_active_raw)
            pager.max_pinned_layers_seen = max(
                pager.max_pinned_layers_seen, len(pager._bwd_weight_pin)
            )
        else:
            pager._fwd_seen_layers.add(layer_id)

        # NEVER save gu_active / dn_active in ctx!
        ctx.save_for_backward(h_2d, tk_idx, tk_w, active_idx_cpu, gu_sentinel, dn_sentinel)
        ctx.pager = pager
        ctx.layer_id = layer_id
        ctx.gu_param = gu_param
        ctx.dn_param = dn_param
        ctx.orig_shape = orig_shape
        ctx.tk_w_shape = top_k_weights.shape
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        h_2d, tk_idx, tk_w, active_idx_cpu, gu_sent, dn_sent = ctx.saved_tensors
        pager = ctx.pager
        layer_id = ctx.layer_id
        gu_param = ctx.gu_param
        dn_param = ctx.dn_param
        dev = grad_output.device

        pager._fwd_seen_layers.discard(layer_id)
        pinned = pager._bwd_weight_pin.pop(layer_id, None)
        if int(active_idx_cpu.numel()) == 0:
            return (
                torch.zeros(ctx.orig_shape, dtype=grad_output.dtype, device=dev),
                None,
                torch.zeros(ctx.tk_w_shape, dtype=tk_w.dtype, device=dev),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if pinned is not None:
            gu_active_raw, dn_active_raw = pinned
            pager.bwd_pin_hits += 1
        else:
            gu_active_raw = _fetch_active_weight_slice(
                pager, layer_id, 0, gu_param, active_idx_cpu, dev, slot_idx=0
            )
            dn_active_raw = _fetch_active_weight_slice(
                pager, layer_id, 1, dn_param, active_idx_cpu, dev, slot_idx=1
            )

        gu_logical = pager.host_weights[gu_param].shape
        gu_2d_view = (
            gu_active_raw.view(active_idx_cpu.numel(), -1, gu_logical[-1])
            if gu_active_raw.ndim == 4
            else gu_active_raw
        )
        go_2d = grad_output.detach().reshape(-1, ctx.orig_shape[-1])

        grad_h, grad_w, d_gu_2d, d_dn = _routed_swiglu_bwd(
            go_2d, h_2d, tk_idx, tk_w, gu_2d_view, dn_active_raw, active_idx_cpu
        )
        d_gu = d_gu_2d.view(gu_active_raw.shape)

        # Stage sparse grads and return empty 0-elem sentinel tokens so PyTorch's
        # post_accumulate_grad_hook commits them strictly on .backward() / requested params
        # (NEVER on torch.autograd.grad(y.sum(), x)!).
        need_gu = bool(ctx.needs_input_grad[3])
        need_dn = bool(ctx.needs_input_grad[4])
        if need_gu or need_dn:
            micro_idx = pager._layer_micro_step.get(layer_id, 0)
            ga = int(pager.grad_accum)
            pager._layer_micro_step[layer_id] = 0 if (micro_idx + 1) >= ga else (micro_idx + 1)
        gu_tok: torch.Tensor | None = None
        dn_tok: torch.Tensor | None = None
        if need_gu:
            pager._staged_sparse_grads.setdefault(gu_param, []).append(
                (
                    active_idx_cpu,
                    d_gu.detach().to(device="cpu", dtype=torch.float32),
                    int(layer_id),
                    0,
                )
            )
            gu_tok = torch.empty_like(gu_sent)
        if need_dn:
            pager._staged_sparse_grads.setdefault(dn_param, []).append(
                (
                    active_idx_cpu,
                    d_dn.detach().to(device="cpu", dtype=torch.float32),
                    int(layer_id),
                    1,
                )
            )
            dn_tok = torch.empty_like(dn_sent)

        return (
            grad_h.view(ctx.orig_shape),
            None,
            grad_w.view(ctx.tk_w_shape),
            gu_tok,
            dn_tok,
            None,
            None,
            None,
            None,
            None,
        )


def _offsets_to_topk_index_weights(
    num_tokens: int,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adapt TorchTitan cumulative `offsets[E]` into `(top_k_index[T,1], top_k_weights[T,1])`.

    Validates monotonic non-decreasing cumulative offsets (`>= 0`) and explicitly leaves
    dropped tail tokens `>= offsets[-1]` unassigned (`idx=-1`, `weight=0.0`, closing `RT20-04`).
    """
    if offsets.ndim != 1:
        raise ValueError(f"offsets_E must be a 1D tensor [E], got shape {tuple(offsets.shape)}")
    off_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
    idx = torch.full((num_tokens, 1), -1, dtype=torch.int64, device=offsets.device)
    weights = torch.zeros((num_tokens, 1), dtype=torch.float32, device=offsets.device)
    prev = 0
    for e_id, end_t_raw in enumerate(off_cpu.tolist()):
        end_t = int(end_t_raw)
        if end_t < prev:
            raise ValueError(
                f"offsets must be monotonically non-decreasing; got {end_t} after {prev} at expert {e_id}"
            )
        end_clamped = min(end_t, num_tokens)
        if end_clamped > prev:
            idx[prev:end_clamped, 0] = e_id
            weights[prev:end_clamped, 0] = 1.0
        prev = end_clamped
    if prev < num_tokens:
        idx[prev:, 0] = -1
        weights[prev:, 0] = 0.0
    return idx, weights


@dataclass
class _WrappedModuleRecord:
    module: nn.Module
    layer_id: int
    gu_path: str
    dn_path: str
    gu_param: nn.Parameter
    dn_param: nn.Parameter
    orig_device: torch.device
    orig_dtype: torch.dtype
    orig_forward: Callable[..., Any]
    sd_hook_handle: Any
    ld_hook_handle: Any
    ld_post_hook_handle: Any
    grad_hook_handles: list[Any] = field(default_factory=list)


def _safe_restore_param(p: torch.Tensor, host_w: torch.Tensor) -> None:
    target = p.device
    if target.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, _total_b = torch.cuda.mem_get_info(target)
            if int(host_w.numel() * host_w.element_size()) + 256 * 1024 * 1024 > int(free_b):
                target = torch.device("cpu")
        except Exception:
            target = torch.device("cpu")
    try:
        p.data = host_w.detach().to(device=target, dtype=host_w.dtype).contiguous()
    except RuntimeError:
        p.data = host_w.detach().cpu().contiguous()


@dataclass
class DualPagedMoEHandle:
    """Reversible handle returned by `attach_dual_paged_moe_hooks(model, pager)`."""

    pager: Any
    model: nn.Module | None = None
    records: list[_WrappedModuleRecord] = field(default_factory=list)
    _detached: bool = False

    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        try:
            self.pager.flush_async()
        finally:
            self.pager._bwd_weight_pin.clear()
            self.pager._ckpt_layers.clear()
            self.pager._fwd_seen_layers.clear()
            self.pager._lru_cache.clear()
            self.pager._pending_sparse_grads.clear()
            self.pager._pending_sparse_meta.clear()
            self.pager._staged_sparse_grads.clear()
            if hasattr(self.pager, "_grad_accum_bufs"):
                self.pager._grad_accum_bufs.clear()
            if hasattr(self.pager, "_layer_micro_step"):
                self.pager._layer_micro_step.clear()
            if self.model is not None:
                clear_expert_pager(self.model, expected=self.pager)
            try:
                for rec in self.records:
                    rec.module.forward = rec.orig_forward
                    rec.sd_hook_handle.remove()
                    rec.ld_hook_handle.remove()
                    rec.ld_post_hook_handle.remove()
                    for gh in rec.grad_hook_handles:
                        gh.remove()
                    for p in (rec.gu_param, rec.dn_param):
                        host_w = self.pager.host_weights.get(p)
                        if host_w is not None:
                            _safe_restore_param(p, host_w)
                        self.pager.host_weights.pop(p, None)
                        self.pager._host_weight_raws.pop(p, None)
                        self.pager._host_weight_pinned.pop(p, None)
                        clear_logical_shape(p)
                        clear_host_weight(p)
            finally:
                self.records.clear()
                self.model = None


def attach_dual_paged_moe_hooks(model: nn.Module, pager: Any) -> DualPagedMoEHandle:
    """Relocate 3D/4D MoE expert weights to 4KB-aligned pinned host memory and attach dual-paging hooks."""
    ddp_cls = torch.nn.parallel.DistributedDataParallel
    if isinstance(model, ddp_cls) or any(isinstance(m, ddp_cls) for m in model.modules()):
        raise RuntimeError(
            "attach_dual_paged_moe_hooks does not support DistributedDataParallel: 0-element "
            "sentinels bypass DDP gradient all-reduce. Use FSDP2/single-rank or page_mode='states_only'."
        )
    handle = DualPagedMoEHandle(pager=pager, model=model)
    set_expert_pager(model, pager)
    layer_id = 0

    for _mod_name, mod in model.named_modules():
        pair = _detect_expert_pair(mod)
        if pair is None:
            continue
        gu_path, dn_path, _is_w13 = pair
        gu_param = _get_param_by_path(mod, gu_path)
        dn_param = _get_param_by_path(mod, dn_path)
        if gu_param in pager.host_weights:
            continue

        orig_dev = gu_param.device
        orig_dt = gu_param.dtype
        for p in (gu_param, dn_param):
            host_w, raw_back = allocate_aligned_host_weight(
                p,
                pin_memory=pager.use_pin_memory,
                target_device=(orig_dev if orig_dev.type != "cpu" else None),
            )
            pager.host_weights[p] = host_w
            pager._host_weight_raws[p] = raw_back
            pager._host_weight_pinned[p] = bool(host_w.is_pinned())
            set_logical_shape(p, tuple(int(d) for d in host_w.shape))
            set_host_weight(p, host_w)
            p.data = torch.empty((0,), dtype=orig_dt, device=orig_dev)

        orig_fwd = mod.forward
        lid = layer_id
        layer_id += 1

        def _make_fwd(_lid: int, _gu: nn.Parameter, _dn: nn.Parameter) -> Callable[..., Any]:
            def _paged_forward(
                hidden_states: torch.Tensor,
                top_k_index_or_offsets: torch.Tensor,
                top_k_weights: torch.Tensor | None = None,
            ) -> torch.Tensor:
                if top_k_weights is None:
                    # TorchTitan RoutedExperts signature: (hidden_states, offsets)
                    h_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
                    tk_idx, tk_w = _offsets_to_topk_index_weights(
                        h_2d.shape[0], top_k_index_or_offsets
                    )
                else:
                    tk_idx = top_k_index_or_offsets
                    tk_w = top_k_weights
                return _PagedMoEExpertsFn.apply(
                    hidden_states,
                    tk_idx,
                    tk_w,
                    _gu,
                    _dn,
                    pager,
                    _lid,
                    _gu,
                    _dn,
                    bool(torch.is_grad_enabled()),
                )

            return _paged_forward

        mod.forward = _make_fwd(lid, gu_param, dn_param)

        def _sd_hook(
            _module: nn.Module,
            state_dict: dict[str, Any],
            prefix: str,
            _local_metadata: dict[str, Any],
            _gu_path: str = gu_path,
            _dn_path: str = dn_path,
            _gu: nn.Parameter = gu_param,
            _dn: nn.Parameter = dn_param,
        ) -> dict[str, Any]:
            pager.flush_async()
            gu_key = f"{prefix}{_gu_path}"
            dn_key = f"{prefix}{_dn_path}"
            if gu_key in state_dict and _gu in pager.host_weights:
                state_dict[gu_key] = pager.host_weights[_gu]
            if dn_key in state_dict and _dn in pager.host_weights:
                state_dict[dn_key] = pager.host_weights[_dn]
            return state_dict

        def _ld_pre_hook(
            state_dict: dict[str, Any],
            prefix: str,
            _local_metadata: dict[str, Any],
            _strict: bool,
            _missing: list[str],
            _unexpected: list[str],
            _error_msgs: list[str],
            _gu_path: str = gu_path,
            _dn_path: str = dn_path,
            _gu: nn.Parameter = gu_param,
            _dn: nn.Parameter = dn_param,
        ) -> None:
            # Invalidate ALL cached/pending state before loading new checkpoint weights!
            pager._lru_cache.clear()
            pager._bwd_weight_pin.clear()
            pager._ckpt_layers.clear()
            pager._fwd_seen_layers.clear()
            pager._grad_accum_bufs.clear()
            pager._layer_micro_step.clear()
            pager._pending_sparse_grads.clear()
            pager._pending_sparse_meta.clear()
            pager._staged_sparse_grads.clear()
            for attr_p, param in ((_gu_path, _gu), (_dn_path, _dn)):
                key = f"{prefix}{attr_p}"
                if key in state_dict and param in pager.host_weights:
                    incoming = state_dict[key]
                    hw = pager.host_weights[param]
                    if incoming.shape == hw.shape:
                        hw.copy_(incoming.detach().to(device="cpu", dtype=hw.dtype))
                        state_dict[key] = param.data

        def _ld_post_hook(
            module: nn.Module,
            _incompatible_keys: Any,
            _gu_path: str = gu_path,
            _dn_path: str = dn_path,
            _gu: nn.Parameter = gu_param,
            _dn: nn.Parameter = dn_param,
        ) -> None:
            cur_gu = _get_param_by_path(module, _gu_path)
            cur_dn = _get_param_by_path(module, _dn_path)
            if cur_gu is not _gu or cur_dn is not _dn:
                raise RuntimeError(
                    "load_state_dict(assign=True) replaced a dual-paged MoE Parameter and would "
                    "orphan pager.host_weights / base_optimizer. Call pager.detach_moe_hooks() "
                    "first or pass assign=False."
                )

        sd_h = mod._register_state_dict_hook(_sd_hook)
        ld_h = mod._register_load_state_dict_pre_hook(_ld_pre_hook)
        ld_post_h = mod.register_load_state_dict_post_hook(_ld_post_hook)
        grad_hs: list[Any] = []

        def _commit_staged(p_sent: torch.Tensor) -> None:
            staged = pager._staged_sparse_grads.pop(p_sent, None)
            if staged:
                for act_idx, d_act, l_id, p_idx in staged:
                    _accumulate_pending_sparse_grad(
                        pager,
                        p_sent,
                        act_idx,
                        d_act,
                        layer_id=l_id,
                        param_idx=p_idx,
                    )
            p_sent.grad = None

        for p_s in (gu_param, dn_param):
            grad_hs.append(p_s.register_post_accumulate_grad_hook(_commit_staged))

        handle.records.append(
            _WrappedModuleRecord(
                module=mod,
                layer_id=lid,
                gu_path=gu_path,
                dn_path=dn_path,
                gu_param=gu_param,
                dn_param=dn_param,
                orig_device=orig_dev,
                orig_dtype=orig_dt,
                orig_forward=orig_fwd,
                sd_hook_handle=sd_h,
                ld_hook_handle=ld_h,
                ld_post_hook_handle=ld_post_h,
                grad_hook_handles=grad_hs,
            )
        )

    return handle
