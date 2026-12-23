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
"""Turnkey single-call fast full-parameter fine-tuning bundle (`enable_fast_full_ft`).

Provides:
  - `FastFullFTBundle`: unified lifecycle handle owning optimizer, optional step controller,
    `HostAnchorW0`, `HostPolyakEMA`, activation offload context factory, and `detach()`.
  - `activation_offload_context`: clean-room `torch.autograd.graph.saved_tensors_hooks` CPU
    activation offloading with exact gradient parity on CPU and accelerator backends.
  - `enable_fast_full_ft`: lazy optional `liger_kernel` auto-patching with mandatory
    `cross_entropy=False, fused_linear_cross_entropy=False` conflict guard when
    `lm_head_backend="zipsr"` (or `"standard"`), attention packing backend probe, and
    automatic routing between `build_zipsr_preset` and `LayerPagedZipSR.for_consumer_gpu`.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn

from ._device import get_device_module
from .core.runtime_meta import get_host_weight, get_layer_pager
from .distributed.layer_pager import LayerPagedZipSR
from .runtime.host_dma import create_device_event, create_device_stream, safe_pin_memory
from .runtime.presets import build_zipsr_preset

PackingBackend = Literal["flash_varlen", "flex_attention", "sdpa", "none"]
LMHeadBackend = Literal["zipsr", "liger", "standard"]

_VALID_LM_HEAD_BACKENDS: frozenset[str] = frozenset({"zipsr", "liger", "standard"})
_VALID_PACKING_OPTIONS: frozenset[str] = frozenset(
    {"auto", "flash_varlen", "flex_attention", "sdpa", "none"}
)
_DEFAULT_EMA_KWARGS: dict[str, Any] = {"mode": "ema", "decay": 0.999, "update_every": 10}


@dataclass
class FastFullFTBundle:
    """Unified handle returned by `enable_fast_full_ft`."""

    model: nn.Module
    optimizer: Any
    controller: Any | None
    anchor: Any | None
    ema: Any | None
    activation_offload_ctx: Callable[[], AbstractContextManager[None]]
    liger_applied: bool
    packing_backend: PackingBackend
    estimated_vram_gb: float
    _detached: bool = field(default=False, init=False, repr=False)

    def detach(self) -> None:
        """Idempotently detach hooks and close owned host-memory handles (`RT2-06`/`RT2-07`)."""
        if self._detached:
            return
        try:
            if self.anchor is not None:
                if hasattr(self.anchor, "detach"):
                    self.anchor.detach()
                if hasattr(self.anchor, "close"):
                    self.anchor.close()
            if self.ema is not None and hasattr(self.ema, "close"):
                self.ema.close()
            if hasattr(self.optimizer, "close"):
                self.optimizer.close()
            elif hasattr(self.optimizer, "detach_layer_hooks"):
                self.optimizer.detach_layer_hooks()
            if self.controller is not None:
                if hasattr(self.controller, "remove_hooks"):
                    self.controller.remove_hooks()
                if hasattr(self.controller, "release_transient_grads"):
                    self.controller.release_transient_grads(clear_native_grads=True)
                elif hasattr(self.controller, "detach"):
                    self.controller.detach()
        finally:
            self._detached = True


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _probe_packing_backend(packing: str) -> PackingBackend:
    req = str(packing).strip().lower()
    if req not in _VALID_PACKING_OPTIONS:
        raise ValueError(
            f"Unsupported packing={packing!r}; expected one of {sorted(_VALID_PACKING_OPTIONS)}."
        )
    if req != "auto":
        return req  # type: ignore[return-value]
    if _module_available("flash_attn"):
        return "flash_varlen"
    if _module_available("torch.nn.attention.flex_attention"):
        return "flex_attention"
    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return "sdpa"
    return "none"


def _collect_param_storage_ptrs(model: nn.Module | None) -> set[int]:
    if model is None:
        return set()
    ptrs: set[int] = set()
    for t in model.parameters():
        if t.numel() > 0:
            ptrs.add(int(t.untyped_storage().data_ptr()))
    for b in model.buffers():
        if b.numel() > 0:
            ptrs.add(int(b.untyped_storage().data_ptr()))
    return ptrs


def activation_offload_context(
    enabled: bool = True,
    pin_memory: bool = True,
    min_bytes: int = 65536,
    *,
    model: nn.Module | None = None,
) -> AbstractContextManager[None]:
    """Context manager offloading saved autograd activation tensors to CPU RAM.

    When `enabled=False`, returns a zero-overhead `contextlib.nullcontext()`.
    Parameter/buffer storages (when `model` is supplied or marked with `_is_param`)
    and tensors smaller than `min_bytes` remain resident in place.
    """
    if int(min_bytes) < 0:
        raise ValueError(f"min_bytes must be >= 0, got {min_bytes}")
    if not enabled:
        return contextlib.nullcontext()

    threshold = int(min_bytes)
    want_pin = bool(pin_memory)
    param_ptrs = _collect_param_storage_ptrs(model)
    streams: dict[tuple[str, int], Any] = {}

    def _get_stream(dev: torch.device) -> Any:
        mod = get_device_module(dev)
        idx = int(dev.index if dev.index is not None else mod.current_device())
        key = (dev.type, idx)
        st = streams.get(key)
        if st is None:
            st = create_device_stream(dev)
            streams[key] = st
        return st

    def _pack_hook(tensor: torch.Tensor) -> Any:
        if not isinstance(tensor, torch.Tensor):
            return tensor
        if isinstance(tensor, nn.Parameter) or bool(getattr(tensor, "_is_param", False)):
            return tensor
        if tensor.is_sparse or tensor.is_meta:
            return tensor
        # Skip paged-weight materializations & stride-0 / expanded views (RT2-04/RT2-08).
        if get_layer_pager(tensor) is not None or get_host_weight(tensor) is not None:
            return tensor
        nbytes = int(tensor.numel() * tensor.element_size())
        if nbytes == 0 or nbytes < threshold:
            return tensor
        try:
            storage = tensor.untyped_storage()
        except (RuntimeError, NotImplementedError):
            return tensor
        if int(storage.nbytes()) < nbytes:
            return tensor
        if param_ptrs and int(storage.data_ptr()) in param_ptrs:
            return tensor

        orig_device = tensor.device
        orig_dtype = tensor.dtype
        detached = tensor.detach()
        if orig_device.type in ("cuda", "xpu"):
            mod = get_device_module(orig_device)
            host_buf = torch.empty(tensor.shape, dtype=orig_dtype, device="cpu")
            if want_pin:
                host_buf = safe_pin_memory(host_buf, device=orig_device)
            copy_stream = _get_stream(orig_device)
            compute_stream = mod.current_stream(device=orig_device)
            ev_ready = create_device_event(orig_device)
            ev_d2h = create_device_event(orig_device)
            ev_ready.record(compute_stream)
            # Keep allocator alive while copy_stream reads detached tensor (P0-7/RT2-03).
            detached.record_stream(copy_stream)
            with mod.stream(copy_stream):
                copy_stream.wait_event(ev_ready)
                host_buf.copy_(detached, non_blocking=bool(host_buf.is_pinned()))
                ev_d2h.record(copy_stream)
            return ("__zipsr_offload__", host_buf, orig_device, orig_dtype, ev_d2h)

        # CPU path: detached copy verifies pack/unpack isolation with exact parity.
        host_buf = torch.empty(tensor.shape, dtype=orig_dtype, device="cpu")
        host_buf.copy_(detached)
        return ("__zipsr_offload__", host_buf, orig_device, orig_dtype, None)

    def _unpack_hook(packed: Any) -> torch.Tensor:
        if not (
            isinstance(packed, tuple) and len(packed) == 5 and packed[0] == "__zipsr_offload__"
        ):
            return packed
        _, host_buf, orig_device, orig_dtype, ev_d2h = packed
        if orig_device.type in ("cuda", "xpu"):
            mod = get_device_module(orig_device)
            copy_stream = _get_stream(orig_device)
            compute_stream = mod.current_stream(device=orig_device)
            ev_alloc = create_device_event(orig_device)
            ev_h2d = create_device_event(orig_device)
            dev_buf = torch.empty(host_buf.shape, dtype=orig_dtype, device=orig_device)
            # Synchronize allocation on compute_stream before copy_stream writes into dev_buf (P0-7).
            ev_alloc.record(compute_stream)
            dev_buf.record_stream(copy_stream)
            with mod.stream(copy_stream):
                copy_stream.wait_event(ev_alloc)
                if ev_d2h is not None:
                    copy_stream.wait_event(ev_d2h)
                dev_buf.copy_(host_buf, non_blocking=bool(host_buf.is_pinned()))
                ev_h2d.record(copy_stream)
            compute_stream.wait_event(ev_h2d)
            return dev_buf
        return host_buf.to(device=orig_device, dtype=orig_dtype)

    return torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook)


def _filter_callable_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _try_apply_liger_kernel(
    model: nn.Module,
    *,
    use_liger: bool | str,
    lm_head_backend: LMHeadBackend,
) -> bool:
    if use_liger is False:
        return False
    if isinstance(use_liger, str) and use_liger.strip().lower() in ("false", "0", "none", "off"):
        return False

    try:
        mp_mod = importlib.import_module("liger_kernel.transformers.monkey_patch")
    except ImportError:
        return False

    apply_fn: Callable[..., Any] | None = getattr(mp_mod, "_apply_liger_kernel_to_instance", None)
    if not callable(apply_fn):
        mapping = getattr(mp_mod, "MODEL_TYPE_TO_APPLY_LIGER_FN", None)
        model_type = getattr(getattr(model, "config", None), "model_type", None)
        if isinstance(mapping, dict) and model_type in mapping:
            cand = mapping[model_type]
            if callable(cand):
                apply_fn = cand
    if apply_fn is None:
        return False

    # Mandatory conflict guard: keep Liger CE/FLCE disabled unless lm_head_backend == "liger"
    # so ZipSR chunked_linear_cross_entropy / ZipSRFSDP2LMHead never double-patches model.forward.
    allow_liger_ce = lm_head_backend == "liger"
    desired_kwargs: dict[str, Any] = {
        "rope": True,
        "rms_norm": True,
        "swiglu": True,
        "cross_entropy": False,
        "fused_linear_cross_entropy": allow_liger_ce,
    }
    filtered = _filter_callable_kwargs(apply_fn, desired_kwargs)
    apply_fn(model, **filtered)
    return True


def _enable_grad_checkpointing(model: nn.Module) -> None:
    fn = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(fn):
        return
    try:
        fn(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        fn()


def _estimate_bytes_per_param(mode: str | None) -> float:
    key = (mode or "bf16_sr_noeco").strip().lower()
    if key == "bf16_int8_kahan":
        return 4.0625
    if key == "fp32_master":
        return 5.0625
    return 3.0625


def _dedup_param_count(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        total += int(p.numel())
    return total


def enable_fast_full_ft(
    model: nn.Module,
    *,
    lr: float = 1e-5,
    preset: str = "sft_low_forget",
    use_liger: bool | str = True,
    lm_head_backend: LMHeadBackend = "zipsr",
    packing: str = "auto",
    step_in_backward: bool = False,
    activation_offload: bool = False,
    activation_offload_min_bytes: int = 65536,
    pin_memory: bool = True,
    anchor_decay: float | None = None,
    use_ema: bool = False,
    consumer_vram_gb: float | None = None,
    gradient_checkpointing: bool = False,
    ema_kwargs: dict[str, Any] | None = None,
    anchor_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> FastFullFTBundle:
    """Configure a model for masterless fast full-parameter fine-tuning.

    Lazily patches Liger kernels when installed (forcing `cross_entropy=False` and
    `fused_linear_cross_entropy=False` unless `lm_head_backend="liger"`), probes
    attention packing, optionally configures `LayerPagedZipSR.for_consumer_gpu`,
    `HostAnchorW0`, `HostPolyakEMA`, and `activation_offload_context`.
    """
    if lm_head_backend not in _VALID_LM_HEAD_BACKENDS:
        raise ValueError(
            f"Unsupported lm_head_backend={lm_head_backend!r}; "
            f"expected one of {sorted(_VALID_LM_HEAD_BACKENDS)}."
        )
    if anchor_decay is not None and float(anchor_decay) < 0.0:
        raise ValueError(f"anchor_decay must be >= 0.0, got {anchor_decay}")

    liger_applied = _try_apply_liger_kernel(
        model, use_liger=use_liger, lm_head_backend=lm_head_backend
    )
    packing_backend = _probe_packing_backend(packing)
    if gradient_checkpointing:
        _enable_grad_checkpointing(model)

    from .runtime.presets import PRESET_CONFIGS, resolve_domain_preset

    canon_preset = resolve_domain_preset(preset)
    pcfg = PRESET_CONFIGS[canon_preset]
    preset_enable_anchor = bool(pcfg.get("enable_anchor_default", False))

    total_params = _dedup_param_count(model)
    merged_anchor_kwargs = dict(anchor_kwargs or {})
    if anchor_decay is None and anchor_kwargs is None:
        want_anchor = preset_enable_anchor
        enable_anchor_arg: bool | None = None
    elif anchor_decay is not None and float(anchor_decay) == 0.0 and anchor_kwargs is None:
        want_anchor = False
        enable_anchor_arg = False
    else:
        want_anchor = True
        enable_anchor_arg = True
        if anchor_decay is not None and float(anchor_decay) > 0.0:
            merged_anchor_kwargs.setdefault("anchor_decay", float(anchor_decay))

    merged_ema_kwargs: dict[str, Any] | None = None
    if use_ema or ema_kwargs is not None:
        merged_ema_kwargs = dict(_DEFAULT_EMA_KWARGS)
        if ema_kwargs:
            merged_ema_kwargs.update(ema_kwargs)

    controller: Any | None = None
    anchor_obj: Any | None = None
    ema_obj: Any | None = None
    optimizer: Any

    if consumer_vram_gb is not None:
        if step_in_backward:
            raise ValueError(
                "consumer_vram_gb cannot be combined with step_in_backward=True; "
                "LayerPagedZipSR uses deferred host-slab updates."
            )
        # RT1-07/RT2-12/RT2-24: forward preset defaults (mode, emb_state_mode, weight_decay) into for_consumer_gpu.
        paged_kwargs: dict[str, Any] = dict(kwargs)
        paged_kwargs.setdefault("mode", pcfg.get("mode", "bf16_int8_kahan"))
        paged_kwargs.setdefault("emb_state_mode", pcfg.get("emb_state_mode", "row_v_int8_m"))
        paged_kwargs.setdefault("weight_decay", pcfg.get("weight_decay", 0.0))
        if gradient_checkpointing:
            # Already enabled above; avoid double gradient_checkpointing_enable call (RT2-12).
            paged_kwargs.setdefault("enable_hf_checkpointing", False)
        paged_opt = LayerPagedZipSR.for_consumer_gpu(
            model,
            vram_gb=float(consumer_vram_gb),
            lr=lr,
            pin_memory=pin_memory,
            **paged_kwargs,
        )
        optimizer = paged_opt
        # Wave 2 R2+R3: Anchor and EMA compose cleanly with LayerPagedZipSR via ZipSRPlugin.
        if want_anchor:
            from .anchor import HostAnchorW0

            anchor_obj = HostAnchorW0(model, **merged_anchor_kwargs)
            paged_opt.base_optimizer.register_plugin(anchor_obj)
        if merged_ema_kwargs is not None:
            from .ema import HostPolyakEMA

            ema_obj = HostPolyakEMA(model, **merged_ema_kwargs)
            paged_opt.base_optimizer.register_plugin(ema_obj)
        # RT2-09: device-only resident bytes + max single-layer bytes * prefetch_depth.
        report = paged_opt.report_host_vs_device_bytes()
        max_layer_bytes = 0
        for rec in getattr(paged_opt, "_layer_records", ()):
            layer_b = sum(
                int(hw.numel() * hw.element_size())
                for p in rec.unique_params
                if (hw := paged_opt.host_weights.get(p)) is not None
            )
            if layer_b > max_layer_bytes:
                max_layer_bytes = layer_b
        estimated_vram_gb = float(
            int(report["device_resident_bytes"]) + max_layer_bytes * paged_opt.prefetch_depth
        ) / float(1024**3)
    else:
        # Wave 2 R2+R3: step_in_backward + anchor composes cleanly via ZipSRPlugin on controller.step().
        bundle_enable_anchor = False if (step_in_backward and want_anchor) else enable_anchor_arg
        bundle = build_zipsr_preset(
            model,
            preset,
            lr=lr,
            step_in_backward=step_in_backward,
            enable_ema=bool(merged_ema_kwargs is not None),
            ema_kwargs=merged_ema_kwargs,
            enable_anchor=bundle_enable_anchor,
            anchor_kwargs=(
                merged_anchor_kwargs
                if (want_anchor and not step_in_backward and merged_anchor_kwargs)
                else None
            ),
            **kwargs,
        )
        optimizer = bundle.optimizer
        controller = bundle.controller
        anchor_obj = bundle.anchor
        ema_obj = bundle.ema
        if step_in_backward and want_anchor:
            from .anchor import HostAnchorW0

            anchor_obj = HostAnchorW0(model, **merged_anchor_kwargs)
            optimizer.register_plugin(anchor_obj)
        if merged_ema_kwargs is not None and ema_obj is None:
            from .ema import HostPolyakEMA

            ema_obj = HostPolyakEMA(model, **merged_ema_kwargs)
        mode_val = getattr(optimizer, "mode", kwargs.get("mode", "bf16_sr_noeco"))
        estimated_vram_gb = (
            float(total_params) * _estimate_bytes_per_param(str(mode_val)) / float(1024**3)
        )

    offload_ctx = functools.partial(
        activation_offload_context,
        enabled=bool(activation_offload),
        pin_memory=bool(pin_memory),
        min_bytes=int(activation_offload_min_bytes),
        model=model,
    )

    return FastFullFTBundle(
        model=model,
        optimizer=optimizer,
        controller=controller,
        anchor=anchor_obj,
        ema=ema_obj,
        activation_offload_ctx=offload_ctx,
        liger_applied=liger_applied,
        packing_backend=packing_backend,
        estimated_vram_gb=estimated_vram_gb,
    )


__all__ = [
    "FastFullFTBundle",
    "LMHeadBackend",
    "PackingBackend",
    "activation_offload_context",
    "enable_fast_full_ft",
]
