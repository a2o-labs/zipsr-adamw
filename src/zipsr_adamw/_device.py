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
"""Internal backend-agnostic accelerator helpers supporting CUDA/ROCm and Intel XPU."""

from __future__ import annotations

from typing import Any

import torch

_XPU_TRITON_PROBE_RESULT: bool | None = None


def is_xpu_available() -> bool:
    """Return True if `torch.xpu` exists and reports an available device."""
    xpu_mod = getattr(torch, "xpu", None)
    if xpu_mod is None or not hasattr(xpu_mod, "is_available"):
        return False
    try:
        return bool(xpu_mod.is_available())
    except Exception:
        return False


def is_xpu_bf16_supported(device: torch.device | str | None = None) -> bool:
    """Return True if `torch.xpu` supports BF16 kernels on `device` (or the active device)."""
    if not is_xpu_available():
        return False
    xpu_mod = getattr(torch, "xpu", None)
    if xpu_mod is None or not hasattr(xpu_mod, "is_bf16_supported"):
        return False
    try:
        if device is not None:
            dev = torch.device(device)
            if dev.type == "xpu" and dev.index is not None and hasattr(xpu_mod, "device"):
                with xpu_mod.device(dev.index):
                    return bool(xpu_mod.is_bf16_supported())
        return bool(xpu_mod.is_bf16_supported())
    except Exception:
        return False


def is_accelerator_available() -> bool:
    """Return True if CUDA/ROCm or XPU is available."""
    return bool(torch.cuda.is_available() or is_xpu_available())


def is_accelerator_tensor(t: torch.Tensor) -> bool:
    """Return True if `t` resides on a supported accelerator device (`cuda` or `xpu`)."""
    return t.device.type in ("cuda", "xpu")


def get_device_module(device: torch.device | str) -> Any:
    """Return the PyTorch device module (`torch.cuda` / `torch.xpu`) for `device`."""
    dev = torch.device(device)
    if hasattr(torch, "get_device_module"):
        try:
            return torch.get_device_module(dev)
        except Exception:
            pass
    if dev.type == "cuda":
        return torch.cuda
    if dev.type == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None:
            return xpu_mod
    raise RuntimeError(f"No accelerator device module available for device={dev!r}")


def _triton_xpu_probe_ok() -> bool:
    """Best-effort check whether Triton's Intel XPU backend is usable.

    Caches `True` permanently, but re-probes when a prior result was `False` and
    `is_xpu_available()` is now `True` (avoids latching transient init failures).
    """
    global _XPU_TRITON_PROBE_RESULT
    if _XPU_TRITON_PROBE_RESULT is True:
        return True
    if _XPU_TRITON_PROBE_RESULT is False and not is_xpu_available():
        return False
    try:
        import triton.runtime.driver as _drv  # type: ignore[import-not-found]

        active = getattr(_drv, "active", None)
        target_fn = getattr(active, "get_current_target", None)
        if callable(target_fn):
            tgt = target_fn()
            _XPU_TRITON_PROBE_RESULT = str(getattr(tgt, "backend", "")).lower() == "xpu"
            return _XPU_TRITON_PROBE_RESULT
    except Exception:
        pass
    _XPU_TRITON_PROBE_RESULT = False
    return False


def is_triton_device(device: torch.device | str) -> bool:
    """Return True when `device` supports launching ZipSR Triton v3 kernels."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return True
    if dev.type == "xpu" and is_xpu_available() and _triton_xpu_probe_ok():
        return True
    return False


def pin_memory_supported(device: torch.device | str | None = None) -> bool:
    """Return True when pinned host memory allocation is supported for `device`."""
    if device is None:
        return is_accelerator_available()
    dev = torch.device(device)
    if dev.type == "cuda":
        return bool(torch.cuda.is_available())
    if dev.type == "xpu":
        return is_xpu_available()
    return False


def safe_pin_memory(
    t: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> torch.Tensor:
    """Pin CPU tensor `t` when supported for `device`, failing open to plain CPU tensor."""
    if not enabled or t.device.type != "cpu" or t.is_pinned():
        return t
    if not pin_memory_supported(device):
        return t
    try:
        if device is not None and torch.device(device).type == "xpu":
            return t.pin_memory(device=torch.device(device))
        return t.pin_memory()
    except (RuntimeError, TypeError):
        return t
