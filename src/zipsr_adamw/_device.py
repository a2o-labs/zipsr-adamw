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

import weakref
from typing import Any

import torch

_XPU_TRITON_PROBE_RESULT: bool | None = None
_CPU_MIRROR_MESH_CACHE: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_CPU_MIRROR_MESH_FALLBACK: dict[tuple[Any, ...], Any] = {}


def contiguous_stride(shape: tuple[int, ...] | torch.Size) -> tuple[int, ...]:
    """Return row-major contiguous strides for `shape`."""
    n = len(shape)
    if n == 0:
        return ()
    st = [1] * n
    for i in range(n - 2, -1, -1):
        st[i] = st[i + 1] * int(shape[i + 1])
    return tuple(st)


def cpu_mirror_mesh(mesh: Any) -> Any:
    """Return a CPU `DeviceMesh` mirroring `mesh` (0 B accelerator VRAM) for host/DCP DTensors."""
    if mesh is None:
        return None
    if str(getattr(mesh, "device_type", "")) == "cpu":
        return mesh
    try:
        cached = _CPU_MIRROR_MESH_CACHE.get(mesh)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    mesh_t = getattr(mesh, "mesh", None)
    if mesh_t is None:
        return None
    if isinstance(mesh_t, torch.Tensor):
        mesh_cpu = mesh_t.detach().to(device="cpu")
        mesh_key = (tuple(mesh_cpu.shape), tuple(mesh_cpu.reshape(-1).tolist()))
    else:
        mesh_cpu = torch.as_tensor(mesh_t, device="cpu")
        mesh_key = (tuple(mesh_cpu.shape), tuple(mesh_cpu.reshape(-1).tolist()))
    dim_names = getattr(mesh, "mesh_dim_names", None)
    dim_key = tuple(dim_names) if dim_names is not None else None
    fb_key = (mesh_key, dim_key)
    if fb_key in _CPU_MIRROR_MESH_FALLBACK:
        return _CPU_MIRROR_MESH_FALLBACK[fb_key]
    try:
        from torch.distributed.device_mesh import DeviceMesh

        out = DeviceMesh("cpu", mesh_cpu, mesh_dim_names=dim_names)
    except Exception:
        return None
    try:
        _CPU_MIRROR_MESH_CACHE[mesh] = out
    except TypeError:
        _CPU_MIRROR_MESH_FALLBACK[fb_key] = out
    return out


def wrap_host_tensor_for_dtensor(
    local_cpu: torch.Tensor,
    ref_param: torch.Tensor,
    *,
    global_shape: tuple[int, ...] | torch.Size | None = None,
    placements: Any = None,
) -> torch.Tensor:
    """Wrap a CPU local tensor as a `0 B`-VRAM CPU `DTensor` mirroring `ref_param`."""
    mesh = getattr(ref_param, "device_mesh", None)
    pls = getattr(ref_param, "placements", None) if placements is None else placements
    if mesh is None or pls is None:
        return local_cpu
    cpu_mesh = cpu_mirror_mesh(mesh)
    if cpu_mesh is None:
        return local_cpu
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor  # type: ignore[no-redef]
    if global_shape is None:
        g_shape = tuple(int(s) for s in ref_param.shape)
    else:
        g_shape = tuple(int(s) for s in global_shape)
    return DTensor.from_local(
        local_cpu,
        device_mesh=cpu_mesh,
        placements=pls,
        run_check=False,
        shape=torch.Size(g_shape),
        stride=contiguous_stride(g_shape),
    )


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
