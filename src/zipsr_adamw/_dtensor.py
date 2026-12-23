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
"""Shared duck-typed DTensor helpers used across optimizer, kernels, and integrations.

Zero eager `torch.distributed.tensor` import at module load time so bare CPU-only
imports stay fast and dependency-light.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def is_dtensor(t: Any) -> bool:
    """Return True if `t` exposes PyTorch `DTensor` mesh/placement attributes."""
    return hasattr(t, "device_mesh") and hasattr(t, "placements")


def _import_dtensor() -> Any:
    """Import `DTensor` supporting both PyTorch 2.6+ (`tensor`) and 2.4 (`_tensor`)."""
    try:
        from torch.distributed.tensor import DTensor

        return DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor as _LegacyDTensor

        return _LegacyDTensor


def is_shard_placement(pl: Any) -> bool:
    """Return True for PyTorch `Shard` or `_StridedShard` placements."""
    return type(pl).__name__ in ("Shard", "_StridedShard")


def has_non_dim0_shard(placements: Any) -> bool:
    """Return True if any shard placement splits a dimension other than `0`."""
    return any(is_shard_placement(pl) and int(pl.dim) != 0 for pl in placements)


def unwrap_local(t: torch.Tensor) -> torch.Tensor:
    """Return the rank-local tensor backing `t` (or `t` itself for plain tensors)."""
    if hasattr(t, "to_local"):
        return t.to_local()
    return t


def _contiguous_stride(shape: Sequence[int]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * int(shape[idx + 1])
    return tuple(strides)


def global_shape(t: torch.Tensor) -> tuple[int, ...]:
    """Return the canonical global tensor shape, honoring sentinel logical-shape metadata."""
    from .core.runtime_meta import get_logical_shape

    raw_log = get_logical_shape(t)
    if unwrap_local(t).numel() == 0 and raw_log:
        return tuple(int(d) for d in raw_log)
    return tuple(int(d) for d in t.shape)


def wrap_like_dtensor(
    local: torch.Tensor,
    template: torch.Tensor,
    *,
    shape: Sequence[int] | torch.Size | None = None,
    stride: Sequence[int] | None = None,
    to_template_device: bool = True,
) -> torch.Tensor:
    """Wrap `local` as a `DTensor` matching `template`'s mesh/placements when applicable."""
    if not is_dtensor(template):
        return local
    DTensor = _import_dtensor()

    if shape is None:
        g_shape = torch.Size(template.shape)
        g_stride = (
            tuple(int(s) for s in template.stride())
            if stride is None
            else tuple(int(s) for s in stride)
        )
    else:
        g_shape = torch.Size(int(d) for d in shape)
        g_stride = _contiguous_stride(g_shape) if stride is None else tuple(int(s) for s in stride)

    wrapped: torch.Tensor = DTensor.from_local(
        local,
        device_mesh=template.device_mesh,  # type: ignore[attr-defined]
        placements=template.placements,  # type: ignore[attr-defined]
        run_check=False,
        shape=g_shape,
        stride=g_stride,
    )
    if to_template_device:
        wrapped = wrapped.to(template.device)
    return wrapped


def as_cpu_mirror_dtensor(t: torch.Tensor) -> torch.Tensor:
    """Return a CPU-backed tensor mirroring `t`'s DTensor mesh/placements metadata."""
    if not is_dtensor(t):
        return t.detach().cpu() if t.device.type != "cpu" else t.detach()
    local_cpu = unwrap_local(t).detach()
    if local_cpu.device.type != "cpu":
        local_cpu = local_cpu.cpu()
    DTensor = _import_dtensor()

    return DTensor.from_local(
        local_cpu,
        device_mesh=t.device_mesh,  # type: ignore[attr-defined]
        placements=t.placements,  # type: ignore[attr-defined]
        run_check=False,
        shape=t.shape,
        stride=t.stride(),
    )
