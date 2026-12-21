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
"""Flattened tensor bucket packing & lazy SGLang IPC helpers (`M2.3` `v0.2.0.dev10`).

Zero eager dependency on `sglang` or `vllm`. Matches SGLang's `FlattenedTensorMetadata` /
`FlattenedTensorBucket` contract with mixed-dtype byte alignment and safe allocator-segment
toggling for CUDA IPC shareability.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch


def _dtype_elem_size(dtype: torch.dtype) -> int:
    try:
        return max(1, int(torch.empty((), dtype=dtype).element_size()))
    except Exception:
        return 1


@dataclass(frozen=True)
class FlattenedTensorMetadata:
    """Per-tensor slice metadata matching SGLang `FlattenedTensorMetadata`."""

    name: str
    shape: torch.Size
    dtype: torch.dtype
    start_idx: int
    end_idx: int
    numel: int


class ZipSRFlattenedTensorBucket:
    """Pure-PyTorch multi-dtype aligned flattened uint8 tensor bucket."""

    supports_multi_dtypes: bool = True

    def __init__(
        self,
        named_tensors: Sequence[tuple[str, torch.Tensor]]
        | Iterable[tuple[str, torch.Tensor]]
        | None = None,
        flattened_tensor: torch.Tensor | None = None,
        metadata: list[FlattenedTensorMetadata] | None = None,
    ) -> None:
        if named_tensors is not None:
            items = list(named_tensors)
            if not items:
                raise ValueError("Cannot create empty tensor bucket")
            dev: torch.device | None = None
            chunks: list[torch.Tensor] = []
            meta_out: list[FlattenedTensorMetadata] = []
            offset = 0
            for name, raw_t in items:
                if dev is None:
                    dev = raw_t.device
                elif raw_t.device != dev:
                    raise ValueError(
                        f"Mixed devices in ZipSRFlattenedTensorBucket: got {dev} and {raw_t.device} ({name!r})"
                    )
                t_c = raw_t.detach().contiguous()
                elem_sz = _dtype_elem_size(t_c.dtype)
                pad = (elem_sz - (offset % elem_sz)) % elem_sz
                if pad > 0:
                    chunks.append(torch.zeros(pad, dtype=torch.uint8, device=dev))
                    offset += pad
                numel = int(t_c.numel())
                nbytes = numel * elem_sz if numel > 0 else 0
                start_idx = offset
                end_idx = offset + nbytes
                if nbytes > 0:
                    chunks.append(t_c.reshape(-1).view(torch.uint8))
                meta_out.append(
                    FlattenedTensorMetadata(
                        name=str(name),
                        shape=torch.Size(t_c.shape),
                        dtype=t_c.dtype,
                        start_idx=start_idx,
                        end_idx=end_idx,
                        numel=numel,
                    )
                )
                offset = end_idx
            assert dev is not None
            self._flattened_tensor: torch.Tensor = (
                torch.cat(chunks, dim=0)
                if chunks
                else torch.empty(0, dtype=torch.uint8, device=dev)
            )
            self._metadata: list[FlattenedTensorMetadata] = meta_out
            return

        if flattened_tensor is None or metadata is None:
            raise ValueError(
                "ZipSRFlattenedTensorBucket requires either named_tensors or both flattened_tensor and metadata"
            )
        buf = flattened_tensor.reshape(-1)
        if buf.dtype != torch.uint8:
            raise ValueError(f"flattened_tensor must have dtype torch.uint8, got {buf.dtype}")
        for m in metadata:
            elem_sz = _dtype_elem_size(m.dtype)
            if m.start_idx < 0 or m.end_idx < m.start_idx or m.end_idx > buf.numel():
                raise ValueError(
                    f"Invalid slice bounds [{m.start_idx}, {m.end_idx}) for buffer len {buf.numel()} ({m.name!r})"
                )
            if m.numel > 0:
                if m.start_idx % elem_sz != 0:
                    raise ValueError(
                        f"Unaligned start_idx={m.start_idx} for dtype={m.dtype} (align={elem_sz}) on {m.name!r}"
                    )
                if (m.end_idx - m.start_idx) != m.numel * elem_sz:
                    raise ValueError(
                        f"Byte span {m.end_idx - m.start_idx} != numel*elem_sz ({m.numel * elem_sz}) on {m.name!r}"
                    )
        self._flattened_tensor = buf
        self._metadata = list(metadata)

    def get_flattened_tensor(self) -> torch.Tensor:
        return self._flattened_tensor

    def get_metadata(self) -> list[FlattenedTensorMetadata]:
        return list(self._metadata)

    def reconstruct_tensors(self) -> list[tuple[str, torch.Tensor]]:
        out: list[tuple[str, torch.Tensor]] = []
        dev = self._flattened_tensor.device
        for m in self._metadata:
            if m.numel == 0:
                out.append((m.name, torch.empty(m.shape, dtype=m.dtype, device=dev)))
            else:
                sl = self._flattened_tensor[m.start_idx : m.end_idx].view(m.dtype).reshape(m.shape)
                out.append((m.name, sl))
        return out

    @classmethod
    def empty(
        cls,
        names: Sequence[str],
        dtypes: Sequence[torch.dtype],
        shapes: Sequence[tuple[int, ...] | torch.Size],
        device: torch.device | str,
    ) -> ZipSRFlattenedTensorBucket:
        if not (len(names) == len(dtypes) == len(shapes)):
            raise ValueError("names, dtypes, and shapes must have identical lengths")
        if len(names) == 0:
            raise ValueError("Cannot create empty tensor bucket")
        offset = 0
        meta_out: list[FlattenedTensorMetadata] = []
        for name, dt, sh in zip(names, dtypes, shapes, strict=True):
            shape_t = torch.Size(tuple(int(d) for d in sh))
            if any(d < 0 for d in shape_t):
                raise ValueError(f"Negative dimension in shape {tuple(shape_t)} for {name!r}")
            numel = 1
            for d in shape_t:
                numel *= d
            elem_sz = _dtype_elem_size(dt)
            pad = (elem_sz - (offset % elem_sz)) % elem_sz
            offset += pad
            nbytes = numel * elem_sz if numel > 0 else 0
            meta_out.append(
                FlattenedTensorMetadata(
                    name=str(name),
                    shape=shape_t,
                    dtype=dt,
                    start_idx=offset,
                    end_idx=offset + nbytes,
                    numel=numel,
                )
            )
            offset += nbytes
        buf = torch.empty(offset, dtype=torch.uint8, device=device)
        return cls(flattened_tensor=buf, metadata=meta_out)


@contextlib.contextmanager
def _ipc_shareable_allocations() -> Iterator[None]:
    """Temporarily disable `expandable_segments` during IPC-shareable bucket allocation."""
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if not callable(getter) or not callable(setter):
        yield
        return
    try:
        orig = str(getter())
    except Exception:
        yield
        return
    if "expandable_segments:True" not in orig:
        yield
        return
    patched = orig.replace("expandable_segments:True", "expandable_segments:False")
    try:
        setter(patched)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            setter(orig)
        except Exception:
            pass


def resolve_sglang_bucket_primitives() -> tuple[Any | None, Any | None]:
    """Lazily resolve `(FlattenedTensorBucket, MultiprocessingSerializer)` from SGLang."""
    bucket_cls: Any | None = None
    try:
        from sglang.srt.weight_sync.tensor_bucket import (  # type: ignore[import-not-found]
            FlattenedTensorBucket as _SGBucket,
        )

        bucket_cls = _SGBucket
    except Exception:
        try:
            from sglang.srt.model_executor.model_runner import (  # type: ignore[import-not-found]
                FlattenedTensorBucket as _SGLegacyBucket,
            )

            bucket_cls = _SGLegacyBucket
        except Exception:
            bucket_cls = None

    serializer_cls: Any | None = None
    try:
        from sglang.srt.utils import (  # type: ignore[import-not-found]
            MultiprocessingSerializer as _SGSerializer,
        )

        serializer_cls = _SGSerializer
    except Exception:
        serializer_cls = None

    return bucket_cls, serializer_cls


def pack_flattened_bucket_payloads(
    named_tensors: Sequence[tuple[str, torch.Tensor]] | Iterable[tuple[str, torch.Tensor]],
    *,
    prefer_sglang: bool = True,
    serialize: bool = True,
) -> tuple[list[Any], list[dict[str, Any]], bool]:
    """Pack `(name, tensor)` pairs into flattened bucket payloads.

    Returns `(payloads, keep_alive, used_sglang_native)`.
    """
    items = list(named_tensors)
    if not items:
        raise ValueError("Cannot create empty tensor bucket")

    if prefer_sglang:
        sg_bucket_cls, sg_serializer_cls = resolve_sglang_bucket_primitives()
    else:
        sg_bucket_cls, sg_serializer_cls = None, None

    used_sglang_native = sg_bucket_cls is not None
    bucket_cls: type[Any] = (
        sg_bucket_cls if sg_bucket_cls is not None else ZipSRFlattenedTensorBucket
    )

    if getattr(bucket_cls, "supports_multi_dtypes", False):
        groups: list[list[tuple[str, torch.Tensor]]] = [items]
    else:
        by_dtype: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
        for name, t in items:
            by_dtype.setdefault(t.dtype, []).append((name, t))
        groups = list(by_dtype.values())

    payloads: list[Any] = []
    keep_alive: list[dict[str, Any]] = []
    with _ipc_shareable_allocations():
        for grp in groups:
            bucket = bucket_cls(named_tensors=grp)
            data = {
                "flattened_tensor": bucket.get_flattened_tensor(),
                "metadata": bucket.get_metadata(),
            }
            keep_alive.append(data)
            if prefer_sglang and serialize and sg_serializer_cls is not None:
                # Serialize the FlattenedTensorBucket instance expected by SGLang TpModelWorker.
                payloads.append(sg_serializer_cls.serialize(bucket, output_str=True))
            else:
                payloads.append(data)

    return payloads, keep_alive, used_sglang_native


__all__ = [
    "FlattenedTensorMetadata",
    "ZipSRFlattenedTensorBucket",
    "_ipc_shareable_allocations",
    "pack_flattened_bucket_payloads",
    "resolve_sglang_bucket_primitives",
]
