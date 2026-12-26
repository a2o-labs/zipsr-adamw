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
"""Zero-fork PyTorch DCP `StorageWriter` / `StorageReader` backed by `io_uring` `O_DIRECT` + FDP.

Coalesces unaligned tensor/slab views into 4096-byte page-aligned `.zslab` extents segregated
by `FDPStreamClass` (`HOT_WEIGHTS`, `OPT_STATE_4BIT`, `EMA_AND_COLD`), keeping `BYTE_IO`
metadata in a separate buffered `.zmeta` sidecar (`METADATA`). Uses a strict pure-JSON
`.metadata` codec (`schema="zipsr.fdp.dcp.v1"`, zero `pickle`), safe basename-only path
confinement, bounds-checked `ctypes.memmove`, and bounded streaming reads.
"""

from __future__ import annotations

import ctypes
import io
import json
import math
import os
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    StorageMeta,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import (
    LoadItemType,
    LoadPlan,
    LoadPlanner,
    SavePlan,
    SavePlanner,
    WriteItem,
    WriteItemType,
)
from torch.distributed.checkpoint.storage import StorageReader, StorageWriter, WriteResult
from torch.futures import Future

from .iouring_fdp import (
    DEFAULT_CHUNK_BYTES,
    ODIRECT_ALIGNMENT_BYTES,
    AlignedBuffer,
    FDPStreamClass,
    IOStats,
    IoUringRing,
    LibUringRing,
    align_up,
    fsync_dir,
    fsync_fd,
    get_system_page_alignment,
    open_io_uring_ring,
    open_stream_file,
    probe_device_io_alignment,
    probe_iouring_fdp_capabilities,
    read_aligned_buffer,
    validate_io_alignment,
    write_aligned_buffer,
)

_METADATA_FILE = ".metadata"
_METADATA_SCHEMA = "zipsr.fdp.dcp.v1"
_INTRA_SLAB_ALIGN = 16


def _resolve_io_alignment(spec: int | Literal["auto"], path: Path) -> int:
    if spec == "auto":
        return probe_device_io_alignment(path)
    return validate_io_alignment(spec)


@dataclass(frozen=True)
class ZSlabLocator:
    """Opaque locator stored in DCP `.metadata` (`WriteResult.storage_data`)."""

    file: str
    slab_offset: int
    unpadded_nbytes: int
    dtype: str
    shape: tuple[int, ...]
    stream_class: int
    is_bytes: bool = False


_STR_TO_DTYPE: dict[str, torch.dtype] = {
    str(dt): dt
    for dt in (
        torch.uint8,
        torch.int8,
        torch.bool,
        torch.int16,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.float32,
        torch.int64,
        torch.float64,
    )
}
_STR_TO_LAYOUT: dict[str, torch.layout] = {str(torch.strided): torch.strided}
_STR_TO_MEMFMT: dict[str, torch.memory_format] = {
    str(mf): mf
    for mf in (
        torch.contiguous_format,
        torch.channels_last,
        torch.preserve_format,
    )
}
_VALID_STREAM_CLASSES: frozenset[int] = frozenset(int(sc) for sc in FDPStreamClass)


def _safe_slab_path(root: Path, fname: str) -> Path:
    """Confine slab/meta filenames strictly to direct children of `root` (anti-ZipSlip)."""
    if not isinstance(fname, str) or not fname or fname in (".", ".."):
        raise ValueError(f"Invalid checkpoint filename: {fname!r}")
    if "/" in fname or "\\" in fname or "\x00" in fname or Path(fname).name != fname:
        raise ValueError(f"Unsafe checkpoint filename (path traversal rejected): {fname!r}")
    root_resolved = root.resolve()
    cand = root_resolved / fname
    if cand.is_symlink():
        raise ValueError(f"Refusing symlink checkpoint artifact: {fname!r}")
    if not cand.resolve().is_relative_to(root_resolved):
        raise ValueError(f"Checkpoint artifact escaped root directory: {fname!r}")
    return cand


def _encode_json_safe(obj: Any, *, field_name: str = "planner_data") -> Any:
    """Strict JSON-safe encoder supporting tuples (`{"__tuple__": [...]}`); fails closed otherwise."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in {field_name}: {obj!r}")
        return obj
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode_json_safe(v, field_name=field_name) for v in obj]}
    if isinstance(obj, list):
        return [_encode_json_safe(v, field_name=field_name) for v in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Non-string dict key in {field_name}: {type(k).__name__}")
            if k == "__tuple__":
                raise ValueError(f"Reserved key '__tuple__' forbidden in {field_name}")
            out[k] = _encode_json_safe(v, field_name=field_name)
        return out
    raise TypeError(
        f"Unsupported non-JSON type in {field_name}: {type(obj).__name__} (pickle disabled)"
    )


def _decode_json_safe(obj: Any, *, field_name: str = "planner_data") -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, list):
        return [_decode_json_safe(v, field_name=field_name) for v in obj]
    if isinstance(obj, dict):
        if len(obj) == 1 and "__tuple__" in obj:
            raw_t = obj["__tuple__"]
            if not isinstance(raw_t, list):
                raise ValueError(f"Malformed __tuple__ payload in {field_name}")
            return tuple(_decode_json_safe(v, field_name=field_name) for v in raw_t)
        return {str(k): _decode_json_safe(v, field_name=field_name) for k, v in obj.items()}
    raise ValueError(f"Invalid JSON value in {field_name}: {type(obj).__name__}")


def _encode_metadata_json(metadata: Metadata, *, io_alignment_bytes: int | None = None) -> bytes:
    """Serialize DCP `Metadata` strictly to versioned pure JSON (`zipsr.fdp.dcp.v1`)."""
    sdm_out: dict[str, Any] = {}
    for key, val in metadata.state_dict_metadata.items():
        if isinstance(val, TensorStorageMetadata):
            p = val.properties
            if str(p.dtype) not in _STR_TO_DTYPE:
                raise ValueError(f"Unsupported tensor dtype in metadata: {p.dtype}")
            if str(p.layout) not in _STR_TO_LAYOUT:
                raise ValueError(f"Unsupported tensor layout in metadata: {p.layout}")
            if str(p.memory_format) not in _STR_TO_MEMFMT:
                raise ValueError(f"Unsupported memory_format in metadata: {p.memory_format}")
            sdm_out[str(key)] = {
                "kind": "tensor",
                "properties": {
                    "dtype": str(p.dtype),
                    "layout": str(p.layout),
                    "requires_grad": bool(p.requires_grad),
                    "memory_format": str(p.memory_format),
                    "pin_memory": bool(p.pin_memory),
                },
                "size": [int(d) for d in val.size],
                "chunks": [
                    {
                        "offsets": [int(o) for o in c.offsets],
                        "sizes": [int(s) for s in c.sizes],
                    }
                    for c in val.chunks
                ],
            }
        elif isinstance(val, BytesStorageMetadata):
            sdm_out[str(key)] = {"kind": "bytes"}
        else:
            raise TypeError(f"Unsupported state_dict_metadata entry: {type(val).__name__}")

    sd_out: list[dict[str, Any]] = []
    if metadata.storage_data is not None:
        if not isinstance(metadata.storage_data, dict):
            raise TypeError(
                f"Expected dict storage_data, got {type(metadata.storage_data).__name__}"
            )
        for idx, loc in metadata.storage_data.items():
            if not isinstance(idx, MetadataIndex) or not isinstance(loc, ZSlabLocator):
                raise TypeError("storage_data must map MetadataIndex -> ZSlabLocator")
            sd_out.append(
                {
                    "index": {
                        "fqn": str(idx.fqn),
                        "offset": [int(x) for x in idx.offset] if idx.offset is not None else None,
                        "idx": int(idx.index) if idx.index is not None else None,
                    },
                    "locator": {
                        "file": str(loc.file),
                        "slab_offset": int(loc.slab_offset),
                        "unpadded_nbytes": int(loc.unpadded_nbytes),
                        "dtype": str(loc.dtype),
                        "shape": [int(d) for d in loc.shape],
                        "stream_class": int(loc.stream_class),
                        "is_bytes": bool(loc.is_bytes),
                    },
                }
            )

    sm_out: dict[str, Any] | None = None
    if metadata.storage_meta is not None:
        sm = metadata.storage_meta
        cid = os.fspath(sm.checkpoint_id) if sm.checkpoint_id is not None else None
        if isinstance(cid, bytes):
            cid = cid.decode("utf-8")
        sm_out = {
            "checkpoint_id": str(cid) if cid is not None else None,
            "save_id": str(sm.save_id) if sm.save_id is not None else None,
            "load_id": str(sm.load_id) if sm.load_id is not None else None,
            "modules": [str(m) for m in (sm.modules or [])],
        }

    doc = {
        "schema": _METADATA_SCHEMA,
        "version": str(metadata.version) if metadata.version is not None else None,
        "io_alignment_bytes": (
            ODIRECT_ALIGNMENT_BYTES
            if io_alignment_bytes is None
            else validate_io_alignment(io_alignment_bytes)
        ),
        "state_dict_metadata": sdm_out,
        "planner_data": _encode_json_safe(metadata.planner_data, field_name="planner_data"),
        "storage_data": sd_out,
        "storage_meta": sm_out,
    }
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _decode_metadata_json_with_alignment(raw: bytes, *, root: Path) -> tuple[Metadata, int | None]:
    """Strictly parse versioned JSON DCP `.metadata` (zero `pickle`) and its IO alignment."""
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != _METADATA_SCHEMA:
        raise ValueError(
            f"Unsupported or corrupt DCP metadata schema: {doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}"
        )
    raw_align = doc.get("io_alignment_bytes")
    manifest_align: int | None = None
    if raw_align is not None:
        manifest_align = validate_io_alignment(raw_align)
    raw_sdm = doc.get("state_dict_metadata")
    if not isinstance(raw_sdm, dict):
        raise ValueError("Invalid state_dict_metadata in JSON metadata")
    sdm: dict[str, TensorStorageMetadata | BytesStorageMetadata] = {}
    for k, entry in raw_sdm.items():
        if not isinstance(k, str) or not isinstance(entry, dict):
            raise ValueError(f"Malformed state_dict_metadata entry for {k!r}")
        kind = entry.get("kind")
        if kind == "bytes":
            sdm[k] = BytesStorageMetadata()
        elif kind == "tensor":
            rp = entry.get("properties")
            rsize = entry.get("size")
            rchunks = entry.get("chunks")
            if (
                not isinstance(rp, dict)
                or not isinstance(rsize, list)
                or not isinstance(rchunks, list)
            ):
                raise ValueError(f"Malformed tensor metadata for {k!r}")
            dt = _STR_TO_DTYPE.get(str(rp.get("dtype")))
            lay = _STR_TO_LAYOUT.get(str(rp.get("layout")))
            mf = _STR_TO_MEMFMT.get(str(rp.get("memory_format")))
            if dt is None or lay is None or mf is None:
                raise ValueError(f"Unsupported tensor properties in metadata for {k!r}: {rp!r}")
            dims = [int(d) for d in rsize]
            if any(d < 0 for d in dims):
                raise ValueError(f"Negative tensor dimension in metadata for {k!r}: {dims}")
            chunks = []
            for ch in rchunks:
                if not isinstance(ch, dict):
                    raise ValueError(f"Malformed chunk metadata for {k!r}")
                offs = [int(o) for o in ch["offsets"]]
                szs = [int(s) for s in ch["sizes"]]
                if any(o < 0 for o in offs) or any(s < 0 for s in szs):
                    raise ValueError(f"Negative chunk bound in metadata for {k!r}")
                chunks.append(ChunkStorageMetadata(offsets=torch.Size(offs), sizes=torch.Size(szs)))
            props = TensorProperties(
                dtype=dt,
                layout=lay,
                requires_grad=bool(rp.get("requires_grad", False)),
                memory_format=mf,
                pin_memory=bool(rp.get("pin_memory", False)),
            )
            sdm[k] = TensorStorageMetadata(properties=props, size=torch.Size(dims), chunks=chunks)
        else:
            raise ValueError(f"Unknown state_dict_metadata kind {kind!r} for {k!r}")

    raw_sd = doc.get("storage_data")
    if not isinstance(raw_sd, list):
        raise ValueError("Invalid storage_data in JSON metadata")
    storage_data: dict[MetadataIndex, ZSlabLocator] = {}
    for row in raw_sd:
        if not isinstance(row, dict):
            raise ValueError("Malformed storage_data row")
        ridx = row.get("index")
        rloc = row.get("locator")
        if not isinstance(ridx, dict) or not isinstance(rloc, dict):
            raise ValueError("Malformed storage_data index/locator")
        raw_off = ridx.get("offset")
        off_sz = torch.Size([int(x) for x in raw_off]) if isinstance(raw_off, list) else None
        if raw_off is not None and off_sz is None:
            raise ValueError("Malformed MetadataIndex offset")
        raw_i = ridx.get("idx")
        midx = MetadataIndex(
            fqn=str(ridx["fqn"]),
            offset=off_sz,
            index=int(raw_i) if raw_i is not None else None,
        )
        fname = rloc.get("file")
        if not isinstance(fname, str):
            raise ValueError(f"Invalid locator filename: {fname!r}")
        _safe_slab_path(root, fname)
        slab_off = int(rloc["slab_offset"])
        unpad = int(rloc["unpadded_nbytes"])
        sc_int = int(rloc["stream_class"])
        is_bytes = bool(rloc.get("is_bytes", False))
        shape_list = rloc.get("shape")
        if not isinstance(shape_list, list):
            raise ValueError(f"Invalid locator shape for {midx.fqn!r}")
        shape_t = tuple(int(d) for d in shape_list)
        if slab_off < 0 or unpad < 0 or sc_int not in _VALID_STREAM_CLASSES:
            raise ValueError(f"Invalid locator bounds/stream for {midx.fqn!r}")
        if any(d < 0 for d in shape_t):
            raise ValueError(f"Negative locator shape dim for {midx.fqn!r}: {shape_t}")
        dt_str = str(rloc["dtype"])
        if not is_bytes:
            dt = _STR_TO_DTYPE.get(dt_str)
            if dt is None:
                raise ValueError(f"Unsupported locator dtype {dt_str!r} for {midx.fqn!r}")
            expected_bytes = math.prod(shape_t) * int(dt.itemsize)
            if expected_bytes != unpad:
                raise ValueError(
                    f"Locator unpadded_nbytes mismatch for {midx.fqn!r}: {unpad} != {expected_bytes}"
                )
        storage_data[midx] = ZSlabLocator(
            file=fname,
            slab_offset=slab_off,
            unpadded_nbytes=unpad,
            dtype=dt_str,
            shape=shape_t,
            stream_class=sc_int,
            is_bytes=is_bytes,
        )

    raw_sm = doc.get("storage_meta")
    storage_meta: StorageMeta | None = None
    if raw_sm is not None:
        if not isinstance(raw_sm, dict):
            raise ValueError("Invalid storage_meta in JSON metadata")
        storage_meta = StorageMeta(
            checkpoint_id=raw_sm.get("checkpoint_id"),
            save_id=raw_sm.get("save_id"),
            load_id=raw_sm.get("load_id"),
            modules=list(raw_sm.get("modules") or []),
        )
    planner_data = _decode_json_safe(doc.get("planner_data"), field_name="planner_data")
    ver = doc.get("version")
    return (
        Metadata(
            state_dict_metadata=sdm,
            planner_data=planner_data,
            storage_data=storage_data,
            storage_meta=storage_meta,
            version=str(ver) if ver is not None else None,
        ),
        manifest_align,
    )


def _decode_metadata_json(raw: bytes, *, root: Path) -> Metadata:
    """Strictly parse and validate versioned JSON DCP `.metadata` (zero `pickle`)."""
    meta, _ = _decode_metadata_json_with_alignment(raw, root=root)
    return meta


def classify_dcp_fqn(fqn: str) -> FDPStreamClass:
    """Classify a DCP key into an NVMe FDP lifetime stream."""
    low = fqn.lower()
    if any(tok in low for tok in ("ema", "shadow", "window_buf", "anchor", "extra_state")):
        return FDPStreamClass.EMA_AND_COLD
    if any(
        tok in low
        for tok in (
            ".m_q",
            ".v_q",
            ".m_scale",
            ".v_scale",
            ".kahan",
            ".codes",
            ".scale",
            "exp_avg",
            "opt_state",
            "optimizer",
            ".state.",
            "state/",
        )
    ):
        return FDPStreamClass.OPT_STATE_4BIT
    return FDPStreamClass.HOT_WEIGHTS


def _current_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        try:
            return int(dist.get_rank())
        except Exception:
            return 0
    return 0


def _is_local_checkpoint_id(checkpoint_id: str | os.PathLike[Any]) -> bool:
    s = os.fspath(checkpoint_id)
    if isinstance(s, bytes):
        s = s.decode("utf-8", errors="ignore")
    return "://" not in s


def _make_done_future(value: Any) -> Future[Any]:
    fut: Future[Any] = Future()
    fut.set_result(value)
    return fut


def _resolve_storage_bytes_slice(item: WriteItem, tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return contiguous CPU tensor for the write item and its original storage ptr."""
    del item
    try:
        src_ptr = int(tensor.untyped_storage().data_ptr())
    except Exception:
        src_ptr = int(tensor.data_ptr())
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.to(device="cpu")
    if not t.is_contiguous():
        t = t.contiguous()
    return t, src_ptr


class ZipSRIOUringFDPStorageWriter(StorageWriter):
    """Zero-fork PyTorch DCP `StorageWriter` using `io_uring` `O_DIRECT` + FDP streams."""

    def __init__(
        self,
        path: str | os.PathLike[Any],
        *,
        prefer_iouring: bool = True,
        prefer_odirect: bool = True,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        staging_buffer_bytes: int = 32 * 1024 * 1024,
        ring_entries: int = 64,
        io_alignment_bytes: int | Literal["auto"] = 4096,
    ) -> None:
        super().__init__()
        self.path: Path = Path(os.fspath(path))
        self.prefer_iouring = bool(prefer_iouring)
        self.prefer_odirect = bool(prefer_odirect)
        self._io_alignment_spec: int | Literal["auto"] = io_alignment_bytes
        self._requested_chunk_bytes = int(chunk_bytes)
        self._requested_staging_bytes = int(staging_buffer_bytes)
        self.io_alignment_bytes: int = _resolve_io_alignment(io_alignment_bytes, self.path)
        eff_align = max(get_system_page_alignment(), self.io_alignment_bytes)
        self.chunk_bytes = max(self.io_alignment_bytes, align_up(chunk_bytes, eff_align))
        self.staging_buffer_bytes = max(self.chunk_bytes, align_up(staging_buffer_bytes, eff_align))
        self.ring_entries = int(ring_entries)
        self.is_coordinator = True
        self._rank = 0
        self._gen_id = uuid.uuid4().hex[:12]
        self._ring: IoUringRing | LibUringRing | None = None
        self._buf: AlignedBuffer | None = None
        self._caps_probed = False
        self._sqe_ws_ok = False
        self._closed = False
        self.stats = IOStats()

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: str | os.PathLike[Any]) -> bool:
        return _is_local_checkpoint_id(checkpoint_id)

    def reset(self, checkpoint_id: str | os.PathLike[Any] | None = None) -> None:
        if checkpoint_id is not None:
            self.path = Path(os.fspath(checkpoint_id))
            if self._io_alignment_spec == "auto":
                new_align = _resolve_io_alignment(self._io_alignment_spec, self.path)
                if new_align != self.io_alignment_bytes:
                    self.io_alignment_bytes = new_align
                    eff_align = max(get_system_page_alignment(), self.io_alignment_bytes)
                    self.chunk_bytes = max(
                        self.io_alignment_bytes, align_up(self._requested_chunk_bytes, eff_align)
                    )
                    self.staging_buffer_bytes = max(
                        self.chunk_bytes, align_up(self._requested_staging_bytes, eff_align)
                    )
                    if self._buf is not None:
                        old_buf = self._buf
                        self._buf = None
                        old_buf.close()
        self._gen_id = uuid.uuid4().hex[:12]
        st = self.stats
        st.backend_used = "uninitialized"
        st.bytes_submitted = 0
        st.bytes_written_aligned = 0
        st.sqe_count = 0
        st.cqe_errors = 0
        st.fsync_ms = 0.0
        st.write_stream_hints_applied = 0
        st.sqe_write_stream_applied = 0
        st.stream_bytes_by_class.clear()
        st.fallback_reasons.clear()

    def set_up_storage_writer(self, is_coordinator: bool, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.is_coordinator = bool(is_coordinator)
        self._rank = _current_rank()
        self.path.mkdir(parents=True, exist_ok=True)
        self._ensure_resources()

    def _ensure_resources(self) -> None:
        if self._closed:
            self._closed = False
        if self._ring is not None and getattr(self._ring, "_closed", False):
            self._ring = None
            self._caps_probed = False
        if not self._caps_probed:
            self._caps_probed = True
            caps = probe_iouring_fdp_capabilities(self.path, read_only=False)
            self._sqe_ws_ok = bool(caps.sqe_write_stream_ok)
            if self.prefer_iouring and caps.io_uring_setup_ok and caps.odirect_ok:
                try:
                    self._ring = open_io_uring_ring(
                        entries=self.ring_entries,
                        allow_sqe_write_stream=caps.sqe_write_stream_ok,
                    )
                except OSError as exc:
                    self._ring = None
                    self.stats.fallback_reasons.append(f"io_uring_init_failed: {exc}")
            elif self.prefer_iouring and not caps.io_uring_setup_ok:
                self.stats.fallback_reasons.append("io_uring_setup_unavailable")
            if self.prefer_odirect and not caps.odirect_ok:
                self.stats.fallback_reasons.append("odirect_unavailable")
        if self._buf is None:
            buf_align = max(get_system_page_alignment(), self.io_alignment_bytes)
            self._buf = AlignedBuffer(self.staging_buffer_bytes, align=buf_align)

    def prepare_local_plan(self, plan: SavePlan) -> SavePlan:
        return plan

    def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:
        return plans

    def _flush_chunk(
        self,
        fd: int,
        file_offset: int,
        nbytes: int,
        *,
        stream_class: FDPStreamClass,
        use_odirect: bool,
        buf: AlignedBuffer,
    ) -> int:
        # Always zero-pad .zslab extents to io_alignment_bytes for cross-mode O_DIRECT reads.
        aligned_len = align_up(nbytes, self.io_alignment_bytes)
        if aligned_len > nbytes:
            buf.zero_range(nbytes, aligned_len)
        return write_aligned_buffer(
            fd,
            buf,
            file_offset,
            aligned_len,
            stream_class=stream_class,
            ring=self._ring if use_odirect else None,
            use_odirect=use_odirect,
            chunk_bytes=self.chunk_bytes,
            stats=self.stats,
            io_align=self.io_alignment_bytes,
        )

    def write_data(self, plan: SavePlan, planner: SavePlanner) -> Future[list[WriteResult]]:
        self._rank = _current_rank()
        self.path.mkdir(parents=True, exist_ok=True)
        self._ensure_resources()
        assert self._buf is not None
        buf = self._buf
        results: list[WriteResult] = []
        used_backends: set[str] = set()

        byte_items: list[WriteItem] = []
        grouped: dict[FDPStreamClass, list[tuple[int, int, WriteItem]]] = {}
        for idx, item in enumerate(plan.items):
            if item.type == WriteItemType.BYTE_IO:
                byte_items.append(item)
                continue
            sc = classify_dcp_fqn(item.index.fqn)
            grouped.setdefault(sc, []).append((0, idx, item))

        if byte_items:
            meta_name = f"rank{self._rank}_g{self._gen_id}_s0.zmeta"
            meta_path = _safe_slab_path(self.path, meta_name)
            mfd = os.open(str(meta_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                cur = 0
                for item in byte_items:
                    raw = planner.resolve_data(item)
                    if isinstance(raw, io.BytesIO):
                        payload = raw.getvalue()
                    elif isinstance(raw, (bytes, bytearray, memoryview)):
                        payload = bytes(raw)
                    else:
                        bio = io.BytesIO()
                        torch.save(raw, bio)
                        payload = bio.getvalue()
                    w = 0
                    while w < len(payload):
                        n = os.pwrite(mfd, payload[w:], cur + w)
                        if n <= 0:
                            raise OSError(f"short write to {meta_path}")
                        w += n
                    self.stats.bytes_submitted += len(payload)
                    self.stats.add_stream_bytes(FDPStreamClass.METADATA, len(payload))
                    loc = ZSlabLocator(
                        file=meta_name,
                        slab_offset=cur,
                        unpadded_nbytes=len(payload),
                        dtype="",
                        shape=(),
                        stream_class=int(FDPStreamClass.METADATA),
                        is_bytes=True,
                    )
                    results.append(
                        WriteResult(index=item.index, size_in_bytes=len(payload), storage_data=loc)
                    )
                    cur += len(payload)
                self.stats.fsync_ms += fsync_fd(mfd)
            finally:
                os.close(mfd)

        for sc in sorted(grouped.keys()):
            entries = grouped[sc]
            resolved_meta: list[tuple[int, int, WriteItem, torch.Tensor]] = []
            for _, orig_idx, item in entries:
                obj = planner.resolve_data(item)
                if not isinstance(obj, torch.Tensor):
                    raise TypeError(f"Expected Tensor for {item.index}, got {type(obj).__name__}")
                t_cpu, s_ptr = _resolve_storage_bytes_slice(item, obj)
                resolved_meta.append((s_ptr, orig_idx, item, t_cpu))
            resolved_meta.sort(key=lambda x: (x[0], x[1]))

            slab_name = f"rank{self._rank}_g{self._gen_id}_s{int(sc)}.zslab"
            slab_path = _safe_slab_path(self.path, slab_name)
            fd, used_odirect, hint_ok = open_stream_file(
                slab_path,
                for_write=True,
                stream_class=sc,
                prefer_odirect=self.prefer_odirect,
            )
            if hint_ok:
                self.stats.write_stream_hints_applied += 1
            if used_odirect and self._ring is not None:
                used_backends.add("io_uring_odirect")
            elif used_odirect:
                used_backends.add("pwrite_odirect")
            else:
                used_backends.add("pwrite_buffered")

            try:
                file_off = 0
                buf_pos = 0
                for _, _, item, t_cpu in resolved_meta:
                    nbytes = int(t_cpu.numel() * t_cpu.element_size())
                    if nbytes == 0:
                        loc = ZSlabLocator(
                            file=slab_name,
                            slab_offset=file_off + buf_pos,
                            unpadded_nbytes=0,
                            dtype=str(t_cpu.dtype),
                            shape=tuple(int(d) for d in t_cpu.shape),
                            stream_class=int(sc),
                            is_bytes=False,
                        )
                        results.append(
                            WriteResult(index=item.index, size_in_bytes=0, storage_data=loc)
                        )
                        continue

                    aligned_off = align_up(buf_pos, _INTRA_SLAB_ALIGN)
                    if aligned_off > buf_pos:
                        buf.zero_range(buf_pos, aligned_off)
                        buf_pos = aligned_off

                    if nbytes <= buf.size:
                        if buf_pos + nbytes > buf.size:
                            flushed = self._flush_chunk(
                                fd,
                                file_off,
                                buf_pos,
                                stream_class=sc,
                                use_odirect=used_odirect,
                                buf=buf,
                            )
                            file_off += flushed
                            buf_pos = 0
                        loc_off = file_off + buf_pos
                        ctypes.memmove(buf.addr + buf_pos, int(t_cpu.data_ptr()), nbytes)
                        buf_pos += nbytes
                    else:
                        if buf_pos > 0:
                            flushed = self._flush_chunk(
                                fd,
                                file_off,
                                buf_pos,
                                stream_class=sc,
                                use_odirect=used_odirect,
                                buf=buf,
                            )
                            file_off += flushed
                            buf_pos = 0
                        loc_off = file_off
                        src_base = int(t_cpu.data_ptr())
                        rem = nbytes
                        src_pos = 0
                        while rem > 0:
                            take = min(buf.size, rem)
                            ctypes.memmove(buf.addr, src_base + src_pos, take)
                            flushed = self._flush_chunk(
                                fd,
                                file_off,
                                take,
                                stream_class=sc,
                                use_odirect=used_odirect,
                                buf=buf,
                            )
                            file_off += flushed
                            src_pos += take
                            rem -= take

                    loc = ZSlabLocator(
                        file=slab_name,
                        slab_offset=loc_off,
                        unpadded_nbytes=nbytes,
                        dtype=str(t_cpu.dtype),
                        shape=tuple(int(d) for d in t_cpu.shape),
                        stream_class=int(sc),
                        is_bytes=False,
                    )
                    results.append(
                        WriteResult(index=item.index, size_in_bytes=nbytes, storage_data=loc)
                    )

                if buf_pos > 0:
                    flushed = self._flush_chunk(
                        fd,
                        file_off,
                        buf_pos,
                        stream_class=sc,
                        use_odirect=used_odirect,
                        buf=buf,
                    )
                    file_off += flushed

                if self._ring is not None and used_odirect:
                    self.stats.fsync_ms += self._ring.submit_fsync(fd, stats=self.stats)
                else:
                    self.stats.fsync_ms += fsync_fd(fd)
            finally:
                os.close(fd)

        if "io_uring_odirect" in used_backends:
            self.stats.backend_used = "io_uring_odirect"
        elif "pwrite_odirect" in used_backends:
            self.stats.backend_used = "pwrite_odirect"
        elif used_backends:
            self.stats.backend_used = "pwrite_buffered"
        else:
            self.stats.backend_used = "metadata_only"

        return _make_done_future(results)

    def finish(self, metadata: Metadata, results: list[list[WriteResult]]) -> None:
        if not self.is_coordinator:
            return
        storage_map: dict[MetadataIndex, ZSlabLocator] = {}
        for rank_res in results:
            for wr in rank_res:
                storage_map[wr.index] = wr.storage_data
        metadata.storage_data = storage_map

        self.path.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path / f"{_METADATA_FILE}.tmp"
        final_path = self.path / _METADATA_FILE
        blob = _encode_metadata_json(metadata, io_alignment_bytes=self.io_alignment_bytes)
        tfd = os.open(str(tmp_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            pos = 0
            while pos < len(blob):
                n = os.pwrite(tfd, blob[pos:], pos)
                if n <= 0:
                    raise OSError(f"short write to {tmp_path}")
                pos += n
            self.stats.fsync_ms += fsync_fd(tfd)
            os.close(tfd)
            tfd = -1
            os.replace(tmp_path, final_path)
            self.stats.fsync_ms += fsync_dir(self.path)
        except BaseException:
            if tfd >= 0:
                os.close(tfd)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._caps_probed = False
        if self._ring is not None:
            ring = self._ring
            self._ring = None
            ring.close()
        if self._buf is not None:
            buf = self._buf
            self._buf = None
            buf.close()

    def __enter__(self) -> ZipSRIOUringFDPStorageWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ZipSRIOUringFDPStorageReader(StorageReader):
    """Zero-fork PyTorch DCP `StorageReader` paired with `ZipSRIOUringFDPStorageWriter`."""

    def __init__(
        self,
        path: str | os.PathLike[Any],
        *,
        prefer_iouring: bool = True,
        prefer_odirect: bool = True,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        ring_entries: int = 64,
        io_alignment_bytes: int | Literal["auto"] = 4096,
    ) -> None:
        super().__init__()
        self.path: Path = Path(os.fspath(path))
        self.prefer_iouring = bool(prefer_iouring)
        self.prefer_odirect = bool(prefer_odirect)
        self._io_alignment_spec: int | Literal["auto"] = io_alignment_bytes
        self._requested_chunk_bytes = int(chunk_bytes)
        self._manifest_io_alignment_bytes: int | None = None
        self.io_alignment_bytes: int = _resolve_io_alignment(io_alignment_bytes, self.path)
        self._probed_io_alignment_bytes: int | None = (
            self.io_alignment_bytes if self._io_alignment_spec == "auto" else None
        )
        eff_align = max(get_system_page_alignment(), self.io_alignment_bytes)
        self.chunk_bytes = max(self.io_alignment_bytes, align_up(chunk_bytes, eff_align))
        self.ring_entries = int(ring_entries)
        self._storage_data: dict[MetadataIndex, ZSlabLocator] = {}
        self._ring: IoUringRing | LibUringRing | None = None
        self._closed = False
        self.stats = IOStats()

    def _apply_alignment(self, new_align: int) -> None:
        self.io_alignment_bytes = validate_io_alignment(new_align)
        eff_align = max(get_system_page_alignment(), self.io_alignment_bytes)
        self.chunk_bytes = max(
            self.io_alignment_bytes, align_up(self._requested_chunk_bytes, eff_align)
        )

    def _reconcile_manifest_alignment(self, manifest_align: int) -> None:
        m_align = validate_io_alignment(manifest_align)
        self._manifest_io_alignment_bytes = m_align
        if self._io_alignment_spec == "auto":
            probed = (
                self._probed_io_alignment_bytes
                if self._probed_io_alignment_bytes is not None
                else self.io_alignment_bytes
            )
            self._apply_alignment(max(probed, m_align))
        elif self._io_alignment_spec == ODIRECT_ALIGNMENT_BYTES:
            if m_align > ODIRECT_ALIGNMENT_BYTES:
                self._apply_alignment(m_align)
        elif self.io_alignment_bytes < m_align:
            warnings.warn(
                f"ZipSRIOUringFDPStorageReader io_alignment_bytes={self.io_alignment_bytes} is smaller "
                f"than checkpoint manifest io_alignment_bytes={m_align}; reads may incur sub-IU overhead.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: str | os.PathLike[Any]) -> bool:
        return _is_local_checkpoint_id(checkpoint_id)

    def reset(self, checkpoint_id: str | os.PathLike[Any] | None = None) -> None:
        if checkpoint_id is not None:
            self.path = Path(os.fspath(checkpoint_id))
        self._manifest_io_alignment_bytes = None
        resolved = _resolve_io_alignment(self._io_alignment_spec, self.path)
        self._probed_io_alignment_bytes = resolved if self._io_alignment_spec == "auto" else None
        self._apply_alignment(resolved)
        self._storage_data = {}
        st = self.stats
        st.backend_used = "uninitialized"
        st.bytes_submitted = 0
        st.bytes_written_aligned = 0
        st.sqe_count = 0
        st.cqe_errors = 0
        st.fsync_ms = 0.0
        st.write_stream_hints_applied = 0
        st.sqe_write_stream_applied = 0
        st.stream_bytes_by_class.clear()
        st.fallback_reasons.clear()

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        del args, kwargs
        meta_path = _safe_slab_path(self.path, _METADATA_FILE)
        meta, manifest_align = _decode_metadata_json_with_alignment(
            meta_path.read_bytes(), root=self.path
        )
        if manifest_align is not None:
            self._reconcile_manifest_alignment(manifest_align)
        return meta

    def set_up_storage_reader(
        self, metadata: Metadata, is_coordinator: bool, *args: Any, **kwargs: Any
    ) -> None:
        del is_coordinator, args, kwargs
        sd = metadata.storage_data
        self._storage_data = dict(sd) if isinstance(sd, dict) else {}
        if self._manifest_io_alignment_bytes is None:
            meta_path = _safe_slab_path(self.path, _METADATA_FILE)
            if meta_path.is_file():
                try:
                    raw_doc = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    raw_doc = None
                if (
                    isinstance(raw_doc, dict)
                    and raw_doc.get("schema") == _METADATA_SCHEMA
                    and raw_doc.get("io_alignment_bytes") is not None
                ):
                    self._reconcile_manifest_alignment(raw_doc["io_alignment_bytes"])
        if self._ring is None and self.prefer_iouring and self.prefer_odirect:
            caps = probe_iouring_fdp_capabilities(self.path, read_only=True)
            if caps.io_uring_setup_ok and caps.odirect_ok:
                try:
                    self._ring = open_io_uring_ring(
                        entries=self.ring_entries, allow_sqe_write_stream=False
                    )
                except OSError:
                    self._ring = None

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        return plans

    def _validate_locator_bounds(self, loc: ZSlabLocator, dt: torch.dtype, key: Any) -> None:
        if loc.slab_offset < 0 or loc.unpadded_nbytes < 0:
            raise ValueError(f"Negative locator bounds for {key!r}: {loc}")
        if any(d < 0 for d in loc.shape):
            raise ValueError(f"Negative locator shape dim for {key!r}: {loc.shape}")
        expected = math.prod(loc.shape) * int(dt.itemsize)
        if expected != loc.unpadded_nbytes:
            raise ValueError(
                f"unpadded_nbytes mismatch for {key!r}: {loc.unpadded_nbytes} != {expected}"
            )

    def _read_tensor_streaming(
        self,
        fd: int,
        fpath: Path,
        loc: ZSlabLocator,
        dt: torch.dtype,
        *,
        used_odirect: bool,
        file_size: int,
        buf: AlignedBuffer,
        key: Any,
    ) -> torch.Tensor:
        self._validate_locator_bounds(loc, dt, key)
        src_t = torch.empty(loc.shape, dtype=dt, device="cpu")
        if loc.unpadded_nbytes == 0:
            return src_t
        if loc.slab_offset + loc.unpadded_nbytes > file_size:
            raise OSError(
                f"Truncated slab {fpath}: need {loc.slab_offset + loc.unpadded_nbytes} > {file_size}"
            )
        read_start = (loc.slab_offset // self.io_alignment_bytes) * self.io_alignment_bytes
        read_end = align_up(loc.slab_offset + loc.unpadded_nbytes, self.io_alignment_bytes)
        dst_base = int(src_t.data_ptr())
        # Cross-mode fallback: buffered unpadded tail shorter than read_end -> buffered os.pread
        # (never call os.pread on an O_DIRECT fd, which fails with EINVAL on Linux).
        if read_end > file_size:
            tail_fd = os.open(str(fpath), os.O_RDONLY) if used_odirect else fd
            try:
                rem = loc.unpadded_nbytes
                src_off = loc.slab_offset
                dst_off = 0
                while rem > 0:
                    take = min(buf.size, rem)
                    raw = os.pread(tail_fd, take, src_off)
                    if len(raw) != take:
                        raise OSError(f"Short buffered read on {fpath}: {len(raw)}/{take}")
                    buf.write_bytes(0, raw)
                    if take > buf.size:
                        raise ValueError("memmove bound exceeded")
                    ctypes.memmove(dst_base + dst_off, buf.addr, take)
                    src_off += take
                    dst_off += take
                    rem -= take
                self.stats.bytes_submitted += loc.unpadded_nbytes
                return src_t
            finally:
                if used_odirect:
                    os.close(tail_fd)

        # Bounded streaming read via reusable AlignedBuffer(chunk_bytes) (no 2x RAM spike).
        win_start = read_start
        data_end = loc.slab_offset + loc.unpadded_nbytes
        while win_start < read_end:
            span = min(buf.size, read_end - win_start)
            read_aligned_buffer(
                fd,
                buf,
                win_start,
                span,
                ring=self._ring if used_odirect else None,
                use_odirect=used_odirect,
                chunk_bytes=self.chunk_bytes,
                stats=self.stats,
                io_align=self.io_alignment_bytes,
            )
            ov_start = max(loc.slab_offset, win_start)
            ov_end = min(data_end, win_start + span)
            if ov_end > ov_start:
                buf_off = ov_start - win_start
                dst_off = ov_start - loc.slab_offset
                take = ov_end - ov_start
                if (
                    buf_off < 0
                    or buf_off + take > buf.size
                    or dst_off < 0
                    or dst_off + take > loc.unpadded_nbytes
                ):
                    raise ValueError(
                        f"memmove bounds violation for {key!r}: buf_off={buf_off} take={take} cap={buf.size}"
                    )
                ctypes.memmove(dst_base + dst_off, buf.addr + buf_off, take)
            win_start += span
        return src_t

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        by_file: dict[str, list[tuple[Any, ZSlabLocator]]] = {}
        for req in plan.items:
            loc = self._storage_data.get(req.storage_index)
            if loc is None:
                raise KeyError(f"Missing ZSlabLocator for {req.storage_index}")
            _safe_slab_path(self.path, loc.file)
            by_file.setdefault(loc.file, []).append((req, loc))

        used_backends: set[str] = set()
        buf: AlignedBuffer | None = None
        try:
            for fname, entries in by_file.items():
                fpath = _safe_slab_path(self.path, fname)
                if entries[0][1].is_bytes:
                    fd = os.open(str(fpath), os.O_RDONLY)
                    try:
                        for req, loc in entries:
                            assert req.type == LoadItemType.BYTE_IO
                            if loc.slab_offset < 0 or loc.unpadded_nbytes < 0:
                                raise ValueError(f"Negative .zmeta bounds for {req.storage_index}")
                            raw = os.pread(fd, loc.unpadded_nbytes, loc.slab_offset)
                            if len(raw) != loc.unpadded_nbytes:
                                raise OSError(
                                    f"Short .zmeta read on {fpath}: {len(raw)}/{loc.unpadded_nbytes}"
                                )
                            self.stats.bytes_submitted += len(raw)
                            planner.load_bytes(req, io.BytesIO(raw))
                    finally:
                        os.close(fd)
                    continue

                fd, used_odirect, _ = open_stream_file(
                    fpath,
                    for_write=False,
                    stream_class=FDPStreamClass(entries[0][1].stream_class),
                    prefer_odirect=self.prefer_odirect,
                )
                try:
                    file_size = int(os.fstat(fd).st_size)
                    if buf is None:
                        buf_align = max(get_system_page_alignment(), self.io_alignment_bytes)
                        buf = AlignedBuffer(self.chunk_bytes, align=buf_align)
                    if used_odirect and self._ring is not None:
                        used_backends.add("io_uring_odirect")
                    elif used_odirect:
                        used_backends.add("pwrite_odirect")
                    else:
                        used_backends.add("pwrite_buffered")
                    for req, loc in entries:
                        assert req.type == LoadItemType.TENSOR
                        dt = _STR_TO_DTYPE.get(loc.dtype)
                        if dt is None:
                            raise ValueError(
                                f"Unsupported stored dtype={loc.dtype!r} for {req.storage_index}"
                            )
                        src_t = self._read_tensor_streaming(
                            fd,
                            fpath,
                            loc,
                            dt,
                            used_odirect=used_odirect,
                            file_size=file_size,
                            buf=buf,
                            key=req.storage_index,
                        )
                        view = src_t
                        for dim, (off, length) in enumerate(
                            zip(req.storage_offsets, req.lengths, strict=True)
                        ):
                            if off != 0 or length != view.size(dim):
                                view = view.narrow(dim, off, length)
                        target = planner.resolve_tensor(req)
                        target.copy_(view)
                        planner.commit_tensor(req, target)
                finally:
                    os.close(fd)
        finally:
            if buf is not None:
                buf.close()

        if "io_uring_odirect" in used_backends:
            self.stats.backend_used = "io_uring_odirect"
        elif "pwrite_odirect" in used_backends:
            self.stats.backend_used = "pwrite_odirect"
        elif used_backends:
            self.stats.backend_used = "pwrite_buffered"
        else:
            self.stats.backend_used = "metadata_only"

        return _make_done_future(None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ring is not None:
            ring = self._ring
            self._ring = None
            ring.close()

    def __enter__(self) -> ZipSRIOUringFDPStorageReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


ZipSRFDPStorageWriter = ZipSRIOUringFDPStorageWriter
ZipSRFDPStorageReader = ZipSRIOUringFDPStorageReader

__all__ = [
    "ZSlabLocator",
    "ZipSRFDPStorageReader",
    "ZipSRFDPStorageWriter",
    "ZipSRIOUringFDPStorageReader",
    "ZipSRIOUringFDPStorageWriter",
    "classify_dcp_fqn",
]
