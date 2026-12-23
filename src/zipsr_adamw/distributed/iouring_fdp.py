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
"""Pure-Python Linux `io_uring` `O_DIRECT` + NVMe FDP write-stream wrapper.

Zero external C extensions or header dependencies: invokes Linux x86_64 syscalls
(`425` `io_uring_setup`, `426` `io_uring_enter`, `427` `io_uring_register`) via
`ctypes` and `mmap`, matching `linux/io_uring.h` (verified against kernel 6.18).
Gracefully falls back from `io_uring_odirect` -> `pwrite_odirect` -> `pwrite_buffered`.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import mmap
import os
import platform
import tempfile
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

# Default alignment for O_DIRECT file offsets, transfer lengths, and host buffers.
ODIRECT_ALIGNMENT_BYTES: int = 4096
DEFAULT_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB
_MIN_SQE_WRITE_STREAM_KERNEL: tuple[int, int] = (6, 16)

# Linux x86_64 io_uring syscall numbers.
SYS_IO_URING_SETUP: int = 425
SYS_IO_URING_ENTER: int = 426
SYS_IO_URING_REGISTER: int = 427

# linux/fcntl.h write-life hints (F_LINUX_SPECIFIC_BASE = 1024).
F_GET_RW_HINT: int = 1035
F_SET_RW_HINT: int = 1036
F_GET_FILE_RW_HINT: int = 1037
F_SET_FILE_RW_HINT: int = 1038

RWH_WRITE_LIFE_NOT_SET: int = 0
RWH_WRITE_LIFE_NONE: int = 1
RWH_WRITE_LIFE_SHORT: int = 2
RWH_WRITE_LIFE_MEDIUM: int = 3
RWH_WRITE_LIFE_LONG: int = 4
RWH_WRITE_LIFE_EXTREME: int = 5

# linux/io_uring.h opcodes, ring offsets, feature/enter flags.
IORING_OP_FSYNC: int = 3
IORING_OP_READ: int = 22
IORING_OP_WRITE: int = 23

IORING_OFF_SQ_RING: int = 0
IORING_OFF_CQ_RING: int = 0x08000000
IORING_OFF_SQES: int = 0x10000000

IORING_ENTER_GETEVENTS: int = 1
IORING_FEAT_SINGLE_MMAP: int = 1

_O_DIRECT: int = int(getattr(os, "O_DIRECT", 0o0040000))


class FDPStreamClass(IntEnum):
    """NVMe FDP / Linux write-life placement class for checkpoint extents."""

    METADATA = 0
    HOT_WEIGHTS = 1
    OPT_STATE_4BIT = 2
    EMA_AND_COLD = 3

    @property
    def write_life_hint(self) -> int:
        if self is FDPStreamClass.HOT_WEIGHTS:
            return RWH_WRITE_LIFE_SHORT
        if self is FDPStreamClass.OPT_STATE_4BIT:
            return RWH_WRITE_LIFE_MEDIUM
        if self is FDPStreamClass.EMA_AND_COLD:
            return RWH_WRITE_LIFE_LONG
        return RWH_WRITE_LIFE_NOT_SET


class IoSqringOffsets(ctypes.Structure):
    _fields_ = [
        ("head", ctypes.c_uint32),
        ("tail", ctypes.c_uint32),
        ("ring_mask", ctypes.c_uint32),
        ("ring_entries", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dropped", ctypes.c_uint32),
        ("array", ctypes.c_uint32),
        ("resv1", ctypes.c_uint32),
        ("user_addr", ctypes.c_uint64),
    ]


class IoCqringOffsets(ctypes.Structure):
    _fields_ = [
        ("head", ctypes.c_uint32),
        ("tail", ctypes.c_uint32),
        ("ring_mask", ctypes.c_uint32),
        ("ring_entries", ctypes.c_uint32),
        ("overflow", ctypes.c_uint32),
        ("cqes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("resv1", ctypes.c_uint32),
        ("user_addr", ctypes.c_uint64),
    ]


class IoUringParams(ctypes.Structure):
    _fields_ = [
        ("sq_entries", ctypes.c_uint32),
        ("cq_entries", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("sq_thread_cpu", ctypes.c_uint32),
        ("sq_thread_idle", ctypes.c_uint32),
        ("features", ctypes.c_uint32),
        ("wq_fd", ctypes.c_uint32),
        ("resv", ctypes.c_uint32 * 3),
        ("sq_off", IoSqringOffsets),
        ("cq_off", IoCqringOffsets),
    ]


class IoUringSqe(ctypes.Structure):
    """64-byte `struct io_uring_sqe` (Linux 6.16+ layout with `write_stream` at offset 44)."""

    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("ioprio", ctypes.c_uint16),
        ("fd", ctypes.c_int32),
        ("off", ctypes.c_uint64),
        ("addr", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("rw_flags", ctypes.c_uint32),
        ("user_data", ctypes.c_uint64),
        ("buf_index", ctypes.c_uint16),
        ("personality", ctypes.c_uint16),
        ("write_stream", ctypes.c_uint8),
        ("__pad4", ctypes.c_uint8 * 3),
        ("addr3", ctypes.c_uint64),
        ("__pad2", ctypes.c_uint64),
    ]


class IoUringCqe(ctypes.Structure):
    _fields_ = [
        ("user_data", ctypes.c_uint64),
        ("res", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


def align_up(n: int, align: int = ODIRECT_ALIGNMENT_BYTES) -> int:
    """Round `n` upward to the next multiple of `align`."""
    if align <= 1:
        return int(n)
    return ((int(n) + align - 1) // align) * align


def is_page_aligned(
    ptr: int,
    nbytes: int,
    offset: int,
    align: int = ODIRECT_ALIGNMENT_BYTES,
) -> bool:
    """Return `True` iff buffer pointer, transfer length, and file offset are aligned."""
    return (ptr % align == 0) and (nbytes % align == 0) and (offset % align == 0)


class AlignedBuffer:
    """4096-byte aligned anonymous `mmap` scratch buffer with safe deterministic cleanup."""

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError(f"AlignedBuffer size must be > 0, got {size}")
        self.size: int = align_up(size, ODIRECT_ALIGNMENT_BYTES)
        self._mm: mmap.mmap | None = mmap.mmap(
            -1,
            self.size,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        arr_t = ctypes.c_char * self.size
        self._view: Any = arr_t.from_buffer(self._mm)
        self.addr: int = ctypes.addressof(self._view)
        self._closed: bool = False

    @property
    def mm(self) -> mmap.mmap:
        if self._mm is None or self._closed:
            raise RuntimeError("AlignedBuffer is closed.")
        return self._mm

    def write_bytes(self, dst_offset: int, data: bytes | bytearray | memoryview) -> int:
        n = len(data)
        if dst_offset < 0 or dst_offset + n > self.size:
            raise ValueError(f"write_bytes out of bounds: off={dst_offset} len={n} cap={self.size}")
        self.mm[dst_offset : dst_offset + n] = data
        return n

    def zero_range(self, start: int, end: int) -> None:
        if start < 0 or end > self.size or start > end:
            raise ValueError(f"zero_range out of bounds: [{start}, {end}) cap={self.size}")
        if end > start:
            self.mm[start:end] = b"\x00" * (end - start)

    def read_bytes(self, src_offset: int, nbytes: int) -> bytes:
        if src_offset < 0 or src_offset + nbytes > self.size:
            raise ValueError(
                f"read_bytes out of bounds: off={src_offset} len={nbytes} cap={self.size}"
            )
        return bytes(self.mm[src_offset : src_offset + nbytes])

    def memoryview(self) -> memoryview:
        if self._closed or self._mm is None:
            raise RuntimeError("AlignedBuffer is closed.")
        return memoryview(self._view)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._view = None
        if self._mm is not None:
            mm = self._mm
            self._mm = None
            mm.close()

    def __enter__(self) -> AlignedBuffer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass
class IOStats:
    """Exact IO telemetry collected by a ring or DCP writer/reader session."""

    backend_used: str = "uninitialized"
    bytes_submitted: int = 0
    bytes_written_aligned: int = 0
    sqe_count: int = 0
    cqe_errors: int = 0
    fsync_ms: float = 0.0
    write_stream_hints_applied: int = 0
    sqe_write_stream_applied: int = 0
    stream_bytes_by_class: dict[str, int] = field(default_factory=dict)
    fallback_reasons: list[str] = field(default_factory=list)

    def add_stream_bytes(self, stream_class: FDPStreamClass, nbytes: int) -> None:
        key = stream_class.name
        self.stream_bytes_by_class[key] = self.stream_bytes_by_class.get(key, 0) + int(nbytes)


@dataclass(frozen=True)
class IOUringFDPCapabilities:
    """Host capability snapshot returned by `probe_iouring_fdp_capabilities()`."""

    system: str
    machine: str
    kernel_release: str
    kernel_major_minor: tuple[int, int]
    io_uring_disabled: int | None
    io_uring_setup_ok: bool
    odirect_ok: bool
    rw_hint_ok: bool
    sqe_write_stream_ok: bool
    recommended_backend: str
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "machine": self.machine,
            "kernel_release": self.kernel_release,
            "kernel_major_minor": list(self.kernel_major_minor),
            "io_uring_disabled": self.io_uring_disabled,
            "io_uring_setup_ok": self.io_uring_setup_ok,
            "odirect_ok": self.odirect_ok,
            "rw_hint_ok": self.rw_hint_ok,
            "sqe_write_stream_ok": self.sqe_write_stream_ok,
            "recommended_backend": self.recommended_backend,
            "notes": list(self.notes),
        }


def _parse_kernel_major_minor(release: str) -> tuple[int, int]:
    parts = release.split(".")
    try:
        return int(parts[0]), int(parts[1].split("-")[0])
    except (IndexError, ValueError):
        return (0, 0)


def _read_io_uring_disabled() -> int | None:
    p = Path("/proc/sys/kernel/io_uring_disabled")
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _load_libc() -> Any:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _is_supported_linux_x86_64() -> bool:
    return platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")


def apply_fd_write_life_hint(fd: int, stream_class: FDPStreamClass) -> bool:
    """Apply `F_SET_RW_HINT` (or `F_SET_FILE_RW_HINT`) to `fd`; returns `True` if accepted."""
    hint_val = int(stream_class.write_life_hint)
    if hint_val <= 0 or platform.system() != "Linux":
        return False
    buf = ctypes.c_uint64(hint_val)
    raw_buf = bytes(buf)
    for cmd in (F_SET_RW_HINT, F_SET_FILE_RW_HINT):
        try:
            fcntl.fcntl(fd, cmd, raw_buf)
            return True
        except OSError:
            continue
    return False


def open_stream_file(
    path: str | Path,
    *,
    for_write: bool,
    stream_class: FDPStreamClass = FDPStreamClass.METADATA,
    prefer_odirect: bool = True,
) -> tuple[int, bool, bool]:
    """Open file with optional `O_DIRECT` + write-life hint. Returns `(fd, odirect, hint_ok)`."""
    flags = (os.O_RDWR | os.O_CREAT | os.O_TRUNC) if for_write else os.O_RDONLY
    use_odirect = bool(prefer_odirect and stream_class is not FDPStreamClass.METADATA)
    mode = 0o600
    used_odirect = False
    fd = -1
    if use_odirect and hasattr(os, "O_DIRECT"):
        try:
            fd = os.open(str(path), flags | _O_DIRECT, mode)
            used_odirect = True
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
    if fd < 0:
        fd = os.open(str(path), flags, mode)
    hint_ok = apply_fd_write_life_hint(fd, stream_class) if for_write else False
    return fd, used_odirect, hint_ok


def fsync_fd(fd: int) -> float:
    """Call `os.fsync(fd)` and return elapsed milliseconds."""
    t0 = time.perf_counter()
    os.fsync(fd)
    return (time.perf_counter() - t0) * 1000.0


def fsync_dir(path: str | Path) -> float:
    """Open directory `O_RDONLY` and `os.fsync` it; return elapsed milliseconds."""
    t0 = time.perf_counter()
    dfd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return (time.perf_counter() - t0) * 1000.0


class IoUringRing:
    """Minimal pure-Python Linux `io_uring` ring supporting READ, WRITE, and FSYNC."""

    def __init__(self, entries: int = 64, *, allow_sqe_write_stream: bool = True) -> None:
        if not _is_supported_linux_x86_64():
            raise OSError(errno.ENOSYS, "Pure-Python io_uring requires Linux x86_64")
        if entries < 1 or (entries & (entries - 1)) != 0:
            raise ValueError(f"entries must be a positive power of 2, got {entries}")
        self._libc = _load_libc()
        self._closed = False
        self._kver = _parse_kernel_major_minor(platform.release())
        self.allow_sqe_write_stream = bool(
            allow_sqe_write_stream and self._kver >= _MIN_SQE_WRITE_STREAM_KERNEL
        )
        self.sq_mm: mmap.mmap | None = None
        self.cq_mm: mmap.mmap | None = None
        self.sqes_mm: mmap.mmap | None = None
        self._sq_view: Any = None
        self._cq_view: Any = None
        self._sqes_view: Any = None

        params = IoUringParams()
        ctypes.set_errno(0)
        ring_fd = int(
            self._libc.syscall(
                ctypes.c_long(SYS_IO_URING_SETUP),
                ctypes.c_uint32(entries),
                ctypes.byref(params),
            )
        )
        if ring_fd < 0:
            err = ctypes.get_errno() or errno.EPERM
            raise OSError(err, f"io_uring_setup failed: {os.strerror(err)}")
        self.ring_fd: int = ring_fd
        self.params: IoUringParams = params
        try:
            sq_ring_sz = params.sq_off.array + params.sq_entries * ctypes.sizeof(ctypes.c_uint32)
            cq_ring_sz = params.cq_off.cqes + params.cq_entries * ctypes.sizeof(IoUringCqe)
            if params.features & IORING_FEAT_SINGLE_MMAP:
                ring_sz = max(sq_ring_sz, cq_ring_sz)
                sq_ring_sz = cq_ring_sz = ring_sz
            self.sq_mm = mmap.mmap(
                ring_fd,
                sq_ring_sz,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                flags=mmap.MAP_SHARED | mmap.MAP_POPULATE,
                offset=IORING_OFF_SQ_RING,
            )
            if params.features & IORING_FEAT_SINGLE_MMAP:
                self.cq_mm = self.sq_mm
            else:
                self.cq_mm = mmap.mmap(
                    ring_fd,
                    cq_ring_sz,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    flags=mmap.MAP_SHARED | mmap.MAP_POPULATE,
                    offset=IORING_OFF_CQ_RING,
                )
            sqes_sz = params.sq_entries * ctypes.sizeof(IoUringSqe)
            self.sqes_mm = mmap.mmap(
                ring_fd,
                sqes_sz,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                flags=mmap.MAP_SHARED | mmap.MAP_POPULATE,
                offset=IORING_OFF_SQES,
            )
            self._sq_view = (ctypes.c_char * sq_ring_sz).from_buffer(self.sq_mm)
            self._cq_view = (
                self._sq_view
                if self.cq_mm is self.sq_mm
                else (ctypes.c_char * cq_ring_sz).from_buffer(self.cq_mm)
            )
            self._sqes_view = (ctypes.c_char * sqes_sz).from_buffer(self.sqes_mm)
            self._sq_base: int = ctypes.addressof(self._sq_view)
            self._cq_base: int = ctypes.addressof(self._cq_view)
            self._sqes_base: int = ctypes.addressof(self._sqes_view)
            self._sq_mask: int = ctypes.c_uint32.from_address(
                self._sq_base + params.sq_off.ring_mask
            ).value
            self._cq_mask: int = ctypes.c_uint32.from_address(
                self._cq_base + params.cq_off.ring_mask
            ).value
            self.sq_entries: int = int(params.sq_entries)
        except Exception:
            self.close()
            raise

    def _enter(self, to_submit: int, min_complete: int, flags: int) -> int:
        submitted = 0
        while True:
            rem_submit = max(0, to_submit - submitted)
            ctypes.set_errno(0)
            rc = int(
                self._libc.syscall(
                    ctypes.c_long(SYS_IO_URING_ENTER),
                    ctypes.c_int(self.ring_fd),
                    ctypes.c_uint32(rem_submit),
                    ctypes.c_uint32(min_complete),
                    ctypes.c_uint32(flags),
                    ctypes.c_void_p(0),
                    ctypes.c_size_t(0),
                )
            )
            if rc < 0:
                err = ctypes.get_errno() or errno.EIO
                if err == errno.EINTR:
                    continue
                raise OSError(err, f"io_uring_enter failed: {os.strerror(err)}")
            submitted += rc
            if to_submit == 0 or submitted >= to_submit:
                return submitted
            if rc == 0:
                raise OSError(errno.EIO, f"io_uring_enter stalled ({submitted}/{to_submit})")

    def _fill_sqe(
        self,
        *,
        opcode: int,
        fd: int,
        offset: int,
        addr: int,
        length: int,
        user_data: int,
        write_stream: int = 0,
    ) -> None:
        tail_cell = ctypes.c_uint32.from_address(self._sq_base + self.params.sq_off.tail)
        tail = tail_cell.value
        idx = tail & self._sq_mask
        sqe_addr = self._sqes_base + idx * ctypes.sizeof(IoUringSqe)
        ctypes.memset(sqe_addr, 0, ctypes.sizeof(IoUringSqe))
        sqe = IoUringSqe.from_address(sqe_addr)
        sqe.opcode = opcode
        sqe.fd = fd
        sqe.off = offset
        sqe.addr = addr
        sqe.len = length
        sqe.user_data = user_data
        if opcode == IORING_OP_WRITE and self.allow_sqe_write_stream and write_stream > 0:
            sqe.write_stream = int(write_stream) & 0xFF
        arr_addr = self._sq_base + self.params.sq_off.array + idx * 4
        ctypes.c_uint32.from_address(arr_addr).value = idx
        tail_cell.value = (tail + 1) & 0xFFFFFFFF

    def _reap_n(self, count: int) -> list[tuple[int, int]]:
        head_cell = ctypes.c_uint32.from_address(self._cq_base + self.params.cq_off.head)
        tail_cell = ctypes.c_uint32.from_address(self._cq_base + self.params.cq_off.tail)
        out: list[tuple[int, int]] = []
        while len(out) < count:
            head = head_cell.value
            tail = tail_cell.value
            while head != tail and len(out) < count:
                cqe_idx = head & self._cq_mask
                cqe_addr = self._cq_base + self.params.cq_off.cqes + cqe_idx * 16
                cqe = IoUringCqe.from_address(cqe_addr)
                out.append((int(cqe.user_data), int(cqe.res)))
                head = (head + 1) & 0xFFFFFFFF
            head_cell.value = head
            if len(out) < count:
                self._enter(0, count - len(out), IORING_ENTER_GETEVENTS)
        return out

    def submit_batch_rw(
        self,
        ops: list[tuple[int, int, int, int, int, int]],
        *,
        stats: IOStats | None = None,
        require_aligned_resubmit: bool = False,
    ) -> list[int]:
        """Submit `(opcode, fd, file_offset, buf_addr, length, write_stream)` and reap all CQEs."""
        if self._closed:
            raise RuntimeError("IoUringRing is closed.")
        if not ops:
            return []
        results = [0] * len(ops)
        pending: list[tuple[int, int, int, int, int, int, int]] = [
            (i, op, fd, off, addr, length, ws)
            for i, (op, fd, off, addr, length, ws) in enumerate(ops)
        ]
        while pending:
            wave = pending[: self.sq_entries]
            pending = pending[self.sq_entries :]
            for seq, (_, op, fd, off, addr, length, ws) in enumerate(wave):
                self._fill_sqe(
                    opcode=op,
                    fd=fd,
                    offset=off,
                    addr=addr,
                    length=length,
                    user_data=seq,
                    write_stream=ws,
                )
                if stats is not None:
                    stats.sqe_count += 1
                    if op == IORING_OP_WRITE and self.allow_sqe_write_stream and ws > 0:
                        stats.sqe_write_stream_applied += 1
            self._enter(len(wave), len(wave), IORING_ENTER_GETEVENTS)
            cqes = self._reap_n(len(wave))
            for user_data, res in cqes:
                orig_idx, op, fd, off, addr, length, ws = wave[user_data]
                if res < 0:
                    if stats is not None:
                        stats.cqe_errors += 1
                    err = -res
                    raise OSError(err, f"io_uring op={op} failed: {os.strerror(err)}")
                results[orig_idx] += res
                if res == 0 and length > 0:
                    if stats is not None:
                        stats.cqe_errors += 1
                    raise OSError(errno.EIO, f"io_uring unexpected 0-byte transfer (len={length})")
                if res < length:
                    nxt_off, nxt_addr, nxt_len = off + res, addr + res, length - res
                    if require_aligned_resubmit and not is_page_aligned(nxt_addr, nxt_len, nxt_off):
                        if stats is not None:
                            stats.cqe_errors += 1
                        raise OSError(
                            errno.EINVAL,
                            f"unaligned O_DIRECT short transfer (res={res}, len={length}, off={off})",
                        )
                    pending.append((orig_idx, op, fd, nxt_off, nxt_addr, nxt_len, ws))
        return results

    def submit_fsync(self, fd: int, *, stats: IOStats | None = None) -> float:
        t0 = time.perf_counter()
        self._fill_sqe(opcode=IORING_OP_FSYNC, fd=fd, offset=0, addr=0, length=0, user_data=0)
        if stats is not None:
            stats.sqe_count += 1
        self._enter(1, 1, IORING_ENTER_GETEVENTS)
        (_, res) = self._reap_n(1)[0]
        if res < 0:
            if stats is not None:
                stats.cqe_errors += 1
            raise OSError(-res, f"io_uring fsync failed: {os.strerror(-res)}")
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._sq_view = None
        self._cq_view = None
        self._sqes_view = None
        sq_mm = self.sq_mm
        cq_mm = self.cq_mm
        sqes_mm = self.sqes_mm
        self.sq_mm = None
        self.cq_mm = None
        self.sqes_mm = None
        if sqes_mm is not None:
            sqes_mm.close()
        if cq_mm is not None and cq_mm is not sq_mm:
            cq_mm.close()
        if sq_mm is not None:
            sq_mm.close()
        if self.ring_fd >= 0:
            fd = self.ring_fd
            self.ring_fd = -1
            os.close(fd)

    def __enter__(self) -> IoUringRing:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def probe_iouring_fdp_capabilities(
    target_dir: str | Path | None = None,
    *,
    read_only: bool = False,
) -> IOUringFDPCapabilities:
    """Probe unprivileged `io_uring`, `O_DIRECT`, `F_SET_RW_HINT`, and `sqe->write_stream`."""
    sys_name = platform.system()
    machine = platform.machine()
    rel = platform.release()
    kver = _parse_kernel_major_minor(rel)
    disabled = _read_io_uring_disabled()
    notes: list[str] = []
    setup_ok = False
    odirect_ok = False
    rw_hint_ok = False
    sqe_ws_ok = False

    ring: IoUringRing | None = None
    if _is_supported_linux_x86_64():
        try:
            ring = IoUringRing(
                entries=8,
                allow_sqe_write_stream=(kver >= _MIN_SQE_WRITE_STREAM_KERNEL),
            )
            setup_ok = True
        except OSError as exc:
            notes.append(f"io_uring_setup_failed: {exc}")
    else:
        notes.append(f"unsupported_arch: {sys_name}/{machine}")

    probe_dir = Path(target_dir) if target_dir is not None else Path(tempfile.gettempdir())
    if read_only:
        try:
            sample = next((p for p in sorted(probe_dir.iterdir()) if p.is_file()), None)
            if sample is not None and hasattr(os, "O_DIRECT"):
                rfd = os.open(str(sample), os.O_RDONLY | _O_DIRECT)
                os.close(rfd)
                odirect_ok = True
            else:
                notes.append(f"odirect_ro_unprobed_on: {probe_dir}")
        except OSError as exc:
            notes.append(f"odirect_ro_unavailable: {exc}")
        if ring is not None:
            ring.close()
        if kver < _MIN_SQE_WRITE_STREAM_KERNEL:
            notes.append("sqe_write_stream_requires_linux_6_16")
        rec = (
            "io_uring_odirect"
            if (setup_ok and odirect_ok)
            else ("pwrite_odirect" if odirect_ok else "pwrite_buffered")
        )
        return IOUringFDPCapabilities(
            system=sys_name,
            machine=machine,
            kernel_release=rel,
            kernel_major_minor=kver,
            io_uring_disabled=disabled,
            io_uring_setup_ok=setup_ok,
            odirect_ok=odirect_ok,
            rw_hint_ok=False,
            sqe_write_stream_ok=False,
            recommended_backend=rec,
            notes=tuple(notes),
        )

    tmp_path: str | None = None
    buf: AlignedBuffer | None = None
    fd = -1
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        fd_tmp, tmp_path = tempfile.mkstemp(prefix=".zipsr_fdp_probe_", dir=str(probe_dir))
        os.close(fd_tmp)
        fd, odirect_ok, rw_hint_ok = open_stream_file(
            tmp_path,
            for_write=True,
            stream_class=FDPStreamClass.HOT_WEIGHTS,
            prefer_odirect=True,
        )
        if not odirect_ok:
            notes.append(f"odirect_unavailable_on: {probe_dir}")
        if kver < _MIN_SQE_WRITE_STREAM_KERNEL:
            notes.append("sqe_write_stream_requires_linux_6_16")
        elif ring is not None and odirect_ok:
            buf = AlignedBuffer(ODIRECT_ALIGNMENT_BYTES)
            buf.zero_range(0, ODIRECT_ALIGNMENT_BYTES)
            try:
                ring.submit_batch_rw(
                    [
                        (
                            IORING_OP_WRITE,
                            fd,
                            0,
                            buf.addr,
                            ODIRECT_ALIGNMENT_BYTES,
                            int(FDPStreamClass.HOT_WEIGHTS),
                        )
                    ],
                    require_aligned_resubmit=True,
                )
                sqe_ws_ok = True
            except OSError as exc:
                notes.append(f"sqe_write_stream_probe_failed: {exc}")
        elif setup_ok:
            notes.append("sqe_write_stream_untested_without_odirect")
    except OSError as exc:
        notes.append(f"probe_io_failed: {exc}")
    finally:
        if fd >= 0:
            os.close(fd)
        if buf is not None:
            buf.close()
        if ring is not None:
            ring.close()
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)

    if setup_ok and odirect_ok:
        rec = "io_uring_odirect"
    elif odirect_ok:
        rec = "pwrite_odirect"
    else:
        rec = "pwrite_buffered"
    return IOUringFDPCapabilities(
        system=sys_name,
        machine=machine,
        kernel_release=rel,
        kernel_major_minor=kver,
        io_uring_disabled=disabled,
        io_uring_setup_ok=setup_ok,
        odirect_ok=odirect_ok,
        rw_hint_ok=rw_hint_ok,
        sqe_write_stream_ok=sqe_ws_ok,
        recommended_backend=rec,
        notes=tuple(notes),
    )


def write_aligned_buffer(
    fd: int,
    buf: AlignedBuffer,
    file_offset: int,
    nbytes: int,
    *,
    stream_class: FDPStreamClass,
    ring: IoUringRing | None,
    use_odirect: bool,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    stats: IOStats | None = None,
) -> int:
    """Write `nbytes` from aligned `buf` starting at `file_offset` via io_uring or pwrite."""
    if nbytes == 0:
        return 0
    if use_odirect and not is_page_aligned(buf.addr, nbytes, file_offset):
        raise ValueError(
            f"O_DIRECT write requires 4KB alignment: addr={buf.addr:#x} len={nbytes} off={file_offset}"
        )
    eff_chunk = max(ODIRECT_ALIGNMENT_BYTES, align_up(chunk_bytes, ODIRECT_ALIGNMENT_BYTES))
    ws_id = int(stream_class)
    if ring is not None and use_odirect:
        ops: list[tuple[int, int, int, int, int, int]] = []
        pos = 0
        while pos < nbytes:
            sz = min(eff_chunk, nbytes - pos)
            ops.append((IORING_OP_WRITE, fd, file_offset + pos, buf.addr + pos, sz, ws_id))
            pos += sz
        if stats is not None:
            stats.bytes_submitted += nbytes
        written = sum(ring.submit_batch_rw(ops, stats=stats, require_aligned_resubmit=True))
        if stats is not None:
            stats.bytes_written_aligned += written
            stats.add_stream_bytes(stream_class, written)
        return written

    # Fallback: chunked os.pwrite (still honors O_DIRECT when fd was opened with it).
    mv = buf.memoryview()
    pos = 0
    while pos < nbytes:
        sz = min(eff_chunk, nbytes - pos)
        if stats is not None:
            stats.bytes_submitted += sz
        w = os.pwrite(fd, mv[pos : pos + sz], file_offset + pos)
        if w <= 0:
            raise OSError(errno.EIO, f"pwrite returned {w} at off={file_offset + pos}")
        pos += w
        if stats is not None:
            stats.bytes_written_aligned += w
            stats.add_stream_bytes(stream_class, w)
    return pos


def read_aligned_buffer(
    fd: int,
    buf: AlignedBuffer,
    file_offset: int,
    nbytes: int,
    *,
    ring: IoUringRing | None,
    use_odirect: bool,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    stats: IOStats | None = None,
) -> int:
    """Read `nbytes` into aligned `buf` starting at `file_offset` via io_uring or pread."""
    if nbytes == 0:
        return 0
    if use_odirect and not is_page_aligned(buf.addr, nbytes, file_offset):
        raise ValueError(
            f"O_DIRECT read requires 4KB alignment: addr={buf.addr:#x} len={nbytes} off={file_offset}"
        )
    eff_chunk = max(ODIRECT_ALIGNMENT_BYTES, align_up(chunk_bytes, ODIRECT_ALIGNMENT_BYTES))
    if ring is not None and use_odirect:
        ops: list[tuple[int, int, int, int, int, int]] = []
        pos = 0
        while pos < nbytes:
            sz = min(eff_chunk, nbytes - pos)
            ops.append((IORING_OP_READ, fd, file_offset + pos, buf.addr + pos, sz, 0))
            pos += sz
        if stats is not None:
            stats.bytes_submitted += nbytes
        return sum(ring.submit_batch_rw(ops, stats=stats, require_aligned_resubmit=True))

    pos = 0
    mm = buf.mm
    while pos < nbytes:
        sz = min(eff_chunk, nbytes - pos)
        chunk = os.pread(fd, sz, file_offset + pos)
        if not chunk:
            raise OSError(errno.EIO, f"unexpected EOF at off={file_offset + pos}")
        mm[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
        if stats is not None:
            stats.bytes_submitted += len(chunk)
    return pos


__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "FDPStreamClass",
    "F_GET_FILE_RW_HINT",
    "F_GET_RW_HINT",
    "F_SET_FILE_RW_HINT",
    "F_SET_RW_HINT",
    "IORING_ENTER_GETEVENTS",
    "IORING_FEAT_SINGLE_MMAP",
    "IORING_OFF_CQ_RING",
    "IORING_OFF_SQES",
    "IORING_OFF_SQ_RING",
    "IORING_OP_FSYNC",
    "IORING_OP_READ",
    "IORING_OP_WRITE",
    "IOStats",
    "IOUringFDPCapabilities",
    "IoCqringOffsets",
    "IoSqringOffsets",
    "IoUringCqe",
    "IoUringParams",
    "IoUringRing",
    "IoUringSqe",
    "ODIRECT_ALIGNMENT_BYTES",
    "RWH_WRITE_LIFE_EXTREME",
    "RWH_WRITE_LIFE_LONG",
    "RWH_WRITE_LIFE_MEDIUM",
    "RWH_WRITE_LIFE_NONE",
    "RWH_WRITE_LIFE_NOT_SET",
    "RWH_WRITE_LIFE_SHORT",
    "SYS_IO_URING_ENTER",
    "SYS_IO_URING_REGISTER",
    "SYS_IO_URING_SETUP",
    "AlignedBuffer",
    "align_up",
    "apply_fd_write_life_hint",
    "fsync_dir",
    "fsync_fd",
    "is_page_aligned",
    "open_stream_file",
    "probe_iouring_fdp_capabilities",
    "read_aligned_buffer",
    "write_aligned_buffer",
]
