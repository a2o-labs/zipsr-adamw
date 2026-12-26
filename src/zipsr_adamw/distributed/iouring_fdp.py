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

Zero external C extensions or header dependencies:
- On Linux `x86_64`, invokes syscalls `425`/`426`/`427` via `ctypes` and `mmap` (matching
  `linux/io_uring.h`, verified against kernel 6.18).
- On Linux `aarch64` (weak memory ordering), enforces a 3-tier safety gradient:
  Tier 1 `liburing-ffi.so.2` (`LIBURING_2.4+` non-inline FFI symbols),
  Tier 2 `libatomic.so.1` acquire/release atomics (`__atomic_load_4`/`__atomic_store_4`),
  Tier 3 fail-closed fallback to `pwrite_odirect` -> `pwrite_buffered`.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import mmap
import os
import platform
import sys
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
_MIN_LIBURING_FFI_VERSION: tuple[int, int] = (2, 4)

# Linux generic io_uring syscall numbers (identical on x86_64 and aarch64 since 5.1).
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

# Arch-specific fallback ONLY when os.O_DIRECT is missing (on arm64, 0x4000 is O_DIRECTORY!).
_ARCH_O_DIRECT_FALLBACK: dict[str, int] = {
    "x86_64": 0x4000,
    "amd64": 0x4000,
    "aarch64": 0x10000,
    "arm64": 0x10000,
}

_LIBURING_FFI_REQUIRED_SYMS: tuple[str, ...] = (
    "io_uring_queue_init_params",
    "io_uring_queue_exit",
    "io_uring_get_sqe",
    "io_uring_prep_read",
    "io_uring_prep_write",
    "io_uring_prep_fsync",
    "io_uring_sqe_set_data64",
    "io_uring_submit_and_wait",
    "io_uring_wait_cqe",
    "io_uring_peek_cqe",
    "io_uring_cqe_seen",
)


def resolve_odirect_flag(machine: str | None = None, os_mod: Any = os) -> int | None:
    """Resolve `O_DIRECT` safely across `x86_64` (`0x4000`) and `aarch64` (`0x10000`)."""
    val = getattr(os_mod, "O_DIRECT", None)
    if val is not None:
        return int(val)
    arch = (platform.machine() if machine is None else str(machine)).lower()
    return _ARCH_O_DIRECT_FALLBACK.get(arch)


def get_system_page_alignment() -> int:
    """Return `max(4096, SC_PAGESIZE)` to honor 64 KiB pages on GH200/GB200 ARM64 hosts."""
    try:
        return max(ODIRECT_ALIGNMENT_BYTES, int(os.sysconf("SC_PAGESIZE")))
    except (AttributeError, OSError, ValueError):
        return ODIRECT_ALIGNMENT_BYTES


MAX_IO_ALIGNMENT_BYTES: int = 4 * 1024 * 1024


def validate_io_alignment(align: int) -> int:
    """Validate an explicit IO alignment is a power-of-2 integer in [4096, 4 MiB]."""
    if isinstance(align, bool) or not isinstance(align, int):
        raise ValueError(
            f"io_align must be a power-of-2 int in [4096, {MAX_IO_ALIGNMENT_BYTES}], got {align!r}"
        )
    if (
        align < ODIRECT_ALIGNMENT_BYTES
        or align > MAX_IO_ALIGNMENT_BYTES
        or (align & (align - 1)) != 0
    ):
        raise ValueError(
            f"io_align must be a power-of-2 int in [4096, {MAX_IO_ALIGNMENT_BYTES}], got {align!r}"
        )
    return int(align)


def probe_device_io_alignment(
    path: str | os.PathLike[Any],
    *,
    _sysfs_root: str | os.PathLike[Any] = "/sys/dev/block",
    _system: str | None = None,
) -> int:
    """Probe block device physical IO alignment via sysfs, clamped to a power of 2 in [4096, 65536]."""
    page_align = get_system_page_alignment()
    sys_name = platform.system() if _system is None else str(_system)
    if sys_name != "Linux":
        return page_align
    try:
        cur = Path(os.fspath(path)).resolve(strict=False)
        existing: Path | None = None
        for cand in (cur, *cur.parents):
            if cand.exists():
                existing = cand
                break
        if existing is None:
            return page_align
        st = os.stat(existing)
        major, minor = os.major(st.st_dev), os.minor(st.st_dev)
        dev_dir = Path(_sysfs_root) / f"{major}:{minor}"
        q_dir = dev_dir / "queue"
        if not q_dir.is_dir():
            parent_q = dev_dir.resolve().parent / "queue"
            if parent_q.is_dir():
                q_dir = parent_q
            else:
                return page_align
        vals: list[int] = []
        for fname in ("optimal_io_size", "physical_block_size"):
            p = q_dir / fname
            if not p.is_file():
                continue
            try:
                v = int(p.read_text(encoding="utf-8").strip())
                if v > 0:
                    vals.append(v)
            except (OSError, ValueError):
                continue
        if not vals:
            return page_align
        raw = max(max(vals), page_align)
        clamped = min(65536, max(ODIRECT_ALIGNMENT_BYTES, raw))
        p2 = 1 << (clamped - 1).bit_length()
        return min(65536, max(ODIRECT_ALIGNMENT_BYTES, p2))
    except (OSError, ValueError, RuntimeError):
        return page_align


_O_DIRECT: int | None = resolve_odirect_flag()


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
    """Page- and IU-aligned anonymous `mmap` scratch buffer."""

    def __init__(self, size: int, *, align: int | None = None) -> None:
        if size <= 0:
            raise ValueError(f"AlignedBuffer size must be > 0, got {size}")
        page_align = get_system_page_alignment()
        self.alignment: int = (
            page_align if align is None else max(page_align, validate_io_alignment(align))
        )
        self.size: int = align_up(size, self.alignment)
        self._base_offset: int = 0
        alloc_size = self.size + self.alignment if self.alignment > page_align else self.size
        self._mm: mmap.mmap | None = mmap.mmap(
            -1,
            alloc_size,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        if self.alignment > page_align:
            tmp = (ctypes.c_char * 1).from_buffer(self._mm)
            base_addr = ctypes.addressof(tmp)
            del tmp
            self._base_offset = (-base_addr) % self.alignment
        arr_t = ctypes.c_char * self.size
        self._view: Any = arr_t.from_buffer(self._mm, self._base_offset)
        self.addr: int = ctypes.addressof(self._view)
        self._closed: bool = False

    @property
    def mm(self) -> mmap.mmap:
        """Return the unshifted raw backing mmap (use write_bytes/read_bytes/memoryview for aligned offsets)."""
        if self._mm is None or self._closed:
            raise RuntimeError("AlignedBuffer is closed.")
        return self._mm

    def write_bytes(self, dst_offset: int, data: bytes | bytearray | memoryview) -> int:
        n = len(data)
        if dst_offset < 0 or dst_offset + n > self.size:
            raise ValueError(f"write_bytes out of bounds: off={dst_offset} len={n} cap={self.size}")
        off = self._base_offset + dst_offset
        self.mm[off : off + n] = data
        return n

    def zero_range(self, start: int, end: int) -> None:
        if start < 0 or end > self.size or start > end:
            raise ValueError(f"zero_range out of bounds: [{start}, {end}) cap={self.size}")
        if end > start:
            base = self._base_offset
            self.mm[base + start : base + end] = b"\x00" * (end - start)

    def read_bytes(self, src_offset: int, nbytes: int) -> bytes:
        if src_offset < 0 or src_offset + nbytes > self.size:
            raise ValueError(
                f"read_bytes out of bounds: off={src_offset} len={nbytes} cap={self.size}"
            )
        off = self._base_offset + src_offset
        return bytes(self.mm[off : off + nbytes])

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


def _is_supported_linux_x86_64(machine: str | None = None, byteorder: str | None = None) -> bool:
    arch = (platform.machine() if machine is None else str(machine)).lower()
    bo = sys.byteorder if byteorder is None else str(byteorder)
    return platform.system() == "Linux" and bo == "little" and arch in ("x86_64", "amd64")


def _is_supported_linux_arm64(machine: str | None = None, byteorder: str | None = None) -> bool:
    arch = (platform.machine() if machine is None else str(machine)).lower()
    bo = sys.byteorder if byteorder is None else str(byteorder)
    return platform.system() == "Linux" and bo == "little" and arch in ("aarch64", "arm64")


_SYM_ATOMIC_LOAD_4 = "__atomic_load_4"
_SYM_ATOMIC_STORE_4 = "__atomic_store_4"


class _Arm64AtomicBarrier:
    """Tier-2 acquire/release barrier via `libatomic.so.1` (fail-closed if unavailable)."""

    def __init__(
        self,
        *,
        libatomic_loader: Any = ctypes.CDLL,
        libc_loader: Any = None,
    ) -> None:
        del libc_loader
        self.kind: str = ""
        self._atomic_load_4: Any = None
        self._atomic_store_4: Any = None
        try:
            liba = libatomic_loader("libatomic.so.1")
            ld_fn = getattr(liba, _SYM_ATOMIC_LOAD_4)
            st_fn = getattr(liba, _SYM_ATOMIC_STORE_4)
            ld_fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
            ld_fn.restype = ctypes.c_uint32
            st_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
            st_fn.restype = None
            self._atomic_load_4 = ld_fn
            self._atomic_store_4 = st_fn
            self.kind = "libatomic"
        except Exception as exc:
            raise OSError(
                errno.ENOSYS,
                f"aarch64_requires_liburing_ffi_or_libatomic_fallback_pwrite_odirect: {exc}",
            ) from exc

    def load_acquire_u32(self, addr: int) -> int:
        if self._atomic_load_4 is not None:
            return int(self._atomic_load_4(ctypes.c_void_p(addr), 2))  # __ATOMIC_ACQUIRE = 2
        raise RuntimeError("_Arm64AtomicBarrier is closed.")

    def store_release_u32(self, addr: int, val: int) -> None:
        uval = int(val) & 0xFFFFFFFF
        if self._atomic_store_4 is not None:
            self._atomic_store_4(
                ctypes.c_void_p(addr), ctypes.c_uint32(uval), 3
            )  # __ATOMIC_RELEASE = 3
            return
        raise RuntimeError("_Arm64AtomicBarrier is closed.")

    def close(self) -> None:
        self._atomic_load_4 = None
        self._atomic_store_4 = None


def _load_liburing_ffi(loader: Any = ctypes.CDLL) -> Any | None:
    """Load `liburing-ffi.so.2` (`LIBURING_2.4+`); never `liburing.so.2` (lacks non-inline FFI)."""
    try:
        lib = loader("liburing-ffi.so.2")
    except OSError:
        return None
    for sym in _LIBURING_FFI_REQUIRED_SYMS:
        if not hasattr(lib, sym):
            return None
    maj_fn = getattr(lib, "io_uring_major_version", None)
    min_fn = getattr(lib, "io_uring_minor_version", None)
    if callable(maj_fn) and callable(min_fn):
        try:
            ver = (int(maj_fn()), int(min_fn()))
            if ver < _MIN_LIBURING_FFI_VERSION:
                return None
        except Exception:
            return None
    return lib


class LibUringRing:
    """Tier-1 ARM64/x86_64 ring backed by `liburing-ffi.so.2` (`LIBURING_2.4+` C11 barriers)."""

    def __init__(
        self,
        entries: int = 64,
        *,
        allow_sqe_write_stream: bool = True,
        _lib: Any | None = None,
    ) -> None:
        if entries < 1 or (entries & (entries - 1)) != 0:
            raise ValueError(f"entries must be a positive power of 2, got {entries}")
        lib = _load_liburing_ffi() if _lib is None else _lib
        if lib is None:
            raise OSError(errno.ENOSYS, "liburing-ffi.so.2 (>=2.4) unavailable")
        self._lib = lib
        self._closed = True
        self.barrier_kind: str = "liburing_ffi"
        self._kver = _parse_kernel_major_minor(platform.release())
        self.allow_sqe_write_stream = bool(
            allow_sqe_write_stream and self._kver >= _MIN_SQE_WRITE_STREAM_KERNEL
        )
        # Linux struct io_uring is 216 B on 64-bit platforms; 256 B gives safe alignment headroom.
        self._ring_mem = (ctypes.c_uint64 * 32)()
        self._ring_ptr = ctypes.c_void_p(ctypes.addressof(self._ring_mem))
        params = IoUringParams()
        self._configure_signatures()
        rc = int(
            lib.io_uring_queue_init_params(
                ctypes.c_uint(entries), self._ring_ptr, ctypes.byref(params)
            )
        )
        if rc < 0:
            raise OSError(-rc, f"io_uring_queue_init_params failed: {os.strerror(-rc)}")
        self._closed = False
        self.sq_entries: int = int(params.sq_entries)

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.io_uring_queue_init_params.argtypes = [
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(IoUringParams),
        ]
        lib.io_uring_queue_init_params.restype = ctypes.c_int
        lib.io_uring_queue_exit.argtypes = [ctypes.c_void_p]
        lib.io_uring_queue_exit.restype = None
        lib.io_uring_get_sqe.argtypes = [ctypes.c_void_p]
        lib.io_uring_get_sqe.restype = ctypes.c_void_p
        lib.io_uring_prep_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint64,
        ]
        lib.io_uring_prep_read.restype = None
        lib.io_uring_prep_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint64,
        ]
        lib.io_uring_prep_write.restype = None
        lib.io_uring_prep_fsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
        lib.io_uring_prep_fsync.restype = None
        lib.io_uring_sqe_set_data64.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.io_uring_sqe_set_data64.restype = None
        lib.io_uring_submit_and_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.io_uring_submit_and_wait.restype = ctypes.c_int
        lib.io_uring_wait_cqe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.io_uring_wait_cqe.restype = ctypes.c_int
        lib.io_uring_peek_cqe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.io_uring_peek_cqe.restype = ctypes.c_int
        lib.io_uring_cqe_seen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.io_uring_cqe_seen.restype = None

    def _submit_wave(self, wave_len: int) -> None:
        submitted = 0
        while submitted < wave_len:
            rc = int(self._lib.io_uring_submit_and_wait(self._ring_ptr, wave_len))
            if rc < 0:
                if -rc == errno.EINTR:
                    continue
                self.close()
                raise OSError(-rc, f"io_uring_submit_and_wait failed: {os.strerror(-rc)}")
            if rc == 0:
                self.close()
                raise OSError(
                    errno.EIO,
                    f"io_uring_submit_and_wait stalled ({submitted}/{wave_len})",
                )
            submitted += rc

    def _reap_n(self, count: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        cqe_ptr = ctypes.c_void_p()
        while len(out) < count:
            rc = int(self._lib.io_uring_wait_cqe(self._ring_ptr, ctypes.byref(cqe_ptr)))
            if rc < 0:
                if -rc == errno.EINTR:
                    continue
                self.close()
                raise OSError(-rc, f"io_uring_wait_cqe failed: {os.strerror(-rc)}")
            if not cqe_ptr.value:
                self.close()
                raise OSError(errno.EIO, "io_uring_wait_cqe returned NULL CQE pointer")
            cqe = IoUringCqe.from_address(int(cqe_ptr.value))
            out.append((int(cqe.user_data), int(cqe.res)))
            self._lib.io_uring_cqe_seen(self._ring_ptr, cqe_ptr)
        return out

    def submit_batch_rw(
        self,
        ops: list[tuple[int, int, int, int, int, int]],
        *,
        stats: IOStats | None = None,
        require_aligned_resubmit: bool = False,
        align: int = ODIRECT_ALIGNMENT_BYTES,
    ) -> list[int]:
        if self._closed:
            raise RuntimeError("LibUringRing is closed.")
        if not ops:
            return []
        results = [0] * len(ops)
        pending = [
            (i, op, fd, off, addr, length, ws)
            for i, (op, fd, off, addr, length, ws) in enumerate(ops)
        ]
        while pending:
            wave = pending[: self.sq_entries]
            pending = pending[self.sq_entries :]
            for seq, (_, op, fd, off, addr, length, ws) in enumerate(wave):
                sqe_ptr = self._lib.io_uring_get_sqe(self._ring_ptr)
                if not sqe_ptr:
                    raise OSError(errno.EBUSY, "io_uring_get_sqe returned NULL")
                if op == IORING_OP_READ:
                    self._lib.io_uring_prep_read(sqe_ptr, fd, ctypes.c_void_p(addr), length, off)
                elif op == IORING_OP_WRITE:
                    self._lib.io_uring_prep_write(sqe_ptr, fd, ctypes.c_void_p(addr), length, off)
                    if self.allow_sqe_write_stream and ws > 0:
                        ctypes.cast(sqe_ptr, ctypes.POINTER(IoUringSqe)).contents.write_stream = (
                            int(ws) & 0xFF
                        )
                else:
                    raise ValueError(f"Unsupported opcode for submit_batch_rw: {op}")
                self._lib.io_uring_sqe_set_data64(sqe_ptr, seq)
                if stats is not None:
                    stats.sqe_count += 1
                    if op == IORING_OP_WRITE and self.allow_sqe_write_stream and ws > 0:
                        stats.sqe_write_stream_applied += 1
            self._submit_wave(len(wave))
            for user_data, res in self._reap_n(len(wave)):
                orig_idx, op, fd, off, addr, length, ws = wave[user_data]
                if res < 0:
                    if stats is not None:
                        stats.cqe_errors += 1
                    self.close()
                    raise OSError(-res, f"io_uring op={op} failed: {os.strerror(-res)}")
                results[orig_idx] += res
                if res == 0 and length > 0:
                    if stats is not None:
                        stats.cqe_errors += 1
                    self.close()
                    raise OSError(errno.EIO, f"io_uring unexpected 0-byte transfer (len={length})")
                if res < length:
                    nxt_off, nxt_addr, nxt_len = off + res, addr + res, length - res
                    if require_aligned_resubmit and not is_page_aligned(
                        nxt_addr, nxt_len, nxt_off, align
                    ):
                        if stats is not None:
                            stats.cqe_errors += 1
                        self.close()
                        raise OSError(
                            errno.EINVAL,
                            f"unaligned O_DIRECT short transfer (res={res}, len={length}, off={off})",
                        )
                    pending.append((orig_idx, op, fd, nxt_off, nxt_addr, nxt_len, ws))
        return results

    def submit_fsync(self, fd: int, *, stats: IOStats | None = None) -> float:
        if self._closed:
            raise RuntimeError("LibUringRing is closed.")
        t0 = time.perf_counter()
        sqe_ptr = self._lib.io_uring_get_sqe(self._ring_ptr)
        if not sqe_ptr:
            self.close()
            raise OSError(errno.EBUSY, "io_uring_get_sqe returned NULL")
        self._lib.io_uring_prep_fsync(sqe_ptr, fd, 0)
        self._lib.io_uring_sqe_set_data64(sqe_ptr, 0)
        if stats is not None:
            stats.sqe_count += 1
        self._submit_wave(1)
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
        self._lib.io_uring_queue_exit(self._ring_ptr)

    def __enter__(self) -> LibUringRing:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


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
    od_flag = resolve_odirect_flag()
    if use_odirect and od_flag is not None:
        try:
            fd = os.open(str(path), flags | od_flag, mode)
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

    def __init__(
        self,
        entries: int = 64,
        *,
        allow_sqe_write_stream: bool = True,
        barrier: _Arm64AtomicBarrier | None = None,
        _skip_arch_check: bool = False,
    ) -> None:
        if not _skip_arch_check:
            if _is_supported_linux_arm64():
                if barrier is None:
                    raise OSError(
                        errno.ENOSYS,
                        "aarch64 IoUringRing requires explicit Tier-2 barrier (use open_io_uring_ring)",
                    )
            elif not _is_supported_linux_x86_64():
                raise OSError(
                    errno.ENOSYS,
                    "Pure-Python io_uring requires little-endian Linux x86_64 or aarch64",
                )
        if entries < 1 or (entries & (entries - 1)) != 0:
            raise ValueError(f"entries must be a positive power of 2, got {entries}")
        self._barrier = barrier
        self.barrier_kind: str = barrier.kind if barrier is not None else "tso_x86_64"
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
        next_tail = (tail + 1) & 0xFFFFFFFF
        if self._barrier is not None:
            self._barrier.store_release_u32(self._sq_base + self.params.sq_off.tail, next_tail)
        else:
            tail_cell.value = next_tail

    def _reap_n(self, count: int) -> list[tuple[int, int]]:
        head_addr = self._cq_base + self.params.cq_off.head
        tail_addr = self._cq_base + self.params.cq_off.tail
        head_cell = ctypes.c_uint32.from_address(head_addr)
        tail_cell = ctypes.c_uint32.from_address(tail_addr)
        out: list[tuple[int, int]] = []
        while len(out) < count:
            head = head_cell.value
            tail = (
                self._barrier.load_acquire_u32(tail_addr)
                if self._barrier is not None
                else tail_cell.value
            )
            while head != tail and len(out) < count:
                cqe_idx = head & self._cq_mask
                cqe_addr = self._cq_base + self.params.cq_off.cqes + cqe_idx * 16
                cqe = IoUringCqe.from_address(cqe_addr)
                out.append((int(cqe.user_data), int(cqe.res)))
                head = (head + 1) & 0xFFFFFFFF
            if self._barrier is not None:
                self._barrier.store_release_u32(head_addr, head)
            else:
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
        align: int = ODIRECT_ALIGNMENT_BYTES,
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
            try:
                self._enter(len(wave), len(wave), IORING_ENTER_GETEVENTS)
                cqes = self._reap_n(len(wave))
            except BaseException:
                self.close()
                raise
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
                    if require_aligned_resubmit and not is_page_aligned(
                        nxt_addr, nxt_len, nxt_off, align
                    ):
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
        if self._barrier is not None:
            bar, self._barrier = self._barrier, None
            bar.close()

    def __enter__(self) -> IoUringRing:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def open_io_uring_ring(
    entries: int = 64,
    *,
    allow_sqe_write_stream: bool = True,
    _machine: str | None = None,
    _byteorder: str | None = None,
    _liburing_loader: Any = ctypes.CDLL,
    _libatomic_loader: Any = ctypes.CDLL,
    _libc_loader: Any = _load_libc,
) -> IoUringRing | LibUringRing:
    """Open the safest `io_uring` ring for host arch (ARM64 3-tier safety gradient)."""
    bo = sys.byteorder if _byteorder is None else str(_byteorder)
    if bo != "little":
        raise OSError(errno.ENOSYS, f"big_endian_unsupported: byteorder={bo}")
    if _is_supported_linux_arm64(machine=_machine, byteorder=bo):
        lib = _load_liburing_ffi(loader=_liburing_loader)
        if lib is not None:
            return LibUringRing(
                entries=entries, allow_sqe_write_stream=allow_sqe_write_stream, _lib=lib
            )
        bar = _Arm64AtomicBarrier(libatomic_loader=_libatomic_loader, libc_loader=_libc_loader)
        try:
            return IoUringRing(
                entries=entries,
                allow_sqe_write_stream=allow_sqe_write_stream,
                barrier=bar,
                _skip_arch_check=True,
            )
        except Exception:
            bar.close()
            raise
    if _is_supported_linux_x86_64(machine=_machine, byteorder=bo):
        return IoUringRing(entries=entries, allow_sqe_write_stream=allow_sqe_write_stream)
    arch = platform.machine() if _machine is None else str(_machine)
    raise OSError(errno.ENOSYS, f"unsupported_arch: {platform.system()}/{arch}")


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
    page_align = get_system_page_alignment()

    ring: IoUringRing | LibUringRing | None = None
    if sys.byteorder != "little":
        notes.append(f"big_endian_unsupported: {sys.byteorder}")
    elif _is_supported_linux_x86_64() or _is_supported_linux_arm64():
        try:
            ring = open_io_uring_ring(
                entries=8,
                allow_sqe_write_stream=(kver >= _MIN_SQE_WRITE_STREAM_KERNEL),
            )
            setup_ok = True
            if _is_supported_linux_arm64():
                notes.append(f"aarch64_barrier:{getattr(ring, 'barrier_kind', 'unknown')}")
        except OSError as exc:
            notes.append(f"io_uring_setup_failed: {exc}")
    else:
        notes.append(f"unsupported_arch: {sys_name}/{machine}")

    od_flag = resolve_odirect_flag()
    probe_dir = Path(target_dir) if target_dir is not None else Path(tempfile.gettempdir())
    if read_only:
        try:
            sample = next((p for p in sorted(probe_dir.iterdir()) if p.is_file()), None)
            if sample is not None and od_flag is not None:
                rfd = os.open(str(sample), os.O_RDONLY | od_flag)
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
            buf = AlignedBuffer(page_align, align=page_align)
            buf.zero_range(0, page_align)
            try:
                ring.submit_batch_rw(
                    [
                        (
                            IORING_OP_WRITE,
                            fd,
                            0,
                            buf.addr,
                            page_align,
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
    ring: IoUringRing | LibUringRing | None,
    use_odirect: bool,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    stats: IOStats | None = None,
    io_align: int | None = None,
) -> int:
    """Write `nbytes` from aligned `buf` starting at `file_offset` via io_uring or pwrite."""
    if nbytes < 0 or nbytes > buf.size:
        raise ValueError(f"write_aligned_buffer out of bounds: nbytes={nbytes} cap={buf.size}")
    eff_align = ODIRECT_ALIGNMENT_BYTES if io_align is None else validate_io_alignment(io_align)
    if nbytes == 0:
        return 0
    if use_odirect and not is_page_aligned(buf.addr, nbytes, file_offset, eff_align):
        raise ValueError(
            f"O_DIRECT write requires {eff_align}B alignment: "
            f"addr={buf.addr:#x} len={nbytes} off={file_offset}"
        )
    eff_chunk = max(eff_align, align_up(chunk_bytes, eff_align))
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
        written = sum(
            ring.submit_batch_rw(ops, stats=stats, require_aligned_resubmit=True, align=eff_align)
        )
        if stats is not None:
            stats.bytes_written_aligned += written
            stats.add_stream_bytes(stream_class, written)
        return written

    # Fallback: chunked os.pwrite (still honors O_DIRECT when fd was opened with it).
    with buf.memoryview() as mv:
        pos = 0
        while pos < nbytes:
            sz = min(eff_chunk, nbytes - pos)
            if stats is not None:
                stats.bytes_submitted += sz
            with mv[pos : pos + sz] as sub:
                w = os.pwrite(fd, sub, file_offset + pos)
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
    ring: IoUringRing | LibUringRing | None,
    use_odirect: bool,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    stats: IOStats | None = None,
    io_align: int | None = None,
) -> int:
    """Read `nbytes` into aligned `buf` starting at `file_offset` via io_uring or pread."""
    if nbytes < 0 or nbytes > buf.size:
        raise ValueError(f"read_aligned_buffer out of bounds: nbytes={nbytes} cap={buf.size}")
    eff_align = ODIRECT_ALIGNMENT_BYTES if io_align is None else validate_io_alignment(io_align)
    if nbytes == 0:
        return 0
    if use_odirect and not is_page_aligned(buf.addr, nbytes, file_offset, eff_align):
        raise ValueError(
            f"O_DIRECT read requires {eff_align}B alignment: "
            f"addr={buf.addr:#x} len={nbytes} off={file_offset}"
        )
    eff_chunk = max(eff_align, align_up(chunk_bytes, eff_align))
    if ring is not None and use_odirect:
        ops: list[tuple[int, int, int, int, int, int]] = []
        pos = 0
        while pos < nbytes:
            sz = min(eff_chunk, nbytes - pos)
            ops.append((IORING_OP_READ, fd, file_offset + pos, buf.addr + pos, sz, 0))
            pos += sz
        if stats is not None:
            stats.bytes_submitted += nbytes
        return sum(
            ring.submit_batch_rw(ops, stats=stats, require_aligned_resubmit=True, align=eff_align)
        )

    pos = 0
    preadv = getattr(os, "preadv", None)
    if preadv is not None:
        with buf.memoryview() as mv:
            while pos < nbytes:
                sz = min(eff_chunk, nbytes - pos)
                with mv[pos : pos + sz] as sub:
                    nread = int(preadv(fd, [sub], file_offset + pos))
                if nread <= 0:
                    raise OSError(errno.EIO, f"unexpected EOF at off={file_offset + pos}")
                pos += nread
                if stats is not None:
                    stats.bytes_submitted += nread
                if use_odirect and pos < nbytes and (pos % eff_align != 0):
                    raise OSError(
                        errno.EINVAL,
                        f"unaligned O_DIRECT short preadv (nread={nread}, pos={pos}, off={file_offset})",
                    )
        return pos

    while pos < nbytes:
        sz = min(eff_chunk, nbytes - pos)
        chunk = os.pread(fd, sz, file_offset + pos)
        if not chunk:
            raise OSError(errno.EIO, f"unexpected EOF at off={file_offset + pos}")
        buf.write_bytes(pos, chunk)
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
    "LibUringRing",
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
    "get_system_page_alignment",
    "is_page_aligned",
    "open_io_uring_ring",
    "open_stream_file",
    "probe_device_io_alignment",
    "probe_iouring_fdp_capabilities",
    "read_aligned_buffer",
    "resolve_odirect_flag",
    "validate_io_alignment",
    "write_aligned_buffer",
]
