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
"""`ZipSRState4Bit` Tensor subclass for FSDP2 / DTensor / DCP / PT2 compatibility.

Inherits from `torchao.utils.TorchAOBaseTensor` when `torchao` is installed, and falls back
cleanly to pure `torch.Tensor` (`__torch_dispatch__` + `__torch_function__`) with zero
hard `torchao` dependency.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import sys
from collections.abc import Callable, Sequence
from typing import Any, TypeGuard

import torch
from torch.utils._python_dispatch import return_and_correct_aliasing

from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DYN4_LEVELS_TUPLE,
    dequantize_table_block128,
    make_codebook_tensor,
    pack_uint4,
    quantize_nf4_block128,
)


def _resolve_torchao_base() -> tuple[type[torch.Tensor], bool]:
    # Never eagerly trigger a third-party `torchao` import at module load time.
    if "torchao" in sys.modules:
        try:
            from torchao.utils import (
                TorchAOBaseTensor as _OptionalTorchAOBase,
            )

            return _OptionalTorchAOBase, True
        except ImportError:
            pass
    return torch.Tensor, False


_BaseTensorClass, TORCHAO_BASE_AVAILABLE = _resolve_torchao_base()

_VALID_KINDS = ("nf4", "dyn4", "dyn_signed")
aten = torch.ops.aten


def _get_codebook(kind: str, device: torch.device) -> torch.Tensor:
    if kind in ("nf4", "dyn_signed"):
        from ..kernels.backend import m_codebook_levels

        return make_codebook_tensor(m_codebook_levels(kind), device)
    return make_codebook_tensor(DYN4_LEVELS_TUPLE, device)


def _quantize_dyn4_rtn_codes(v_pos: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    """Nearest-level Dyn4 RTN quantization used by generic `copy_` fallback."""
    v_bar = torch.clamp(v_pos * inv_scale, 0.0, 1.0)
    cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, v_pos.device)
    diffs = (v_bar.unsqueeze(-1) - cb).abs()
    return diffs.argmin(dim=-1).to(dtype=torch.uint8) & 0x0F


def _quantize_for_kind(
    tensor: torch.Tensor,
    kind: str,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if kind == "nf4":
        return quantize_nf4_block128(tensor, block_size=block_size)
    if kind == "dyn_signed":
        from ..kernels.backend import quantize_m_rtn_codes

        flat = tensor.reshape(-1).to(dtype=torch.float32)
        n_blk = (flat.numel() + block_size - 1) // block_size
        pad = n_blk * block_size - flat.numel()
        blocks = (torch.nn.functional.pad(flat, (0, pad)) if pad else flat).view(n_blk, block_size)
        scale = torch.clamp(blocks.abs().amax(dim=1), min=1e-12)
        return pack_uint4(quantize_m_rtn_codes(blocks, (1.0 / scale).view(n_blk, 1), kind)), scale.contiguous()  # fmt: skip
    flat = torch.clamp(tensor.reshape(-1).to(dtype=torch.float32), min=0.0)
    numel = flat.numel()
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    padded = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    blocks = padded.view(n_blk, block_size)
    scale = torch.clamp(blocks.amax(dim=1), min=1e-12)
    inv_scale = (1.0 / scale).view(n_blk, 1)
    codes = _quantize_dyn4_rtn_codes(blocks, inv_scale)
    return pack_uint4(codes), scale.contiguous()


class ZipSRState4Bit(_BaseTensorClass):  # type: ignore[misc,valid-type]
    """Block-scaled 4-bit optimizer state wrapper subclass (`NF4` or `Dyn4`).

    Internal storage stays strictly `codes` (`uint8`, packed 2 nibbles/byte) and
    `scale` (`float32`, one scalar per `block_size=128` elements) across `.to(...)`,
    `DTensor` sharding, `all_gather_into_tensor`, and DCP resharding.
    """

    tensor_data_names: list[str] = ["codes", "scale"]
    tensor_attribute_names: list[str] = ["kind", "shape", "block_size", "dtype"]
    _ATEN_OP_TABLE: dict[Any, Callable[..., Any]] = {}
    _TORCH_FN_TABLE: dict[Any, Callable[..., Any]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._ATEN_OP_TABLE = dict(cls._ATEN_OP_TABLE)
        cls._TORCH_FN_TABLE = dict(cls._TORCH_FN_TABLE)

    @staticmethod
    def __new__(
        cls,
        codes: torch.Tensor,
        scale: torch.Tensor,
        kind: str = "nf4",
        shape: torch.Size | tuple[int, ...] = (),
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        dtype: torch.dtype | None = torch.float32,
    ) -> ZipSRState4Bit:
        if kind not in _VALID_KINDS:
            raise ValueError(f"Unsupported ZipSRState4Bit kind={kind!r}, expected {_VALID_KINDS}")
        if codes.dtype is not torch.uint8 or codes.ndim != 1:
            raise ValueError(
                f"codes must be 1D uint8 tensor, got shape={tuple(codes.shape)}, dtype={codes.dtype}"
            )
        if scale.dtype is not torch.float32 or scale.ndim != 1:
            raise ValueError(
                f"scale must be 1D float32 tensor, got shape={tuple(scale.shape)}, dtype={scale.dtype}"
            )
        shape_t = torch.Size(tuple(int(s) for s in shape))
        expected_numel = math.prod(shape_t) if len(shape_t) > 0 else 0
        if expected_numel % 2 != 0 or codes.numel() * 2 != expected_numel:
            raise ValueError(
                f"codes numel ({codes.numel()} bytes = {codes.numel() * 2} nibbles) "
                f"does not match shape={tuple(shape_t)} (numel={expected_numel})"
            )
        if expected_numel > 0 and scale.numel() * int(block_size) != expected_numel:
            raise ValueError(
                f"scale numel ({scale.numel()}) * block_size ({block_size}) != {expected_numel}"
            )
        app_dtype = torch.float32 if dtype is None else dtype
        obj = torch.Tensor._make_wrapper_subclass(
            cls,
            shape_t,
            device=codes.device,
            dtype=app_dtype,
            requires_grad=False,
        )
        return obj

    def __init__(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        kind: str = "nf4",
        shape: torch.Size | tuple[int, ...] = (),
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        dtype: torch.dtype | None = torch.float32,
    ) -> None:
        self.codes = codes
        self.scale = scale
        self.kind = str(kind)
        self._shape = torch.Size(tuple(int(s) for s in shape))
        self.block_size = int(block_size)

    @classmethod
    def zeros(
        cls,
        shape: torch.Size | tuple[int, ...],
        *,
        kind: str = "nf4",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
    ) -> ZipSRState4Bit:
        shape_t = torch.Size(tuple(int(s) for s in shape))
        numel = math.prod(shape_t) if len(shape_t) > 0 else 0
        if numel % block_size != 0:
            raise ValueError(
                f"ZipSRState4Bit.zeros requires numel % {block_size} == 0, got {numel}"
            )
        n_blk = numel // block_size
        fill_byte = 0x77 if kind in ("nf4", "dyn_signed") else 0x00
        codes = torch.full((numel // 2,), fill_byte, dtype=torch.uint8, device=device)
        scale = torch.full((n_blk,), 1e-12, dtype=torch.float32, device=device)
        return cls(codes, scale, kind=kind, shape=shape_t, block_size=block_size, dtype=dtype)

    @classmethod
    def from_float(
        cls,
        tensor: torch.Tensor,
        *,
        kind: str = "nf4",
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        dtype: torch.dtype | None = None,
    ) -> ZipSRState4Bit:
        if tensor.numel() % block_size != 0:
            raise ValueError(
                f"ZipSRState4Bit requires numel divisible by {block_size}, got {tensor.numel()}"
            )
        codes, scale = _quantize_for_kind(tensor, kind, block_size)
        return cls(
            codes,
            scale,
            kind=kind,
            shape=tensor.shape,
            block_size=block_size,
            dtype=tensor.dtype if dtype is None else dtype,
        )

    def dequantize(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        out_dtype = self.dtype if dtype is None else dtype
        numel = math.prod(self._shape) if len(self._shape) > 0 else 0
        if numel == 0:
            return torch.empty(self._shape, dtype=out_dtype, device=self.codes.device)
        cb = _get_codebook(self.kind, self.codes.device)
        flat = dequantize_table_block128(
            self.codes, self.scale, cb, numel, block_size=self.block_size
        )
        return flat.view(self._shape).to(dtype=out_dtype)

    def _stable_hash_for_caching(self) -> str:
        """Process-independent deterministic hash for PyTorch AOT autograd cache keys."""
        payload = (
            type(self).__qualname__,
            tuple(self._shape),
            str(self.dtype),
            bool(self.requires_grad),
            self.kind,
            int(self.block_size),
            (
                tuple(self.codes.shape),
                str(self.codes.dtype),
                tuple(self.codes.stride()),
                str(self.codes.device.type),
            ),
            (
                tuple(self.scale.shape),
                str(self.scale.dtype),
                tuple(self.scale.stride()),
                str(self.scale.device.type),
            ),
        )
        raw = pickle.dumps(payload, protocol=4)
        return hashlib.blake2b(raw, digest_size=16).hexdigest()

    def __tensor_flatten__(self) -> tuple[list[str], list[Any]]:
        return ["codes", "scale"], [self.kind, tuple(self._shape), self.block_size, self.dtype]

    @classmethod
    def __tensor_unflatten__(
        cls,
        tensor_data_dict: dict[str, torch.Tensor],
        tensor_attributes: list[Any],
        outer_size: Any = None,
        outer_stride: Any = None,
    ) -> ZipSRState4Bit:
        kind, shape, block_size, dtype = tensor_attributes
        return cls(
            tensor_data_dict["codes"],
            tensor_data_dict["scale"],
            kind=kind,
            shape=shape,
            block_size=block_size,
            dtype=dtype,
        )

    def __repr__(self) -> str:
        return (
            f"ZipSRState4Bit(shape={tuple(self._shape)}, kind={self.kind!r}, "
            f"block_size={self.block_size}, dtype={self.dtype}, device={self.codes.device})"
        )

    @classmethod
    def register_aten(cls, op: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            cls._ATEN_OP_TABLE[op] = fn
            return fn

        return _wrap

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        handler = cls._TORCH_FN_TABLE.get(func)
        if handler is not None:
            return handler(func, types, args, kw)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kw)

    @classmethod
    def __torch_dispatch__(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = {} if kwargs is None else kwargs
        handler = cls._ATEN_OP_TABLE.get(func)
        if handler is not None:
            return handler(func, types, args, kw)
        func_name = str(func)
        if any(
            func_name.startswith(prefix)
            for prefix in (
                "c10d_functional.all_gather_into_tensor.",
                "_c10d_functional.all_gather_into_tensor.",
                "c10d_functional.wait_tensor.",
                "_c10d_functional.wait_tensor.",
                "c10d_functional._wrap_tensor_autograd.",
                "_c10d_functional._wrap_tensor_autograd.",
            )
        ):
            return _op_c10d_forward(func, types, args, kw)
        arg_types = tuple(type(a).__name__ for a in args)
        raise NotImplementedError(
            f"ZipSRState4Bit has no dispatch implementation for {func} with arg_types={arg_types}"
        )


def _op_copy_(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    dst, src = args[0], args[1]
    non_blocking = bool(kwargs.get("non_blocking", False))
    if isinstance(dst, ZipSRState4Bit) and isinstance(src, ZipSRState4Bit):
        if dst.kind != src.kind or dst.block_size != src.block_size or dst._shape != src._shape:
            raise ValueError(
                f"Incompatible ZipSRState4Bit copy_: dst=({dst.kind},{dst.block_size},{tuple(dst._shape)}) "
                f"vs src=({src.kind},{src.block_size},{tuple(src._shape)})"
            )
        dst.codes.copy_(src.codes, non_blocking=non_blocking)
        dst.scale.copy_(src.scale, non_blocking=non_blocking)
        return dst
    if isinstance(dst, ZipSRState4Bit) and isinstance(src, torch.Tensor):
        codes, scale = _quantize_for_kind(src, dst.kind, dst.block_size)
        dst.codes.copy_(codes.to(device=dst.codes.device), non_blocking=non_blocking)
        dst.scale.copy_(scale.to(device=dst.scale.device), non_blocking=non_blocking)
        return dst
    if isinstance(dst, torch.Tensor) and isinstance(src, ZipSRState4Bit):
        dst.copy_(src.dequantize(dtype=dst.dtype), non_blocking=non_blocking)
        return dst
    raise NotImplementedError(f"Unsupported copy_ types: {type(dst)}, {type(src)}")


def _op_to_copy(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    x: ZipSRState4Bit = args[0]
    device = kwargs.get("device", x.codes.device)
    non_blocking = bool(kwargs.get("non_blocking", False))
    app_dtype = kwargs.get("dtype", x.dtype)
    codes = x.codes.to(device=device, non_blocking=non_blocking)
    scale = x.scale.to(device=device, non_blocking=non_blocking)
    out = ZipSRState4Bit(
        codes, scale, kind=x.kind, shape=x._shape, block_size=x.block_size, dtype=app_dtype
    )
    return return_and_correct_aliasing(func, args, kwargs, out)


def _op_lerp_scalar(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    unwrapped = [a.dequantize() if isinstance(a, ZipSRState4Bit) else a for a in args]
    return func(*unwrapped, **kwargs)


def _resolve_view_shape(orig_numel: int, raw_shape: Sequence[int]) -> torch.Size:
    """Resolve any same-numel shape tuple (supporting at most one `-1` dimension)."""
    shape_list = [int(s) for s in raw_shape]
    neg_count = shape_list.count(-1)
    if neg_count > 1:
        raise ValueError(f"Only one dimension can be -1 in view shape, got {tuple(shape_list)}")
    if neg_count == 1:
        known = 1
        neg_idx = -1
        for i, s in enumerate(shape_list):
            if s == -1:
                neg_idx = i
            else:
                if s < 0:
                    raise ValueError(
                        f"Invalid negative dimension {s} in view shape {tuple(shape_list)}"
                    )
                known *= s
        if known == 0:
            if orig_numel != 0:
                raise ValueError(f"Cannot reshape {orig_numel} elements into {tuple(shape_list)}")
            shape_list[neg_idx] = 0
        else:
            if orig_numel % known != 0:
                raise ValueError(
                    f"Shape {tuple(shape_list)} is invalid for input of size {orig_numel}"
                )
            shape_list[neg_idx] = orig_numel // known
    else:
        if any(s < 0 for s in shape_list):
            raise ValueError(f"Invalid negative dimension in view shape {tuple(shape_list)}")
        if math.prod(shape_list) != orig_numel:
            raise ValueError(f"Shape {tuple(shape_list)} is invalid for input of size {orig_numel}")
    return torch.Size(shape_list)


def _op_view(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ZipSRState4Bit:
    x: ZipSRState4Bit = args[0]
    orig_numel = math.prod(x._shape) if len(x._shape) > 0 else 0
    out_shape = _resolve_view_shape(orig_numel, args[1])
    out = ZipSRState4Bit(
        x.codes, x.scale, kind=x.kind, shape=out_shape, block_size=x.block_size, dtype=x.dtype
    )
    return return_and_correct_aliasing(func, args, kwargs, out)


def _op_empty_like(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ZipSRState4Bit:
    x: ZipSRState4Bit = args[0]
    dev = kwargs.get("device", x.codes.device)
    raw_dtype = kwargs.get("dtype", x.dtype)
    app_dtype: torch.dtype = torch.float32 if raw_dtype is None else raw_dtype
    return ZipSRState4Bit.zeros(
        x._shape, kind=x.kind, device=dev, dtype=app_dtype, block_size=x.block_size
    )


def _op_new_empty(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.Tensor:
    x: ZipSRState4Bit = args[0]
    size_t = torch.Size(tuple(int(s) for s in args[1]))
    dev = kwargs.get("device", x.codes.device)
    raw_dtype = kwargs.get("dtype", x.dtype)
    app_dtype: torch.dtype = torch.float32 if raw_dtype is None else raw_dtype
    numel = math.prod(size_t) if len(size_t) > 0 else 0
    if numel % x.block_size == 0:
        return ZipSRState4Bit.zeros(
            size_t, kind=x.kind, device=dev, dtype=app_dtype, block_size=x.block_size
        )
    return torch.empty(size_t, dtype=app_dtype, device=dev)


def _op_cat(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    tensors = list(args[0])
    dim = int(args[1]) if len(args) > 1 else int(kwargs.get("dim", 0))
    if not tensors:
        raise ValueError("torch.cat expected a non-empty list of tensors")
    all_sub = all(isinstance(t, ZipSRState4Bit) for t in tensors)
    if all_sub:
        first: ZipSRState4Bit = tensors[0]
        if dim < 0:
            dim += len(first._shape)
        same_meta = all(
            t.kind == first.kind and t.block_size == first.block_size and t.dtype == first.dtype
            for t in tensors
        )
        # Fast lossless zero-dequant cat on dim=0 when trailing dims match and sizes are block-aligned.
        if (
            dim == 0
            and same_meta
            and all(tuple(t._shape[1:]) == tuple(first._shape[1:]) for t in tensors)
            and all((math.prod(t._shape) % first.block_size) == 0 for t in tensors)
        ):
            codes = torch.cat([t.codes for t in tensors], dim=0)
            scale = torch.cat([t.scale for t in tensors], dim=0)
            out_shape = (sum(t._shape[0] for t in tensors),) + tuple(first._shape[1:])
            return ZipSRState4Bit(
                codes,
                scale,
                kind=first.kind,
                shape=out_shape,
                block_size=first.block_size,
                dtype=first.dtype,
            )
        # Fallback: dequantize -> cat -> requantize when shape is block-128 divisible (e.g. dim=1 TP).
        deq = [t.dequantize() for t in tensors]
        cat_t = torch.cat(deq, dim=dim)
        if same_meta and (cat_t.numel() % first.block_size) == 0:
            return ZipSRState4Bit.from_float(
                cat_t, kind=first.kind, block_size=first.block_size, dtype=first.dtype
            )
        return cat_t
    unwrapped = [t.dequantize() if isinstance(t, ZipSRState4Bit) else t for t in tensors]
    return torch.cat(unwrapped, dim=dim)


def _op_detach_alias(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ZipSRState4Bit:
    x: ZipSRState4Bit = args[0]
    out = ZipSRState4Bit(
        x.codes.detach(),
        x.scale.detach(),
        kind=x.kind,
        shape=x._shape,
        block_size=x.block_size,
        dtype=x.dtype,
    )
    return return_and_correct_aliasing(func, args, kwargs, out)


def _op_clone(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ZipSRState4Bit:
    x: ZipSRState4Bit = args[0]
    return ZipSRState4Bit(
        x.codes.clone(),
        x.scale.clone(),
        kind=x.kind,
        shape=x._shape,
        block_size=x.block_size,
        dtype=x.dtype,
    )


def _op_contiguous(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ZipSRState4Bit:
    x: ZipSRState4Bit = args[0]
    return ZipSRState4Bit(
        x.codes.contiguous(),
        x.scale.contiguous(),
        kind=x.kind,
        shape=x._shape,
        block_size=x.block_size,
        dtype=x.dtype,
    )


def _op_equal(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    a, b = args[0], args[1]
    if not (isinstance(a, ZipSRState4Bit) and isinstance(b, ZipSRState4Bit)):
        return False
    return (
        a.kind == b.kind
        and a.block_size == b.block_size
        and a._shape == b._shape
        and a.dtype == b.dtype
        and bool(torch.equal(a.codes, b.codes))
        and bool(torch.equal(a.scale, b.scale))
    )


def _op_is_pinned(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    x: ZipSRState4Bit = args[0]
    return bool(x.codes.is_pinned() and x.scale.is_pinned())


def _op_slice(func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
    """Slice `ZipSRState4Bit` losslessly on block-aligned `dim=0`, or via dequant-requant on `dim!=0`.

    - `dim=0, step=1`: zero-copy lossless view when aligned to `block_size=128`; fails closed
      with `ValueError('not aligned')` on unaligned `dim=0` cuts.
    - `dim!=0` or `step!=1` (e.g., 2D TP `RowwiseParallel` `Shard(1)`): explicit lossy
      dequantize -> slice -> requantize fallback (returns plain Tensor if resulting numel is
      not divisible by `block_size`).
    """
    x: ZipSRState4Bit = args[0]
    dim = int(args[1]) if len(args) > 1 else 0
    if dim < 0:
        dim += len(x._shape)
    start_raw = args[2] if len(args) > 2 else 0
    end_raw = args[3] if len(args) > 3 else sys.maxsize
    step = int(args[4]) if len(args) > 4 else 1

    if dim != 0 or step != 1:
        dim_sz = x._shape[dim]
        start = 0 if start_raw is None else int(start_raw)
        end = dim_sz if end_raw is None else int(end_raw)
        idx = [slice(None)] * len(x._shape)
        idx[dim] = slice(start, end, step)
        sliced = x.dequantize()[tuple(idx)].contiguous()
        if sliced.numel() % x.block_size == 0:
            return ZipSRState4Bit.from_float(
                sliced, kind=x.kind, block_size=x.block_size, dtype=x.dtype
            )
        return sliced

    dim0 = x._shape[0]
    start = 0 if start_raw is None else int(start_raw)
    end = dim0 if end_raw is None else int(end_raw)
    if start < 0:
        start += dim0
    if end < 0:
        end += dim0
    start = max(0, min(start, dim0))
    end = max(start, min(end, dim0))

    row_stride = math.prod(x._shape[1:]) if len(x._shape) > 1 else 1
    bs = x.block_size
    if (start * row_stride) % bs != 0 or (end * row_stride) % bs != 0:
        raise ValueError(
            f"ZipSRState4Bit slice [{start}:{end}] with row_stride={row_stride} is not aligned "
            f"to block_size={bs}"
        )
    c_start = (start * row_stride) // 2
    c_end = (end * row_stride) // 2
    s_start = (start * row_stride) // bs
    s_end = (end * row_stride) // bs
    new_shape = (end - start,) + tuple(x._shape[1:])
    out = ZipSRState4Bit(
        x.codes[c_start:c_end],
        x.scale[s_start:s_end],
        kind=x.kind,
        shape=new_shape,
        block_size=bs,
        dtype=x.dtype,
    )
    return return_and_correct_aliasing(func, args, kwargs, out)


def _split_by_ranges(
    x: ZipSRState4Bit, types: Any, dim: int, ranges: list[tuple[int, int]]
) -> tuple[torch.Tensor, ...]:
    if dim != 0:
        sizes = [en - st for st, en in ranges]
        return tuple(torch.split(x.dequantize(), sizes, dim=dim))
    return tuple(_op_slice(aten.slice.Tensor, types, (x, dim, st, en, 1), {}) for st, en in ranges)


def _op_split(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor, ...]:
    del func
    x: ZipSRState4Bit = args[0]
    split_size = int(args[1])
    dim = int(args[2]) if len(args) > 2 else int(kwargs.get("dim", 0))
    if dim < 0:
        dim += len(x._shape)
    dim_sz = x._shape[dim]
    if split_size <= 0:
        raise ValueError(f"split_size must be > 0, got {split_size}")
    if dim_sz == 0:
        return (x.clone(),)
    ranges = [(st, min(st + split_size, dim_sz)) for st in range(0, dim_sz, split_size)]
    return _split_by_ranges(x, types, dim, ranges)


def _op_split_with_sizes(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor, ...]:
    del func
    x: ZipSRState4Bit = args[0]
    split_sizes = [int(s) for s in args[1]]
    dim = int(args[2]) if len(args) > 2 else int(kwargs.get("dim", 0))
    if dim < 0:
        dim += len(x._shape)
    dim_sz = x._shape[dim]
    if any(s < 0 for s in split_sizes) or sum(split_sizes) != dim_sz:
        raise ValueError(f"split_sizes {split_sizes} invalid for dim={dim} size={dim_sz}")
    ranges: list[tuple[int, int]] = []
    pos = 0
    for s in split_sizes:
        ranges.append((pos, pos + s))
        pos += s
    return _split_by_ranges(x, types, dim, ranges)


def _op_c10d_forward(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> ZipSRState4Bit:
    x: ZipSRState4Bit = args[0]
    tail = args[1:]
    codes = func(x.codes, *tail, **kwargs)
    scale = func(x.scale, *tail, **kwargs)
    if x.codes.numel() == 0:
        new_dim0 = 0
    else:
        new_dim0 = (x._shape[0] * codes.numel()) // x.codes.numel()
    new_shape = (new_dim0,) + tuple(x._shape[1:])
    return ZipSRState4Bit(
        codes, scale, kind=x.kind, shape=new_shape, block_size=x.block_size, dtype=x.dtype
    )


def _op_constant_pad_nd(
    func: Any, types: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.Tensor:
    """Pad `ZipSRState4Bit` losslessly on block-128-aligned trailing `dim=0` zero pads.

    Enables uneven `DTensor(ZipSRState4Bit).full_tensor()` collectives (e.g., `[191, 128]`
    sharded as `[96, 128]` and `[95, 128]`). Uses `0x77` for `nf4` (`NF4[7] == 0.0`) and
    `0x00` for `dyn4` (`DYN4[0] == 0.0`) with `scale=1e-12` so padded rows dequantize to
    exact `0.0`. Non-aligned or non-zero pads fall back to `dequant -> F.pad -> from_float`.
    """
    x: ZipSRState4Bit = args[0]
    pad = tuple(int(p) for p in args[1])
    pad_val = (
        float(args[2]) if len(args) > 2 and args[2] is not None else float(kwargs.get("value", 0.0))
    )
    ndim = len(x._shape)

    if len(pad) % 2 == 0 and len(pad) <= 2 * ndim and pad_val == 0.0 and ndim >= 1:
        dim_pads: list[tuple[int, int]] = [(0, 0)] * ndim
        for i in range(0, len(pad), 2):
            dim_idx = ndim - 1 - (i // 2)
            dim_pads[dim_idx] = (pad[i], pad[i + 1])
        d0_left, d0_right = dim_pads[0]
        other_zero = all(lft == 0 and rgt == 0 for lft, rgt in dim_pads[1:])
        row_stride = math.prod(x._shape[1:]) if ndim > 1 else 1
        bs = x.block_size
        if other_zero and d0_left == 0 and d0_right >= 0 and (row_stride % bs == 0):
            if d0_right == 0:
                return ZipSRState4Bit(
                    x.codes.clone(),
                    x.scale.clone(),
                    kind=x.kind,
                    shape=x._shape,
                    block_size=bs,
                    dtype=x.dtype,
                )
            extra_elems = d0_right * row_stride
            fill_byte = 0x77 if x.kind in ("nf4", "dyn_signed") else 0x00
            pad_codes = torch.full(
                (extra_elems // 2,), fill_byte, dtype=torch.uint8, device=x.codes.device
            )
            pad_scale = torch.full(
                (extra_elems // bs,), 1e-12, dtype=torch.float32, device=x.scale.device
            )
            new_shape = (x._shape[0] + d0_right,) + tuple(x._shape[1:])
            return ZipSRState4Bit(
                torch.cat([x.codes, pad_codes], dim=0),
                torch.cat([x.scale, pad_scale], dim=0),
                kind=x.kind,
                shape=new_shape,
                block_size=bs,
                dtype=x.dtype,
            )

    padded = torch.nn.functional.pad(
        x.dequantize(), pad, mode="constant", value=pad_val
    ).contiguous()
    if padded.numel() % x.block_size == 0:
        return ZipSRState4Bit.from_float(
            padded, kind=x.kind, block_size=x.block_size, dtype=x.dtype
        )
    return padded


def _register_builtin_ops() -> None:
    ZipSRState4Bit.register_aten(aten.copy_.default)(_op_copy_)
    ZipSRState4Bit.register_aten(aten._to_copy.default)(_op_to_copy)
    ZipSRState4Bit.register_aten(aten.lerp.Scalar)(_op_lerp_scalar)
    ZipSRState4Bit.register_aten(aten.view.default)(_op_view)
    ZipSRState4Bit.register_aten(aten._unsafe_view.default)(_op_view)
    ZipSRState4Bit.register_aten(aten.empty_like.default)(_op_empty_like)
    ZipSRState4Bit.register_aten(aten.new_empty.default)(_op_new_empty)
    ZipSRState4Bit.register_aten(aten.cat.default)(_op_cat)
    ZipSRState4Bit.register_aten(aten.detach.default)(_op_detach_alias)
    ZipSRState4Bit.register_aten(aten.alias.default)(_op_detach_alias)
    ZipSRState4Bit.register_aten(aten.clone.default)(_op_clone)
    ZipSRState4Bit.register_aten(aten.contiguous.default)(_op_contiguous)
    ZipSRState4Bit.register_aten(aten.equal.default)(_op_equal)
    ZipSRState4Bit.register_aten(aten.is_pinned.default)(_op_is_pinned)
    ZipSRState4Bit.register_aten(aten.slice.Tensor)(_op_slice)
    ZipSRState4Bit.register_aten(aten.split.Tensor)(_op_split)
    ZipSRState4Bit.register_aten(aten.split_with_sizes.default)(_op_split_with_sizes)
    ZipSRState4Bit.register_aten(aten.constant_pad_nd.default)(_op_constant_pad_nd)

    try:
        import torch.distributed._functional_collectives  # noqa: F401
    except Exception:
        pass
    for ns_name in ("c10d_functional", "_c10d_functional"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is None:
            continue
        for op_name in ("all_gather_into_tensor", "wait_tensor", "_wrap_tensor_autograd"):
            op_group = getattr(ns, op_name, None)
            if op_group is not None and hasattr(op_group, "default"):
                ZipSRState4Bit.register_aten(op_group.default)(_op_c10d_forward)


_register_builtin_ops()


def is_zipsr_state_4bit(t: Any) -> TypeGuard[ZipSRState4Bit]:
    """Narrow an arbitrary object or unwrapped Tensor to `ZipSRState4Bit`."""
    return isinstance(t, ZipSRState4Bit)


def wrap_local_state_for_dtensor(
    local_state: ZipSRState4Bit, ref_param: torch.Tensor
) -> torch.Tensor:
    """Wrap a local `ZipSRState4Bit` as a `DTensor` matching `ref_param` (and its CPU/GPU device).

    Explicitly moves the constructed `DTensor` back to `ref_param.device` so FSDP2 CPU offload
    tensors are never dragged back onto `device_mesh.device_type`.
    """
    mesh = getattr(ref_param, "device_mesh", None)
    placements = getattr(ref_param, "placements", None)
    if mesh is None or placements is None:
        return local_state
    from .._dtensor import _import_dtensor

    DTensor = _import_dtensor()
    if DTensor is None:
        raise ImportError("torch.distributed.tensor.DTensor is unavailable.")
    out = DTensor.from_local(
        local_tensor=local_state,
        device_mesh=mesh,
        placements=placements,
        run_check=False,
        shape=ref_param.shape,
        stride=ref_param.stride(),
    )
    return out.to(ref_param.device)


if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([ZipSRState4Bit])
