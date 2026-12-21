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
"""Clean-room delta formats: PEFT/Diffusers/ComfyUI LoRA, lossless ULP-diff, BitDelta, LoRA+sparse."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .svd import randomized_svd_lowrank

VLLM_MAX_LORA_RANKS: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 320, 512)
SUPPORTED_DELTA_FORMATS: tuple[str, ...] = (
    "peft-lora",
    "diffusers-lora",
    "comfyui-lora",
    "ulp-diff",
    "bitdelta",
    "lora-sparse",
)
SUPPORTED_COMFY_PREFIXES: tuple[str, ...] = ("flux", "flux2", "wan", "sdxl", "dit")
ZDELTA_MAGIC: bytes = b"ZSRDELTA\x01\x00"

_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
_STR_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}


def validate_vllm_rank(
    rank: int,
    *,
    allow_non_vllm_rank: bool = False,
    snap_vllm_rank: bool = False,
) -> int:
    """Enforce vLLM `MaxLoRARanks` `{1, 8, 16, 32, 64, 128, 256, 320, 512}` unless overridden."""
    r = int(rank)
    if r <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    if r in VLLM_MAX_LORA_RANKS:
        return r
    if snap_vllm_rank:
        for allowed in VLLM_MAX_LORA_RANKS:
            if allowed >= r:
                return allowed
        if allow_non_vllm_rank:
            return r
        raise ValueError(
            f"rank={r} exceeds maximum vLLM MaxLoRARanks ({VLLM_MAX_LORA_RANKS[-1]}); "
            "pass --allow-non-vllm-rank to bypass."
        )
    if allow_non_vllm_rank:
        return r
    raise ValueError(
        f"rank={r} is not in vLLM MaxLoRARanks {VLLM_MAX_LORA_RANKS}; "
        "pass --snap-vllm-rank or --allow-non-vllm-rank."
    )


def strip_weight_suffix(key: str) -> str:
    """Strip trailing `.weight` from a linear parameter FQN."""
    return key[:-7] if key.endswith(".weight") else key


def _strip_known_backbone_prefix(mod_fqn: str) -> str:
    for pref in ("diffusion_model.", "transformer.", "unet."):
        if mod_fqn.startswith(pref):
            return mod_fqn[len(pref) :]
    return mod_fqn


def format_lora_keys(
    param_key: str,
    fmt: str,
    *,
    arch_prefix: str = "flux",
) -> tuple[str, str, str | None]:
    """Return `(key_a_or_down, key_b_or_up, key_alpha_or_none)` for a LoRA export format."""
    mod_fqn = strip_weight_suffix(param_key)
    if fmt == "peft-lora":
        base = f"base_model.model.{mod_fqn}"
        return f"{base}.lora_A.weight", f"{base}.lora_B.weight", None
    core_fqn = _strip_known_backbone_prefix(mod_fqn)
    if fmt == "diffusers-lora":
        base = f"transformer.{core_fqn}"
        return f"{base}.lora_A.weight", f"{base}.lora_B.weight", None
    if fmt == "comfyui-lora":
        pref = str(arch_prefix).strip().lower()
        if pref not in SUPPORTED_COMFY_PREFIXES:
            raise ValueError(
                f"Unsupported arch_prefix={arch_prefix!r}; expected one of {SUPPORTED_COMFY_PREFIXES}"
            )
        if pref in ("wan", "dit"):
            base = f"diffusion_model.{core_fqn}"
        elif pref == "flux2":
            base = f"lora_transformer_{core_fqn.replace('.', '_')}"
        else:
            base = f"lora_unet_{core_fqn.replace('.', '_')}"
        return f"{base}.lora_down.weight", f"{base}.lora_up.weight", f"{base}.alpha"
    raise ValueError(f"format_lora_keys does not support fmt={fmt!r}")


def build_peft_adapter_config(
    *,
    rank: int,
    target_modules: Sequence[str],
    base_model_name_or_path: str = "",
    task_type: str = "CAUSAL_LM",
    rank_pattern: Mapping[str, int] | None = None,
    alpha_pattern: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build standard HuggingFace PEFT `adapter_config.json` with `lora_alpha / r == 1.0`."""
    r = int(rank)
    cfg: dict[str, Any] = {
        "alpha_pattern": dict(alpha_pattern or {}),
        "auto_mapping": None,
        "base_model_name_or_path": str(base_model_name_or_path),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": r,
        "lora_dropout": 0.0,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": r,
        "rank_pattern": dict(rank_pattern or {}),
        "revision": None,
        "target_modules": sorted(set(str(m) for m in target_modules)),
        "task_type": str(task_type),
        "use_dora": False,
        "use_rslora": False,
    }
    return cfg


def _try_import_zstd_backend() -> tuple[str, Any | None]:
    """Lazily locate `zstandard` or Python 3.14 `compression.zstd` without top-level deps."""
    try:
        import zstandard  # type: ignore[import-not-found]

        return "zstandard", zstandard
    except ImportError:
        pass
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        return "compression.zstd", stdlib_zstd
    except ImportError:
        pass
    return "none", None


def _compress_bytes(data: bytes, compression: str = "auto") -> tuple[bytes, str]:
    pref = str(compression).strip().lower()
    if pref == "raw":
        return data, "raw"
    if pref in ("auto", "zstd"):
        kind, mod = _try_import_zstd_backend()
        if mod is not None:
            if kind == "zstandard":
                cctx = mod.ZstdCompressor(level=3)
                return bytes(cctx.compress(data)), "zstd"
            return bytes(mod.compress(data, level=3)), "zstd"
        if pref == "zstd":
            raise ImportError(
                "compression='zstd' requested but neither 'zstandard' nor stdlib 'compression.zstd' is available."
            )
    if pref in ("auto", "zlib"):
        return zlib.compress(data, level=6), "zlib"
    raise ValueError(
        f"Unsupported compression={compression!r}; expected 'auto', 'zstd', 'zlib', or 'raw'."
    )


_MAX_ZDELTA_HEADER_BYTES: int = 64 * 1024 * 1024
_MAX_ZDELTA_UNCOMPRESSED_BYTES: int = 16 * 1024**3


def _decompress_bytes(payload: bytes, codec: str, expected_bytes: int) -> bytes:
    """Bounded decompression defending against bombs, truncation, and trailing garbage (`P0-2`)."""
    if expected_bytes < 0 or expected_bytes > _MAX_ZDELTA_UNCOMPRESSED_BYTES:
        raise ValueError(
            f".zdelta expected_bytes={expected_bytes} outside safe range [0, {_MAX_ZDELTA_UNCOMPRESSED_BYTES}]."
        )
    if codec == "raw":
        if len(payload) != expected_bytes:
            raise ValueError(
                f".zdelta raw payload size mismatch: got {len(payload)}, expected {expected_bytes}."
            )
        return payload
    if codec == "zlib":
        dec = zlib.decompressobj()
        out = dec.decompress(payload, expected_bytes + 1)
        if len(out) > expected_bytes:
            raise ValueError(
                "Decompressed .zdelta zlib payload exceeds expected size (bomb guard)."
            )
        if not dec.eof:
            raise ValueError("Truncated or oversized .zdelta zlib stream.")
        if dec.unused_data or dec.unconsumed_tail:
            raise ValueError("Trailing or unconsumed data in .zdelta zlib payload.")
        if len(out) != expected_bytes:
            raise ValueError(
                f"Decompressed .zdelta zlib length mismatch: got {len(out)}, expected {expected_bytes}."
            )
        return out
    if codec == "zstd":
        kind, mod = _try_import_zstd_backend()
        if mod is None:
            raise ImportError(
                "Archive was compressed with 'zstd' but neither 'zstandard' nor stdlib 'compression.zstd' is available."
            )
        if kind == "zstandard":
            dctx = mod.ZstdDecompressor()
            with dctx.stream_reader(io.BytesIO(payload)) as reader:
                out = bytes(reader.read(expected_bytes + 1))
            if len(out) != expected_bytes:
                raise ValueError(
                    f"Decompressed .zdelta zstd size mismatch or bomb: got {len(out)}, expected {expected_bytes}."
                )
            return out
        zd = mod.ZstdDecompressor()
        out = bytes(zd.decompress(payload, max_length=expected_bytes + 1))
        if len(out) > expected_bytes:
            raise ValueError(
                "Decompressed .zdelta zstd payload exceeds expected size (bomb guard)."
            )
        if not bool(getattr(zd, "eof", True)) or bool(getattr(zd, "unused_data", b"")):
            raise ValueError("Truncated or trailing data in .zdelta zstd payload.")
        if len(out) != expected_bytes:
            raise ValueError(
                f"Decompressed .zdelta zstd length mismatch: got {len(out)}, expected {expected_bytes}."
            )
        return out
    raise ValueError(f"Unsupported .zdelta codec={codec!r}")


def _tensor_to_bytes_no_numpy(t: torch.Tensor) -> bytes:
    """Convert contiguous CPU tensor to exact raw bytes without importing `numpy`."""
    cpu = t.detach().cpu().contiguous()
    if cpu.numel() == 0:
        return b""
    u8 = cpu.view(-1).view(torch.uint8)
    # `bytes(tensor.tolist())` is exact, zero-numpy, and works on PyTorch >=2.4;
    # use untyped_storage byte slice via ctypes for fast zero-copy conversion.
    import ctypes

    nbytes = int(u8.numel())
    buf = (ctypes.c_ubyte * nbytes).from_address(int(u8.data_ptr()))
    return bytes(buf)


def _bytes_to_tensor_no_numpy(raw: bytes, dtype: torch.dtype, shape: Sequence[int]) -> torch.Tensor:
    """Reconstruct exact CPU tensor from raw bytes without importing `numpy`."""
    n_elems = 1
    for d in shape:
        n_elems *= int(d)
    if n_elems == 0:
        return torch.empty(tuple(int(d) for d in shape), dtype=dtype, device="cpu")
    u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    return u8.view(dtype).reshape(tuple(int(d) for d in shape)).contiguous()


def _encode_ordered_u16_diff(w0: torch.Tensor, w_ft: torch.Tensor) -> bytes:
    """Bijective sign-magnitude ordered-int16 ULP delta + zigzag + 2 byte planes."""
    b0 = w0.detach().cpu().contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    b1 = w_ft.detach().cpu().contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    o0 = torch.where((b0 & 0x8000) != 0, (~b0) & 0xFFFF, b0 | 0x8000)
    o1 = torch.where((b1 & 0x8000) != 0, (~b1) & 0xFFFF, b1 | 0x8000)
    diff = (o1 - o0) & 0xFFFF
    signed = torch.where(diff >= 0x8000, diff - 0x10000, diff)
    zz = ((signed << 1) ^ (signed >> 15)) & 0xFFFF
    hi = ((zz >> 8) & 0xFF).to(torch.uint8).reshape(-1)
    lo = (zz & 0xFF).to(torch.uint8).reshape(-1)
    planes = torch.cat([hi, lo], dim=0).contiguous()
    return _tensor_to_bytes_no_numpy(planes)


def _decode_ordered_u16_diff(
    w0: torch.Tensor,
    planes_bytes: bytes,
    dtype: torch.dtype,
    shape: Sequence[int],
) -> torch.Tensor:
    """Exact 0-ULP inverse of `_encode_ordered_u16_diff` (handles -0.0, subnormals, NaN/Inf)."""
    n = int(w0.numel())
    planes = _bytes_to_tensor_no_numpy(planes_bytes, torch.uint8, (2 * n,))
    hi = planes[:n].to(torch.int32)
    lo = planes[n:].to(torch.int32)
    zz = (hi << 8) | lo
    signed = (zz >> 1) ^ -(zz & 1)
    diff = signed & 0xFFFF
    b0 = w0.detach().cpu().contiguous().reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
    o0 = torch.where((b0 & 0x8000) != 0, (~b0) & 0xFFFF, b0 | 0x8000)
    o1 = (o0 + diff) & 0xFFFF
    b1 = torch.where((o1 & 0x8000) != 0, o1 & 0x7FFF, (~o1) & 0xFFFF)
    out = b1.to(torch.int16).view(dtype).reshape(tuple(int(d) for d in shape)).contiguous()
    return out


def _encode_ordered_u32_diff(w0: torch.Tensor, w_ft: torch.Tensor) -> bytes:
    """Bijective sign-magnitude ordered-int32 ULP delta + zigzag + 4 byte planes."""
    b0 = w0.detach().cpu().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    b1 = w_ft.detach().cpu().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    o0 = torch.where((b0 & 0x80000000) != 0, (~b0) & 0xFFFFFFFF, b0 | 0x80000000)
    o1 = torch.where((b1 & 0x80000000) != 0, (~b1) & 0xFFFFFFFF, b1 | 0x80000000)
    diff = (o1 - o0) & 0xFFFFFFFF
    signed = torch.where(diff >= 0x80000000, diff - 0x100000000, diff)
    zz = ((signed << 1) ^ (signed >> 31)) & 0xFFFFFFFF
    planes = torch.cat(
        [
            ((zz >> 24) & 0xFF).to(torch.uint8).reshape(-1),
            ((zz >> 16) & 0xFF).to(torch.uint8).reshape(-1),
            ((zz >> 8) & 0xFF).to(torch.uint8).reshape(-1),
            (zz & 0xFF).to(torch.uint8).reshape(-1),
        ],
        dim=0,
    ).contiguous()
    return _tensor_to_bytes_no_numpy(planes)


def _decode_ordered_u32_diff(
    w0: torch.Tensor,
    planes_bytes: bytes,
    dtype: torch.dtype,
    shape: Sequence[int],
) -> torch.Tensor:
    """Exact 0-ULP inverse of `_encode_ordered_u32_diff`."""
    n = int(w0.numel())
    planes = _bytes_to_tensor_no_numpy(planes_bytes, torch.uint8, (4 * n,))
    b3 = planes[:n].to(torch.int64)
    b2 = planes[n : 2 * n].to(torch.int64)
    b1p = planes[2 * n : 3 * n].to(torch.int64)
    b0p = planes[3 * n :].to(torch.int64)
    zz = (b3 << 24) | (b2 << 16) | (b1p << 8) | b0p
    signed = (zz >> 1) ^ -(zz & 1)
    diff = signed & 0xFFFFFFFF
    b0 = w0.detach().cpu().contiguous().reshape(-1).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    o0 = torch.where((b0 & 0x80000000) != 0, (~b0) & 0xFFFFFFFF, b0 | 0x80000000)
    o1 = (o0 + diff) & 0xFFFFFFFF
    b1 = torch.where((o1 & 0x80000000) != 0, o1 & 0x7FFFFFFF, (~o1) & 0xFFFFFFFF)
    out = b1.to(torch.int32).view(dtype).reshape(tuple(int(d) for d in shape)).contiguous()
    return out


def pack_ulp_diff_bytes(
    base_sd: Mapping[str, torch.Tensor],
    ft_sd: Mapping[str, torch.Tensor],
    *,
    compression: str = "auto",
) -> tuple[bytes, dict[str, Any]]:
    """Serialize lossless 0-ULP diff container (`.zdelta`) covering all matched tensor keys."""
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    raw_bytes_total = 0

    common_keys = sorted(k for k in ft_sd if k in base_sd)
    if not common_keys:
        raise ValueError("pack_ulp_diff_bytes found 0 matching keys between base and ft state.")

    for key in common_keys:
        w0 = base_sd[key].detach().cpu().contiguous()
        w_ft = ft_sd[key].detach().cpu().contiguous()
        if w0.shape != w_ft.shape or w0.dtype != w_ft.dtype:
            raise ValueError(
                f"Shape/dtype mismatch for key {key!r}: base=({tuple(w0.shape)}, {w0.dtype}) "
                f"vs ft=({tuple(w_ft.shape)}, {w_ft.dtype})"
            )
        dt_str = _DTYPE_TO_STR.get(w_ft.dtype)
        if dt_str is None:
            raise ValueError(f"Unsupported dtype {w_ft.dtype} for ulp-diff key {key!r}")

        ft_raw = _tensor_to_bytes_no_numpy(w_ft)
        sha256_hex = hashlib.sha256(ft_raw).hexdigest()
        raw_bytes_total += len(ft_raw)

        if w_ft.numel() == 0:
            plane_bytes = b""
            enc_kind = "raw_xor"
        elif w_ft.dtype in (torch.bfloat16, torch.float16):
            plane_bytes = _encode_ordered_u16_diff(w0, w_ft)
            enc_kind = "ordered_u16_plane"
        elif w_ft.dtype == torch.float32:
            plane_bytes = _encode_ordered_u32_diff(w0, w_ft)
            enc_kind = "ordered_u32_plane"
        else:
            b0_u8 = w0.view(-1).view(torch.uint8)
            b1_u8 = w_ft.view(-1).view(torch.uint8)
            plane_bytes = _tensor_to_bytes_no_numpy(b0_u8 ^ b1_u8)
            enc_kind = "raw_xor"

        chunks.append(plane_bytes)
        entries.append(
            {
                "key": key,
                "dtype": dt_str,
                "shape": [int(d) for d in w_ft.shape],
                "encoding": enc_kind,
                "offset": offset,
                "length": len(plane_bytes),
                "sha256": sha256_hex,
            }
        )
        offset += len(plane_bytes)

    joined = b"".join(chunks)
    compressed, codec = _compress_bytes(joined, compression=compression)
    header = {
        "format": "ulp-diff",
        "version": 1,
        "codec": codec,
        "raw_total_bytes": raw_bytes_total,
        "uncompressed_plane_bytes": len(joined),
        "compressed_bytes": len(compressed),
        "entries": entries,
    }
    header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    blob = ZDELTA_MAGIC + struct.pack("<Q", len(header_bytes)) + header_bytes + compressed
    stats = {
        "format": "ulp-diff",
        "codec": codec,
        "n_tensors": len(entries),
        "base_bytes": raw_bytes_total,
        "delta_bytes": len(blob),
        "compression_ratio": (len(blob) / raw_bytes_total) if raw_bytes_total > 0 else 1.0,
    }
    return blob, stats


def unpack_ulp_diff_bytes(
    base_sd: Mapping[str, torch.Tensor],
    blob: bytes,
    *,
    verify: bool = True,
) -> dict[str, torch.Tensor]:
    """Reconstruct exact 0-ULP tensors from `.zdelta` container bytes (hardened `P0-2`)."""
    if not blob.startswith(ZDELTA_MAGIC):
        raise ValueError("Invalid .zdelta magic header.")
    pos = len(ZDELTA_MAGIC)
    if len(blob) < pos + 8:
        raise ValueError("Truncated .zdelta header length.")
    (hdr_len,) = struct.unpack("<Q", blob[pos : pos + 8])
    pos += 8
    if hdr_len > _MAX_ZDELTA_HEADER_BYTES or len(blob) < pos + hdr_len:
        raise ValueError("Truncated or oversized .zdelta JSON header.")
    header = json.loads(blob[pos : pos + hdr_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Invalid .zdelta header object.")
    if header.get("format") != "ulp-diff":
        raise ValueError(f"Invalid .zdelta format={header.get('format')!r}; expected 'ulp-diff'.")
    if header.get("version") != 1:
        raise ValueError(f"Unsupported .zdelta version={header.get('version')!r}; expected 1.")
    entries = header.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Invalid .zdelta header entries; expected list.")

    compressed_payload = blob[pos + hdr_len :]
    decl_comp = header.get("compressed_bytes")
    if (
        isinstance(decl_comp, bool)
        or not isinstance(decl_comp, int)
        or decl_comp != len(compressed_payload)
    ):
        raise ValueError(
            f".zdelta compressed_bytes mismatch: header={decl_comp!r} vs actual={len(compressed_payload)}."
        )

    validated: list[tuple[str, torch.dtype, tuple[int, ...], str, int, int, str, torch.Tensor]] = []
    seen_keys: set[str] = set()
    cursor = 0
    expected_raw_bytes = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid .zdelta entry; expected dict.")
        key = str(entry["key"])
        if key in seen_keys:
            raise ValueError(f"Duplicate .zdelta entry key {key!r}.")
        seen_keys.add(key)
        if key not in base_sd:
            raise KeyError(f"Base state missing required ulp-diff key {key!r}")
        dt_str = str(entry["dtype"])
        if dt_str not in _STR_TO_DTYPE:
            raise ValueError(f"Unsupported .zdelta dtype {dt_str!r} for key {key!r}.")
        dtype = _STR_TO_DTYPE[dt_str]
        raw_shape = entry["shape"]
        if not isinstance(raw_shape, list):
            raise ValueError(f"Invalid shape for .zdelta key {key!r}.")
        shape_tuple = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in shape_tuple):
            raise ValueError(f"Negative dimension in .zdelta key {key!r}: {shape_tuple}.")
        w0 = base_sd[key].detach().cpu().contiguous()
        if w0.shape != shape_tuple or w0.dtype != dtype:
            raise ValueError(f"Base mismatch for key {key!r}")
        start = entry.get("offset")
        length = entry.get("length")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(length, bool)
            or not isinstance(length, int)
        ):
            raise ValueError(f"Invalid offset/length types for .zdelta key {key!r}.")
        if start < 0 or length < 0 or start != cursor:
            raise ValueError(
                f"Non-contiguous or negative .zdelta range for key {key!r}: "
                f"offset={start}, length={length}, expected_offset={cursor}."
            )
        tensor_bytes = int(w0.numel() * w0.element_size())
        enc = str(entry["encoding"])
        if w0.numel() == 0:
            if length != 0:
                raise ValueError(f"Empty tensor {key!r} must have length=0, got {length}.")
        elif length != tensor_bytes:
            raise ValueError(
                f"Invalid plane length for non-empty key {key!r}: got {length}, expected {tensor_bytes}."
            )
        expected_raw_bytes += tensor_bytes
        cursor += length
        validated.append((key, dtype, shape_tuple, enc, start, length, str(entry["sha256"]), w0))

    decl_raw = header.get("raw_total_bytes")
    if (
        isinstance(decl_raw, bool)
        or not isinstance(decl_raw, int)
        or decl_raw != expected_raw_bytes
    ):
        raise ValueError(
            f".zdelta raw_total_bytes mismatch: header={decl_raw!r} vs expected={expected_raw_bytes}."
        )
    decl_plane = header.get("uncompressed_plane_bytes")
    if isinstance(decl_plane, bool) or not isinstance(decl_plane, int) or decl_plane != cursor:
        raise ValueError(
            f".zdelta uncompressed_plane_bytes mismatch: header={decl_plane!r} vs expected={cursor}."
        )

    payload = _decompress_bytes(compressed_payload, str(header.get("codec", "")), cursor)

    out: dict[str, torch.Tensor] = {}
    for key, dtype, shape_tuple, enc, start, length, sha_hex, w0 in validated:
        chunk = payload[start : start + length]
        if len(chunk) != length:
            raise ValueError(f"Truncated .zdelta chunk for key {key!r}.")
        if w0.numel() == 0:
            recon = torch.empty(shape_tuple, dtype=dtype, device="cpu")
        elif enc == "ordered_u16_plane":
            recon = _decode_ordered_u16_diff(w0, chunk, dtype, shape_tuple)
        elif enc == "ordered_u32_plane":
            recon = _decode_ordered_u32_diff(w0, chunk, dtype, shape_tuple)
        elif enc == "raw_xor":
            diff_u8 = _bytes_to_tensor_no_numpy(
                chunk, torch.uint8, (int(w0.numel() * w0.element_size()),)
            )
            recon_u8 = w0.view(-1).view(torch.uint8) ^ diff_u8
            recon = recon_u8.view(dtype).reshape(shape_tuple).contiguous()
        else:
            raise ValueError(f"Unknown ulp-diff encoding {enc!r}")
        if verify:
            actual_sha = hashlib.sha256(_tensor_to_bytes_no_numpy(recon)).hexdigest()
            if actual_sha != sha_hex:
                raise RuntimeError(f"ulp-diff SHA-256 verification failed for key {key!r}")
        out[key] = recon
    return out


def encode_bitdelta(
    delta_w: torch.Tensor,
    *,
    per_row: bool = True,
) -> dict[str, torch.Tensor]:
    """Pack 1-bit `sign(delta_w)` (`0.125 B/p`) + FP32 magnitude scale `alpha`."""
    x = delta_w.detach().to(dtype=torch.float32)
    orig_shape = torch.tensor(list(x.shape), dtype=torch.int64, device=x.device)
    if x.numel() == 0:
        alpha_empty = torch.zeros(
            (int(x.shape[0]),) if (per_row and x.ndim >= 2) else (1,),
            dtype=torch.float32,
            device=x.device,
        )
        return {
            "packed": torch.empty((0,), dtype=torch.uint8, device=x.device),
            "alpha": alpha_empty,
            "shape": orig_shape,
        }
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("encode_bitdelta received non-finite delta_w tensor.")
    if per_row and x.ndim >= 2:
        flat_rows = x.reshape(int(x.shape[0]), -1)
        alpha = flat_rows.abs().mean(dim=1).to(dtype=torch.float32).contiguous()
    else:
        alpha = x.abs().mean().reshape(1).to(dtype=torch.float32).contiguous()
    signs = (x.reshape(-1) >= 0.0).to(dtype=torch.uint8)
    n = int(signs.numel())
    pad = (-n) % 8
    if pad:
        signs = torch.nn.functional.pad(signs, (0, pad))
    bits_mat = signs.view(-1, 8)
    shifts = torch.arange(8, dtype=torch.uint8, device=bits_mat.device).view(1, 8)
    packed = (bits_mat << shifts).sum(dim=1).to(dtype=torch.uint8).contiguous()
    return {"packed": packed, "alpha": alpha, "shape": orig_shape}


def decode_bitdelta(
    packed: torch.Tensor,
    alpha: torch.Tensor,
    shape: Sequence[int],
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack 1-bit BitDelta back to dense delta tensor."""
    target_shape = tuple(int(d) for d in shape)
    n = 1
    for d in target_shape:
        n *= d
    p = packed.detach().reshape(-1).to(dtype=torch.uint8)
    shifts = torch.arange(8, dtype=torch.uint8, device=p.device).view(1, 8)
    bits = ((p.unsqueeze(1) >> shifts) & 1).reshape(-1)[:n].to(dtype=torch.float32)
    signs = bits * 2.0 - 1.0
    a = alpha.detach().to(device=p.device, dtype=torch.float32)
    if a.numel() == 1:
        out = signs * a.reshape(())
    else:
        rows = target_shape[0]
        out = (signs.view(rows, -1) * a.view(rows, 1)).reshape(-1)
    return out.reshape(target_shape).to(dtype=out_dtype).contiguous()


def encode_lora_sparse(
    delta_w: torch.Tensor,
    *,
    rank: int,
    sparse_ratio: float = 0.01,
    seed: int = 0,
    n_iter: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Decompose 2D `delta_w` into rank-`r` `(A, B)` plus top-`k` sparse residual `(idx, val)`."""
    if not (0.0 <= sparse_ratio <= 1.0):
        raise ValueError(f"sparse_ratio must be in [0, 1], got {sparse_ratio}")
    a, b, svd_stats = randomized_svd_lowrank(
        delta_w, rank=rank, seed=seed, n_iter=n_iter, out_dtype=out_dtype
    )
    x = delta_w.detach().to(dtype=torch.float32)
    recon_lr = b.to(dtype=torch.float32) @ a.to(dtype=torch.float32)
    res_flat = (x - recon_lr).reshape(-1)
    numel = int(res_flat.numel())
    k = min(numel, int(round(numel * float(sparse_ratio)))) if sparse_ratio > 0.0 else 0
    if k > 0 and float(res_flat.abs().max().item()) > 0.0:
        _, top_idx = torch.topk(res_flat.abs(), k, sorted=False)
        idx_dtype = torch.int32 if numel <= 0x7FFFFFFF else torch.int64
        sp_idx = top_idx.to(dtype=idx_dtype).contiguous()
        sp_val = res_flat[top_idx].to(dtype=out_dtype).contiguous()
    else:
        sp_idx = torch.empty((0,), dtype=torch.int32, device=delta_w.device)
        sp_val = torch.empty((0,), dtype=out_dtype, device=delta_w.device)

    recon_full = recon_lr.reshape(-1).clone()
    if sp_idx.numel() > 0:
        recon_full.index_add_(0, sp_idx.to(dtype=torch.long), sp_val.to(dtype=torch.float32))
    fro_norm = float(svd_stats["fro_norm"])
    fro_err = float(torch.linalg.norm(x.reshape(-1) - recon_full).item())
    stats = dict(svd_stats)
    stats["sparse_nnz"] = int(sp_idx.numel())
    stats["fro_error"] = fro_err
    stats["rel_fro_error"] = (fro_err / fro_norm) if fro_norm > 0.0 else 0.0
    return {"lora_A": a, "lora_B": b, "sparse_idx": sp_idx, "sparse_val": sp_val}, stats


def decode_lora_sparse(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    sparse_idx: torch.Tensor,
    sparse_val: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reconstruct dense delta from rank-`r` factors plus COO flat sparse residual."""
    dense = (lora_b.to(dtype=torch.float32) @ lora_a.to(dtype=torch.float32)).reshape(-1)
    if sparse_idx.numel() > 0:
        dense = dense.clone()
        dense.index_add_(
            0,
            sparse_idx.to(device=dense.device, dtype=torch.long),
            sparse_val.to(device=dense.device, dtype=torch.float32),
        )
    out_shape = (int(lora_b.shape[0]), int(lora_a.shape[1]))
    return dense.reshape(out_shape).to(dtype=out_dtype).contiguous()
