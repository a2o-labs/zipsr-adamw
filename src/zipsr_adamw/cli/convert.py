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
"""Bidirectional checkpoint migration CLI (`zipsr-convert`).

Subcommands:
  - `from-adamw`:    Convert standard `torch.optim.AdamW` state_dict -> ZipSR Schema v2.
  - `from-bnb`:      Convert `bitsandbytes` 8-bit (`state1`/`state2`/`qmap1`/`qmap2`) -> ZipSR Schema v2 (pure PyTorch).
  - `from-torchao`:  Convert `torchao` `OptimState4bit` (live or dict) -> ZipSR Schema v2 (pure PyTorch).
  - `to-adamw`:      Dequantize ZipSR Schema v2 -> standard `torch.optim.AdamW` (optional `kahan_i8` fold).
  - `export-hf`:     Export HF sharded `safetensors` (or `.pt` fallback) with optional EMA / Kahan folding and zero custom keys.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

    from .._dtensor import unwrap_local as _unwrap_local
    from ..core.state_subclass import ZipSRState4Bit
    from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_named_params
    from ..optim import SUPPORTED_MODES, ZIPSR_STATE_SCHEMA_VERSION
    from ..quant import (
        ADAMW4BIT_BLOCK_SIZE,
        ADAMW4BIT_MIN_NUMEL,
        DEFAULT_PHILOX_ROUNDS,
        DYN4_LEVELS_TUPLE,
        FP32_MAX,
        GUARDED_ABSMAX_EPS,
        NF4_LEVELS_TUPLE,
        _bracket_lo_15,
        bf16_half_ulp_f32,
        dequantize_table_block128,
        make_codebook_tensor,
        pack_uint4,
        quantize_nf4_block128,
    )
else:
    torch: Any = None
    dist: Any = None
    _unwrap_local: Any = None
    ZipSRState4Bit: Any = None
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: Any = None
    split_zipsr_named_params: Any = None
    SUPPORTED_MODES: Any = None
    ZIPSR_STATE_SCHEMA_VERSION: Any = None
    ADAMW4BIT_BLOCK_SIZE: Any = 128
    ADAMW4BIT_MIN_NUMEL: Any = 4096
    DEFAULT_PHILOX_ROUNDS: Any = 7
    DYN4_LEVELS_TUPLE: Any = None
    FP32_MAX: Any = None
    GUARDED_ABSMAX_EPS: Any = None
    NF4_LEVELS_TUPLE: Any = None
    _bracket_lo_15: Any = None
    bf16_half_ulp_f32: Any = None
    dequantize_table_block128: Any = None
    make_codebook_tensor: Any = None
    pack_uint4: Any = None
    quantize_nf4_block128: Any = None

_CLI_SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)
_CLI_DEFAULT_BLOCK_SIZE: int = 128
_CLI_DEFAULT_MIN_NUMEL: int = 4096
_CLI_DEFAULT_PHILOX_ROUNDS: int = 7
_TORCH_LOADED: bool = False


def _ensure_torch() -> None:
    """Lazily import PyTorch & torch-coupled helpers so `--help` needs zero `torch` (`RT3-08`)."""
    global _TORCH_LOADED
    if _TORCH_LOADED:
        return
    import torch as _torch
    import torch.distributed as _dist

    from .._dtensor import unwrap_local as _unwrap_local
    from ..core.state_subclass import ZipSRState4Bit as _ZipSRState4Bit
    from ..grouping import (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS as _DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    )
    from ..grouping import split_zipsr_named_params as _split_zipsr_named_params
    from ..optim import SUPPORTED_MODES as _SUPPORTED_MODES
    from ..optim import ZIPSR_STATE_SCHEMA_VERSION as _ZIPSR_STATE_SCHEMA_VERSION
    from ..quant import (
        ADAMW4BIT_BLOCK_SIZE as _ADAMW4BIT_BLOCK_SIZE,
    )
    from ..quant import (
        ADAMW4BIT_MIN_NUMEL as _ADAMW4BIT_MIN_NUMEL,
    )
    from ..quant import (
        DEFAULT_PHILOX_ROUNDS as _DEFAULT_PHILOX_ROUNDS,
    )
    from ..quant import (
        DYN4_LEVELS_TUPLE as _DYN4_LEVELS_TUPLE,
    )
    from ..quant import (
        FP32_MAX as _FP32_MAX,
    )
    from ..quant import (
        GUARDED_ABSMAX_EPS as _GUARDED_ABSMAX_EPS,
    )
    from ..quant import (
        NF4_LEVELS_TUPLE as _NF4_LEVELS_TUPLE,
    )
    from ..quant import (
        _bracket_lo_15 as _b_lo_15,
    )
    from ..quant import (
        bf16_half_ulp_f32 as _bf16_half_ulp_f32,
    )
    from ..quant import (
        dequantize_table_block128 as _dequantize_table_block128,
    )
    from ..quant import (
        make_codebook_tensor as _make_codebook_tensor,
    )
    from ..quant import (
        pack_uint4 as _pack_uint4,
    )
    from ..quant import (
        quantize_nf4_block128 as _quantize_nf4_block128,
    )

    globals().update(
        {
            "torch": _torch,
            "dist": _dist,
            "_unwrap_local": _unwrap_local,
            "ZipSRState4Bit": _ZipSRState4Bit,
            "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS": _DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
            "split_zipsr_named_params": _split_zipsr_named_params,
            "SUPPORTED_MODES": _SUPPORTED_MODES,
            "ZIPSR_STATE_SCHEMA_VERSION": _ZIPSR_STATE_SCHEMA_VERSION,
            "ADAMW4BIT_BLOCK_SIZE": _ADAMW4BIT_BLOCK_SIZE,
            "ADAMW4BIT_MIN_NUMEL": _ADAMW4BIT_MIN_NUMEL,
            "DEFAULT_PHILOX_ROUNDS": _DEFAULT_PHILOX_ROUNDS,
            "DYN4_LEVELS_TUPLE": _DYN4_LEVELS_TUPLE,
            "FP32_MAX": _FP32_MAX,
            "GUARDED_ABSMAX_EPS": _GUARDED_ABSMAX_EPS,
            "NF4_LEVELS_TUPLE": _NF4_LEVELS_TUPLE,
            "_bracket_lo_15": _b_lo_15,
            "bf16_half_ulp_f32": _bf16_half_ulp_f32,
            "dequantize_table_block128": _dequantize_table_block128,
            "make_codebook_tensor": _make_codebook_tensor,
            "pack_uint4": _pack_uint4,
            "quantize_nf4_block128": _quantize_nf4_block128,
        }
    )
    _TORCH_LOADED = True


def _reject_symlink(path: Path, role: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {role} path: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_torch_save(obj: Any, path: Path) -> None:
    _ensure_torch()
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


FORBIDDEN_HF_KEY_SUBSTRINGS: tuple[str, ...] = (
    "zipsr_",
    "kahan_i8",
    "m_q",
    "v_q",
    "m_scale",
    "v_scale",
    "expert_steps",
    "ema_grad_norm",
)

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)?\s*$", re.IGNORECASE)
_UNIT_MULT: dict[str, int] = {
    "": 1,
    "B": 1,
    "KB": 1000,
    "KIB": 1024,
    "MB": 1000**2,
    "MIB": 1024**2,
    "GB": 1000**3,
    "GIB": 1024**3,
    "TB": 1000**4,
    "TIB": 1024**4,
}


def _parse_size_bytes(spec: str | int) -> int:
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"max_shard_size must be positive, got {spec}")
        return spec
    m = _SIZE_RE.match(str(spec))
    if not m:
        raise ValueError(
            f"Cannot parse --max-shard-size={spec!r} (e.g. '5GB', '512MiB', '1048576')"
        )
    val = float(m.group(1))
    unit = (m.group(2) or "B").upper()
    out = int(val * _UNIT_MULT[unit])
    if out <= 0:
        raise ValueError(f"max_shard_size must be positive, got {spec!r}")
    return out


def _extract_step_int(val: Any) -> int:
    _ensure_torch()
    if val is None:
        return 0
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val).detach().cpu()
        return (
            int(v_loc.reshape(()).item())
            if v_loc.numel() == 1
            else int(v_loc.reshape(-1)[0].item())
        )
    return int(val)


_KNOWN_STATE_LEAVES: tuple[str, ...] = (
    ".ema_world_size",
    ".ema_grad_norm",
    ".ema_norm_step",
    ".expert_steps",
    ".expert_numel",
    ".param_shape",
    ".m_scale_i8",
    ".exp_avg_sq",
    ".kahan_i8",
    ".exp_avg",
    ".m_scale",
    ".v_scale",
    ".m_q_i8",
    ".v_row",
    ".step",
    ".m_q",
    ".v_q",
)

_KNOWN_BUFFER_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "inv_freq",
        "freqs_cis",
        "causal_mask",
        "attn_mask",
        "position_ids",
        "running_mean",
        "running_var",
        "num_batches_tracked",
        "sin_cached",
        "cos_cached",
    }
)


def _merge_dcp_sidecar(loaded: dict[str, Any], sidecar: dict[str, Any]) -> dict[str, Any]:
    """Merge non-tensor metadata from `zipsr_convert_meta.json` back into a DCP state_dict."""
    out = dict(loaded)
    if "zipsr_meta" in sidecar and "zipsr_meta" not in out:
        out["zipsr_meta"] = sidecar["zipsr_meta"]
    if "param_groups" in sidecar and isinstance(sidecar["param_groups"], list):
        out["param_groups"] = sidecar["param_groups"]
    raw_state = out.get("state")
    sc_state = sidecar.get("state")
    if isinstance(raw_state, dict):
        norm_state: dict[Any, Any] = {}
        for k, v in raw_state.items():
            nk: Any = int(k) if (isinstance(k, str) and k.isdigit()) else k
            norm_state[nk] = v
        out["state"] = norm_state
    else:
        out["state"] = {}
    if isinstance(sc_state, dict):
        for sk, sv in sc_state.items():
            nk = int(sk) if (isinstance(sk, str) and sk.isdigit()) else sk
            entry = out["state"].setdefault(nk, {})
            if isinstance(entry, dict) and isinstance(sv, dict):
                for ek, ev in sv.items():
                    if ek not in entry:
                        entry[ek] = (
                            tuple(ev) if (ek == "param_shape" and isinstance(ev, list)) else ev
                        )
    return out


def _load_obj(
    path: str | Path,
    *,
    fmt: str = "auto",
    allow_unsafe_pickle: bool = False,
) -> Any:
    _ensure_torch()
    p = Path(path)
    _reject_symlink(p, "input")
    use_fmt = fmt
    if use_fmt == "auto":
        use_fmt = "dcp" if p.is_dir() else "pt"
    if use_fmt == "dcp":
        import torch.distributed.checkpoint as dcp

        # Load metadata first to materialize an empty template for dcp.load.
        reader = dcp.FileSystemReader(str(p))
        meta = reader.read_metadata()
        no_dist = not (dist.is_available() and dist.is_initialized())
        sd_template: dict[str, Any] = {}
        for fqn, item in meta.state_dict_metadata.items():
            if hasattr(item, "size") and hasattr(item, "properties"):
                sd_template[fqn] = torch.empty(
                    tuple(item.size),
                    dtype=item.properties.dtype,
                    device="cpu",
                )
        dcp.load(sd_template, storage_reader=reader, no_dist=no_dist)
        rebuilt = _unflatten_dcp_dict(sd_template)
        sidecar_path = p / "zipsr_convert_meta.json"
        if sidecar_path.is_file():
            _reject_symlink(sidecar_path, "sidecar")
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(sidecar, dict):
                rebuilt = _merge_dcp_sidecar(rebuilt, sidecar)
        return rebuilt
    # P0-1: fail closed on weights_only=True; require explicit allow_unsafe_pickle opt-in.
    if allow_unsafe_pickle:
        warnings.warn(
            f"Loading {p} with weights_only=False because --allow-unsafe-pickle was explicitly "
            "requested. Only load checkpoints from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        return torch.load(str(p), map_location="cpu", weights_only=False)  # nosec B614 -- explicit allow_unsafe_pickle opt-in
    safe_ctx = getattr(torch.serialization, "safe_globals", None)
    try:
        get_sg = getattr(torch.serialization, "get_safe_globals", None)
        already_safe = callable(get_sg) and ZipSRState4Bit in get_sg()
        if not already_safe and callable(safe_ctx):
            with safe_ctx([ZipSRState4Bit]):
                return torch.load(str(p), map_location="cpu", weights_only=True)
        return torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Refused unsafe pickle load for {p} under weights_only=True: {exc}. "
            "Pass --allow-unsafe-pickle only for trusted checkpoints."
        ) from exc


def _unflatten_dcp_dict(flat: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct nested dicts from dotted DCP keys without splitting dotted parameter FQNs."""
    if not any("." in k for k in flat):
        return flat
    root: dict[str, Any] = {}
    for k, v in flat.items():
        if k.startswith("state."):
            rest = k[len("state.") :]
            matched_leaf: str | None = None
            for suf in _KNOWN_STATE_LEAVES:
                if rest.endswith(suf):
                    matched_leaf = suf
                    break
            if matched_leaf is not None:
                pid_raw = rest[: -len(matched_leaf)]
                leaf_name = matched_leaf[1:]
                pid_key: Any = int(pid_raw) if pid_raw.isdigit() else pid_raw
                st_map = root.setdefault("state", {})
                if not isinstance(st_map, dict):
                    st_map = {}
                    root["state"] = st_map
                st_entry = st_map.setdefault(pid_key, {})
                if isinstance(st_entry, dict):
                    st_entry[leaf_name] = v
                continue
        parts = k.split(".")
        cur: dict[str, Any] = root
        for seg in parts[:-1]:
            if seg not in cur or not isinstance(cur[seg], dict):
                cur[seg] = {}
            cur = cur[seg]
        cur[parts[-1]] = v
    return root


def _flatten_for_dcp(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten_for_dcp(v, key))
            elif isinstance(v, torch.Tensor):
                out[key] = v.detach().cpu().contiguous()
            elif isinstance(v, list):
                for idx, elem in enumerate(v):
                    out.update(_flatten_for_dcp(elem, f"{key}.{idx}"))
    elif isinstance(obj, torch.Tensor):
        out[prefix] = obj.detach().cpu().contiguous()
    return out


def _save_obj(obj: Any, path: str | Path, *, fmt: str = "pt") -> None:
    _ensure_torch()
    p = Path(path)
    _reject_symlink(p, "output")
    if fmt == "dcp":
        import torch.distributed.checkpoint as dcp

        p.mkdir(parents=True, exist_ok=True)
        no_dist = not (dist.is_available() and dist.is_initialized())
        # Save tensors via DCP and sidecar non-tensor metadata JSON for exact roundtrip.
        flat_tensors = _flatten_for_dcp(obj)
        dcp.save(
            flat_tensors,
            storage_writer=dcp.FileSystemWriter(str(p)),
            no_dist=no_dist,
        )
        sidecar = _strip_tensors_for_json(obj)
        _atomic_write_text(p / "zipsr_convert_meta.json", json.dumps(sidecar, indent=2))
        return
    _atomic_torch_save(obj, p)


def _strip_tensors_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_tensors_for_json(v)
            for k, v in obj.items()
            if not isinstance(v, torch.Tensor)
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors_for_json(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _quantize_dyn4_sqrt_rtn_block(
    v_f32: torch.Tensor,
    *,
    step: int,
    beta2: float = 0.999,
    eps: float = 1e-8,
    block_size: int = _CLI_DEFAULT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic sqrt-preconditioner-domain Dyn4 RTN quantization (`v >= 0.0`).

    Chooses bracket endpoint `lo` vs `hi` minimizing:
        |1 / (sqrt(q * s / bc2) + eps) - 1 / (sqrt(v / bc2) + eps)|
    """
    _ensure_torch()
    flat = torch.clamp(v_f32.reshape(-1).to(dtype=torch.float32), min=0.0)
    numel = flat.numel()
    if numel == 0:
        return torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.float32)
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    padded = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    blocks = padded.view(n_blk, block_size)

    scale = torch.clamp(blocks.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    v_bar = torch.clamp(blocks / scale.view(n_blk, 1), 0.0, 1.0)

    lo = _bracket_lo_15(v_bar, DYN4_LEVELS_TUPLE)
    hi = torch.clamp(lo + 1, max=15)
    tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, flat.device)
    lo_val = tbl[lo] * scale.view(n_blk, 1)
    hi_val = tbl[hi] * scale.view(n_blk, 1)

    bc2 = (1.0 - float(beta2) ** max(1, int(step))) if step >= 1 else 1.0
    inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
    eps_f = float(eps)

    p_v = 1.0 / (torch.sqrt(blocks) * inv_sqrt_bc2 + eps_f)
    p_lo = 1.0 / (torch.sqrt(torch.clamp(lo_val, min=0.0)) * inv_sqrt_bc2 + eps_f)
    p_hi = 1.0 / (torch.sqrt(torch.clamp(hi_val, min=0.0)) * inv_sqrt_bc2 + eps_f)

    choose_hi = (p_hi - p_v).abs() < (p_lo - p_v).abs()
    codes = torch.where(choose_hi, hi, lo).to(dtype=torch.uint8) & 0x0F
    return pack_uint4(codes), scale.contiguous()


def _dequantize_bnb_state_pair(st: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pure-PyTorch `bitsandbytes` 8-bit (`state1`/`state2`/`absmax`/`qmap`) dequantizer."""
    _ensure_torch()
    step = _extract_step_int(st.get("step", 0))
    s1 = st["state1"].to(dtype=torch.long)
    s2 = st["state2"].to(dtype=torch.long)
    shape = s1.shape
    numel = s1.numel()

    qmap1 = st["qmap1"].to(dtype=torch.float32, device=s1.device).reshape(-1)
    qmap2 = st["qmap2"].to(dtype=torch.float32, device=s2.device).reshape(-1)
    absmax1 = st["absmax1"].to(dtype=torch.float32, device=s1.device).reshape(-1)
    absmax2 = st["absmax2"].to(dtype=torch.float32, device=s2.device).reshape(-1)

    n_blk1 = absmax1.numel()
    bs_raw = st.get("blocksize") or st.get("block_size")
    if bs_raw:
        bs = int(bs_raw)
    elif n_blk1 > 0 and (n_blk1 - 1) * 2048 < numel <= n_blk1 * 2048:
        bs = 2048
    elif n_blk1 > 0 and (n_blk1 - 1) * 256 < numel <= n_blk1 * 256:
        bs = 256
    else:
        bs = max(1, math.ceil(numel / max(1, n_blk1)))
    n_blk2 = absmax2.numel()
    pad1 = n_blk1 * bs - numel
    pad2 = n_blk2 * bs - numel

    m_raw = qmap1[s1.reshape(-1)]
    if pad1 > 0:
        m_raw = torch.nn.functional.pad(m_raw, (0, pad1))
    m_f32 = (m_raw.view(n_blk1, bs) * absmax1.view(n_blk1, 1)).reshape(-1)[:numel].view(shape)

    v_raw = qmap2[s2.reshape(-1)]
    if pad2 > 0:
        v_raw = torch.nn.functional.pad(v_raw, (0, pad2))
    v_f32 = torch.clamp(
        (v_raw.view(n_blk2, bs) * absmax2.view(n_blk2, 1)).reshape(-1)[:numel].view(shape),
        min=0.0,
    )
    return m_f32.contiguous(), v_f32.contiguous(), step


def _dequantize_torchao_tensor(obj: Any, *, nibble_order: str = "high_first") -> torch.Tensor:
    """Pure-PyTorch `torchao` `OptimState4bit` dequantizer (supports live or dict form).

    Handles zero-omitting qmaps (e.g. `torch.linspace(0, 1, 17)[1:]`) cleanly.
    """
    _ensure_torch()
    if (
        isinstance(obj, torch.Tensor)
        and not hasattr(obj, "codes")
        and not hasattr(obj, "_tensor_data")
    ):
        if callable(getattr(obj, "dequantize", None)):
            return obj.dequantize().to(dtype=torch.float32)
        return obj.to(dtype=torch.float32)

    if isinstance(obj, dict):
        codes = obj["codes"]
        scale = obj["scale"]
        qmap = obj["qmap"]
        shape = tuple(int(d) for d in obj["shape"]) if "shape" in obj else None
        order = str(obj.get("nibble_order", nibble_order))
    elif hasattr(obj, "codes") and hasattr(obj, "scale") and hasattr(obj, "qmap"):
        if callable(getattr(obj, "dequantize", None)):
            return obj.dequantize().to(dtype=torch.float32)
        codes = obj.codes
        scale = obj.scale
        qmap = obj.qmap
        shape = tuple(int(d) for d in obj.shape)
        order = nibble_order
    elif hasattr(obj, "_tensor_data") and isinstance(obj._tensor_data, dict):
        return _dequantize_torchao_tensor(obj._tensor_data, nibble_order=nibble_order)
    else:
        raise TypeError(f"Unsupported torchao state object: {type(obj).__name__}")

    codes_u8 = codes.reshape(-1).to(dtype=torch.uint8)
    qmap_f32 = qmap.reshape(-1).to(dtype=torch.float32, device=codes_u8.device)
    if qmap_f32.numel() != 16:
        raise ValueError(f"Expected 16-entry torchao qmap, got {qmap_f32.numel()}")
    scale_f32 = scale.reshape(-1).to(dtype=torch.float32, device=codes_u8.device)

    n_pairs = codes_u8.numel()
    idx = torch.empty(n_pairs * 2, dtype=torch.long, device=codes_u8.device)
    if order == "low_first":
        idx[0::2] = (codes_u8 & 0x0F).to(dtype=torch.long)
        idx[1::2] = ((codes_u8 >> 4) & 0x0F).to(dtype=torch.long)
    else:
        # Matches torchao/optim/subclass_4bit.py default (high nibble first).
        idx[0::2] = ((codes_u8 >> 4) & 0x0F).to(dtype=torch.long)
        idx[1::2] = (codes_u8 & 0x0F).to(dtype=torch.long)

    numel = math.prod(shape) if shape is not None else idx.numel()
    vals = qmap_f32[idx[:numel]]
    n_sc = scale_f32.numel()
    if n_sc > 0 and (n_sc - 1) * 128 < numel <= n_sc * 128:
        bs = 128
    else:
        bs = max(1, math.ceil(numel / max(1, n_sc)))
    pad = n_sc * bs - numel
    if pad > 0:
        vals = torch.nn.functional.pad(vals, (0, pad))
    out = (vals.view(scale_f32.numel(), bs) * scale_f32.view(-1, 1)).reshape(-1)[:numel]
    if shape is not None:
        out = out.view(shape)
    return out.contiguous()


def _dequantize_zipsr_state_entry(
    st: dict[str, Any],
    *,
    block_size: int = _CLI_DEFAULT_BLOCK_SIZE,
    fallback_shape: tuple[int, ...] | None = None,
    m_codebook: str = "nf4",
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Dequantize one ZipSR optimizer state dict entry to `(m_f32, v_f32, step, kahan_i8)`."""
    _ensure_torch()
    step = _extract_step_int(st.get("step", 0))
    kahan_raw = st.get("kahan_i8")
    kahan_i8 = (
        _unwrap_local(kahan_raw).detach().cpu() if isinstance(kahan_raw, torch.Tensor) else None
    )

    if "exp_avg" in st and "exp_avg_sq" in st:
        ea = _unwrap_local(st["exp_avg"])
        es = _unwrap_local(st["exp_avg_sq"])
        m_f32 = (
            ea.dequantize().to(dtype=torch.float32)
            if isinstance(ea, ZipSRState4Bit)
            else ea.to(dtype=torch.float32)
        )
        v_f32 = (
            es.dequantize().to(dtype=torch.float32)
            if isinstance(es, ZipSRState4Bit)
            else es.to(dtype=torch.float32)
        )
        return m_f32.detach().cpu(), torch.clamp(v_f32.detach().cpu(), min=0.0), step, kahan_i8

    # RT3-10: support row_v_int8_m embedding state entries (v_row, m_q_i8, m_scale_i8).
    if "v_row" in st and "m_q_i8" in st and "m_scale_i8" in st:
        v_row = _unwrap_local(st["v_row"]).detach().cpu().to(dtype=torch.float32)
        m_q_i8 = _unwrap_local(st["m_q_i8"]).detach().cpu()
        m_scale_i8 = _unwrap_local(st["m_scale_i8"]).detach().cpu().to(dtype=torch.float32)
        v_dim, d_dim = int(m_q_i8.shape[0]), int(m_q_i8.shape[1])
        n_blk = int(m_scale_i8.shape[1])
        scale_exp = m_scale_i8.repeat_interleave(block_size, dim=1)[:, :d_dim]
        if scale_exp.shape[1] < d_dim and n_blk > 0:
            raise ValueError(
                f"m_scale_i8 blocks ({n_blk}*{block_size}) cannot cover embedding dim {d_dim}"
            )
        m_f32 = (m_q_i8.to(dtype=torch.float32) / 127.0) * scale_exp
        v_f32 = torch.clamp(v_row.reshape(v_dim, 1).expand(v_dim, d_dim).contiguous(), min=0.0)
        return m_f32.contiguous(), v_f32, step, kahan_i8

    if "m_q" not in st or "v_q" not in st:
        raise KeyError(f"Unrecognized ZipSR state entry keys: {sorted(st.keys())}")

    m_q = _unwrap_local(st["m_q"]).detach().cpu()
    m_scale = _unwrap_local(st["m_scale"]).detach().cpu()
    v_q = _unwrap_local(st["v_q"]).detach().cpu()
    v_scale = _unwrap_local(st["v_scale"]).detach().cpu()
    raw_ps = st.get("param_shape")
    ps_tup = tuple(int(d) for d in raw_ps) if raw_ps is not None else ()
    fb_tup = tuple(int(d) for d in fallback_shape) if fallback_shape is not None else ()
    if ps_tup and ps_tup != (0,):
        shape: tuple[int, ...] | None = ps_tup
    elif fb_tup and fb_tup != (0,):
        shape = fb_tup
    else:
        if raw_ps is not None and ps_tup == (0,):
            raise ValueError(
                "ZipSR state entry has sentinel param_shape=(0,) with no usable fallback shape; "
                "pass --model-state to recover the logical parameter shape."
            )
        shape = None

    from ..kernels.backend import m_codebook_levels

    nf4_cb = make_codebook_tensor(m_codebook_levels(m_codebook), "cpu")
    dyn4_cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu")

    if m_q.ndim == 3:
        # MoE3D [E, B_e, 64] / [E, B_e]
        num_e = int(m_q.shape[0])
        b_e = int(m_q.shape[1])
        expert_numel = int(st.get("expert_numel") or (b_e * block_size))
        if "expert_steps" in st:
            e_steps = _unwrap_local(st["expert_steps"]).detach().cpu()
            step = int(e_steps.reshape(-1)[0].item()) if step == 0 and e_steps.numel() > 0 else step
        m_list = [
            dequantize_table_block128(
                m_q[e], m_scale[e], nf4_cb, expert_numel, block_size=block_size
            )
            for e in range(num_e)
        ]
        v_list = [
            dequantize_table_block128(
                v_q[e], v_scale[e], dyn4_cb, expert_numel, block_size=block_size
            )
            for e in range(num_e)
        ]
        m_f32 = torch.stack(m_list, dim=0)
        v_f32 = torch.clamp(torch.stack(v_list, dim=0), min=0.0)
        if shape is not None and math.prod(shape) == m_f32.numel():
            m_f32 = m_f32.view(shape)
            v_f32 = v_f32.view(shape)
        return m_f32, v_f32, step, kahan_i8

    numel = int(math.prod(shape)) if shape is not None else int(m_q.numel() * 2)
    m_f32 = dequantize_table_block128(m_q, m_scale, nf4_cb, numel, block_size=block_size)
    v_f32 = torch.clamp(
        dequantize_table_block128(v_q, v_scale, dyn4_cb, numel, block_size=block_size),
        min=0.0,
    )
    if shape is not None:
        m_f32 = m_f32.view(shape)
        v_f32 = v_f32.view(shape)
    return m_f32, v_f32, step, kahan_i8


def _filter_dedup_model_params(
    model_sd: dict[str, torch.Tensor],
) -> list[tuple[str, torch.Tensor]]:
    """Filter out likely non-parameter buffers and deduplicate tied weight aliases."""
    _ensure_torch()
    deduped, _dropped = _dedup_tied_weights(model_sd, "auto")
    out: list[tuple[str, torch.Tensor]] = []
    for name, t in deduped.items():
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf in _KNOWN_BUFFER_LEAF_NAMES:
            continue
        out.append((name, t))
    return out


def _state_entry_shape_hint(
    st: Any, meta_shape: Any = None
) -> tuple[tuple[int, ...] | None, int | None]:
    if not isinstance(st, dict):
        return None, None
    raw_ps = meta_shape if meta_shape is not None else st.get("param_shape")
    if raw_ps is not None:
        sh = tuple(int(d) for d in raw_ps)
        if sh and sh != (0,):
            return sh, int(math.prod(sh))
    for k in ("exp_avg", "state1"):
        t = st.get(k)
        if isinstance(t, ZipSRState4Bit):
            sh = tuple(int(d) for d in t._shape)
            return sh, int(math.prod(sh))
        if isinstance(t, torch.Tensor):
            tl = _unwrap_local(t)
            return tuple(int(d) for d in tl.shape), int(tl.numel())
    if "m_q" in st and isinstance(st["m_q"], torch.Tensor):
        mq = _unwrap_local(st["m_q"])
        if mq.ndim == 3 and "expert_numel" in st:
            return None, int(mq.shape[0]) * int(st["expert_numel"])
        return None, int(mq.numel() * 2)
    return None, None


def _match_model_names_to_flat_order(
    opt_sd: dict[str, Any],
    model_sd: dict[str, torch.Tensor],
    flat_order: list[tuple[Any, str]],
) -> dict[Any, str]:
    """Match optimizer pids to model_sd parameter names, skipping buffers & tied aliases."""
    cand_params = _filter_dedup_model_params(model_sd)
    if len(cand_params) == len(flat_order):
        return {pid: nm for (pid, _), (nm, _t) in zip(flat_order, cand_params, strict=True)}
    if len(model_sd) == len(flat_order):
        return {pid: nm for (pid, _), (nm, _t) in zip(flat_order, model_sd.items(), strict=True)}

    # Ordered subsequence matching against shape / numel hints skips arbitrary user buffers.
    opt_state = opt_sd.get("state") or {}
    meta_shapes = (opt_sd.get("zipsr_meta") or {}).get("param_shapes") or {}
    hints = [
        _state_entry_shape_hint(
            opt_state.get(pid), meta_shapes.get(str(pid), meta_shapes.get(pid))
        )
        for pid, _ in flat_order
    ]
    matched: dict[Any, str] = {}
    cursor = 0
    for (pid, _), (sh_hint, numel_hint) in zip(flat_order, hints, strict=True):
        if sh_hint is None and numel_hint is None:
            continue
        found_idx: int | None = None
        for j in range(cursor, len(cand_params)):
            _nm, mt = cand_params[j]
            if sh_hint is not None and tuple(int(d) for d in mt.shape) == sh_hint:
                found_idx = j
                break
            if sh_hint is None and numel_hint is not None and int(mt.numel()) == numel_hint:
                found_idx = j
                break
        if found_idx is not None:
            matched[pid] = cand_params[found_idx][0]
            cursor = found_idx + 1
    return matched


def _infer_param_metadata(
    opt_sd: dict[str, Any],
    model_sd: dict[str, torch.Tensor] | None,
    *,
    emb_state_fp32: bool,
    block_size: int,
) -> dict[Any, dict[str, Any]]:
    """Map optimizer state pid -> {name, fp32_state, is_moe_grouped, cautious_exempt, shape}."""
    info: dict[Any, dict[str, Any]] = {}
    groups = opt_sd.get("param_groups") or []
    model_items = list(model_sd.items()) if isinstance(model_sd, dict) else []

    # First check explicit param_names stored on param_groups.
    flat_order: list[tuple[Any, str]] = []
    for g_idx, g in enumerate(groups):
        pids = list(g.get("params") or [])
        names = g.get("param_names")
        for idx, pid in enumerate(pids):
            name = str(names[idx]) if (isinstance(names, list) and idx < len(names)) else ""
            flat_order.append((pid, name))
            info[pid] = {
                "name": name,
                "src_group_idx": g_idx,
                "lr": float(g.get("lr", 1e-3)),
                "weight_decay": float(g.get("weight_decay", 0.1)),
                "betas": tuple(float(b) for b in (g.get("betas") or (0.9, 0.999))),
                "eps": float(g.get("eps", 1e-8)),
                "fp32_state": bool(g.get("fp32_state", False)),
                "is_moe_grouped": bool(g.get("is_moe_grouped", False)),
                "cautious_exempt": bool(g.get("cautious_exempt", False)),
                "zipsr_emb": bool(g.get("zipsr_emb", False)),
                "zipsr_norm": bool(g.get("zipsr_norm", False)),
                "beta2": float((g.get("betas") or (0.9, 0.999))[1]),
            }

    # If model_state is available, match names (skipping buffers & deduplicating tied aliases).
    if model_items and model_sd is not None:
        has_any_names = any(bool(n) for _, n in flat_order)
        if not has_any_names:
            matched_names = _match_model_names_to_flat_order(opt_sd, model_sd, flat_order)
            for pid, mname in matched_names.items():
                info[pid]["name"] = mname

        named_for_split: list[tuple[str, torch.Tensor]] = []
        pid_by_name: dict[str, list[Any]] = {}
        for pid, meta in info.items():
            nm = meta["name"]
            if nm and nm in model_sd:
                t_raw = model_sd[nm]
                t_meta = t_raw.detach().requires_grad_(True) if t_raw.is_floating_point() else t_raw
                named_for_split.append((nm, t_meta))
                pid_by_name.setdefault(nm, []).append(pid)

        if named_for_split:
            q_grps, f_grps, _, _ = split_zipsr_named_params(
                named_for_split,
                lr=1e-3,
                emb_state_fp32=emb_state_fp32,
                exempt_cautious_patterns=DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
                block_size=block_size,
            )
            for grp in q_grps + f_grps:
                for nm in grp["param_names"]:
                    for pid in pid_by_name.get(nm, ()):
                        info[pid]["fp32_state"] = bool(grp["fp32_state"])
                        info[pid]["is_moe_grouped"] = bool(grp["is_moe_grouped"])
                        info[pid]["cautious_exempt"] = bool(grp["cautious_exempt"])
                        info[pid]["zipsr_emb"] = bool(grp["zipsr_emb"])
                        info[pid]["zipsr_norm"] = bool(grp["zipsr_norm"])
    return info


def _build_moe3d_entry(
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    *,
    step: int,
    beta2: float,
    eps: float,
    block_size: int,
    mode: str,
) -> dict[str, Any]:
    _ensure_torch()
    num_e = int(m_f32.shape[0])
    expert_numel = int(m_f32.numel() // max(1, num_e))
    b_e = (expert_numel + block_size - 1) // block_size
    m_q_rows = []
    m_s_rows = []
    v_q_rows = []
    v_s_rows = []
    for e in range(num_e):
        mq, ms = quantize_nf4_block128(m_f32[e], u_rand=None, block_size=block_size)
        vq, vs = _quantize_dyn4_sqrt_rtn_block(
            v_f32[e], step=step, beta2=beta2, eps=eps, block_size=block_size
        )
        m_q_rows.append(mq)
        m_s_rows.append(ms)
        v_q_rows.append(vq)
        v_s_rows.append(vs)
    entry: dict[str, Any] = {
        "step": int(step),
        "m_q": torch.stack(m_q_rows, dim=0).view(num_e, b_e, block_size // 2),
        "m_scale": torch.stack(m_s_rows, dim=0).view(num_e, b_e),
        "v_q": torch.stack(v_q_rows, dim=0).view(num_e, b_e, block_size // 2),
        "v_scale": torch.stack(v_s_rows, dim=0).view(num_e, b_e),
        "expert_steps": torch.full((num_e,), int(step), dtype=torch.int64),
        "param_shape": tuple(int(d) for d in m_f32.shape),
        "expert_numel": int(expert_numel),
    }
    if mode == "bf16_int8_kahan":
        entry["kahan_i8"] = torch.zeros((num_e, expert_numel), dtype=torch.int8)
    return entry


def _convert_pair_to_zipsr(
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    *,
    step: int,
    beta2: float,
    eps: float,
    mode: str,
    state_format: str,
    block_size: int,
    min_numel: int,
    force_fp32_state: bool,
    is_moe_grouped: bool,
    expert_chunked_3d: bool,
) -> tuple[dict[str, Any], float, float]:
    """Convert FP32 `(m, v)` -> ZipSR Schema v2 entry and return `(entry, m_rel_err, v_rel_err)`."""
    m_cpu = m_f32.detach().to(device="cpu", dtype=torch.float32)
    v_cpu = torch.clamp(v_f32.detach().to(device="cpu", dtype=torch.float32), min=0.0)
    numel = m_cpu.numel()
    shape = tuple(int(d) for d in m_cpu.shape)

    use_fp32 = force_fp32_state or numel < min_numel or (numel % block_size != 0)
    if is_moe_grouped and expert_chunked_3d and m_cpu.ndim >= 3 and not force_fp32_state:
        expert_numel = int(numel // max(1, m_cpu.shape[0]))
        if expert_numel >= block_size:
            entry = _build_moe3d_entry(
                m_cpu, v_cpu, step=step, beta2=beta2, eps=eps, block_size=block_size, mode=mode
            )
            return entry, 0.0, 0.0

    if use_fp32:
        entry = {
            "step": int(step),
            "exp_avg": m_cpu.contiguous(),
            "exp_avg_sq": v_cpu.contiguous(),
        }
        if mode == "bf16_int8_kahan":
            entry["kahan_i8"] = torch.zeros(numel, dtype=torch.int8)
        return entry, 0.0, 0.0

    m_q, m_s = quantize_nf4_block128(m_cpu, u_rand=None, block_size=block_size)
    v_q, v_s = _quantize_dyn4_sqrt_rtn_block(
        v_cpu, step=step, beta2=beta2, eps=eps, block_size=block_size
    )

    # Sample up to 4 blocks to track conversion quantization fidelity.
    nf4_cb = make_codebook_tensor(NF4_LEVELS_TUPLE, "cpu")
    dyn4_cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu")
    m_hat = dequantize_table_block128(m_q, m_s, nf4_cb, numel, block_size=block_size).view(shape)
    v_hat = dequantize_table_block128(v_q, v_s, dyn4_cb, numel, block_size=block_size).view(shape)
    m_rel = float((m_hat - m_cpu).norm().item() / max(float(m_cpu.norm().item()), 1e-12))
    v_rel = float((v_hat - v_cpu).norm().item() / max(float(v_cpu.norm().item()), 1e-12))

    if state_format == "subclass":
        entry = {
            "step": int(step),
            "exp_avg": ZipSRState4Bit(
                m_q, m_s, kind="nf4", shape=shape, block_size=block_size, dtype=torch.float32
            ),
            "exp_avg_sq": ZipSRState4Bit(
                v_q, v_s, kind="dyn4", shape=shape, block_size=block_size, dtype=torch.float32
            ),
        }
    else:
        entry = {
            "step": int(step),
            "m_q": m_q,
            "m_scale": m_s,
            "v_q": v_q,
            "v_scale": v_s,
            "param_shape": shape,
        }
    if mode == "bf16_int8_kahan":
        entry["kahan_i8"] = torch.zeros(numel, dtype=torch.int8)
    return entry, m_rel, v_rel


def _tensor_nbytes(obj: Any) -> int:
    _ensure_torch()
    if isinstance(obj, ZipSRState4Bit):
        return int(
            obj.codes.numel() * obj.codes.element_size()
            + obj.scale.numel() * obj.scale.element_size()
        )
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    return 0


def _build_zipsr_meta(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema_version": ZIPSR_STATE_SCHEMA_VERSION,
        "mode": args.mode,
        "block_size": int(args.block_size),
        "philox_rounds": int(args.philox_rounds),
        "use_l1_lut": not bool(args.no_l1_lut),
        "use_cautious": not bool(args.no_cautious),
        "cautious_2d_only": True,
        "m_nf4_sr": bool(args.m_nf4_sr),
        "emb_state_fp32": bool(args.emb_state_fp32),
        "triton_kernel_version": "v3",
        "expert_chunked_3d": bool(args.expert_chunked_3d),
        "ema_world_size": 1,
    }


def _fold_kahan_residual(w: torch.Tensor, kahan_i8: torch.Tensor) -> torch.Tensor:
    _ensure_torch()
    w_f32 = w.detach().to(device="cpu", dtype=torch.float32)
    k_f32 = kahan_i8.detach().to(device="cpu", dtype=torch.float32).reshape(w_f32.shape)
    hu = bf16_half_ulp_f32(w_f32)
    return w_f32 + (k_f32 / 127.0) * hu


def _convert_to_zipsr_cmd(args: argparse.Namespace, source: str) -> int:
    _ensure_torch()
    if args.mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported --mode={args.mode!r}; expected one of {SUPPORTED_MODES}")

    allow_unsafe = bool(getattr(args, "allow_unsafe_pickle", False))
    src_sd = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    if not isinstance(src_sd, dict) or "state" not in src_sd:
        raise ValueError(f"Expected optimizer state_dict with 'state' key at {args.inp}")
    model_sd = (
        _load_obj(args.model_state, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        if args.model_state
        else None
    )
    if isinstance(model_sd, dict) and "model" in model_sd and isinstance(model_sd["model"], dict):
        model_sd = model_sd["model"]

    pinfo = _infer_param_metadata(
        src_sd,
        model_sd if isinstance(model_sd, dict) else None,
        emb_state_fp32=bool(args.emb_state_fp32),
        block_size=int(args.block_size),
    )

    out_state: dict[Any, dict[str, Any]] = {}
    in_bytes = 0
    out_bytes = 0
    n_params_states = 0
    max_m_rel = 0.0
    max_v_rel = 0.0
    src_state = src_sd["state"]
    keys = list(src_state.keys())

    for pid in keys:
        st_in = src_state.pop(pid) if args.streaming else src_state[pid]
        meta = pinfo.get(pid, {})
        eps = float(args.eps if args.eps is not None else meta.get("eps", 1e-8))
        beta2 = float(meta.get("beta2", 0.999))

        for v in st_in.values():
            in_bytes += _tensor_nbytes(v)

        if source == "adamw":
            step = _extract_step_int(st_in.get("step", 0))
            m_f32 = st_in["exp_avg"].to(dtype=torch.float32)
            v_f32 = st_in["exp_avg_sq"].to(dtype=torch.float32)
        elif source == "bnb":
            m_f32, v_f32, step = _dequantize_bnb_state_pair(st_in)
        elif source == "torchao":
            step = _extract_step_int(st_in.get("step", 0))
            order = str(args.nibble_order)
            m_f32 = _dequantize_torchao_tensor(st_in["exp_avg"], nibble_order=order)
            v_f32 = torch.clamp(
                _dequantize_torchao_tensor(st_in["exp_avg_sq"], nibble_order=order), min=0.0
            )
        else:
            raise ValueError(f"Unknown source={source!r}")

        if not torch.isfinite(m_f32).all() or not torch.isfinite(v_f32).all():
            raise ValueError(
                f"Non-finite input state (NaN/Inf) detected at pid={pid} in from-{source}; "
                "refusing to clamp non-finite optimizer states."
            )

        entry, m_rel, v_rel = _convert_pair_to_zipsr(
            m_f32,
            v_f32,
            step=step,
            beta2=beta2,
            eps=eps,
            mode=args.mode,
            state_format=args.state_format,
            block_size=int(args.block_size),
            min_numel=int(args.min_numel),
            force_fp32_state=bool(meta.get("fp32_state", False)),
            is_moe_grouped=bool(meta.get("is_moe_grouped", False)),
            expert_chunked_3d=bool(args.expert_chunked_3d),
        )
        out_state[pid] = entry
        for v in entry.values():
            out_bytes += _tensor_nbytes(v)
        max_m_rel = max(max_m_rel, m_rel)
        max_v_rel = max(max_v_rel, v_rel)
        n_params_states += 1
        if args.streaming:
            del st_in, m_f32, v_f32
            gc.collect()

    out_groups: list[dict[str, Any]] = []
    if args.regroup_zipsr and isinstance(model_sd, dict):
        # Regroup converted optimizer state into ZipSRAdamW(model) role groups while
        # preserving per-source-group hyperparameters and keeping unstepped params.
        by_src_grp: dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]] = {}
        for pid, meta in pinfo.items():
            nm = str(meta.get("name") or "")
            if not nm or nm not in model_sd:
                continue
            t_raw = model_sd[nm]
            t_ref = t_raw.detach().requires_grad_(True) if t_raw.is_floating_point() else t_raw
            hp_key = (
                int(meta.get("src_group_idx", 0)),
                float(meta.get("lr", 1e-3)),
                float(meta.get("weight_decay", 0.1)),
                tuple(meta.get("betas") or (0.9, 0.999)),
                float(args.eps if args.eps is not None else meta.get("eps", 1e-8)),
            )
            by_src_grp.setdefault(hp_key, []).append((pid, nm, t_ref))
        if by_src_grp:
            remapped_state: dict[int, dict[str, Any]] = {}
            next_pid = 0
            for (_sg, g_lr, g_wd, g_betas, g_eps), entries in by_src_grp.items():
                named_list = [(nm, t_ref) for _pid, nm, t_ref in entries]
                name_to_old_pid = {nm: pid for pid, nm, _t_ref in entries}
                q_grps, f_grps, _, _ = split_zipsr_named_params(
                    named_list,
                    lr=g_lr,
                    weight_decay=g_wd,
                    betas=(g_betas[0], g_betas[1]),
                    eps=g_eps,
                    emb_state_fp32=bool(args.emb_state_fp32),
                    exempt_cautious_patterns=DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
                    block_size=int(args.block_size),
                )
                for grp in q_grps + f_grps:
                    new_pids: list[int] = []
                    for nm in grp["param_names"]:
                        old_pid = name_to_old_pid[nm]
                        if old_pid in out_state:
                            remapped_state[next_pid] = out_state[old_pid]
                        new_pids.append(next_pid)
                        next_pid += 1
                    g_copy = {k: v for k, v in grp.items() if k != "params"}
                    g_copy["params"] = new_pids
                    out_groups.append(g_copy)
            out_state = remapped_state
    if not out_groups:
        for g in src_sd.get("param_groups") or []:
            gc_out = {k: v for k, v in g.items()}
            g_pids = list(g.get("params") or [])
            if args.model_state and g_pids:
                # Only stamp group-level ZipSR flags when ALL params in the group agree
                # (never stamp first_pid's flags onto heterogeneous multi-param groups).
                known = [pinfo[pid] for pid in g_pids if pid in pinfo]
                if len(known) == len(g_pids):
                    for flag in (
                        "fp32_state",
                        "is_moe_grouped",
                        "cautious_exempt",
                        "zipsr_emb",
                        "zipsr_norm",
                    ):
                        vals = {bool(m[flag]) for m in known}
                        if len(vals) == 1:
                            gc_out.setdefault(flag, next(iter(vals)))
            out_groups.append(gc_out)

    zmeta = _build_zipsr_meta(args)
    out_sd: dict[str, Any] = {
        "state": out_state,
        "param_groups": out_groups,
        "zipsr_meta": zmeta,
    }

    summary = {
        "command": f"from-{source}",
        "n_states": n_params_states,
        "in_bytes": in_bytes,
        "out_bytes": out_bytes,
        "ratio": round(out_bytes / max(1, in_bytes), 4),
        "max_m_rel_err": round(max_m_rel, 6),
        "max_v_rel_err": round(max_v_rel, 6),
        "mode": args.mode,
        "state_format": args.state_format,
        "streaming": bool(args.streaming),
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    _save_obj(out_sd, args.out, fmt=args.format)

    if args.verify:
        chk = _load_obj(args.out, fmt=args.format)
        if chk.get("zipsr_meta", {}).get("schema_version") != ZIPSR_STATE_SCHEMA_VERSION:
            raise RuntimeError("Verification failed: missing or invalid zipsr_meta.schema_version")
        for pid, st in chk["state"].items():
            for k, t in st.items():
                if isinstance(t, ZipSRState4Bit):
                    if not torch.isfinite(t.scale).all():
                        raise RuntimeError(f"Non-finite scale in state[{pid}][{k}]")
                elif isinstance(t, torch.Tensor) and t.is_floating_point():
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite tensor in state[{pid}][{k}]")
        summary["verified"] = True

    print(json.dumps(summary, indent=2))
    return 0


def _to_adamw_cmd(args: argparse.Namespace) -> int:
    allow_unsafe = bool(getattr(args, "allow_unsafe_pickle", False))
    src_sd = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    if not isinstance(src_sd, dict) or "state" not in src_sd:
        raise ValueError(f"Expected ZipSR state_dict with 'state' key at {args.inp}")

    zmeta = src_sd.get("zipsr_meta") or {}
    block_size = int(zmeta.get("block_size", args.block_size))
    m_codebook = str(zmeta.get("m_codebook", "nf4"))
    out_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    model_sd: dict[str, torch.Tensor] | None = None
    fallback_shapes: dict[Any, tuple[int, ...]] = {}
    pid_to_name: dict[Any, str] = {}
    if args.model_state:
        loaded_m = _load_obj(args.model_state, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        if (
            isinstance(loaded_m, dict)
            and "model" in loaded_m
            and isinstance(loaded_m["model"], dict)
        ):
            loaded_m = loaded_m["model"]
        if isinstance(loaded_m, dict):
            model_sd = loaded_m
            flat_order: list[tuple[Any, str]] = []
            for g in src_sd.get("param_groups") or []:
                pids = list(g.get("params") or [])
                names = g.get("param_names") or []
                for idx, pid in enumerate(pids):
                    nm = str(names[idx]) if idx < len(names) and names[idx] else ""
                    flat_order.append((pid, nm))
                    if nm:
                        pid_to_name[pid] = nm
            if not any(bool(n) for _, n in flat_order):
                pid_to_name = _match_model_names_to_flat_order(src_sd, model_sd, flat_order)
            for pid, nm in pid_to_name.items():
                if nm in model_sd and isinstance(model_sd[nm], torch.Tensor):
                    fallback_shapes[pid] = tuple(int(d) for d in _unwrap_local(model_sd[nm]).shape)

    out_state: dict[Any, dict[str, Any]] = {}
    kahan_map: dict[Any, torch.Tensor] = {}
    src_state = src_sd["state"]
    meta_shapes = (src_sd.get("zipsr_meta") or {}).get("param_shapes") or {}
    for pid in list(src_state.keys()):
        st_in = src_state.pop(pid) if args.streaming else src_state[pid]
        fb_sh = fallback_shapes.get(pid)
        raw_ms = meta_shapes.get(str(pid), meta_shapes.get(pid)) if isinstance(meta_shapes, dict) else None  # fmt: skip
        if fb_sh is None and raw_ms is not None:
            ms_t = tuple(int(d) for d in raw_ms)
            if ms_t and ms_t != (0,):
                fb_sh = ms_t
        m_f32, v_f32, step, kahan_i8 = _dequantize_zipsr_state_entry(
            st_in,
            block_size=block_size,
            fallback_shape=fb_sh,
            m_codebook=m_codebook,
        )
        out_state[pid] = {
            "step": torch.tensor(float(step), dtype=torch.float32),
            "exp_avg": m_f32.to(dtype=out_dtype).contiguous(),
            "exp_avg_sq": torch.clamp(v_f32, min=0.0).to(dtype=out_dtype).contiguous(),
        }
        if kahan_i8 is not None:
            kahan_map[pid] = kahan_i8
        if args.streaming:
            del st_in, m_f32, v_f32
            gc.collect()

    out_sd: dict[str, Any] = {
        "state": out_state,
        "param_groups": list(src_sd.get("param_groups") or []),
    }

    folded_kahan = 0
    if model_sd is not None and kahan_map:
        cand_keys = [nm for nm, _t in _filter_dedup_model_params(model_sd)]
        for idx, (pid, k_i8) in enumerate(kahan_map.items()):
            nm_opt: str | None = pid_to_name.get(pid) or (
                cand_keys[idx] if idx < len(cand_keys) else None
            )
            if (
                nm_opt is not None
                and nm_opt in model_sd
                and isinstance(model_sd[nm_opt], torch.Tensor)
            ):
                if model_sd[nm_opt].numel() == k_i8.numel():
                    model_sd[nm_opt] = _fold_kahan_residual(model_sd[nm_opt], k_i8).to(
                        dtype=out_dtype
                    )
                    folded_kahan += 1
        if not args.dry_run:
            _save_obj(model_sd, f"{args.out}.model.pt", fmt="pt")

    summary = {
        "command": "to-adamw",
        "n_states": len(out_state),
        "dtype": args.dtype,
        "folded_kahan_tensors": folded_kahan,
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    _save_obj(out_sd, args.out, fmt=args.format)
    if args.verify:
        chk = _load_obj(args.out, fmt=args.format)
        for pid, st in chk["state"].items():
            if (
                not torch.isfinite(st["exp_avg"]).all()
                or not torch.isfinite(st["exp_avg_sq"]).all()
            ):
                raise RuntimeError(f"Non-finite dequantized AdamW state at pid={pid}")
            if (st["exp_avg_sq"] < 0).any():
                raise RuntimeError(f"Negative exp_avg_sq at pid={pid}")
        summary["verified"] = True
    print(json.dumps(summary, indent=2))
    return 0


def _assert_no_zipsr_keys(keys: list[str]) -> None:
    bad: list[str] = []
    for k in keys:
        kl = k.lower()
        for sub in FORBIDDEN_HF_KEY_SUBSTRINGS:
            if sub in kl:
                bad.append(k)
                break
    if bad:
        raise RuntimeError(f"export-hf verification failed: custom ZipSR keys leaked: {bad[:8]}")


def _dedup_tied_weights(
    tensors: dict[str, torch.Tensor],
    tie_mode: str,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    if tie_mode == "false":
        return {k: v.clone() for k, v in tensors.items()}, []
    kept: dict[str, torch.Tensor] = {}
    seen_ptrs: dict[int, str] = {}
    dropped: list[str] = []
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            continue
        ptr = int(t.untyped_storage().data_ptr()) + int(t.storage_offset() * t.element_size())
        if ptr in seen_ptrs:
            owner = seen_ptrs[ptr]
            if tie_mode == "true" or "lm_head" in name or "embed" in owner:
                dropped.append(f"{name}=={owner}")
                continue
        seen_ptrs[ptr] = name
        kept[name] = t
    return kept, dropped


def _shard_tensors(
    tensors: dict[str, torch.Tensor],
    max_shard_bytes: int,
) -> list[dict[str, torch.Tensor]]:
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k, t in tensors.items():
        nb = int(t.numel() * t.element_size())
        if cur and cur_bytes + nb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nb
    if cur:
        shards.append(cur)
    return shards


def _export_hf_cmd(args: argparse.Namespace) -> int:
    allow_unsafe = bool(getattr(args, "allow_unsafe_pickle", False))
    raw = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    if not isinstance(raw, dict):
        raise ValueError(f"Expected model state_dict dict at {args.inp}")

    tensors: dict[str, torch.Tensor] = {
        str(k): _unwrap_local(v).detach().cpu()
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }

    # Strip internal ZipSR keys and deduplicate tied weights BEFORE folding EMA / Kahan
    # so folding never breaks shared storage pointers or leaves stale tied aliases.
    clean_tensors: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        kl = k.lower()
        if any(sub in kl for sub in FORBIDDEN_HF_KEY_SUBSTRINGS):
            continue
        clean_tensors[k] = v

    deduped, dropped_tied = _dedup_tied_weights(clean_tensors, args.tie_word_embeddings)
    tied_to_owner: dict[str, str] = {}
    for pair in dropped_tied:
        if "==" in pair:
            alias_name, owner_name = pair.split("==", 1)
            tied_to_owner[alias_name] = owner_name

    # Optional HostPolyakEMA shadow folding (supports "shadows", "shadows_fp32", nested {"ema": ...}).
    ema_folded = 0
    if args.ema:
        ema_sd = _load_obj(args.ema, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        shadows: Any = None
        if isinstance(ema_sd, dict):
            shadows = ema_sd.get("shadows")
            if not isinstance(shadows, dict):
                shadows = ema_sd.get("shadows_fp32")
            if not isinstance(shadows, dict) and isinstance(ema_sd.get("ema"), dict):
                inner = ema_sd["ema"]
                shadows = (
                    inner.get("shadows")
                    if isinstance(inner.get("shadows"), dict)
                    else inner.get("shadows_fp32")
                )
        if isinstance(shadows, dict):
            for k, sh in shadows.items():
                tgt_k = k if k in deduped else tied_to_owner.get(k)
                if tgt_k is not None and tgt_k in deduped and isinstance(sh, torch.Tensor):
                    deduped[tgt_k] = (
                        sh.detach().cpu().to(dtype=torch.float32).reshape(deduped[tgt_k].shape)
                    )
                    ema_folded += 1
        if ema_folded == 0:
            raise ValueError(
                f"export-hf --ema {args.ema!r} matched 0 tensors in model state_dict "
                "(expected 'shadows', 'shadows_fp32', or nested {'ema': {'shadows': ...}})."
            )

    # Optional Kahan sub-ULP residual folding.
    kahan_folded = 0
    if args.kahan_opt:
        kopt = _load_obj(args.kahan_opt, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        kstate = kopt.get("state") if isinstance(kopt, dict) else None
        kgroups = (kopt.get("param_groups") if isinstance(kopt, dict) else None) or []
        if isinstance(kstate, dict):
            pid_to_name: dict[Any, str] = {}
            flat_order: list[tuple[Any, str]] = []
            for g in kgroups:
                pids = g.get("params") or []
                names = g.get("param_names") or []
                for idx, pid in enumerate(pids):
                    nm = str(names[idx]) if (idx < len(names) and names[idx]) else ""
                    flat_order.append((pid, nm))
                    if nm:
                        pid_to_name[pid] = nm
            if not pid_to_name and flat_order:
                pid_to_name = _match_model_names_to_flat_order(kopt, deduped, flat_order)
            for pid, st in kstate.items():
                if not isinstance(st, dict) or "kahan_i8" not in st:
                    continue
                nm_fold: str | None = pid_to_name.get(pid)
                tgt_k = (
                    nm_fold
                    if (nm_fold is not None and nm_fold in deduped)
                    else (tied_to_owner.get(nm_fold) if nm_fold is not None else None)
                )
                if tgt_k is not None and tgt_k in deduped:
                    deduped[tgt_k] = _fold_kahan_residual(
                        deduped[tgt_k], _unwrap_local(st["kahan_i8"])
                    )
                    kahan_folded += 1
        if kahan_folded == 0:
            raise ValueError(
                f"export-hf --kahan-opt {args.kahan_opt!r} matched 0 tensors in model state_dict."
            )

    target_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    casted = {k: v.to(dtype=target_dtype).contiguous() for k, v in deduped.items()}
    max_bytes = _parse_size_bytes(args.max_shard_size)
    shards = _shard_tensors(casted, max_bytes)
    total_size = sum(int(t.numel() * t.element_size()) for t in casted.values())

    export_fmt = str(args.export_format)
    summary = {
        "command": "export-hf",
        "export_format": export_fmt,
        "n_tensors": len(casted),
        "n_shards": len(shards),
        "total_bytes": total_size,
        "dropped_tied": dropped_tied,
        "ema_folded": ema_folded,
        "kahan_folded": kahan_folded,
        "dtype": args.dtype,
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}

    if export_fmt == "safetensors":
        try:
            from safetensors.torch import (
                load_file as st_load_file,
            )
            from safetensors.torch import (
                save_file as st_save_file,
            )
        except ImportError as exc:
            raise ImportError(
                "export-hf with --export-format safetensors requires 'safetensors'. "
                "Install via `pip install safetensors` or pass `--export-format pt`."
            ) from exc

        n_shards = len(shards)
        for i, shard in enumerate(shards, start=1):
            fname = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            )
            st_dst = out_dir / fname
            _reject_symlink(st_dst, "output")
            fd_s, tmp_s = tempfile.mkstemp(prefix=f".{fname}.tmp.", dir=str(out_dir))
            os.close(fd_s)
            try:
                st_save_file(shard, tmp_s, metadata={"format": "pt"})
                with open(tmp_s, "rb") as fh_s:
                    os.fsync(fh_s.fileno())
                os.replace(tmp_s, st_dst)
            except Exception:
                if os.path.exists(tmp_s):
                    os.unlink(tmp_s)
                raise
            for k in shard:
                weight_map[k] = fname
        if n_shards > 1:
            index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            _atomic_write_text(
                out_dir / "model.safetensors.index.json", json.dumps(index_obj, indent=2)
            )
        if args.verify:
            loaded_keys: list[str] = []
            for fname in sorted(set(weight_map.values())):
                loaded = st_load_file(str(out_dir / fname))
                for k, t in loaded.items():
                    loaded_keys.append(k)
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite exported tensor {k} in {fname}")
            _assert_no_zipsr_keys(loaded_keys)
            summary["verified"] = True
    elif export_fmt == "pt":
        n_shards = len(shards)
        for i, shard in enumerate(shards, start=1):
            fname = "model.pt" if n_shards == 1 else f"model-{i:05d}-of-{n_shards:05d}.pt"
            _atomic_torch_save(shard, out_dir / fname)
            for k in shard:
                weight_map[k] = fname
        if n_shards > 1:
            index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            _atomic_write_text(out_dir / "model.pt.index.json", json.dumps(index_obj, indent=2))
        if args.verify:
            loaded_keys = []
            for fname in sorted(set(weight_map.values())):
                loaded = _load_obj(out_dir / fname, fmt="pt")
                for k, t in loaded.items():
                    loaded_keys.append(k)
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite exported tensor {k} in {fname}")
            _assert_no_zipsr_keys(loaded_keys)
            summary["verified"] = True
    else:
        raise ValueError(f"Unsupported --export-format={export_fmt!r}")

    print(json.dumps(summary, indent=2))
    return 0


def _add_target_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--in", dest="inp", required=True, help="Input checkpoint path (.pt or DCP dir)."
    )
    p.add_argument("--out", required=True, help="Output checkpoint path (.pt or DCP dir).")
    p.add_argument(
        "--model-state",
        default=None,
        help="Optional model state_dict for Emb32/LN32 & MoE grouping.",
    )
    p.add_argument("--mode", default="bf16_sr_noeco", choices=list(_CLI_SUPPORTED_MODES))
    p.add_argument("--state-format", default="packed", choices=["packed", "subclass"])
    p.add_argument("--emb-state-fp32", action="store_true")
    p.add_argument(
        "--regroup-zipsr",
        action="store_true",
        help="Regroup converted param_groups using split_zipsr_named_params (requires --model-state).",
    )
    p.add_argument("--expert-chunked-3d", action="store_true")
    p.add_argument("--block-size", type=int, default=_CLI_DEFAULT_BLOCK_SIZE)
    p.add_argument("--min-numel", type=int, default=_CLI_DEFAULT_MIN_NUMEL)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--philox-rounds", type=int, default=_CLI_DEFAULT_PHILOX_ROUNDS)
    p.add_argument("--no-cautious", action="store_true")
    p.add_argument("--no-l1-lut", action="store_true")
    p.add_argument("--m-nf4-sr", action="store_true")
    p.add_argument("--format", default="pt", choices=["pt", "dcp"])
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow unsafe weights_only=False loading for trusted legacy .pt checkpoints.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-convert",
        description="Bidirectional checkpoint migration tool for ZipSR-AdamW.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_adamw = sub.add_parser("from-adamw", help="Convert torch.optim.AdamW -> ZipSR Schema v2.")
    _add_target_flags(p_adamw)

    p_bnb = sub.add_parser("from-bnb", help="Convert bitsandbytes 8-bit AdamW -> ZipSR Schema v2.")
    _add_target_flags(p_bnb)

    p_ao = sub.add_parser("from-torchao", help="Convert torchao OptimState4bit -> ZipSR Schema v2.")
    _add_target_flags(p_ao)
    p_ao.add_argument("--nibble-order", default="high_first", choices=["high_first", "low_first"])

    p_to = sub.add_parser("to-adamw", help="Dequantize ZipSR Schema v2 -> torch.optim.AdamW.")
    p_to.add_argument("--in", dest="inp", required=True)
    p_to.add_argument("--out", required=True)
    p_to.add_argument("--model-state", default=None)
    p_to.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p_to.add_argument("--block-size", type=int, default=_CLI_DEFAULT_BLOCK_SIZE)
    p_to.add_argument("--format", default="pt", choices=["pt", "dcp"])
    p_to.add_argument("--streaming", action="store_true")
    p_to.add_argument("--dry-run", action="store_true")
    p_to.add_argument("--verify", action="store_true")
    p_to.add_argument("--allow-unsafe-pickle", action="store_true")

    p_hf = sub.add_parser(
        "export-hf", help="Export HF sharded safetensors (or .pt) with zero ZipSR keys."
    )
    p_hf.add_argument("--in", dest="inp", required=True)
    p_hf.add_argument("--out", required=True)
    p_hf.add_argument("--ema", default=None, help="Optional HostPolyakEMA checkpoint to fold.")
    p_hf.add_argument(
        "--kahan-opt", default=None, help="Optional bf16_int8_kahan optimizer checkpoint to fold."
    )
    p_hf.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p_hf.add_argument("--max-shard-size", default="5GB")
    p_hf.add_argument("--tie-word-embeddings", default="auto", choices=["auto", "true", "false"])
    p_hf.add_argument("--export-format", default="safetensors", choices=["safetensors", "pt"])
    p_hf.add_argument("--dry-run", action="store_true")
    p_hf.add_argument("--verify", action="store_true")
    p_hf.add_argument("--allow-unsafe-pickle", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _ensure_torch()
    if args.command == "from-adamw":
        return _convert_to_zipsr_cmd(args, "adamw")
    if args.command == "from-bnb":
        return _convert_to_zipsr_cmd(args, "bnb")
    if args.command == "from-torchao":
        return _convert_to_zipsr_cmd(args, "torchao")
    if args.command == "to-adamw":
        return _to_adamw_cmd(args)
    if args.command == "export-hf":
        return _export_hf_cmd(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
