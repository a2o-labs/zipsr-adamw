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
"""Triton availability probe, backend hardware profiles, L1 tables, and launch guards."""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass
from typing import Any

import torch

from .._device import is_xpu_bf16_supported
from ..quant import (
    NF4_LEVELS_TUPLE,
    build_l1_tables,
    make_codebook_tensor,
    quantize_nf4_rtn_codes,
    quantize_nf4_sr_codes,
)

# Cleanroom 16-entry signed dynamic-exponent midpoint LUT (Dettmers 2015 arXiv:1511.04561 /
# Li et al. 2023 arXiv:2309.01507; Apache-2.0 cleanroom derivation).
M_CODEBOOKS: tuple[str, ...] = ("nf4", "dyn_signed")
DYN_SIGNED_LEVELS_TUPLE: tuple[float, ...] = (
    -0.8875, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0,
    0.0055, 0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0,
)  # fmt: skip
DYN_SIGNED_MIDS_TUPLE: tuple[float, ...] = tuple(
    0.5 * (DYN_SIGNED_LEVELS_TUPLE[i] + DYN_SIGNED_LEVELS_TUPLE[i + 1]) for i in range(15)
)


def validate_m_codebook(m_codebook: str, *, m_nf4_sr: bool = False) -> str:
    cb = str(m_codebook)
    if cb not in M_CODEBOOKS:
        raise ValueError(f"Unsupported m_codebook={m_codebook!r}; expected one of {M_CODEBOOKS}")
    if cb == "dyn_signed" and m_nf4_sr:
        raise ValueError("m_codebook='dyn_signed' rejects m_nf4_sr=True (asymmetric -0.8875).")
    return cb


def m_codebook_id(m_codebook: str) -> int:
    return 1 if validate_m_codebook(m_codebook) == "dyn_signed" else 0


def m_codebook_levels(m_codebook: str) -> tuple[float, ...]:
    return (
        DYN_SIGNED_LEVELS_TUPLE
        if validate_m_codebook(m_codebook) == "dyn_signed"
        else NF4_LEVELS_TUPLE
    )


def validate_m_codebook_meta(meta: dict[str, Any], expected: dict[str, Any]) -> None:
    cm = str(meta.get("m_codebook", "nf4"))
    em = str(expected.get("m_codebook", "nf4"))
    if cm != em:
        raise ValueError(
            f"Checkpoint zipsr_meta mismatch on 'm_codebook': checkpoint={cm!r} vs optimizer={em!r}"
        )


def quantize_m_rtn_codes(
    x: torch.Tensor, inv_s: torch.Tensor, m_codebook: str = "nf4"
) -> torch.Tensor:
    if validate_m_codebook(m_codebook) == "nf4":
        return quantize_nf4_rtn_codes(x, inv_s)
    y = torch.clamp(x.to(dtype=torch.float32) * inv_s, min=-1.0, max=1.0)
    mids = make_codebook_tensor(DYN_SIGNED_MIDS_TUPLE, x.device)
    return torch.bucketize(y, mids, right=True).to(dtype=torch.uint8)


def quantize_m_sr_codes(
    x: torch.Tensor, inv_s: torch.Tensor, u_rand: torch.Tensor, m_codebook: str = "nf4"
) -> torch.Tensor:
    if validate_m_codebook(m_codebook) == "nf4":
        return quantize_nf4_sr_codes(x, inv_s, u_rand)
    y = torch.clamp(x.to(dtype=torch.float32) * inv_s, min=-1.0, max=1.0)
    tbl = make_codebook_tensor(DYN_SIGNED_LEVELS_TUPLE, x.device)
    lo = torch.clamp(torch.bucketize(y, tbl[1:15], right=False), min=0, max=14)
    # Match strict `y > tbl[k]` bracket rule (`right=False` gives count of `tbl[k] < y`).
    lo_val = tbl[lo]
    hi_val = tbl[lo + 1]
    span = torch.clamp(hi_val - lo_val, min=1e-30)
    prob_hi = torch.clamp((y - lo_val) / span, min=0.0, max=1.0)
    return torch.where(u_rand < prob_hi, lo + 1, lo).to(dtype=torch.uint8) & 0x0F


try:
    import triton
    import triton.language as tl
    from triton.language import random as tl_random

    _triton_jit = triton.jit
    TRITON_ZIPSR_AVAILABLE = True
except ImportError:
    TRITON_ZIPSR_AVAILABLE = False

    class _TritonStub:
        @staticmethod
        def jit(fn: Any) -> Any:
            return fn

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    class _TlStub:
        constexpr = Any

    triton = _TritonStub()
    tl = _TlStub()
    tl_random = None
    _triton_jit = triton.jit

WEIGHT_MODE_FP32_MASTER: int = 0
WEIGHT_MODE_BF16_SR_NOECO: int = 1
WEIGHT_MODE_BF16_INT8_KAHAN: int = 2
WEIGHT_MODE_BF16_RTN_ECO050: int = 3
DEFAULT_BLOCKS_PER_PROGRAM: int = 8

_ALLOWED_PARAM_DTYPES = (torch.bfloat16, torch.float32)
_ALLOWED_GRAD_DTYPES = (torch.bfloat16, torch.float32)
_WARNED_MAXNREG_DEVICES: set[str] = set()
_L1_TABLE_CACHE: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}
_BACKEND_PROFILE_CACHE: dict[tuple[str, int | None, str | None], BackendProfile] = {}


@dataclass(frozen=True)
class BackendProfile:
    """Backend-specific Triton v3 launch defaults resolved from device architecture."""

    family: str
    num_warps: int
    num_stages: int
    blocks_per_program: int
    blocks_per_program_mt: int
    use_l1_lut: bool
    lut_cache_mod: str
    mt_max_numel: int
    waves_per_eu: int | None
    allow_maxnreg: bool


def _detect_hip_family(device: torch.device) -> str:
    """Classify AMD ROCm GPU architecture from `gcnArchName`."""
    try:
        props = torch.cuda.get_device_properties(device)
        arch = str(getattr(props, "gcnArchName", "") or "").lower().split(":")[0]
    except Exception:
        return "hip_generic"
    if arch.startswith(("gfx11", "gfx12")):
        return "rdna34"
    if arch.startswith(("gfx94", "gfx95")):
        return "cdna3"
    if arch.startswith("gfx90"):
        return "cdna2"
    return "hip_generic"


def resolve_backend_profile(device: torch.device | str) -> BackendProfile:
    """Resolve and cache hardware-tuned Triton v3 defaults for CUDA/ROCm/XPU/CPU."""
    dev = torch.device(device)
    hip_ver = getattr(torch.version, "hip", None)
    key = (dev.type, dev.index, str(hip_ver) if hip_ver is not None else None)
    cached = _BACKEND_PROFILE_CACHE.get(key)
    if cached is not None:
        return cached

    if dev.type == "xpu":
        prof = BackendProfile(
            family="xpu",
            num_warps=4,
            num_stages=1,
            blocks_per_program=4,
            blocks_per_program_mt=4,
            use_l1_lut=True,
            lut_cache_mod=".ca",
            mt_max_numel=-1,
            waves_per_eu=None,
            allow_maxnreg=False,
        )
    elif dev.type == "cuda" and hip_ver is not None:
        fam = _detect_hip_family(dev)
        bpp_hip = 8 if fam == "rdna34" else 4
        prof = BackendProfile(
            family=fam,
            num_warps=1,
            num_stages=1,
            blocks_per_program=bpp_hip,
            blocks_per_program_mt=4,
            use_l1_lut=True,
            lut_cache_mod=".ca",
            mt_max_numel=-1,
            waves_per_eu=2,
            allow_maxnreg=False,
        )
    elif dev.type == "cuda":
        bpp = 8
        try:
            major, _minor = torch.cuda.get_device_capability(dev)
            if major < 8:
                bpp = 4
        except Exception:
            pass
        prof = BackendProfile(
            family="cuda",
            num_warps=1,
            num_stages=2,
            blocks_per_program=bpp,
            blocks_per_program_mt=bpp,
            use_l1_lut=True,
            lut_cache_mod=".ca",
            mt_max_numel=-1,
            waves_per_eu=None,
            allow_maxnreg=True,
        )
    else:
        prof = BackendProfile(
            family="cpu",
            num_warps=1,
            num_stages=1,
            blocks_per_program=4,
            blocks_per_program_mt=4,
            use_l1_lut=False,
            lut_cache_mod="",
            mt_max_numel=-1,
            waves_per_eu=None,
            allow_maxnreg=False,
        )

    _BACKEND_PROFILE_CACHE[key] = prof
    return prof


def build_zipsr_v3_l1_tables(
    device: torch.device | str,
    m_codebook: str = "nf4",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build or fetch cached 256 B L1 codebook tables `(packed_f32_tbl, sqrt_pair_u64_tbl)`."""
    cb = validate_m_codebook(m_codebook)
    dev = torch.device(device)
    key: tuple[Any, ...] = (dev.type, dev.index) if cb == "nf4" else (dev.type, dev.index, cb)
    cached = _L1_TABLE_CACHE.get(key)
    if cached is not None and cached[0].device == dev:
        return cached
    tables = build_l1_tables(dev)
    if cb == "dyn_signed":
        packed_ds = tables[0].clone()
        packed_ds[0:16] = make_codebook_tensor(DYN_SIGNED_LEVELS_TUPLE, dev)
        tables = (packed_ds, tables[1])
    _L1_TABLE_CACHE[key] = tables
    return tables


def validate_triton_kernel_dtypes(
    param: torch.Tensor,
    grad: torch.Tensor,
    *,
    strict: bool = False,
) -> bool:
    """Validate parameter and gradient dtypes accepted by the Triton v3 kernels."""
    ok = param.dtype in _ALLOWED_PARAM_DTYPES and grad.dtype in _ALLOWED_GRAD_DTYPES
    if not ok:
        if strict:
            raise TypeError(
                f"ZipSR Triton v3 supports BF16/FP32 only, got param={param.dtype}, grad={grad.dtype}"
            )
        return False
    if param.device.type == "xpu" and (
        param.dtype == torch.bfloat16 or grad.dtype == torch.bfloat16
    ):
        if not is_xpu_bf16_supported(param.device):
            if strict:
                raise RuntimeError(
                    "Intel XPU device does not report BF16 support (torch.xpu.is_bf16_supported() == False)."
                )
            return False
    return True


def _supports_hip_launch_kwarg(
    kernel_fn: Any,
    name: str,
    *,
    available: bool | None = None,
) -> bool:
    """Runtime probe whether a Triton HIP kernel launcher accepts `name` (e.g., `waves_per_eu`)."""
    eff_avail = TRITON_ZIPSR_AVAILABLE if available is None else bool(available)
    if getattr(torch.version, "hip", None) is None or not eff_avail or kernel_fn is None:
        return False
    for attr in ("run", "__call__"):
        fn = getattr(kernel_fn, attr, None)
        if fn is None:
            continue
        try:
            sig = inspect.signature(fn)
            if name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return True
        except (TypeError, ValueError):
            pass
    try:
        from triton.backends.amd.compiler import HIPOptions

        return name in getattr(HIPOptions, "__dataclass_fields__", {}) or hasattr(HIPOptions, name)
    except Exception:
        return False


def _supports_maxnreg(kernel_fn: Any, *, available: bool | None = None) -> bool:
    """Runtime probe whether a Triton kernel launcher accepts `maxnreg`."""
    eff_avail = TRITON_ZIPSR_AVAILABLE if available is None else bool(available)
    if not eff_avail or kernel_fn is None:
        return False
    for attr in ("run", "__call__"):
        fn = getattr(kernel_fn, attr, None)
        if fn is None:
            continue
        try:
            sig = inspect.signature(fn)
            if "maxnreg" in sig.parameters:
                return True
        except (TypeError, ValueError):
            pass
    try:
        import triton.runtime.driver as _drv

        _ = _drv
        ver = getattr(triton, "__version__", "0.0")
        major = int(str(ver).split(".")[0])
        return major >= 3
    except Exception:
        return False


def triton_launch_kwargs(
    device: torch.device | str,
    *,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    kernel_fn: Any = None,
    available: bool | None = None,
) -> dict[str, Any]:
    """Build backend-safe Triton kernel launch kwargs (`CUDA`, `ROCm`, `XPU`)."""
    dev = torch.device(device)
    hip_ver = getattr(torch.version, "hip", None)
    is_hip = dev.type == "cuda" and hip_ver is not None
    profile = resolve_backend_profile(dev)

    eff_warps = profile.num_warps if num_warps is None else max(1, int(num_warps))
    eff_stages = profile.num_stages if num_stages is None else max(1, int(num_stages))

    kwargs: dict[str, Any] = {
        "num_warps": eff_warps,
        "num_stages": eff_stages,
    }
    if is_hip:
        eff_wpe = profile.waves_per_eu if waves_per_eu is None else int(waves_per_eu)
        if (
            eff_wpe is not None
            and eff_wpe > 0
            and _supports_hip_launch_kwarg(kernel_fn, "waves_per_eu", available=available)
        ):
            kwargs["waves_per_eu"] = eff_wpe

    if maxnreg is not None:
        if profile.allow_maxnreg and _supports_maxnreg(kernel_fn, available=available):
            kwargs["maxnreg"] = int(maxnreg)
        else:
            reason = (
                f"HIP/ROCm ({hip_ver})"
                if is_hip
                else f"device={dev.type!r} / unsupported Triton signature"
            )
            tag = f"{dev.type}:{hip_ver}"
            if tag not in _WARNED_MAXNREG_DEVICES:
                _WARNED_MAXNREG_DEVICES.add(tag)
                warnings.warn(
                    f"Ignoring triton_maxnreg={maxnreg} on {reason}; proceeding without maxnreg.",
                    UserWarning,
                    stacklevel=2,
                )
    return kwargs


def _is_compiling() -> bool:
    return bool(
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    )


def iter_triton_compiled_kernels(kern: Any) -> list[Any]:
    """Return compiled Triton kernel artifacts from both `device_caches` (3.5+) and legacy `cache`."""
    found: list[Any] = []
    seen_ids: set[int] = set()

    def _add(obj: Any) -> None:
        if obj is None or id(obj) in seen_ids:
            return
        if hasattr(obj, "asm") or hasattr(obj, "metadata") or hasattr(obj, "n_spills"):
            seen_ids.add(id(obj))
            found.append(obj)

    def _walk_mapping(mapping: Any) -> None:
        if not isinstance(mapping, dict):
            return
        for val in mapping.values():
            if isinstance(val, dict):
                _walk_mapping(val)
            elif isinstance(val, tuple):
                for item in val:
                    if isinstance(item, dict):
                        _walk_mapping(item)
                    else:
                        _add(item)
            else:
                _add(val)

    dev_caches = getattr(kern, "device_caches", None)
    if isinstance(dev_caches, dict):
        for dev_entry in dev_caches.values():
            kcache = dev_entry[0] if isinstance(dev_entry, tuple) and dev_entry else dev_entry
            if isinstance(kcache, dict):
                _walk_mapping(kcache)
            else:
                _add(kcache)

    legacy_cache = getattr(kern, "cache", None)
    if isinstance(legacy_cache, dict):
        _walk_mapping(legacy_cache)

    return found


def scan_kernel_spills(compiled: Any) -> tuple[int, list[str]]:
    """Return `(spill_count, issues)` inspecting `n_spills`, AMDGCN, and PTX local-memory ops."""
    import re as _re

    issues: list[str] = []
    meta = getattr(compiled, "metadata", None)
    n_spills = int(getattr(meta, "n_spills", getattr(compiled, "n_spills", 0)) or 0)
    if n_spills > 0:
        issues.append(f"n_spills={n_spills}")

    asm = getattr(compiled, "asm", {}) or {}
    amdgcn = asm.get("amdgcn")
    if isinstance(amdgcn, str):
        if "scratch_store" in amdgcn or "scratch_load" in amdgcn:
            n_spills = max(n_spills, 1)
            issues.append("amdgcn_scratch_op")
        for pat, name in (
            (_re.compile(r"\.vgpr_spill_count:\s*(\d+)"), "vgpr"),
            (_re.compile(r"\.sgpr_spill_count:\s*(\d+)"), "sgpr"),
        ):
            for m in pat.finditer(amdgcn):
                cnt = int(m.group(1))
                if cnt > 0:
                    n_spills = max(n_spills, cnt)
                    issues.append(f"amdgcn_{name}_spill_count={cnt}")

    ptx = asm.get("ptx")
    if isinstance(ptx, str):
        ptx_body = "\n".join(
            line for line in ptx.splitlines() if not _re.match(r"\.(?:file|loc)\b", line.lstrip())
        )
        if _re.search(r"(?:^|[\s,;])\.local\b|\b(?:st|ld)\.local\b", ptx_body):
            n_spills = max(n_spills, 1)
            issues.append("ptx_local_memory_spill")

    return n_spills, issues
