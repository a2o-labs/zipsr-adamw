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
import math
import os
import warnings
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch

from .._device import is_xpu_bf16_supported
from .._dtensor import is_dtensor, unwrap_local
from ..quant import (
    FP32_MAX,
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
_BACKEND_PROFILE_CACHE: dict[
    tuple[str, int | None, str | None, int | None, int | None, int | None], BackendProfile
] = {}


def _parse_positive_int_env(
    var_name: str, *, power_of_two: bool = False, max_value: int | None = None
) -> int | None:
    raw = os.environ.get(var_name)
    if raw is None or not raw.strip():
        return None
    s = raw.strip()
    try:
        val = int(s, 10)
    except ValueError as exc:
        raise ValueError(f"{var_name} must be a positive integer, got {raw!r}") from exc
    if val < 1:
        raise ValueError(f"{var_name} must be >= 1, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{var_name} must be <= {max_value}, got {val}")
    if power_of_two and (val & (val - 1)) != 0:
        raise ValueError(f"{var_name} must be a positive power of 2, got {val}")
    return val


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
    """Resolve and cache hardware-tuned Triton v3 defaults for CUDA/ROCm/XPU/CPU.

    Supports optional positive-integer env overrides:
      - `ZIPSR_TRITON_NUM_WARPS` (positive power of 2)
      - `ZIPSR_TRITON_NUM_STAGES`
      - `ZIPSR_TRITON_BPP` (overrides both `blocks_per_program` and `blocks_per_program_mt`)
    """
    dev = torch.device(device)
    hip_ver = getattr(torch.version, "hip", None)
    eff_idx = (
        torch.cuda.current_device()
        if (dev.type == "cuda" and dev.index is None and torch.cuda.is_available())
        else dev.index
    )
    max_warps = (
        16
        if (
            dev.type == "cuda"
            and hip_ver is not None
            and _detect_hip_family(dev) in ("cdna2", "cdna3")
        )
        else 32
    )
    env_warps = _parse_positive_int_env(
        "ZIPSR_TRITON_NUM_WARPS", power_of_two=True, max_value=max_warps
    )
    env_stages = _parse_positive_int_env("ZIPSR_TRITON_NUM_STAGES", max_value=16)
    env_bpp = _parse_positive_int_env("ZIPSR_TRITON_BPP", max_value=64)
    key = (
        dev.type,
        eff_idx,
        str(hip_ver) if hip_ver is not None else None,
        env_warps,
        env_stages,
        env_bpp,
    )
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
        nw_hip = 2 if fam in ("cdna3", "cdna2") else 1
        prof = BackendProfile(
            family=fam,
            num_warps=nw_hip,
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
        bpp, ns = 8, 2
        try:
            major, _minor = torch.cuda.get_device_capability(dev)
            if major < 8:
                bpp = 4
            if major >= 10:
                ns = 1
        except Exception:
            pass
        prof = BackendProfile(
            family="cuda",
            num_warps=1,
            num_stages=ns,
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

    if env_warps is not None or env_stages is not None or env_bpp is not None:
        prof = replace(
            prof,
            num_warps=prof.num_warps if env_warps is None else env_warps,
            num_stages=prof.num_stages if env_stages is None else env_stages,
            blocks_per_program=prof.blocks_per_program if env_bpp is None else env_bpp,
            blocks_per_program_mt=prof.blocks_per_program_mt if env_bpp is None else env_bpp,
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
        if int(maxnreg) <= 0:
            pass
        elif profile.allow_maxnreg and _supports_maxnreg(kernel_fn, available=available):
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


def is_triton_pdl_safe(
    device: torch.device | str,
    *,
    warp_specialize: bool = False,
    triton_version: str | None = None,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True iff Triton PDL is safe (CUDA SM90+, Triton >= 3.8, `warp_specialize=False`)."""
    dev = torch.device(device)
    if warp_specialize or dev.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    if capability is None:
        if not torch.cuda.is_available():
            return False
        try:
            cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev)[:2])
        except Exception:
            return False
    else:
        cap = (int(capability[0]), int(capability[1]))
    if cap < (9, 0):
        return False
    ver_str = triton_version if triton_version is not None else (str(getattr(triton, "__version__", "")) if TRITON_ZIPSR_AVAILABLE else "")  # fmt: skip
    try:
        parts = str(ver_str).strip().split("+")[0].split(".")
        t_maj, t_min = int(parts[0]), int("".join(c for c in parts[1][:3] if c.isdigit()) or "")
    except Exception:
        return False
    return (t_maj, t_min) >= (3, 8)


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


class StepAdvance(NamedTuple):
    """Result of `advance_step_and_validate_lr` (shared zero-eager launcher helper)."""

    ok: bool
    use_cap: bool
    lr_f: float
    lr_t: torch.Tensor | None
    step_dev: torch.Tensor | None
    lr_sc_dev: torch.Tensor | None
    valid_step_dev: torch.Tensor | None
    step_int: int
    is_first: bool
    inv_bc1: float
    bc1: float
    inv_sqrt_bc2: float


def advance_step_and_validate_lr(
    st: dict[str, Any], *, lr: float | torch.Tensor, beta1: float, beta2: float,
    dev: torch.device, lr_scale: torch.Tensor | None = None, capturable: bool = False,
    step_t: torch.Tensor | None = None, step_counter: int | None = None,
    is_first_step: bool | None = None, strict_step_t: bool = False,
) -> StepAdvance:  # fmt: skip
    """Validate `lr`/`lr_scale` and advance step counter in capturable or eager mode."""
    if not isinstance(lr, torch.Tensor):
        lr_h = float(lr)
        if not (math.isfinite(lr_h) and 0.0 <= lr_h < FP32_MAX):
            return StepAdvance(False, bool(capturable), 0.0, None, None, None, None, 0, False, 1.0, 1.0, 1.0)  # fmt: skip
    use_cap = bool(capturable or step_t is not None or lr_scale is not None or isinstance(lr, torch.Tensor))  # fmt: skip
    if use_cap:
        st_step = st.get("step") if step_t is None else step_t
        if strict_step_t:
            if not isinstance(st_step, torch.Tensor) or st_step.dtype != torch.float32 or st_step.device != dev or st_step.ndim != 0:  # fmt: skip
                raise ValueError("Capturable launch requires 0-D float32 step_t on param device.")
        elif not isinstance(st_step, torch.Tensor):
            st_step = torch.tensor(float(st_step or 0), dtype=torch.float32, device=dev)
            if step_t is None:
                st["step"] = st_step
        elif st_step.device != dev or st_step.dtype != torch.float32 or st_step.ndim != 0:
            st_step = st_step.to(device=dev, dtype=torch.float32).reshape(())
            if step_t is None:
                st["step"] = st_step
        lr_t = lr.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(lr, torch.Tensor) else torch.full((), float(lr), dtype=torch.float32, device=dev)  # fmt: skip
        ok_lr = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t < FP32_MAX)
        if lr_scale is not None:
            lrs_d = unwrap_local(lr_scale).to(device=dev, dtype=torch.float32).reshape(())
            prod = lr_t * lrs_d
            ok_lr = ok_lr & torch.isfinite(lrs_d) & (lrs_d > 0.0) & (lrs_d < FP32_MAX) & torch.isfinite(prod) & (prod >= 0.0) & (prod.abs() < FP32_MAX)  # fmt: skip
        else:
            lrs_d = None
        st_step.add_(ok_lr.to(dtype=st_step.dtype))
        return StepAdvance(True, True, 0.0 if isinstance(lr, torch.Tensor) else float(lr), lr_t, st_step, lrs_d, ok_lr, 0, False, 1.0, 1.0, 1.0)  # fmt: skip
    lr_f = float(lr)
    prev = (int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st.get("step", 0))) if step_counter is None else (int(step_counter) - 1)  # fmt: skip
    step_next = prev + 1 if step_counter is None else int(step_counter)
    st["step"] = step_next
    bc1 = max(1.0 - (float(beta1) ** step_next), 1e-30)
    bc2 = max(1.0 - (float(beta2) ** step_next), 1e-30)
    return StepAdvance(True, False, lr_f, None, None, None, None, step_next, (prev == 0) if is_first_step is None else bool(is_first_step), 1.0 / bc1, bc1, 1.0 / (bc2**0.5))  # fmt: skip


def extract_and_validate_4bit_state(
    st: dict[str, Any], state_format: str, p_plain: torch.Tensor, *,
    weight_mode: int, alloc_kahan_shape: tuple[int, ...] | None = None,
    allow_sharded: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:  # fmt: skip
    """Extract `(m_q, m_scale, v_q, v_scale, kahan)` for packed or subclass state."""
    from .._dtensor import is_shard_placement

    def _unw(t: torch.Tensor, nm: str) -> torch.Tensor:
        if not allow_sharded and is_dtensor(t) and any(is_shard_placement(pl) for pl in getattr(t, "placements", ())):  # fmt: skip
            raise ValueError(f"Sharded DTensor {nm!r} rejected; pass allow_sharded_dtensor=True.")
        return unwrap_local(t)

    if state_format == "subclass":
        from ..core.state_subclass import is_zipsr_state_4bit

        m_o, v_o = _unw(st["exp_avg"], "exp_avg"), _unw(st["exp_avg_sq"], "exp_avg_sq")
        if not is_zipsr_state_4bit(m_o) or not is_zipsr_state_4bit(v_o):
            raise TypeError("state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq")  # fmt: skip
        m_q, m_sc, v_q, v_sc = m_o.codes, m_o.scale, v_o.codes, v_o.scale
    else:
        m_q, m_sc = _unw(st["m_q"], "m_q"), _unw(st["m_scale"], "m_scale")
        v_q, v_sc = _unw(st["v_q"], "v_q"), _unw(st["v_scale"], "v_scale")
    k_raw = st.get("kahan_i8")
    if k_raw is None and int(weight_mode) == WEIGHT_MODE_BF16_INT8_KAHAN and alloc_kahan_shape is not None:  # fmt: skip
        k_raw = torch.zeros_like(p_plain, dtype=torch.int8) if alloc_kahan_shape == tuple(p_plain.shape) else torch.zeros(alloc_kahan_shape, dtype=torch.int8, device=p_plain.device)  # fmt: skip
        st["kahan_i8"] = k_raw
    k_plain = _unw(k_raw, "kahan_i8") if k_raw is not None else None
    return m_q, m_sc, v_q, v_sc, k_plain


def prepare_triton_launch_env(
    device: torch.device | str, *, kernel_fn: Any, blocks_per_program: int | None = None,
    use_mt_bpp: bool = False, use_l1_lut: bool = True, m_codebook: str = "nf4",
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, available: bool | None = None,
    launch_kwargs_fn: Any | None = None, l1_tables_fn: Any | None = None,
    profile_fn: Any | None = None,
) -> tuple[BackendProfile, int, bool, str, torch.Tensor, torch.Tensor, dict[str, Any], int]:  # fmt: skip
    """Resolve profile, L1 tables, launch kwargs, and codebook id for Triton launchers."""
    prof = resolve_backend_profile(device) if profile_fn is None else profile_fn(device)
    base_bpp = prof.blocks_per_program_mt if use_mt_bpp else prof.blocks_per_program
    eff_bpp = base_bpp if blocks_per_program is None else max(1, int(blocks_per_program))
    eff_lut = bool(use_l1_lut and prof.use_l1_lut)
    if l1_tables_fn is None or l1_tables_fn is build_zipsr_v3_l1_tables:
        tbl_f32, tbl_u64 = build_zipsr_v3_l1_tables(device, m_codebook=m_codebook)
    else:
        try:
            _ps = inspect.signature(l1_tables_fn).parameters
            _takes_cb = "m_codebook" in _ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _ps.values())  # fmt: skip
        except (TypeError, ValueError):
            _takes_cb = False
        if _takes_cb:
            tbl_f32, tbl_u64 = l1_tables_fn(device, m_codebook=m_codebook)
        elif m_codebook == "nf4":
            tbl_f32, tbl_u64 = l1_tables_fn(device)
        else:
            raise TypeError(f"Custom l1_tables_fn must accept m_codebook for {m_codebook!r}.")
    lkw = (
        triton_launch_kwargs(device, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu, kernel_fn=kernel_fn, available=available)
        if (launch_kwargs_fn is None or launch_kwargs_fn is triton_launch_kwargs)
        else launch_kwargs_fn(device, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu, kernel_fn=kernel_fn)
    )  # fmt: skip
    return prof, eff_bpp, eff_lut, prof.lut_cache_mod or ".ca", tbl_f32, tbl_u64, lkw, m_codebook_id(m_codebook)  # fmt: skip
