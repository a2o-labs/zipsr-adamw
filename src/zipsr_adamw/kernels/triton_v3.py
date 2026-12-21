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
"""Cross-platform Triton v3 kernels and `torch.library.triton_op` wrappers for ZipSR-AdamW.

Highlights:
  - CPU import-safe: zero hard `triton` dependency.
  - Strict launch-parameter guard (`triton_launch_kwargs`): injects `maxnreg` ONLY on
    non-HIP CUDA devices when the installed Triton launcher supports it; warns cleanly
    on ROCm/XPU/CPU when `maxnreg` is explicitly requested.
  - Exact `d_r > d_l` tie-break guard in both register-tree and L1-LUT Dyn4 SR helpers,
    matching `zipsr_adamw.quant.dyn4_sr_prob_and_quant_nodiv` 1:1.
  - Single-tensor op registered via `torch.library.triton_op` + `wrap_triton` (PyTorch >= 2.6)
    with automatic fallback to `torch.library.custom_op` + empty `register_fake` on older
    PyTorch. `DTensor` / `ZipSRState4Bit` subclasses are unwrapped before invoking the op.
  - Multi-tensor `data_ptr()` kernel runs strictly in eager mode; `torch.compiler.is_compiling()`
    routes cleanly to the single-tensor `triton_op`.
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass
from typing import Any

import torch

from .._device import is_xpu_bf16_supported
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    build_l1_tables,
)
from ..seed import to_signed_i64

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]
    from triton.language import random as tl_random  # type: ignore[import-not-found]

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
        if fam == "rdna34":
            prof = BackendProfile(
                family="rdna34",
                num_warps=1,
                num_stages=1,
                blocks_per_program=8,
                blocks_per_program_mt=4,
                use_l1_lut=True,
                lut_cache_mod=".ca",
                mt_max_numel=-1,
                waves_per_eu=2,
                allow_maxnreg=False,
            )
        elif fam == "cdna3":
            prof = BackendProfile(
                family="cdna3",
                num_warps=1,
                num_stages=1,
                blocks_per_program=4,
                blocks_per_program_mt=4,
                use_l1_lut=True,
                lut_cache_mod=".ca",
                mt_max_numel=-1,
                waves_per_eu=2,
                allow_maxnreg=False,
            )
        else:
            prof = BackendProfile(
                family=fam,
                num_warps=1,
                num_stages=1,
                blocks_per_program=4,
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


def build_zipsr_v3_l1_tables(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build or fetch cached 256 B L1 codebook tables `(packed_f32_tbl, sqrt_pair_u64_tbl)`."""
    dev = torch.device(device)
    key = (dev.type, dev.index)
    cached = _L1_TABLE_CACHE.get(key)
    if cached is not None and cached[0].device == dev:
        return cached
    tables = build_l1_tables(dev)
    _L1_TABLE_CACHE[key] = tables
    return tables


def validate_triton_kernel_dtypes(
    param: torch.Tensor,
    grad: torch.Tensor,
    *,
    strict: bool = False,
) -> bool:
    """Validate parameter and gradient dtypes accepted by the Triton v3 kernels.

    Supports `{bfloat16, float32}` only. On Intel XPU, verifies `torch.xpu.is_bf16_supported()`
    before allowing the BF16 Triton path. Returns False (or raises `TypeError` / `RuntimeError`
    if `strict=True`) when unsupported.
    """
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


def _supports_hip_launch_kwarg(kernel_fn: Any, name: str) -> bool:
    """Runtime probe whether a Triton HIP kernel launcher accepts `name` (e.g., `waves_per_eu`)."""
    if getattr(torch.version, "hip", None) is None or not TRITON_ZIPSR_AVAILABLE or kernel_fn is None:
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
        from triton.backends.amd.compiler import HIPOptions  # type: ignore[import-not-found]

        return name in getattr(HIPOptions, "__dataclass_fields__", {}) or hasattr(HIPOptions, name)
    except Exception:
        return False


def _supports_maxnreg(kernel_fn: Any) -> bool:
    """Runtime probe whether a Triton kernel launcher accepts `maxnreg`."""
    if not TRITON_ZIPSR_AVAILABLE or kernel_fn is None:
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
        import triton.runtime.driver as _drv  # type: ignore[import-not-found]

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
) -> dict[str, Any]:
    """Build backend-safe Triton kernel launch kwargs (`CUDA`, `ROCm`, `XPU`).

    - Defaults via `resolve_backend_profile`:
      - Non-HIP CUDA: `num_warps=1`, `num_stages=2`, `maxnreg` allowed when supported.
      - ROCm RDNA3/4 (`gfx11xx`/`gfx12xx`) & CDNA3 (`gfx942`/`gfx950`):
        `num_warps=1`, `num_stages=1`, optional `waves_per_eu` only if launcher accepts it.
      - Intel XPU (`torch.xpu`): `num_warps=4`, `num_stages=1`, `maxnreg` omitted.
    - Explicit `maxnreg` on ROCm/HIP, XPU, MPS, or CPU emits a `UserWarning` and omits it.
    """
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
        if eff_wpe is not None and eff_wpe > 0 and _supports_hip_launch_kwarg(kernel_fn, "waves_per_eu"):
            kwargs["waves_per_eu"] = eff_wpe

    if maxnreg is not None:
        if profile.allow_maxnreg and _supports_maxnreg(kernel_fn):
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


@_triton_jit
def _philox4x32_scalar_hi(
    seed_u64,
    c0_vec,
    c1_scalar,
    c2_scalar,
    c3_scalar,
    N_ROUNDS: tl.constexpr,
    VEC_LEN: tl.constexpr = 64,
):
    """Bit-exact Random123 Philox-4x32 keeping `(c1, c2, c3)` as SGPR scalars in round 0."""
    M0: tl.constexpr = 0xD2511F53
    M1: tl.constexpr = 0xCD9E8D57
    W0: tl.constexpr = 0x9E3779B9
    W1: tl.constexpr = 0xBB67AE85
    M0_U64: tl.constexpr = 0x00000000D2511F53
    M1_U64: tl.constexpr = 0x00000000CD9E8D57

    k0 = (seed_u64 & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)

    # Round 0: c0_vec is vector, (c1, c2, c3) are scalar SGPRs (no hoisted vector counters).
    m0_vec = tl.full([VEC_LEN], M0, dtype=tl.uint32)
    m1_vec = tl.full([VEC_LEN], M1, dtype=tl.uint32)
    hi0 = tl.umulhi(c0_vec, m0_vec)
    lo0 = c0_vec * m0_vec
    p1_s = c2_scalar.to(tl.uint64) * M1_U64
    hi1_s = (p1_s >> 32).to(tl.uint32)
    lo1_s = (p1_s & 0xFFFFFFFF).to(tl.uint32)

    z_vec = tl.zeros([VEC_LEN], dtype=tl.uint32)
    ctr0 = (hi1_s ^ c1_scalar ^ k0) + z_vec
    ctr1 = lo1_s + z_vec
    ctr2 = hi0 ^ c3_scalar ^ k1
    ctr3 = lo0

    for _r in tl.static_range(1, N_ROUNDS):
        _ = M0_U64  # keep constant documented alongside M1_U64
        k0 = k0 + W0
        k1 = k1 + W1
        h0 = tl.umulhi(ctr0, m0_vec)
        l0 = ctr0 * m0_vec
        h1 = tl.umulhi(ctr2, m1_vec)
        l1 = ctr2 * m1_vec
        ctr0 = h1 ^ ctr1 ^ k0
        ctr1 = l1
        ctr2 = h0 ^ ctr3 ^ k1
        ctr3 = l0
    return ctr0, ctr1, ctr2, ctr3


# =============================================================================
# Triton v3 register-tree & L1-LUT device helpers
# =============================================================================


@_triton_jit
def _bf16_half_ulp_f32(w_bf16_f32):
    u = w_bf16_f32.to(tl.int32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    is_valid = (exp_bits > 8) & (exp_bits < 255)
    safe_e = tl.where(is_valid, exp_bits - 8, 0)
    hu = (safe_e << 23).to(tl.float32, bitcast=True)
    return tl.where(is_valid, hu, 0.0)


@_triton_jit
def _fp32_to_bf16_sr_u16_triton(x_f32, r16_u32):
    u = x_f32.to(tl.uint32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    is_special = exp_bits == 255
    mag_bits = u & 0x7FFFFFFF
    can_add = (~is_special) & (mag_bits < 0x7F7F0000)
    u_added = tl.where(can_add, u + r16_u32, u)
    u_trunc = tl.where(is_special, u, u_added & 0xFFFF0000)
    return u_trunc.to(tl.float32, bitcast=True).to(tl.bfloat16)


@_triton_jit
def _pack_kahan_i8_rtn_triton(res_f32, half_ulp):
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, (res_f32 / safe_hu) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    q_int = tl.minimum(tl.maximum(tl.floor(q_raw + 0.5), -127.0), 127.0)
    return q_int.to(tl.int8)


@_triton_jit
def _dequant_nf4_reg(c):
    b0 = (c & 1) != 0
    b1 = (c & 2) != 0
    b2 = (c & 4) != 0
    b3 = (c & 8) != 0
    v01 = tl.where(b0, -0.6961928, -1.0000000)
    v23 = tl.where(b0, -0.3949175, -0.5250731)
    v45 = tl.where(b0, -0.1847734, -0.2844414)
    v67 = tl.where(b0, 0.0000000, -0.0910500)
    v89 = tl.where(b0, 0.1609302, 0.0795803)
    vab = tl.where(b0, 0.3379152, 0.2461123)
    vcd = tl.where(b0, 0.5626170, 0.4407098)
    vef = tl.where(b0, 1.0000000, 0.7229568)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _dequant_dyn4_reg(c):
    b0 = (c & 1) != 0
    b1 = (c & 2) != 0
    b2 = (c & 4) != 0
    b3 = (c & 8) != 0
    v01 = tl.where(b0, 0.00325, 0.0)
    v23 = tl.where(b0, 0.02125, 0.00775)
    v45 = tl.where(b0, 0.06625, 0.04375)
    v67 = tl.where(b0, 0.15625, 0.08875)
    v89 = tl.where(b0, 0.38125, 0.26875)
    vab = tl.where(b0, 0.60625, 0.49375)
    vcd = tl.where(b0, 0.83125, 0.71875)
    vef = tl.where(b0, 1.0, 0.94375)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _dequant_sqrt_dyn4_reg(c):
    b0 = (c & 1) != 0
    b1 = (c & 2) != 0
    b2 = (c & 4) != 0
    b3 = (c & 8) != 0
    v01 = tl.where(b0, 0.0570087730884552, 0.0)
    v23 = tl.where(b0, 0.14577379822731018, 0.08803408592939377)
    v45 = tl.where(b0, 0.25739073753356934, 0.20916500687599182)
    v67 = tl.where(b0, 0.3952847123146057, 0.29790937900543213)
    v89 = tl.where(b0, 0.617454469203949, 0.5184110403060913)
    vab = tl.where(b0, 0.7786205410957336, 0.7026734948158264)
    vcd = tl.where(b0, 0.9117291569709778, 0.8477912545204163)
    vef = tl.where(b0, 1.0, 0.9714679718017578)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _dequant_inv_dsqrt_dyn4_reg(lo):
    b0 = (lo & 1) != 0
    b1 = (lo & 2) != 0
    b2 = (lo & 4) != 0
    b3 = (lo & 8) != 0
    v01 = tl.where(b0, 32.231746673583984, 17.541160583496094)
    v23 = tl.where(b0, 15.775057792663574, 17.319103240966797)
    v45 = tl.where(b0, 24.680015563964844, 20.73580551147461)
    v67 = tl.where(b0, 8.121739387512207, 10.269540786743164)
    v89 = tl.where(b0, 11.734468460083008, 10.096580505371094)
    vab = tl.where(b0, 14.456997871398926, 13.167058944702148)
    vcd = tl.where(b0, 16.739519119262695, 15.640190124511719)
    vef = tl.where(b0, 35.04833221435547, 35.04833221435547)
    v03 = tl.where(b1, v23, v01)
    v47 = tl.where(b1, v67, v45)
    v8b = tl.where(b1, vab, v89)
    vcf = tl.where(b1, vef, vcd)
    v07 = tl.where(b2, v47, v03)
    v8f = tl.where(b2, vcf, v8b)
    return tl.where(b3, v8f, v07)


@_triton_jit
def _quant_nf4_rtn_reg_mul(val, inv_s):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    ge3 = y >= 0.03979014977812767
    t2 = tl.where(ge3, 0.3893125057220459, -0.33967944979667664)
    ge2 = y >= t2
    t1_lo = tl.where(ge2, -0.13791170716285706, -0.6106329560279846)
    t1_hi = tl.where(ge2, 0.6427868604660034, 0.2035212516784668)
    t1 = tl.where(ge3, t1_hi, t1_lo)
    ge1 = y >= t1
    t0_0 = tl.where(ge1, -0.459995299577713, -0.8480963706970215)
    t0_1 = tl.where(ge1, -0.045524999499320984, -0.23460739850997925)
    t0_2 = tl.where(ge1, 0.2920137643814087, 0.120255246758461)
    t0_3 = tl.where(ge1, 0.8614783883094788, 0.5016633868217468)
    t0_lo = tl.where(ge2, t0_1, t0_0)
    t0_hi = tl.where(ge2, t0_3, t0_2)
    t0 = tl.where(ge3, t0_hi, t0_lo)
    ge0 = y >= t0
    return (
        (ge3.to(tl.uint8) << 3)
        | (ge2.to(tl.uint8) << 2)
        | (ge1.to(tl.uint8) << 1)
        | ge0.to(tl.uint8)
    )


@_triton_jit
def _quant_nf4_sr_reg_mul(val, inv_s, u_rand):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    gt3 = y > 0.0795803
    t2 = tl.where(gt3, 0.4407098, -0.2844414)
    gt2 = y > t2
    t1_lo = tl.where(gt2, -0.0910500, -0.5250731)
    t1_hi = tl.where(gt2, 0.7229568, 0.2461123)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = y > t1
    t0_0 = tl.where(gt1, -0.3949175, -0.6961928)
    t0_1 = tl.where(gt1, 0.0000000, -0.1847734)
    t0_2 = tl.where(gt1, 0.3379152, 0.1609302)
    t0_3 = tl.where(gt1, 1.0000000, 0.5626170)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = y > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    hi = lo + 1
    lo_val = _dequant_nf4_reg(lo)
    hi_val = _dequant_nf4_reg(hi)
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum((y - lo_val) / span, 0.0), 1.0)
    chosen = tl.where(u_rand < prob_hi, hi, lo)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _quant_nf4_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    gt3 = y > 0.0795803
    t2 = tl.where(gt3, 0.4407098, -0.2844414)
    gt2 = y > t2
    t1_lo = tl.where(gt2, -0.0910500, -0.5250731)
    t1_hi = tl.where(gt2, 0.7229568, 0.2461123)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = y > t1
    t0_0 = tl.where(gt1, -0.3949175, -0.6961928)
    t0_1 = tl.where(gt1, 0.0000000, -0.1847734)
    t0_2 = tl.where(gt1, 0.3379152, 0.1609302)
    t0_3 = tl.where(gt1, 1.0000000, 0.5626170)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = y > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    lo_val = tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD)
    hi_val = tl.load(packed_tbl_ptr + lo + 1, cache_modifier=LUT_CACHE_MOD)
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum((y - lo_val) / span, 0.0), 1.0)
    chosen = tl.where(u_rand < prob_hi, lo + 1, lo)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _quant_zipsr_dyn4_reg_nodiv(
    v_pos,
    sqrt_v_bc2,
    inv_den,
    inv_v_sc,
    v_sc,
    scale_sqrt_bc2,
    inv_scale_sqrt_bc2,
    eps,
    u_rand,
):
    """Zero-div Dyn4 preconditioner-space SR with `d_r > d_l` and zero extra endpoint trees."""
    _ = v_sc
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    gt3 = v_bar > 0.26875
    t2 = tl.where(gt3, 0.71875, 0.04375)
    gt2 = v_bar > t2
    t1_lo = tl.where(gt2, 0.08875, 0.00775)
    t1_hi = tl.where(gt2, 0.94375, 0.49375)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = v_bar > t1
    t0_0 = tl.where(gt1, 0.02125, 0.00325)
    t0_1 = tl.where(gt1, 0.15625, 0.06625)
    t0_2 = tl.where(gt1, 0.60625, 0.38125)
    t0_3 = tl.where(gt1, 1.0, 0.83125)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = v_bar > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    hi = lo + 1

    lo_lvl = _dequant_dyn4_reg(lo)
    hi_lvl = _dequant_dyn4_reg(hi)
    sqrt_lo = _dequant_sqrt_dyn4_reg(lo)
    sqrt_hi = _dequant_sqrt_dyn4_reg(hi)
    inv_dsqrt = _dequant_inv_dsqrt_dyn4_reg(lo)
    d_l_raw = sqrt_lo * scale_sqrt_bc2
    d_r_raw = sqrt_hi * scale_sqrt_bc2
    d_l = d_l_raw + eps
    d_r = d_r_raw + eps
    diff_r = d_r_raw - sqrt_v_bc2
    prob_left_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(at_hi, 0.0, prob_left)
    chosen = tl.where(u_rand < prob_left, lo, hi)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _quant_zipsr_dyn4_l1_nodiv(
    v_pos,
    sqrt_v_bc2,
    inv_den,
    inv_v_sc,
    v_sc,
    scale_sqrt_bc2,
    inv_scale_sqrt_bc2,
    eps,
    u_rand,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    LUT_CACHE_MOD: tl.constexpr,
):
    """L1-cached zero-div Dyn4 SR with exact `lo_lvl`/`hi_lvl` guards and `d_r > d_l`."""
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    gt3 = v_bar > 0.26875
    t2 = tl.where(gt3, 0.71875, 0.04375)
    gt2 = v_bar > t2
    t1_lo = tl.where(gt2, 0.08875, 0.00775)
    t1_hi = tl.where(gt2, 0.94375, 0.49375)
    t1 = tl.where(gt3, t1_hi, t1_lo)
    gt1 = v_bar > t1
    t0_0 = tl.where(gt1, 0.02125, 0.00325)
    t0_1 = tl.where(gt1, 0.15625, 0.06625)
    t0_2 = tl.where(gt1, 0.60625, 0.38125)
    t0_3 = tl.where(gt1, 1.0, 0.83125)
    t0_lo = tl.where(gt2, t0_1, t0_0)
    t0_hi = tl.where(gt2, t0_3, t0_2)
    t0 = tl.where(gt3, t0_hi, t0_lo)
    gt0 = v_bar > t0
    lo = (
        (gt3.to(tl.int32) << 3)
        | (gt2.to(tl.int32) << 2)
        | (gt1.to(tl.int32) << 1)
        | gt0.to(tl.int32)
    )
    hi = lo + 1
    lo_lvl = tl.load(packed_tbl_ptr + 16 + lo, cache_modifier=LUT_CACHE_MOD)
    hi_lvl = tl.load(packed_tbl_ptr + 16 + hi, cache_modifier=LUT_CACHE_MOD)
    pair_u64 = tl.load(sqrt_pair_u64_ptr + lo, cache_modifier=LUT_CACHE_MOD)
    sqrt_lo = (pair_u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    sqrt_hi = ((pair_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    inv_dsqrt = tl.load(packed_tbl_ptr + 48 + lo, cache_modifier=LUT_CACHE_MOD)
    d_l_raw = sqrt_lo * scale_sqrt_bc2
    d_r_raw = sqrt_hi * scale_sqrt_bc2
    d_l = d_l_raw + eps
    d_r = d_r_raw + eps
    diff_r = d_r_raw - sqrt_v_bc2
    prob_left_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(at_hi, 0.0, prob_left)
    chosen = tl.where(u_rand < prob_left, lo, hi)
    return chosen.to(tl.uint8) & 0x0F


@_triton_jit
def _zipsr_v3_tile_update(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    blk0,
    n_blk,
    lr,
    lr_ptr,
    step_ptr,
    lr_scale_ptr,
    step_counter,
    beta1,
    beta2,
    inv_bc1,
    bc1,
    inv_sqrt_bc2,
    eps,
    weight_decay,
    eco_ef_gain,
    eco_ef_cap,
    base_seed,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    CAPTURED_TENSORS: tl.constexpr,
    HAS_LR_SCALE: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
):
    if HAS_LR_SCALE:
        ls_f = tl.load(lr_scale_ptr).to(tl.float32)
        do_step = ls_f > 0.0
    else:
        ls_f = tl.full((), 1.0, dtype=tl.float32)
        do_step = True

    if do_step:
        b1_f = beta1.to(tl.float32)
        b2_f = beta2.to(tl.float32)
        one_m_b1 = 1.0 - b1_f
        one_m_b2 = 1.0 - b2_f
        if CAPTURED_TENSORS:
            lr_f = tl.load(lr_ptr).to(tl.float32)
            step_f = tl.load(step_ptr).to(tl.float32)
            b1_pow = tl.where(b1_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b1_f, 1e-30))), 0.0)
            b2_pow = tl.where(b2_f > 0.0, tl.exp(step_f * tl.log(tl.maximum(b2_f, 1e-30))), 0.0)
            bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
            inv_bc1_f = 1.0 / bc1_f
            inv_sbc2_f = tl.rsqrt(tl.maximum(1.0 - b2_pow, 1e-30))
            is_first_rt = step_f <= 1.5
            step_u64 = step_f.to(tl.uint64)
        else:
            lr_f = lr.to(tl.float32)
            inv_bc1_f = inv_bc1.to(tl.float32)
            bc1_f = bc1.to(tl.float32)
            inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
            is_first_rt = IS_FIRST_STEP
            step_u64 = tl.full((), step_counter, dtype=tl.int64).to(tl.uint64)

        eff_lr_f = lr_f * ls_f
        nonzero_lr = eff_lr_f != 0.0
        eps_f = eps.to(tl.float32)
        decay_f = 1.0 - eff_lr_f * weight_decay.to(tl.float32)
        eco_gain_f = eco_ef_gain.to(tl.float32)
        eco_cap_f = eco_ef_cap.to(tl.float32)
        inv_lr_f = 1.0 / tl.maximum(eff_lr_f, 1e-8)

        # Scalar 64-bit SGPR block bases + 32-bit VGPR offsets (zero >2^31 overflow, half address VGPRs).
        offs_128 = tl.arange(0, 128)
        offs_64 = tl.arange(0, 64)
        blk0_64 = blk0.to(tl.int64)
        n_blk_64 = n_blk.to(tl.int64)
        c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
        c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        seed_u64 = tl.full((), base_seed, dtype=tl.int64).to(tl.uint64)
        flt_max_f: tl.constexpr = 3.4028234663852886e38

        for b_iter in range(BLOCKS_PER_PROGRAM):
            blk_id_64 = blk0_64 + b_iter
            if blk_id_64 < n_blk_64:
                elem_base = blk_id_64 * 128
                byte_base = blk_id_64 * 64
                p_blk = p_ptr + elem_base
                g_blk = g_ptr + elem_base
                mq_blk = m_q_ptr + byte_base
                vq_blk = v_q_ptr + byte_base

                w = tl.load(p_blk + offs_128).to(tl.float32)
                g = tl.load(g_blk + offs_128).to(tl.float32)

                if CAPTURED_TENSORS:
                    ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
                    vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
                    mb_prev = tl.load(mq_blk + offs_64)
                    vb_prev = tl.load(vq_blk + offs_64)
                    mc_128 = tl.reshape(
                        tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                        (128,),
                    )
                    vc_128 = tl.reshape(
                        tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                        (128,),
                    )
                    if USE_L1_LUT:
                        m_dec = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                        v_dec = tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
                    else:
                        m_dec = _dequant_nf4_reg(mc_128) * ms_prev
                        v_dec = _dequant_dyn4_reg(vc_128) * vs_prev
                    z_128 = tl.zeros([128], dtype=tl.float32)
                    m_prev = tl.where(is_first_rt, z_128, m_dec)
                    v_prev = tl.where(is_first_rt, z_128, v_dec)
                elif IS_FIRST_STEP:
                    m_prev = tl.zeros([128], dtype=tl.float32)
                    v_prev = tl.zeros([128], dtype=tl.float32)
                else:
                    ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
                    vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
                    mb_prev = tl.load(mq_blk + offs_64)
                    vb_prev = tl.load(vq_blk + offs_64)
                    mc_128 = tl.reshape(
                        tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                        (128,),
                    )
                    vc_128 = tl.reshape(
                        tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                        (128,),
                    )
                    if USE_L1_LUT:
                        m_prev = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                        v_prev = tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
                    else:
                        m_prev = _dequant_nf4_reg(mc_128) * ms_prev
                        v_prev = _dequant_dyn4_reg(vc_128) * vs_prev

                m_new = b1_f * m_prev + one_m_b1 * g
                v_new = b2_f * v_prev + one_m_b2 * (g * g)
                v_pos = tl.maximum(v_new, 0.0)
                sqrt_v_bc2 = tl.sqrt(v_pos) * inv_sbc2_f
                den = sqrt_v_bc2 + eps_f
                inv_den = 1.0 / den
                upd = (m_new * inv_bc1_f) * inv_den

                if USE_CAUTIOUS:
                    cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
                    act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
                    upd = upd * cm * (128.0 / act_c)

                # byte_base is always a multiple of 64, so (byte_base & 0xFFFFFFFF) + offs_64 never carries past bit 31.
                c0_vec = (byte_base & 0xFFFFFFFF).to(tl.uint32) + offs_64.to(tl.uint32)
                c1_scalar = ((byte_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
                r0, r1, r2, r3 = _philox4x32_scalar_hi(
                    seed_u64, c0_vec, c1_scalar, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
                )
                u0 = r0.to(tl.uint32, bitcast=True)
                u1 = r1.to(tl.uint32, bitcast=True)
                u2 = r2.to(tl.uint32, bitcast=True)

                if WEIGHT_MODE == 0:
                    w_dec = w * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    tl.store(p_blk + offs_128, w_ideal.to(p_ptr.dtype.element_ty))
                    m_store = m_new
                elif WEIGHT_MODE == 1:
                    w_dec = w * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
                    w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
                    tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                    m_store = m_new
                elif WEIGHT_MODE == 2:
                    k_blk = kahan_ptr + elem_base
                    k_prev = tl.load(k_blk + offs_128).to(tl.float32)
                    w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
                    w_dec = w_eff * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    w_new = w_ideal.to(tl.bfloat16)
                    w_new_f32 = w_new.to(tl.float32)
                    k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32))
                    tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                    tl.store(k_blk + offs_128, k_new)
                    m_store = m_new
                else:
                    w_dec = w * decay_f
                    w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
                    w_new = w_ideal.to(tl.bfloat16)
                    tl.store(p_blk + offs_128, w_new.to(p_ptr.dtype.element_ty))
                    fb_raw = eco_gain_f * (w_new.to(tl.float32) - w_ideal) * den * bc1_f * inv_lr_f
                    fb = tl.where(nonzero_lr, fb_raw, 0.0)
                    cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
                    m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)

                m_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f)
                v_sc_new = tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
                inv_m_sc = 1.0 / m_sc_new
                inv_v_sc = 1.0 / v_sc_new
                scale_sqrt_bc2 = tl.sqrt(v_sc_new) * inv_sbc2_f
                inv_scale_sqrt_bc2 = 1.0 / tl.maximum(scale_sqrt_bc2, 1e-30)

                if M_STOCHASTIC:
                    u3 = r3.to(tl.uint32, bitcast=True)
                    um_128 = tl.reshape(
                        tl.join(
                            (u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                            ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                        ),
                        (128,),
                    )
                    if USE_L1_LUT:
                        q_m = _quant_nf4_sr_l1_mul(m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD)
                    else:
                        q_m = _quant_nf4_sr_reg_mul(m_store, inv_m_sc, um_128)
                else:
                    q_m = _quant_nf4_rtn_reg_mul(m_store, inv_m_sc)

                uv_128 = tl.reshape(
                    tl.join(
                        (u1 >> 8).to(tl.float32) * 5.960464477539063e-08,
                        (u2 >> 8).to(tl.float32) * 5.960464477539063e-08,
                    ),
                    (128,),
                )
                if USE_L1_LUT:
                    q_v = _quant_zipsr_dyn4_l1_nodiv(
                        v_pos,
                        sqrt_v_bc2,
                        inv_den,
                        inv_v_sc,
                        v_sc_new,
                        scale_sqrt_bc2,
                        inv_scale_sqrt_bc2,
                        eps_f,
                        uv_128,
                        packed_tbl_ptr,
                        sqrt_pair_u64_ptr,
                        LUT_CACHE_MOD=LUT_CACHE_MOD,
                    )
                else:
                    q_v = _quant_zipsr_dyn4_reg_nodiv(
                        v_pos,
                        sqrt_v_bc2,
                        inv_den,
                        inv_v_sc,
                        v_sc_new,
                        scale_sqrt_bc2,
                        inv_scale_sqrt_bc2,
                        eps_f,
                        uv_128,
                    )

                qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
                qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
                tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
                tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
                tl.store(m_scale_ptr + blk_id_64, m_sc_new)
                tl.store(v_scale_ptr + blk_id_64, v_sc_new)


@_triton_jit
def zipsr_adamw_4bit_single_v3_kernel(
    p_ptr,
    g_ptr,
    m_q_ptr,
    m_scale_ptr,
    v_q_ptr,
    v_scale_ptr,
    kahan_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_elements,
    lr,
    lr_ptr,
    step_ptr,
    lr_scale_ptr,
    step_counter,
    beta1,
    beta2,
    inv_bc1,
    bc1,
    inv_sqrt_bc2,
    eps,
    weight_decay,
    eco_ef_gain,
    eco_ef_cap,
    base_seed,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    CAPTURED_TENSORS: tl.constexpr,
    HAS_LR_SCALE: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    n_blk = n_elements.to(tl.int64) // 128
    blk0 = pid * BLOCKS_PER_PROGRAM
    _zipsr_v3_tile_update(
        p_ptr,
        g_ptr,
        m_q_ptr,
        m_scale_ptr,
        v_q_ptr,
        v_scale_ptr,
        kahan_ptr,
        blk0,
        n_blk,
        lr,
        lr_ptr,
        step_ptr,
        lr_scale_ptr,
        step_counter,
        beta1,
        beta2,
        inv_bc1,
        bc1,
        inv_sqrt_bc2,
        eps,
        weight_decay,
        eco_ef_gain,
        eco_ef_cap,
        base_seed,
        packed_tbl_ptr,
        sqrt_pair_u64_ptr,
        BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
        IS_FIRST_STEP=IS_FIRST_STEP,
        WEIGHT_MODE=WEIGHT_MODE,
        USE_CAUTIOUS=USE_CAUTIOUS,
        M_STOCHASTIC=M_STOCHASTIC,
        USE_L1_LUT=USE_L1_LUT,
        PHILOX_ROUNDS=PHILOX_ROUNDS,
        CAPTURED_TENSORS=CAPTURED_TENSORS,
        HAS_LR_SCALE=HAS_LR_SCALE,
        LUT_CACHE_MOD=LUT_CACHE_MOD,
    )


@_triton_jit
def zipsr_adamw_4bit_multitensor_v3_kernel(
    p_ptrs_ptr,
    g_ptrs_ptr,
    mq_ptrs_ptr,
    ms_ptrs_ptr,
    vq_ptrs_ptr,
    vs_ptrs_ptr,
    kahan_ptrs_ptr,
    cta_starts_ptr,
    n_blks_ptr,
    seeds_ptr,
    wds_ptr,
    packed_tbl_ptr,
    sqrt_pair_u64_ptr,
    n_tensors,
    lr,
    step_counter,
    beta1,
    beta2,
    inv_bc1,
    bc1,
    inv_sqrt_bc2,
    eps,
    eco_ef_gain,
    eco_ef_cap,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    LOG2_T: tl.constexpr,
    P_IS_BF16: tl.constexpr,
    G_IS_BF16: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr,
    USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    t_lo = 0
    t_hi = n_tensors
    for _ in tl.static_range(LOG2_T):
        t_mid = (t_lo + t_hi) >> 1
        c_mid = tl.load(cta_starts_ptr + t_mid)
        go_r = pid >= c_mid
        t_lo = tl.where(go_r, t_mid, t_lo)
        t_hi = tl.where(go_r, t_hi, t_mid)
    t_idx = t_lo

    cta_start = tl.load(cta_starts_ptr + t_idx)
    n_blk = tl.load(n_blks_ptr + t_idx).to(tl.int64)
    blk0 = (pid - cta_start).to(tl.int64) * BLOCKS_PER_PROGRAM

    p_ptr = tl.load(p_ptrs_ptr + t_idx).to(
        tl.pointer_type(tl.bfloat16 if P_IS_BF16 else tl.float32)
    )
    g_ptr = tl.load(g_ptrs_ptr + t_idx).to(
        tl.pointer_type(tl.bfloat16 if G_IS_BF16 else tl.float32)
    )
    m_q_ptr = tl.load(mq_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint8))
    m_scale_ptr = tl.load(ms_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
    v_q_ptr = tl.load(vq_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint8))
    v_scale_ptr = tl.load(vs_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
    kahan_ptr = tl.load(kahan_ptrs_ptr + t_idx).to(tl.pointer_type(tl.int8))
    base_seed = tl.load(seeds_ptr + t_idx).to(tl.int64)
    weight_decay = tl.load(wds_ptr + t_idx)

    _zipsr_v3_tile_update(
        p_ptr,
        g_ptr,
        m_q_ptr,
        m_scale_ptr,
        v_q_ptr,
        v_scale_ptr,
        kahan_ptr,
        blk0,
        n_blk,
        lr,
        p_ptr,
        p_ptr,
        p_ptr,
        step_counter,
        beta1,
        beta2,
        inv_bc1,
        bc1,
        inv_sqrt_bc2,
        eps,
        weight_decay,
        eco_ef_gain,
        eco_ef_cap,
        base_seed,
        packed_tbl_ptr,
        sqrt_pair_u64_ptr,
        BLOCKS_PER_PROGRAM=BLOCKS_PER_PROGRAM,
        IS_FIRST_STEP=IS_FIRST_STEP,
        WEIGHT_MODE=WEIGHT_MODE,
        USE_CAUTIOUS=USE_CAUTIOUS,
        M_STOCHASTIC=M_STOCHASTIC,
        USE_L1_LUT=USE_L1_LUT,
        PHILOX_ROUNDS=PHILOX_ROUNDS,
        CAPTURED_TENSORS=False,
        HAS_LR_SCALE=False,
        LUT_CACHE_MOD=LUT_CACHE_MOD,
    )


# =============================================================================
# torch.library.triton_op (with torch < 2.6 custom_op + empty register_fake fallback)
# =============================================================================

_HAS_TRITON_OP = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")
_TRITON_OP_MODE = "none"


def _unwrap_plain_tensor(t: torch.Tensor) -> torch.Tensor:
    """Unwrap `DTensor`-like subclasses before entering `triton_op` / `FunctionalTensorMode`."""
    if hasattr(t, "to_local"):
        t = t.to_local()
    return t


def _step_single_impl(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor,
    lr_scale_t: torch.Tensor,
    packed_tbl: torch.Tensor,
    sqrt_pair_u64: torch.Tensor,
    lr: float,
    step_counter: int,
    beta1: float,
    beta2: float,
    inv_bc1: float,
    bc1: float,
    inv_sqrt_bc2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    blocks_per_program: int,
    is_first_step: bool,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    use_l1_lut: bool,
    philox_rounds: int,
    has_lr_scale: bool,
    num_warps: int,
    num_stages: int,
    maxnreg: int,
    lut_cache_mod: str = ".ca",
    waves_per_eu: int = -1,
) -> None:
    n_elements = p.numel()
    n_blk = n_elements // ADAMW4BIT_BLOCK_SIZE
    grid = (triton.cdiv(n_blk, blocks_per_program),)
    launch_fn = (
        torch.library.wrap_triton(zipsr_adamw_4bit_single_v3_kernel)
        if _HAS_TRITON_OP
        else zipsr_adamw_4bit_single_v3_kernel
    )
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    launch_fn[grid](
        p,
        g,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan,
        packed_tbl,
        sqrt_pair_u64,
        n_elements,
        lr,
        p,
        p,
        lr_scale_t,
        step_counter,
        beta1,
        beta2,
        inv_bc1,
        bc1,
        inv_sqrt_bc2,
        eps,
        weight_decay,
        eco_ef_gain,
        eco_ef_cap,
        base_seed,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        IS_FIRST_STEP=is_first_step,
        WEIGHT_MODE=weight_mode,
        USE_CAUTIOUS=use_cautious,
        M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut,
        PHILOX_ROUNDS=philox_rounds,
        CAPTURED_TENSORS=False,
        HAS_LR_SCALE=has_lr_scale,
        LUT_CACHE_MOD=lut_cache_mod,
        **extra_kw,
    )


def _step_single_captured_impl(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor,
    lr_scale_t: torch.Tensor,
    packed_tbl: torch.Tensor,
    sqrt_pair_u64: torch.Tensor,
    lr_t: torch.Tensor,
    step_t: torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    blocks_per_program: int,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    use_l1_lut: bool,
    philox_rounds: int,
    has_lr_scale: bool,
    num_warps: int,
    num_stages: int,
    maxnreg: int,
    lut_cache_mod: str = ".ca",
    waves_per_eu: int = -1,
) -> None:
    """Device-resident capturable op reading `lr_t`, `step_t`, and optional `lr_scale_t` on-device."""
    n_elements = p.numel()
    n_blk = n_elements // ADAMW4BIT_BLOCK_SIZE
    grid = (triton.cdiv(n_blk, blocks_per_program),)
    launch_fn = (
        torch.library.wrap_triton(zipsr_adamw_4bit_single_v3_kernel)
        if _HAS_TRITON_OP
        else zipsr_adamw_4bit_single_v3_kernel
    )
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    launch_fn[grid](
        p,
        g,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan,
        packed_tbl,
        sqrt_pair_u64,
        n_elements,
        0.0,
        lr_t,
        step_t,
        lr_scale_t,
        0,
        beta1,
        beta2,
        1.0,
        1.0,
        1.0,
        eps,
        weight_decay,
        eco_ef_gain,
        eco_ef_cap,
        base_seed,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        IS_FIRST_STEP=False,
        WEIGHT_MODE=weight_mode,
        USE_CAUTIOUS=use_cautious,
        M_STOCHASTIC=m_stochastic,
        USE_L1_LUT=use_l1_lut,
        PHILOX_ROUNDS=philox_rounds,
        CAPTURED_TENSORS=True,
        HAS_LR_SCALE=has_lr_scale,
        LUT_CACHE_MOD=lut_cache_mod,
        **extra_kw,
    )


def _register_single_op() -> str:
    mutates = ("p", "m_q", "m_scale", "v_q", "v_scale", "kahan")
    if _HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE:
        try:
            torch.library.triton_op(
                "zipsr_adamw::step_single",
                _step_single_impl,
                mutates_args=mutates,
            )
            torch.library.triton_op(
                "zipsr_adamw::step_single_captured",
                _step_single_captured_impl,
                mutates_args=mutates,
            )
            return "triton_op"
        except Exception:
            pass
    if _HAS_CUSTOM_OP:
        try:
            op = torch.library.custom_op(
                "zipsr_adamw::step_single",
                _step_single_impl,
                mutates_args=mutates,
            )
            op.register_fake(
                lambda p, g, m_q, m_scale, v_q, v_scale, kahan, lr_scale_t, packed_tbl, sqrt_pair_u64,
                lr, step_counter, beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay,
                eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program, is_first_step,
                weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds, has_lr_scale,
                num_warps, num_stages, maxnreg, lut_cache_mod=".ca", waves_per_eu=-1: None
            )
            op_cap = torch.library.custom_op(
                "zipsr_adamw::step_single_captured",
                _step_single_captured_impl,
                mutates_args=mutates,
            )
            op_cap.register_fake(
                lambda p, g, m_q, m_scale, v_q, v_scale, kahan, lr_scale_t, packed_tbl, sqrt_pair_u64,
                lr_t, step_t, beta1, beta2, eps, weight_decay,
                eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program,
                weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds, has_lr_scale,
                num_warps, num_stages, maxnreg, lut_cache_mod=".ca", waves_per_eu=-1: None
            )
            return "custom_op"
        except Exception:
            pass
    return "eager"


_TRITON_OP_MODE = _register_single_op()


def _is_compiling() -> bool:
    return bool(
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    )


def launch_zipsr_single_step(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor | None,
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    step_t: torch.Tensor | None = None,
    step_counter: int = 0,
    blocks_per_program: int | None = None,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    lr_scale: torch.Tensor | None = None,
) -> None:
    """Launch the single-tensor Triton v3 kernel with strict shape validation and backend guards."""
    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    p_plain = _unwrap_plain_tensor(p)
    g_plain = _unwrap_plain_tensor(g)
    m_q_plain = _unwrap_plain_tensor(m_q)
    m_sc_plain = _unwrap_plain_tensor(m_scale)
    v_q_plain = _unwrap_plain_tensor(v_q)
    v_sc_plain = _unwrap_plain_tensor(v_scale)
    validate_triton_kernel_dtypes(p_plain, g_plain, strict=True)

    n_el = p_plain.numel()
    if n_el == 0 or (n_el % ADAMW4BIT_BLOCK_SIZE) != 0:
        raise ValueError(
            f"launch_zipsr_single_step requires non-empty numel divisible by {ADAMW4BIT_BLOCK_SIZE}, got {n_el}."
        )
    exp_q = n_el // 2
    exp_sc = n_el // ADAMW4BIT_BLOCK_SIZE
    if g_plain.numel() != n_el:
        raise ValueError(f"Gradient numel mismatch: expected {n_el}, got {g_plain.numel()}.")
    if m_q_plain.numel() != exp_q or v_q_plain.numel() != exp_q:
        raise ValueError(
            f"Quantized code buffer numel mismatch: expected {exp_q}, got m_q={m_q_plain.numel()}, v_q={v_q_plain.numel()}."
        )
    if m_sc_plain.numel() != exp_sc or v_sc_plain.numel() != exp_sc:
        raise ValueError(
            f"Scale buffer numel mismatch: expected {exp_sc}, got m_scale={m_sc_plain.numel()}, v_scale={v_sc_plain.numel()}."
        )
    k_plain = (
        torch.empty(0, dtype=torch.int8, device=p_plain.device)
        if kahan is None
        else _unwrap_plain_tensor(kahan)
    )
    if kahan is not None and k_plain.numel() != n_el:
        raise ValueError(f"Kahan buffer numel mismatch: expected {n_el}, got {k_plain.numel()}.")

    has_lr_scale = lr_scale is not None
    lr_scale_t = (
        lr_scale.to(device=p_plain.device, dtype=torch.float32).reshape(())
        if lr_scale is not None
        else torch.empty(0, dtype=torch.float32, device=p_plain.device)
    )
    profile = resolve_backend_profile(p_plain.device)
    eff_bpp = profile.blocks_per_program if blocks_per_program is None else int(blocks_per_program)
    eff_use_lut = bool(use_l1_lut)
    eff_cache_mod = profile.lut_cache_mod or ".ca"
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(p_plain.device)
    lkwargs = triton_launch_kwargs(
        p_plain.device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=zipsr_adamw_4bit_single_v3_kernel,
    )
    eff_maxnreg = int(lkwargs["maxnreg"]) if "maxnreg" in lkwargs else -1
    eff_wpe = int(lkwargs["waves_per_eu"]) if "waves_per_eu" in lkwargs else -1
    is_captured = (
        isinstance(lr, torch.Tensor)
        or isinstance(step_t, torch.Tensor)
        or isinstance(inv_bc1, torch.Tensor)
        or isinstance(bc1, torch.Tensor)
        or isinstance(inv_sqrt_bc2, torch.Tensor)
    )
    if is_captured:
        if step_t is None:
            raise ValueError(
                "Capturable Triton launch with Tensor lr/bias-correction requires 0-D Tensor step_t "
                "(avoids float(0-D Tensor) host synchronization)."
            )
        lr_t = (
            lr.to(device=p_plain.device, dtype=torch.float32).reshape(())
            if isinstance(lr, torch.Tensor)
            else torch.full((), float(lr), dtype=torch.float32, device=p_plain.device)
        )
        step_dev = step_t.to(device=p_plain.device, dtype=torch.float32).reshape(())
        if _TRITON_OP_MODE in ("triton_op", "custom_op"):
            torch.ops.zipsr_adamw.step_single_captured(
                p_plain,
                g_plain,
                m_q_plain,
                m_sc_plain,
                v_q_plain,
                v_sc_plain,
                k_plain,
                lr_scale_t,
                packed_tbl,
                sqrt_pair_u64,
                lr_t,
                step_dev,
                float(beta1),
                float(beta2),
                float(eps),
                float(weight_decay),
                float(eco_ef_gain),
                float(eco_ef_cap),
                to_signed_i64(int(base_seed)),
                eff_bpp,
                int(weight_mode),
                bool(use_cautious),
                bool(m_stochastic),
                eff_use_lut,
                int(philox_rounds),
                has_lr_scale,
                int(lkwargs["num_warps"]),
                int(lkwargs["num_stages"]),
                eff_maxnreg,
                eff_cache_mod,
                eff_wpe,
            )
            return
        _step_single_captured_impl(
            p_plain,
            g_plain,
            m_q_plain,
            m_sc_plain,
            v_q_plain,
            v_sc_plain,
            k_plain,
            lr_scale_t,
            packed_tbl,
            sqrt_pair_u64,
            lr_t,
            step_dev,
            float(beta1),
            float(beta2),
            float(eps),
            float(weight_decay),
            float(eco_ef_gain),
            float(eco_ef_cap),
            to_signed_i64(int(base_seed)),
            eff_bpp,
            int(weight_mode),
            bool(use_cautious),
            bool(m_stochastic),
            eff_use_lut,
            int(philox_rounds),
            has_lr_scale,
            int(lkwargs["num_warps"]),
            int(lkwargs["num_stages"]),
            eff_maxnreg,
            eff_cache_mod,
            eff_wpe,
        )
        return

    if _TRITON_OP_MODE in ("triton_op", "custom_op"):
        torch.ops.zipsr_adamw.step_single(
            p_plain,
            g_plain,
            m_q_plain,
            m_sc_plain,
            v_q_plain,
            v_sc_plain,
            k_plain,
            lr_scale_t,
            packed_tbl,
            sqrt_pair_u64,
            float(lr),
            int(step_counter),
            float(beta1),
            float(beta2),
            float(inv_bc1),
            float(bc1),
            float(inv_sqrt_bc2),
            float(eps),
            float(weight_decay),
            float(eco_ef_gain),
            float(eco_ef_cap),
            to_signed_i64(int(base_seed)),
            eff_bpp,
            bool(is_first_step),
            int(weight_mode),
            bool(use_cautious),
            bool(m_stochastic),
            eff_use_lut,
            int(philox_rounds),
            has_lr_scale,
            int(lkwargs["num_warps"]),
            int(lkwargs["num_stages"]),
            eff_maxnreg,
            eff_cache_mod,
            eff_wpe,
        )
        return

    _step_single_impl(
        p_plain,
        g_plain,
        m_q_plain,
        m_sc_plain,
        v_q_plain,
        v_sc_plain,
        k_plain,
        lr_scale_t,
        packed_tbl,
        sqrt_pair_u64,
        float(lr),
        int(step_counter),
        float(beta1),
        float(beta2),
        float(inv_bc1),
        float(bc1),
        float(inv_sqrt_bc2),
        float(eps),
        float(weight_decay),
        float(eco_ef_gain),
        float(eco_ef_cap),
        to_signed_i64(int(base_seed)),
        eff_bpp,
        bool(is_first_step),
        int(weight_mode),
        bool(use_cautious),
        bool(m_stochastic),
        eff_use_lut,
        int(philox_rounds),
        has_lr_scale,
        int(lkwargs["num_warps"]),
        int(lkwargs["num_stages"]),
        eff_maxnreg,
        eff_cache_mod,
        eff_wpe,
    )


def launch_zipsr_multitensor_step(
    bucket: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    eps: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    step_counter: int = 0,
    blocks_per_program: int | None = None,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
) -> None:
    """Launch batched multi-tensor kernel in eager mode, or single-tensor `triton_op` if compiling."""
    if _is_compiling():
        for entry in bucket["entries"]:
            launch_zipsr_single_step(
                entry["p"],
                entry["g"],
                entry["m_q"],
                entry["m_scale"],
                entry["v_q"],
                entry["v_scale"],
                entry.get("kahan"),
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=eps,
                weight_decay=entry["wd"],
                eco_ef_gain=eco_ef_gain,
                eco_ef_cap=eco_ef_cap,
                base_seed=entry["seed"],
                step_counter=step_counter,
                blocks_per_program=blocks_per_program,
                is_first_step=is_first_step,
                weight_mode=weight_mode,
                use_cautious=use_cautious,
                m_stochastic=m_stochastic,
                use_l1_lut=use_l1_lut,
                philox_rounds=philox_rounds,
                num_warps=num_warps,
                num_stages=num_stages,
                maxnreg=maxnreg,
                waves_per_eu=waves_per_eu,
            )
        return

    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    if isinstance(lr, torch.Tensor) or isinstance(inv_bc1, torch.Tensor) or isinstance(bc1, torch.Tensor) or isinstance(inv_sqrt_bc2, torch.Tensor):
        raise ValueError(
            "launch_zipsr_multitensor_step requires scalar float hyperparameters; use capturable single-tensor path for Tensor lr/step."
        )

    device = bucket["device"]
    profile = resolve_backend_profile(device)
    eff_bpp = profile.blocks_per_program_mt if blocks_per_program is None else int(blocks_per_program)
    eff_use_lut = bool(use_l1_lut)
    eff_cache_mod = profile.lut_cache_mod or ".ca"
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(device)
    lkwargs = triton_launch_kwargs(
        device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=zipsr_adamw_4bit_multitensor_v3_kernel,
    )
    total_ctas = int(bucket["total_ctas"])
    n_tensors = int(bucket["n_tensors"])
    log2_t = max(1, (n_tensors).bit_length())
    zipsr_adamw_4bit_multitensor_v3_kernel[(total_ctas,)](
        bucket["p_ptrs"],
        bucket["g_ptrs"],
        bucket["mq_ptrs"],
        bucket["ms_ptrs"],
        bucket["vq_ptrs"],
        bucket["vs_ptrs"],
        bucket["kahan_ptrs"],
        bucket["cta_starts"],
        bucket["n_blks"],
        bucket["seeds"],
        bucket["wds"],
        packed_tbl,
        sqrt_pair_u64,
        n_tensors,
        float(lr),
        int(step_counter),
        float(beta1),
        float(beta2),
        float(inv_bc1),
        float(bc1),
        float(inv_sqrt_bc2),
        float(eps),
        float(eco_ef_gain),
        float(eco_ef_cap),
        BLOCKS_PER_PROGRAM=eff_bpp,
        LOG2_T=log2_t,
        P_IS_BF16=bool(bucket["p_is_bf16"]),
        G_IS_BF16=bool(bucket["g_is_bf16"]),
        IS_FIRST_STEP=bool(is_first_step),
        WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_stochastic),
        USE_L1_LUT=eff_use_lut,
        PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=eff_cache_mod,
        **lkwargs,
    )
