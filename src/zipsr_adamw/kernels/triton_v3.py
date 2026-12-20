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
from typing import Any

import torch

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

    Supports `{bfloat16, float32}` only. Returns False (or raises `TypeError` if `strict=True`)
    for `float16`, `float64`, integer, or complex tensors.
    """
    ok = param.dtype in _ALLOWED_PARAM_DTYPES and grad.dtype in _ALLOWED_GRAD_DTYPES
    if not ok and strict:
        raise TypeError(
            f"ZipSR Triton v3 supports BF16/FP32 only, got param={param.dtype}, grad={grad.dtype}"
        )
    return ok


def _supports_maxnreg(kernel_fn: Any) -> bool:
    """Runtime probe whether a Triton kernel launcher accepts `maxnreg`."""
    if not TRITON_ZIPSR_AVAILABLE or kernel_fn is None:
        return False
    # Check triton.compiler.AttrsDescriptor or JITFunction.run signature heuristically.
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
        # Triton 3.x CUDA backend accepts `maxnreg` via compiler options/kwargs.
        ver = getattr(triton, "__version__", "0.0")
        major = int(str(ver).split(".")[0])
        return major >= 3
    except Exception:
        return False


def triton_launch_kwargs(
    device: torch.device | str,
    *,
    num_warps: int | None = None,
    num_stages: int = 2,
    maxnreg: int | None = None,
    kernel_fn: Any = None,
) -> dict[str, Any]:
    """Build backend-safe Triton kernel launch kwargs.

    - Default `num_warps`: `1` on non-HIP CUDA, `4` on ROCm/HIP.
    - `maxnreg` is injected ONLY when `device.type == "cuda"`, `torch.version.hip is None`,
      AND the installed Triton launcher supports `maxnreg`.
    - Explicit `maxnreg` on ROCm/HIP, XPU, MPS, or CPU emits a `UserWarning` and omits it.
    """
    dev = torch.device(device)
    hip_ver = getattr(torch.version, "hip", None)
    is_non_hip_cuda = dev.type == "cuda" and hip_ver is None

    if num_warps is None:
        eff_warps = 1 if is_non_hip_cuda else 4
    else:
        eff_warps = max(1, int(num_warps))

    kwargs: dict[str, Any] = {
        "num_warps": eff_warps,
        "num_stages": max(1, int(num_stages)),
    }
    if maxnreg is not None:
        if is_non_hip_cuda and _supports_maxnreg(kernel_fn):
            kwargs["maxnreg"] = int(maxnreg)
        else:
            reason = (
                f"HIP/ROCm ({hip_ver})"
                if hip_ver is not None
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
def _quant_nf4_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr):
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
    lo_val = tl.load(packed_tbl_ptr + lo, cache_modifier=".ca")
    hi_val = tl.load(packed_tbl_ptr + lo + 1, cache_modifier=".ca")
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
    """Zero-div Dyn4 preconditioner-space SR with `d_r > d_l` and exact endpoint guards."""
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
    d_l = sqrt_lo * scale_sqrt_bc2 + eps
    d_r = sqrt_hi * scale_sqrt_bc2 + eps
    diff_r = sqrt_hi * scale_sqrt_bc2 - sqrt_v_bc2
    prob_left_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(valid & at_hi, 0.0, prob_left)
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
):
    """L1-cached zero-div Dyn4 preconditioner-space SR with `d_r > d_l` and exact endpoint guards."""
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
    lo_lvl = tl.load(packed_tbl_ptr + 16 + lo, cache_modifier=".ca")
    hi_lvl = tl.load(packed_tbl_ptr + 16 + lo + 1, cache_modifier=".ca")
    pair_u64 = tl.load(sqrt_pair_u64_ptr + lo, cache_modifier=".ca")
    sqrt_lo = (pair_u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    sqrt_hi = ((pair_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    inv_dsqrt = tl.load(packed_tbl_ptr + 48 + lo, cache_modifier=".ca")
    d_l = sqrt_lo * scale_sqrt_bc2 + eps
    d_r = sqrt_hi * scale_sqrt_bc2 + eps
    diff_r = sqrt_hi * scale_sqrt_bc2 - sqrt_v_bc2
    prob_left_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(valid & at_hi, 0.0, prob_left)
    chosen = tl.where(u_rand < prob_left, lo, lo + 1)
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
):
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

    eps_f = eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f = eco_ef_gain.to(tl.float32)
    eco_cap_f = eco_ef_cap.to(tl.float32)
    inv_lr_f = 1.0 / tl.maximum(lr_f, 1e-8)

    offs_128 = tl.arange(0, 128).to(tl.int64)
    offs_64 = tl.arange(0, 64).to(tl.int64)
    blk0_64 = blk0.to(tl.int64)
    n_blk_64 = n_blk.to(tl.int64)
    step_lo = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    step_hi = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c2_vec = tl.full([64], 0, dtype=tl.uint32) + step_lo
    c3_vec = tl.full([64], 0, dtype=tl.uint32) + step_hi
    seed_u64 = tl.full((), base_seed, dtype=tl.int64).to(tl.uint64)
    flt_max_f: tl.constexpr = 3.4028234663852886e38

    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0_64 + b_iter
        if blk_id_64 < n_blk_64:
            elem_offs = blk_id_64 * 128 + offs_128
            byte_offs = blk_id_64 * 64 + offs_64

            w = tl.load(p_ptr + elem_offs).to(tl.float32)
            g = tl.load(g_ptr + elem_offs).to(tl.float32)

            if CAPTURED_TENSORS:
                ms_prev = tl.load(m_scale_ptr + blk_id_64).to(tl.float32)
                vs_prev = tl.load(v_scale_ptr + blk_id_64).to(tl.float32)
                mb_prev = tl.load(m_q_ptr + byte_offs)
                vb_prev = tl.load(v_q_ptr + byte_offs)
                mc_128 = tl.reshape(
                    tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                    (128,),
                )
                vc_128 = tl.reshape(
                    tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                    (128,),
                )
                if USE_L1_LUT:
                    m_dec = tl.load(packed_tbl_ptr + mc_128, cache_modifier=".ca") * ms_prev
                    v_dec = tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=".ca") * vs_prev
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
                mb_prev = tl.load(m_q_ptr + byte_offs)
                vb_prev = tl.load(v_q_ptr + byte_offs)
                mc_128 = tl.reshape(
                    tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                    (128,),
                )
                vc_128 = tl.reshape(
                    tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                    (128,),
                )
                if USE_L1_LUT:
                    m_prev = tl.load(packed_tbl_ptr + mc_128, cache_modifier=".ca") * ms_prev
                    v_prev = tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=".ca") * vs_prev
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

            c0_vec = (byte_offs & 0xFFFFFFFF).to(tl.uint32)
            c1_vec = ((byte_offs >> 32) & 0xFFFFFFFF).to(tl.uint32)
            r0, r1, r2, r3 = tl_random.philox(seed_u64, c0_vec, c1_vec, c2_vec, c3_vec, n_rounds=PHILOX_ROUNDS)
            u0 = r0.to(tl.uint32, bitcast=True)
            u1 = r1.to(tl.uint32, bitcast=True)
            u2 = r2.to(tl.uint32, bitcast=True)

            if WEIGHT_MODE == 0:
                w_ideal = w * decay_f - lr_f * upd
                tl.store(p_ptr + elem_offs, w_ideal.to(p_ptr.dtype.element_ty))
                m_store = m_new
            elif WEIGHT_MODE == 1:
                w_ideal = w * decay_f - lr_f * upd
                r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
                w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
                tl.store(p_ptr + elem_offs, w_new.to(p_ptr.dtype.element_ty))
                m_store = m_new
            elif WEIGHT_MODE == 2:
                k_prev = tl.load(kahan_ptr + elem_offs).to(tl.float32)
                w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
                w_ideal = w_eff * decay_f - lr_f * upd
                w_new = w_ideal.to(tl.bfloat16)
                w_new_f32 = w_new.to(tl.float32)
                k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32))
                tl.store(p_ptr + elem_offs, w_new.to(p_ptr.dtype.element_ty))
                tl.store(kahan_ptr + elem_offs, k_new)
                m_store = m_new
            else:
                w_ideal = w * decay_f - lr_f * upd
                w_new = w_ideal.to(tl.bfloat16)
                tl.store(p_ptr + elem_offs, w_new.to(p_ptr.dtype.element_ty))
                fb = eco_gain_f * (w_new.to(tl.float32) - w_ideal) * den * bc1_f * inv_lr_f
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
                    q_m = _quant_nf4_sr_l1_mul(m_store, inv_m_sc, um_128, packed_tbl_ptr)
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
            tl.store(m_q_ptr + byte_offs, (qe_m | (qo_m << 4)).to(tl.uint8))
            tl.store(v_q_ptr + byte_offs, (qe_v | (qo_v << 4)).to(tl.uint8))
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
    num_warps: int,
    num_stages: int,
    maxnreg: int,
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
    num_warps: int,
    num_stages: int,
    maxnreg: int,
) -> None:
    """Device-resident capturable op reading `lr_t` and `step_t` on-device (zero host sync)."""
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
                lambda p, g, m_q, m_scale, v_q, v_scale, kahan, packed_tbl, sqrt_pair_u64,
                lr, step_counter, beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay,
                eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program, is_first_step,
                weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds,
                num_warps, num_stages, maxnreg: None
            )
            op_cap = torch.library.custom_op(
                "zipsr_adamw::step_single_captured",
                _step_single_captured_impl,
                mutates_args=mutates,
            )
            op_cap.register_fake(
                lambda p, g, m_q, m_scale, v_q, v_scale, kahan, packed_tbl, sqrt_pair_u64,
                lr_t, step_t, beta1, beta2, eps, weight_decay,
                eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program,
                weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds,
                num_warps, num_stages, maxnreg: None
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
    blocks_per_program: int = DEFAULT_BLOCKS_PER_PROGRAM,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int = 2,
    maxnreg: int | None = None,
) -> None:
    """Launch the single-tensor Triton v3 kernel with subclass unwrapping and `maxnreg` guards.

    Supports both scalar host hyperparams (`zipsr_adamw::step_single`) and zero-sync
    device-resident 0-D tensors `(lr_t, step_t)` (`zipsr_adamw::step_single_captured`)
    for `CUDAGraph` capture. `maxnreg` is forwarded inside `triton_op` via `wrap_triton`
    instead of bypassing the registered op.
    """
    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    p_plain = _unwrap_plain_tensor(p)
    g_plain = _unwrap_plain_tensor(g)
    validate_triton_kernel_dtypes(p_plain, g_plain, strict=True)
    k_plain = (
        torch.empty(0, dtype=torch.int8, device=p_plain.device)
        if kahan is None
        else _unwrap_plain_tensor(kahan)
    )
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(p_plain.device)
    lkwargs = triton_launch_kwargs(
        p_plain.device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        kernel_fn=zipsr_adamw_4bit_single_v3_kernel,
    )
    eff_maxnreg = int(lkwargs["maxnreg"]) if "maxnreg" in lkwargs else -1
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
                _unwrap_plain_tensor(m_q),
                _unwrap_plain_tensor(m_scale),
                _unwrap_plain_tensor(v_q),
                _unwrap_plain_tensor(v_scale),
                k_plain,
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
                int(blocks_per_program),
                int(weight_mode),
                bool(use_cautious),
                bool(m_stochastic),
                bool(use_l1_lut),
                int(philox_rounds),
                int(lkwargs["num_warps"]),
                int(lkwargs["num_stages"]),
                eff_maxnreg,
            )
            return
        _step_single_captured_impl(
            p_plain,
            g_plain,
            _unwrap_plain_tensor(m_q),
            _unwrap_plain_tensor(m_scale),
            _unwrap_plain_tensor(v_q),
            _unwrap_plain_tensor(v_scale),
            k_plain,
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
            int(blocks_per_program),
            int(weight_mode),
            bool(use_cautious),
            bool(m_stochastic),
            bool(use_l1_lut),
            int(philox_rounds),
            int(lkwargs["num_warps"]),
            int(lkwargs["num_stages"]),
            eff_maxnreg,
        )
        return

    if _TRITON_OP_MODE in ("triton_op", "custom_op"):
        torch.ops.zipsr_adamw.step_single(
            p_plain,
            g_plain,
            _unwrap_plain_tensor(m_q),
            _unwrap_plain_tensor(m_scale),
            _unwrap_plain_tensor(v_q),
            _unwrap_plain_tensor(v_scale),
            k_plain,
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
            int(blocks_per_program),
            bool(is_first_step),
            int(weight_mode),
            bool(use_cautious),
            bool(m_stochastic),
            bool(use_l1_lut),
            int(philox_rounds),
            int(lkwargs["num_warps"]),
            int(lkwargs["num_stages"]),
            eff_maxnreg,
        )
        return

    _step_single_impl(
        p_plain,
        g_plain,
        _unwrap_plain_tensor(m_q),
        _unwrap_plain_tensor(m_scale),
        _unwrap_plain_tensor(v_q),
        _unwrap_plain_tensor(v_scale),
        k_plain,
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
        int(blocks_per_program),
        bool(is_first_step),
        int(weight_mode),
        bool(use_cautious),
        bool(m_stochastic),
        bool(use_l1_lut),
        int(philox_rounds),
        int(lkwargs["num_warps"]),
        int(lkwargs["num_stages"]),
        eff_maxnreg,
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
    blocks_per_program: int = DEFAULT_BLOCKS_PER_PROGRAM,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int = 2,
    maxnreg: int | None = None,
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
            )
        return

    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    if isinstance(lr, torch.Tensor) or isinstance(inv_bc1, torch.Tensor) or isinstance(bc1, torch.Tensor) or isinstance(inv_sqrt_bc2, torch.Tensor):
        raise ValueError(
            "launch_zipsr_multitensor_step requires scalar float hyperparameters; use capturable single-tensor path for Tensor lr/step."
        )

    device = bucket["device"]
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(device)
    lkwargs = triton_launch_kwargs(
        device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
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
        BLOCKS_PER_PROGRAM=int(blocks_per_program),
        LOG2_T=log2_t,
        P_IS_BF16=bool(bucket["p_is_bf16"]),
        G_IS_BF16=bool(bucket["g_is_bf16"]),
        IS_FIRST_STEP=bool(is_first_step),
        WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious),
        M_STOCHASTIC=bool(m_stochastic),
        USE_L1_LUT=bool(use_l1_lut),
        PHILOX_ROUNDS=int(philox_rounds),
        **lkwargs,
    )
