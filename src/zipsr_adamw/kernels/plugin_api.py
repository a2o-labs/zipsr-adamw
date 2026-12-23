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
"""Thin opt-in `ZipSRKernelBackend` resolver ABI & lazy `entry_points` loader (`v0.2.8 B3`).

Callers opt in via `resolve_kernel_backend(...)`; `ZipSRAdamW` keeps `optim.py` untouched (`<1050` LOC).
"""

from __future__ import annotations

import importlib.metadata
import inspect
import os
import threading
import warnings
from typing import Any, Protocol, runtime_checkable

import torch

from ..core.kernels.step_device import EPILOGUE_DIRTY_XOR_DELTA, EPILOGUE_NONE
from ..quant import DEFAULT_PHILOX_ROUNDS
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    validate_triton_kernel_dtypes,
)

ENTRY_POINT_GROUP: str = "zipsr_adamw.kernel_backends"
ENV_KERNEL_BACKEND: str = "ZIPSR_KERNEL_BACKEND"
STATE_LAYOUT_CONTRACT: dict[str, Any] = {"block_size": 128, "nibble_order": "lo_even_hi_odd", "v_scale_domain": "v"}  # fmt: skip
_VALID_WM = (WEIGHT_MODE_FP32_MASTER, WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_BF16_RTN_ECO050)  # fmt: skip


@runtime_checkable
class ZipSRKernelBackend(Protocol):
    """Plugin ABI for block-128 step kernels (`0-D` device scalars; `step_t` is 0-based pre-step)."""

    name: str
    priority: int

    def supports(
        self, *, device: torch.device | str, cc: tuple[int, int] | None, weight_mode: int,
        epilogue: int, param_dtype: torch.dtype, grad_dtype: torch.dtype, m_codebook: str = "nf4",
        use_cautious: bool = True, m_nf4_sr: bool = False,
    ) -> bool: ...  # fmt: skip

    def step_single(
        self, *, param: torch.Tensor, grad: torch.Tensor, m_q: torch.Tensor, v_q: torch.Tensor,
        m_scale: torch.Tensor, v_scale: torch.Tensor, kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor, inv_bc1_t: torch.Tensor, inv_bc2_t: torch.Tensor, wd: float,
        beta1: float, beta2: float, eps: float, seed_u64: int, step_t: torch.Tensor, param_id: int,
        weight_mode: int, epilogue: int, epilogue_buffers: Any | None, stream: Any | None,
        use_cautious: bool = True, m_nf4_sr: bool = False,
    ) -> None: ...  # fmt: skip


@runtime_checkable
class ZipSRMultiTensorKernelBackend(ZipSRKernelBackend, Protocol):
    """Optional multi-tensor extension; `step_single()`-only plugins remain 100% compatible."""

    min_mt: int

    def prepare_multi(self, params: list[torch.Tensor], states: list[dict[str, torch.Tensor]], *, device: torch.device | str) -> Any: ...  # fmt: skip
    def step_multi(self, handle: Any, grads: list[torch.Tensor], *, lr_t: torch.Tensor, inv_bc1_t: torch.Tensor, inv_bc2_t: torch.Tensor, step_t: torch.Tensor, weight_mode: int, beta1: float, beta2: float, eps: float, wds: list[float], seeds_u64: list[int], use_cautious: bool = True, m_nf4_sr: bool = False, stream: Any | None = None) -> None: ...  # fmt: skip


class TritonZipSRKernelBackend:
    """Built-in Triton backend wrapper conforming to `ZipSRKernelBackend`."""

    name: str = "triton"
    priority: int = 0

    def supports(
        self, *, device: torch.device | str, cc: tuple[int, int] | None, weight_mode: int,
        epilogue: int, param_dtype: torch.dtype, grad_dtype: torch.dtype, m_codebook: str = "nf4",
        use_cautious: bool = True, m_nf4_sr: bool = False,
    ) -> bool:  # fmt: skip
        del cc, use_cautious, m_nf4_sr
        if not TRITON_ZIPSR_AVAILABLE or torch.device(device).type not in ("cuda", "xpu"):
            return False
        if int(epilogue) not in (EPILOGUE_NONE, EPILOGUE_DIRTY_XOR_DELTA) or int(weight_mode) not in _VALID_WM:  # fmt: skip
            return False
        if int(epilogue) == EPILOGUE_DIRTY_XOR_DELTA and (int(weight_mode) == WEIGHT_MODE_FP32_MASTER or param_dtype != torch.bfloat16 or str(m_codebook) != "nf4"):  # fmt: skip
            return False
        return validate_triton_kernel_dtypes(torch.empty(0, dtype=param_dtype), torch.empty(0, dtype=grad_dtype), strict=False)  # fmt: skip

    def step_single(
        self, *, param: torch.Tensor, grad: torch.Tensor, m_q: torch.Tensor, v_q: torch.Tensor,
        m_scale: torch.Tensor, v_scale: torch.Tensor, kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor, inv_bc1_t: torch.Tensor, inv_bc2_t: torch.Tensor, wd: float,
        beta1: float, beta2: float, eps: float, seed_u64: int, step_t: torch.Tensor, param_id: int,
        weight_mode: int, epilogue: int, epilogue_buffers: Any | None, stream: Any | None,
        use_cautious: bool = True, m_nf4_sr: bool = False,
    ) -> None:  # fmt: skip
        del stream
        eff_seed = (int(seed_u64) ^ (int(param_id) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        eco_gain = 0.5 if int(weight_mode) == WEIGHT_MODE_BF16_RTN_ECO050 else 0.0
        if int(epilogue) == EPILOGUE_DIRTY_XOR_DELTA:
            from .triton_delta_epilogue import (  # fmt: skip
                DELTA_MODE_OVERWRITE_U16,
                launch_zipsr_delta_epilogue_step,
            )

            st: dict[str, torch.Tensor] = {"m_q": m_q, "v_q": v_q, "m_scale": m_scale, "v_scale": v_scale}  # fmt: skip
            if kahan_i8 is not None:
                st["kahan_i8"] = kahan_i8
            d_mode = int(getattr(epilogue_buffers, "delta_mode", DELTA_MODE_OVERWRITE_U16))
            bufs = getattr(epilogue_buffers, "buffers", epilogue_buffers)
            if bufs is None:
                raise ValueError("EPILOGUE_DIRTY_XOR_DELTA requires epilogue_buffers.")
            # Clone required: launch_zipsr_delta_epilogue_step increments st_step in-place.
            launch_zipsr_delta_epilogue_step(
                param, grad, st, bufs, lr=lr_t, beta1=beta1, beta2=beta2, eps=eps, weight_decay=wd,
                eco_ef_gain=eco_gain, eco_ef_cap=0.15, base_seed=eff_seed, step_t=step_t.clone(),
                weight_mode=weight_mode, use_cautious=bool(use_cautious), m_nf4_sr=bool(m_nf4_sr),
                delta_mode=d_mode, capturable=True, use_triton=True,
            )  # fmt: skip
            return
        from .triton_v3 import launch_zipsr_single_step

        launch_zipsr_single_step(
            param, grad, m_q, m_scale, v_q, v_scale, kahan_i8, lr=lr_t, beta1=beta1, beta2=beta2,
            inv_bc1=inv_bc1_t, bc1=1.0 / torch.clamp(inv_bc1_t, min=1e-30), inv_sqrt_bc2=inv_bc2_t,
            eps=eps, weight_decay=wd, eco_ef_gain=eco_gain, eco_ef_cap=0.15, base_seed=eff_seed,
            step_t=step_t + 1.0, weight_mode=weight_mode, use_cautious=bool(use_cautious),
            m_stochastic=bool(m_nf4_sr), use_l1_lut=True, philox_rounds=DEFAULT_PHILOX_ROUNDS, epilogue=epilogue,
        )  # fmt: skip


_REGISTERED_BACKENDS: dict[str, ZipSRKernelBackend] = {}
_DISCOVERED_EP_BACKENDS: dict[str, ZipSRKernelBackend] = {}
_ENTRY_POINTS_SCANNED: bool = False
_DISCOVERY_LOCK = threading.Lock()
_BUILTIN_TRITON = TritonZipSRKernelBackend()


def register_kernel_backend(backend: ZipSRKernelBackend, *, replace: bool = True) -> None:
    if not isinstance(backend, ZipSRKernelBackend):
        raise TypeError(f"Backend {backend!r} does not conform to ZipSRKernelBackend protocol.")
    name = str(backend.name).strip()
    if not name or name == "none" or (name in _REGISTERED_BACKENDS and not replace):
        raise ValueError(f"Invalid or duplicate kernel backend name: {backend.name!r}")
    _REGISTERED_BACKENDS[name] = backend


def unregister_kernel_backend(name: str) -> bool:
    return _REGISTERED_BACKENDS.pop(str(name), None) is not None


def reset_kernel_backend_discovery() -> None:
    global _ENTRY_POINTS_SCANNED
    _DISCOVERED_EP_BACKENDS.clear()
    _ENTRY_POINTS_SCANNED = False


def discover_kernel_backends(*, force_rescan: bool = False) -> list[ZipSRKernelBackend]:
    global _ENTRY_POINTS_SCANNED
    with _DISCOVERY_LOCK:
        if force_rescan or not _ENTRY_POINTS_SCANNED:
            _ENTRY_POINTS_SCANNED = True
            _DISCOVERED_EP_BACKENDS.clear()
            try:
                eps: Any = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
            except Exception as exc:
                warnings.warn(f"Failed to query entry_points(group={ENTRY_POINT_GROUP!r}): {exc}", UserWarning, stacklevel=2)  # fmt: skip
                eps = ()
            for ep in eps:
                try:
                    loaded = ep.load()
                    cand = loaded() if isinstance(loaded, type) else (loaded if isinstance(loaded, ZipSRKernelBackend) else (loaded() if callable(loaded) else loaded))  # fmt: skip
                    if not isinstance(cand, ZipSRKernelBackend):
                        raise TypeError(f"Entry point {ep.name!r} did not yield a ZipSRKernelBackend.")  # fmt: skip
                    _DISCOVERED_EP_BACKENDS[str(cand.name)] = cand
                except Exception as exc:
                    warnings.warn(f"Ignoring broken ZipSR kernel backend entry point {getattr(ep, 'name', '?')!r}: {exc}", UserWarning, stacklevel=2)  # fmt: skip
        merged = {_BUILTIN_TRITON.name: _BUILTIN_TRITON, **_DISCOVERED_EP_BACKENDS, **_REGISTERED_BACKENDS}  # fmt: skip
    return sorted(merged.values(), key=lambda b: (-int(b.priority), str(b.name)))


def _call_supports(bk: ZipSRKernelBackend, kw: dict[str, Any]) -> bool:
    ps = inspect.signature(bk.supports).parameters
    has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())
    drop = {k for k in ("use_cautious", "m_nf4_sr") if not has_vk and k not in ps}
    if ("use_cautious" in drop and not kw["use_cautious"]) or ("m_nf4_sr" in drop and kw["m_nf4_sr"]):  # fmt: skip
        return False
    return bool(bk.supports(**{k: v for k, v in kw.items() if k not in drop}))


def resolve_kernel_backend(
    *, device: torch.device | str, weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    epilogue: int = EPILOGUE_NONE, param_dtype: torch.dtype = torch.bfloat16,
    grad_dtype: torch.dtype = torch.bfloat16, m_codebook: str = "nf4",
    use_cautious: bool = True, m_nf4_sr: bool = False,
    requested: str | None = None, strict: bool = False,
) -> ZipSRKernelBackend | None:  # fmt: skip
    dev = torch.device(device)
    cap = torch.cuda.get_device_capability(dev) if (dev.type == "cuda" and torch.cuda.is_available()) else None  # fmt: skip
    cc: tuple[int, int] | None = (int(cap[0]), int(cap[1])) if cap is not None else None
    sel = (os.environ.get(ENV_KERNEL_BACKEND, "auto") if requested is None else str(requested)).strip() or "auto"  # fmt: skip
    if sel.lower() == "none":
        return None
    kw: dict[str, Any] = dict(device=dev, cc=cc, weight_mode=int(weight_mode), epilogue=int(epilogue), param_dtype=param_dtype, grad_dtype=grad_dtype, m_codebook=str(m_codebook), use_cautious=bool(use_cautious), m_nf4_sr=bool(m_nf4_sr))  # fmt: skip
    if sel.lower() == "triton":
        if _BUILTIN_TRITON.supports(**kw):
            return _BUILTIN_TRITON
        if strict:
            raise LookupError("Built-in 'triton' backend does not support requested configuration.")
        return None
    candidates = discover_kernel_backends()
    if sel.lower() != "auto":
        for bk in candidates:
            if bk.name == sel:
                try:
                    ok_sup = _call_supports(bk, kw)
                except Exception as exc:
                    if strict:
                        raise LookupError(f"Backend {sel!r}.supports() raised {type(exc).__name__}: {exc}") from exc  # fmt: skip
                    warnings.warn(f"Backend {sel!r}.supports() raised {type(exc).__name__}: {exc}; returning None.", UserWarning, stacklevel=2)  # fmt: skip
                    return None
                if ok_sup:
                    return bk
                if strict:
                    raise LookupError(f"Backend {sel!r} does not support configuration.")
                return None
        if strict:
            raise LookupError(f"Kernel backend {sel!r} not found.")
        return None
    for bk in candidates:
        try:
            if _call_supports(bk, kw):
                return bk
        except Exception as exc:
            warnings.warn(f"Backend {bk.name!r}.supports() raised {type(exc).__name__}: {exc}; skipping.", UserWarning, stacklevel=2)  # fmt: skip
    return None


def make_step_scalars_0d(
    device: torch.device | str, *, lr: float, step: int, beta1: float, beta2: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, t = torch.device(device), max(1, int(step))
    bc1, bc2 = max(1.0 - float(beta1) ** t, 1e-30), max(1.0 - float(beta2) ** t, 1e-30)  # fmt: skip
    return (
        torch.tensor(float(lr), dtype=torch.float32, device=dev),
        torch.tensor(1.0 / bc1, dtype=torch.float32, device=dev),
        torch.tensor(1.0 / (bc2**0.5), dtype=torch.float32, device=dev),
        torch.tensor(float(t - 1), dtype=torch.float32, device=dev),
    )


__all__ = [
    "ENTRY_POINT_GROUP", "ENV_KERNEL_BACKEND", "STATE_LAYOUT_CONTRACT", "TritonZipSRKernelBackend",
    "ZipSRKernelBackend", "ZipSRMultiTensorKernelBackend", "discover_kernel_backends",
    "make_step_scalars_0d", "register_kernel_backend", "reset_kernel_backend_discovery",
    "resolve_kernel_backend", "unregister_kernel_backend",
]  # fmt: skip
