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

External backend discovery is strictly opt-in via explicit `kernel_backend=...` or `ZIPSR_KERNEL_BACKEND`.
"""

from __future__ import annotations

import functools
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
SUPPORTED_SCALAR_ABIS: frozenset[str] = frozenset({"plugin_0d", "sleek"})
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


@runtime_checkable
class ZipSRFlatArenaKernelBackend(ZipSRKernelBackend, Protocol):
    """Optional v2 static flat-arena & safe-PDL backend protocol (v1 plugins remain compatible)."""

    supports_pdl: bool
    scalar_abi: str

    def prepare_flat_arena(
        self, m_items: list[dict[str, Any]], *, device: torch.device | str, is_cap: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any | None]: ...  # fmt: skip

    def step_flat_arena(
        self, descriptor_buf: torch.Tensor, scalar_arena_buf: torch.Tensor, n_tensors: int, *,
        seed_ptr_0d: torch.Tensor | None = None, active_mask_buf: torch.Tensor | None = None,
        launch_pdl: bool = False, fused_epilogue_spec: Any | None = None,
    ) -> None: ...  # fmt: skip


def get_backend_v2_capabilities(bk: Any) -> dict[str, Any]:
    """Inspect optional v2 capabilities on any v1 or v2 `ZipSRKernelBackend` instance."""
    abi = str(getattr(bk, "scalar_abi", None) or "plugin_0d")
    return {
        "supports_pdl": bool(getattr(bk, "supports_pdl", False)),
        "scalar_abi": abi, "scalar_abi_known": abi in SUPPORTED_SCALAR_ABIS,
        "supports_flat_arena": isinstance(bk, ZipSRFlatArenaKernelBackend),
        "supports_prepare_flat_arena": callable(getattr(bk, "prepare_flat_arena", None)),
    }  # fmt: skip


class TritonZipSRKernelBackend:
    """Built-in Triton backend wrapper conforming to `ZipSRKernelBackend`."""

    name: str = "triton"
    priority: int = 0
    supports_pdl: bool = False
    scalar_abi: str = "plugin_0d"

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
            from ..core.plugin import get_delta_epilogue_launcher

            st: dict[str, torch.Tensor] = {"m_q": m_q, "v_q": v_q, "m_scale": m_scale, "v_scale": v_scale}  # fmt: skip
            if kahan_i8 is not None:
                st["kahan_i8"] = kahan_i8
            d_mode = int(getattr(epilogue_buffers, "delta_mode", 0))
            bufs = getattr(epilogue_buffers, "buffers", epilogue_buffers)
            if bufs is None:
                raise ValueError("EPILOGUE_DIRTY_XOR_DELTA requires epilogue_buffers.")
            # Clone required: launch_zipsr_delta_epilogue_step increments st_step in-place.
            get_delta_epilogue_launcher()(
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
_BACKEND_DISTS: dict[str, str] = {"triton": "zipsr-adamw"}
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
    _BACKEND_DISTS[name] = getattr(type(backend), "__module__", "registered")


def unregister_kernel_backend(name: str) -> bool:
    key = str(name)
    if key != "triton":
        _BACKEND_DISTS.pop(key, None)
    return _REGISTERED_BACKENDS.pop(key, None) is not None


def get_kernel_backend_dist(name: str) -> str:
    return _BACKEND_DISTS.get(str(name), "unknown")


def reset_kernel_backend_discovery() -> None:
    global _ENTRY_POINTS_SCANNED
    for nm in list(_DISCOVERED_EP_BACKENDS):
        if nm not in _REGISTERED_BACKENDS:
            _BACKEND_DISTS.pop(nm, None)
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
                    ep_dist = getattr(ep, "dist", None)
                    _BACKEND_DISTS[str(cand.name)] = str(getattr(ep_dist, "name", None) or getattr(ep, "name", "entry_point"))  # fmt: skip
                except Exception as exc:
                    warnings.warn(f"Ignoring broken ZipSR kernel backend entry point {getattr(ep, 'name', '?')!r}: {exc}", UserWarning, stacklevel=2)  # fmt: skip
        merged = {_BUILTIN_TRITON.name: _BUILTIN_TRITON, **_DISCOVERED_EP_BACKENDS, **_REGISTERED_BACKENDS}  # fmt: skip
    return sorted(merged.values(), key=lambda b: (-int(b.priority), str(b.name)))


def has_external_kernel_backends() -> bool:
    """Return True iff any non-builtin backend is registered or discovered via entry points."""
    if _REGISTERED_BACKENDS or _DISCOVERED_EP_BACKENDS:
        return True
    return any(bk.name != _BUILTIN_TRITON.name for bk in discover_kernel_backends())


@functools.lru_cache(maxsize=64)
def _opt_kw_drop_mask(bk_cls: Any, method_name: str) -> frozenset[str]:
    fn = getattr(bk_cls, method_name, None)
    if fn is None:
        return frozenset()
    ps = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values()):
        return frozenset()
    return frozenset(k for k in ("use_cautious", "m_nf4_sr") if k not in ps)


def filter_opt_kwargs(bk: Any, method_name: str, kw: dict[str, Any]) -> dict[str, Any]:
    """Drop optional `use_cautious`/`m_nf4_sr` kwargs absent from a plugin method signature."""
    bk_cls: Any = type(bk)
    if getattr(bk_cls, method_name, None) is not None:
        drop = _opt_kw_drop_mask(bk_cls, method_name)
    else:
        fn = getattr(bk, method_name, None)
        if fn is None:
            return kw
        ps = inspect.signature(fn).parameters
        has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())
        drop = frozenset() if has_vk else frozenset(k for k in ("use_cautious", "m_nf4_sr") if k not in ps)  # fmt: skip
    return kw if not drop else {k: v for k, v in kw.items() if k not in drop}


class _KwMultiTensorBridge:
    """Compat bridge adapting kw-unpacked `prepare_multi(m_qs=...)` plugins (e.g. `ologan-sleek>=0.2.1`)."""

    _is_kw_mt_bridge: bool = True

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name: str = str(inner.name)
        self.priority: int = int(inner.priority)
        self.min_mt: int = max(1, int(getattr(inner, "min_mt", 1)))

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def supports(self, **kw: Any) -> bool:
        return _call_supports(self._inner, kw)

    def step_single(self, **kw: Any) -> None:
        self._inner.step_single(**filter_opt_kwargs(self._inner, "step_single", kw))

    def _check_not_capturing(self, dev: torch.device, msg: str) -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            try:
                capturing = bool(torch.cuda.is_current_stream_capturing())
            except Exception as exc:
                warnings.warn(
                    f"CUDA Graph capture probe failed ({type(exc).__name__}: {exc}); assuming eager.",
                    UserWarning,
                    stacklevel=2,
                )
                capturing = False
            if capturing:
                raise RuntimeError(msg)

    def _call_inner_prepare(
        self,
        params: list[torch.Tensor],
        states: list[dict[str, torch.Tensor]],
        grads: list[torch.Tensor] | None,
        param_ids: list[int],
        *,
        weight_mode: int | None = None,
        use_cautious: bool = True,
    ) -> Any:
        if params:
            self._check_not_capturing(
                params[0].device,
                "Plugin MT prepare_multi missed during CUDA Graph capture; run an eager warmup step first.",
            )
        eff_grads = [torch.empty_like(p) for p in params] if grads is None else grads
        prep_kw: dict[str, Any] = {
            "params": params,
            "grads": eff_grads,
            "m_qs": [s["m_q"] for s in states],
            "v_qs": [s["v_q"] for s in states],
            "m_scales": [s["m_scale"] for s in states],
            "v_scales": [s["v_scale"] for s in states],
            "kahan_i8s": [s.get("kahan_i8") for s in states],
            "param_ids": param_ids,
            "weight_mode": weight_mode,
            "use_cautious": bool(use_cautious),
        }
        ps = inspect.signature(self._inner.prepare_multi).parameters
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values()):
            prep_kw = {k: v for k, v in prep_kw.items() if k in ps}
        return self._inner.prepare_multi(**prep_kw)

    def prepare_multi(
        self,
        params: list[torch.Tensor],
        states: list[dict[str, torch.Tensor]],
        *,
        device: torch.device | str,
        grads: list[torch.Tensor] | None = None,
        param_ids: list[int] | None = None,
        wds: list[float] | None = None,
    ) -> Any:
        del device, wds
        pids = list(range(len(params))) if param_ids is None else list(param_ids)
        return {
            "params": list(params),
            "states": list(states),
            "grads": list(grads) if grads is not None else None,
            "param_ids": pids,
            "plans": {},
        }

    def step_multi(
        self,
        handle: Any,
        grads: list[torch.Tensor],
        *,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        step_t: torch.Tensor,
        weight_mode: int,
        beta1: float,
        beta2: float,
        eps: float,
        wds: list[float],
        seeds_u64: list[int],
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
        stream: Any | None = None,
    ) -> None:
        buckets: dict[tuple[float, int], list[int]] = {}
        for idx, (wd_val, sd_val) in enumerate(zip(wds, seeds_u64, strict=True)):
            buckets.setdefault((float(wd_val), int(sd_val) & 0xFFFFFFFFFFFFFFFF), []).append(idx)
        ps = inspect.signature(self._inner.step_multi).parameters
        has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())
        params_all, states_all, pids_all, plans = (
            handle["params"],
            handle["states"],
            handle["param_ids"],
            handle["plans"],
        )
        for (wd_val, seed_val), idxs in buckets.items():
            sub_p = [params_all[i] for i in idxs]
            sub_s = [states_all[i] for i in idxs]
            sub_g = [grads[i] for i in idxs]
            sub_pids = [pids_all[i] for i in idxs]
            g_ptrs = tuple(int(g.data_ptr()) for g in sub_g)
            k_sig = tuple(int(s["kahan_i8"].data_ptr()) if s.get("kahan_i8") is not None else 0 for s in sub_s)  # fmt: skip
            group_key = (wd_val, seed_val, tuple(sub_pids), int(weight_mode), bool(use_cautious), k_sig)  # fmt: skip
            cached_entry = plans.get(group_key)
            if cached_entry is not None and cached_entry[0] == g_ptrs:
                plan = cached_entry[1]
            else:
                self._check_not_capturing(
                    sub_p[0].device,
                    "Plugin MT plan cache miss (grad ptr or wd/seed changed) during CUDA Graph capture.",
                )
                plan = self._call_inner_prepare(
                    sub_p, sub_s, sub_g, sub_pids,
                    weight_mode=int(weight_mode), use_cautious=bool(use_cautious),
                )  # fmt: skip
                plans[group_key] = (g_ptrs, plan)
            call_kw: dict[str, Any] = {
                "params": sub_p,
                "grads": sub_g,
                "m_qs": [s["m_q"] for s in sub_s],
                "v_qs": [s["v_q"] for s in sub_s],
                "m_scales": [s["m_scale"] for s in sub_s],
                "v_scales": [s["v_scale"] for s in sub_s],
                "kahan_i8s": [s.get("kahan_i8") for s in sub_s],
                "lr_t": lr_t,
                "inv_bc1_t": inv_bc1_t,
                "inv_bc2_t": inv_bc2_t,
                "step_t": step_t,
                "weight_mode": weight_mode,
                "beta1": beta1,
                "beta2": beta2,
                "eps": eps,
                "wd": wd_val,
                "seed_u64": seed_val,
                "param_ids": sub_pids,
                "plan": plan,
                "use_cautious": use_cautious,
                "m_nf4_sr": m_nf4_sr,
                "stream": stream,
            }
            if not has_vk:
                call_kw = {k: v for k, v in call_kw.items() if k in ps}
            self._inner.step_multi(**call_kw)


def adapt_kw_multitensor_backend(bk: Any) -> Any:
    """Wrap plugins whose `prepare_multi` takes kw-unpacked `m_qs=` (e.g. `ologan-sleek>=0.2.1`)."""
    if getattr(bk, "_is_kw_mt_bridge", False):
        return bk
    pm = getattr(bk, "prepare_multi", None)
    sm = getattr(bk, "step_multi", None)
    if not callable(pm) or not callable(sm):
        return bk
    if "m_qs" in inspect.signature(pm).parameters:
        return _KwMultiTensorBridge(bk)
    return bk


def _call_supports(bk: ZipSRKernelBackend, kw: dict[str, Any]) -> bool:
    return (
        bool(bk.supports(**filter_opt_kwargs(bk, "supports", kw)))
        if _supports_allows(bk, kw)
        else False
    )


def _supports_allows(bk: ZipSRKernelBackend, kw: dict[str, Any]) -> bool:
    ps = inspect.signature(bk.supports).parameters
    has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())
    drop = {k for k in ("use_cautious", "m_nf4_sr") if not has_vk and k not in ps}
    if ("use_cautious" in drop and not kw["use_cautious"]) or ("m_nf4_sr" in drop and kw["m_nf4_sr"]):  # fmt: skip
        return False
    return True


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
    "ENTRY_POINT_GROUP", "ENV_KERNEL_BACKEND", "STATE_LAYOUT_CONTRACT", "SUPPORTED_SCALAR_ABIS",
    "TritonZipSRKernelBackend", "ZipSRFlatArenaKernelBackend", "ZipSRKernelBackend",
    "ZipSRMultiTensorKernelBackend", "adapt_kw_multitensor_backend", "discover_kernel_backends",
    "filter_opt_kwargs", "get_backend_v2_capabilities", "has_external_kernel_backends",
    "make_step_scalars_0d", "register_kernel_backend", "reset_kernel_backend_discovery",
    "resolve_kernel_backend", "unregister_kernel_backend",
]  # fmt: skip
