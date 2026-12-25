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
"""Zero-fork FP8 / MXFP8 epilogue cache registration for `torchao` and `TransformerEngine`.

Strictly zero top-level imports of `torchao` or `transformer_engine`; optional
frameworks are imported lazily only inside helper functions when active.

Notes (`v0.2.1`):
  - `mxfp8_ue8m0_*` emits round-up `RCEIL` UE8M0 exponents (`ceil(log2(amax / 448)) + 127`).
    `torchao 0.10.0` `to_mx` defaults to `ScaleCalculationMode.FLOOR`; pass
    `scale_calculation_mode=ScaleCalculationMode.RCEIL` when comparing bit-exact parity.
  - `attach_te_fp8_epilogue` supports exact per-step block-scaled `mxfp8_ue8m0_rowwise` /
    `mxfp8_ue8m0_dual` modes only (delayed-scale `fp8_rowwise` / `fp8_tensorwise` fail closed
    because skipping TE `is_first_microbatch` would freeze `fp8_meta["scaling_fwd"]` history).
  - Single-GPU non-FSDP `torchao` `Float8Linear` / `MXLinear` weights are plain tensors that
    upstream `torchao` cannot intercept via `_zipsr_cached_fp8`; `attach_torchao_fp8_epilogue`
    fails closed unless `allow_shadow_cache=True` is explicitly requested.
"""

from __future__ import annotations

import inspect
import re
import warnings
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .._dtensor import unwrap_local
from ..core.plugin import ParamStepStats, StepContext
from ..core.runtime_meta import (
    clear_cached_fp8,
    clear_step_provider,
    get_step_provider,
    set_cached_fp8,
    set_step_provider,
)
from .kernels.triton_fp8_epilogue import (
    FP8_E4M3FN_MAX,
    MXFP8_BLOCK_SIZE,
    SUPPORTED_FP8_EPILOGUE_MODES,
    validate_fp8_epilogue_shape,
)

_PRECOMPUTED_FP8_CLS_CACHE: dict[type[Any], type[Any]] = {}
_TE_SUPPORTED_MODES: tuple[str, ...] = ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual")
_WARNED_TE_REASONS: set[str] = set()
_TE_WEIGHT_INDEX_RE = re.compile(r"^weight(\d+)$")
_MXFP8_SMALL_DIM_THRESHOLD: int = 2048


def _maybe_warn_small_mxfp8_dim(
    mode: str, shapes: list[tuple[int, ...]], *, warn_small_dim: bool
) -> None:
    if not warn_small_dim or not mode.startswith("mxfp8"):
        return
    small = [sh for sh in shapes if len(sh) == 2 and min(sh) < _MXFP8_SMALL_DIM_THRESHOLD]
    if small:
        warnings.warn(
            f"MXFP8 epilogue ({mode!r}) attached to 2D weight(s) with min(shape) < "
            f"{_MXFP8_SMALL_DIM_THRESHOLD} (first={small[0]}); standalone quantization overhead "
            f"often exceeds Tensor Core speedup below D=2048 (pass warn_small_dim=False to silence).",
            UserWarning,
            stacklevel=3,
        )


def _warn_te_once(reason: str, msg: str) -> None:
    if reason not in _WARNED_TE_REASONS:
        _WARNED_TE_REASONS.add(reason)
        warnings.warn(msg, UserWarning, stacklevel=3)


def _weak_or_ref(obj: Any) -> Any:
    try:
        return weakref.ref(obj)
    except TypeError:
        return obj


def _as_fp8_view(t: Any, fp8_dt: torch.dtype) -> torch.Tensor | None:
    if not isinstance(t, torch.Tensor) or not t.is_contiguous():
        return None
    if t.dtype == fp8_dt:
        return t
    if t.dtype == torch.uint8:
        return t.view(fp8_dt)
    return None


def _require_fp8_dtype() -> torch.dtype:
    dt = getattr(torch, "float8_e4m3fn", None)
    if dt is None:
        raise RuntimeError("This PyTorch build does not expose torch.float8_e4m3fn.")
    return dt


@dataclass
class FP8EpilogueTarget:
    """Registered output buffers and freshness tag for single-pass FP8/MXFP8 epilogue."""

    param: torch.Tensor
    mode: str
    scale_is_inv: bool = False
    fresh_step: int = -1
    row_data: torch.Tensor | None = None
    row_scale: torch.Tensor | None = None
    col_data: torch.Tensor | None = None
    col_scale: torch.Tensor | None = None
    amax_buf: torch.Tensor | None = None
    delayed_scale_update: bool = False
    default_scale: float = 1.0
    te_workspace_key: str = "weight"
    te_param_attr: str = "weight"
    col_transposed: bool = True
    swizzle_32_4_4: bool = False
    _on_fresh: list[Callable[[FP8EpilogueTarget, int], None]] = field(
        default_factory=list, repr=False
    )
    _te_unswizzle_ws: Any = field(default=None, repr=False)
    _ao_base_cls: type[Any] | None = field(default=None, repr=False)
    _ao_sub_cls: type[Any] | None = field(default=None, repr=False)
    _ao_orig_cls: type[Any] | None = field(default=None, repr=False)
    _ao_bound_loc: Any = field(default=None, repr=False)
    _ao_optimizer: Any = field(default=None, repr=False)

    def detach_ao_binding(self) -> None:
        """Restore and release any currently bound dynamic-FP8 tensor subclass (`RT021-01`)."""
        wl = self._ao_bound_loc
        orig = self._ao_orig_cls
        self._ao_bound_loc = None
        self._ao_orig_cls = None
        self._te_unswizzle_ws = None
        self._on_fresh.clear()
        if wl is not None:
            if hasattr(wl, "invalidate_zipsr_cache"):
                wl.invalidate_zipsr_cache()
            wl._precomputed_fp8_data = None
            wl._precomputed_scale = None
            clear_step_provider(wl)
            if orig is not None:
                wl.__class__ = orig

    def invalidate(self) -> None:
        """Mark cached FP8/MXFP8 buffers stale and scrub non-finite delayed scales (`RT021-04`)."""
        self.fresh_step = -1
        if self.delayed_scale_update:
            def_sc = float(self.default_scale)
            if self.row_scale is not None and self.row_scale.is_floating_point():
                rs = self.row_scale
                rs.copy_(torch.where(torch.isfinite(rs), rs, torch.full_like(rs, def_sc)))
            if self.amax_buf is not None and self.amax_buf.is_floating_point():
                ab = self.amax_buf
                ab.copy_(torch.where(torch.isfinite(ab), ab, torch.full_like(ab, def_sc)))

    def is_fresh(self, step: int) -> bool:
        """Return True iff buffers were emitted at `step` (`>= 0`)."""
        s = int(step)
        return s >= 0 and self.fresh_step == s

    def mark_fresh(self, step: int) -> None:
        """Bump freshness tag to `step` and notify attached wrapper callbacks."""
        self.fresh_step = int(step)
        for cb in self._on_fresh:
            cb(self, self.fresh_step)

    def update_delayed_scale_from_amax(self) -> None:
        """Update delayed-scale buffer from finite positive `amax_buf` entries (`RT021-04`)."""
        if not self.delayed_scale_update or self.amax_buf is None or self.row_scale is None:
            return
        amax_f = self.amax_buf.to(dtype=torch.float32)
        valid = torch.isfinite(amax_f) & (amax_f > 0.0)
        safe_amax = torch.clamp(torch.where(valid, amax_f, torch.ones_like(amax_f)), min=1e-12)
        computed_scale = (
            (safe_amax / FP8_E4M3FN_MAX) if self.scale_is_inv else (FP8_E4M3FN_MAX / safe_amax)
        )
        cur_scale = self.row_scale.to(dtype=torch.float32)
        fallback = torch.where(
            torch.isfinite(cur_scale) & (cur_scale > 0.0),
            cur_scale,
            torch.full_like(cur_scale, float(self.default_scale)),
        )
        self.row_scale.copy_(
            torch.where(valid, computed_scale, fallback).to(dtype=self.row_scale.dtype)
        )

    name: str = "fp8_epilogue_target"

    def on_attach(self, optimizer: Any) -> None:
        reg = _bind_optimizer_fp8_registry(optimizer)
        reg[id(self.param)] = self
        self._ao_optimizer = optimizer

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "scale_is_inv": self.scale_is_inv,
            "fresh_step": self.fresh_step,
            "delayed_scale_update": self.delayed_scale_update,
            "default_scale": self.default_scale,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "mode" in state:
            self.mode = str(state["mode"])
        if "scale_is_inv" in state:
            self.scale_is_inv = bool(state["scale_is_inv"])
        if "fresh_step" in state:
            self.fresh_step = int(state["fresh_step"])
        if "delayed_scale_update" in state:
            self.delayed_scale_update = bool(state["delayed_scale_update"])
        if "default_scale" in state:
            self.default_scale = float(state["default_scale"])

    def on_detach(self, optimizer: Any) -> None:
        reg = getattr(optimizer, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict) and reg.get(id(self.param)) is self:
            reg.pop(id(self.param), None)
        self.detach_ao_binding()
        self.invalidate()


class FP8EpilogueHandle:
    """Lifecycle handle returned by `attach_torchao_fp8_epilogue` / `attach_te_fp8_epilogue`."""

    def __init__(
        self,
        optimizer: Any,
        targets: list[FP8EpilogueTarget],
        hook_handles: list[Any],
        *,
        on_detach: list[Callable[[], None]] | None = None,
    ) -> None:
        self._optimizer = optimizer
        self.targets: list[FP8EpilogueTarget] = list(targets)
        self._hook_handles: list[Any] = list(hook_handles)
        self._on_detach: list[Callable[[], None]] = list(on_detach or ())
        self._detached: bool = False

    def invalidate_all(self) -> None:
        for t in self.targets:
            t.invalidate()

    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        reg = getattr(self._optimizer, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict):
            for t in self.targets:
                if reg.get(id(t.param)) is t:
                    reg.pop(id(t.param), None)
        for t in self.targets:
            t.detach_ao_binding()
        for fn in self._on_detach:
            fn()
        self.invalidate_all()


def _current_param_step(optimizer: Any, param: torch.Tensor) -> int:
    """Return per-parameter step (`RT030-15`/`RT021-04`) without forcing GPU `.item()` sync."""
    host_map = getattr(optimizer, "_param_step_host", None)
    if isinstance(host_map, dict) and id(param) in host_map:
        return int(host_map[id(param)])
    st_map = getattr(optimizer, "state", None)
    st = st_map.get(param) if isinstance(st_map, dict) else None
    if isinstance(st, dict) and "step" in st:
        sv = st["step"]
        if isinstance(sv, torch.Tensor):
            if sv.device.type == "cpu":
                return int(sv.item())
            return int(getattr(optimizer, "_global_step", 0))
        return int(sv)
    return int(getattr(optimizer, "_global_step", 0))


def _sync_ao_target(t: FP8EpilogueTarget, step: int) -> None:
    """Sync precomputed FP8 cache onto the currently bound dynamic-FP8 tensor subclass."""
    wl = t._ao_bound_loc
    if wl is not None and t.row_data is not None and t.row_scale is not None:
        wl.set_zipsr_precomputed(t.row_data, t.row_scale, step)


def _bind_ao_loc_to_target(
    w_loc: Any,
    target: FP8EpilogueTarget,
    optimizer: Any,
    ao_base_cls: type[Any],
    ao_sub_cls: type[Any],
) -> None:
    """Swap `w_loc.__class__` to `ao_sub_cls` and bind sync callback without capturing old tensors."""
    orig_cls = w_loc.__class__
    if not isinstance(w_loc, ao_sub_cls):
        w_loc.__class__ = ao_sub_cls
    target._ao_base_cls = ao_base_cls
    target._ao_sub_cls = ao_sub_cls
    target._ao_orig_cls = (
        orig_cls if orig_cls is not ao_sub_cls else target._ao_orig_cls or ao_base_cls
    )
    target._ao_bound_loc = w_loc
    target._ao_optimizer = optimizer
    w_loc.attach_zipsr_cache(
        data=target.row_data,
        scale=target.row_scale,
        get_step=lambda opt=optimizer, t=target: _current_param_step(opt, t.param),
        step_tag=-1,
    )
    if _sync_ao_target not in target._on_fresh:
        target._on_fresh.append(_sync_ao_target)


def _rebind_target_if_assigned(
    module: nn.Module,
    target: FP8EpilogueTarget,
    reg: dict[int, FP8EpilogueTarget],
    *,
    invalidate_on_change: bool = True,
    param_attr: str | None = None,
) -> bool:
    """Re-bind `reg[id(param)]` & dynamic-FP8 subclass after `load_state_dict(..., assign=True)` (`RT021-01`)."""
    w_now = getattr(module, param_attr or target.te_param_attr, None)
    if isinstance(w_now, torch.Tensor) and w_now is not target.param:
        old_id = id(target.param)
        if reg.get(old_id) is target:
            reg.pop(old_id, None)
        ao_base_cls = target._ao_base_cls
        ao_sub_cls = target._ao_sub_cls
        ao_opt = target._ao_optimizer
        had_ao = target._ao_bound_loc is not None
        if had_ao:
            target.detach_ao_binding()
        target.param = w_now
        reg[id(w_now)] = target
        new_loc = unwrap_local(w_now)
        need_realloc = (
            target.row_data is None
            or target.row_scale is None
            or tuple(int(d) for d in target.row_data.shape) != tuple(int(d) for d in new_loc.shape)
            or target.row_data.device != new_loc.device
        )
        if (
            had_ao
            and ao_base_cls is not None
            and ao_sub_cls is not None
            and isinstance(new_loc, ao_base_cls)
        ):
            if need_realloc:
                r_d, r_s, c_d, c_s, amax, delayed = _allocate_epilogue_buffers(
                    new_loc, target.mode, scale_is_inv=target.scale_is_inv
                )
                target.row_data = r_d
                target.row_scale = r_s
                target.col_data = c_d
                target.col_scale = c_s
                target.amax_buf = amax
                target.delayed_scale_update = delayed
            _bind_ao_loc_to_target(new_loc, target, ao_opt, ao_base_cls, ao_sub_cls)
        if invalidate_on_change:
            target.invalidate()
        return True
    return False


def _ao_attach_zipsr_cache(
    self: Any,
    *,
    data: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    get_step: Callable[[], int] | None = None,
    step_tag: int = -1,
) -> None:
    self._precomputed_fp8_data = data
    self._precomputed_scale = scale
    self._fp8_step_tag = int(step_tag)
    set_step_provider(self, get_step)


def _ao_set_zipsr_precomputed(
    self: Any,
    data: torch.Tensor,
    scale: torch.Tensor,
    step_tag: int,
) -> None:
    self._precomputed_fp8_data = data
    self._precomputed_scale = scale
    self._fp8_step_tag = int(step_tag)


def _ao_invalidate_zipsr_cache(self: Any) -> None:
    self._fp8_step_tag = -1


def _rebuild_precomputed_fp8_weight(
    base_cls: type[Any],
    raw_tensor: torch.Tensor,
    state: dict[str, Any] | None = None,
) -> Any:
    """Module-level pickle factory rebuilding `_ZipSRPrecomputed_*` in fresh worker processes (`RT021-01`)."""
    sub_cls = make_precomputed_fp8_weight_cls(base_cls)
    obj = torch.Tensor._make_subclass(
        sub_cls, raw_tensor, require_grad=bool(raw_tensor.requires_grad)
    )
    if state:
        obj.__dict__.update(state)
    obj._precomputed_fp8_data = None
    obj._precomputed_scale = None
    obj._fp8_step_tag = -1
    clear_step_provider(obj)
    return obj


def make_precomputed_fp8_weight_cls(base_cls: type[Any]) -> type[Any]:
    """Build cached, cross-process-picklable `ZipSRPrecomputedFloat8Weight(base_cls)`.

    Inspects `base_cls.fsdp_pre_all_gather` signature to match both PyTorch 2.6+ 5-arg FSDP2
    `(self, mesh, orig_size, contiguous_orig_stride, module, mp_policy)` and legacy 1-arg
    `(self, mesh)` bases (`RT021-01`).
    """
    cached = _PRECOMPUTED_FP8_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached

    base_fn = getattr(base_cls, "fsdp_pre_all_gather", None)
    if base_fn is not None:
        sig = inspect.signature(base_fn)
        sig_params = list(sig.parameters.values())
        is_5arg = len(sig_params) >= 6 or (len(sig_params) == 5 and sig_params[0].name != "self")
    else:
        is_5arg = False

    def _build_ao_hit_metadata(pre_scale: torch.Tensor) -> Any | None:
        try:
            from torchao.float8.fsdp_utils import (
                Float8AllGatherMetadata,
            )
        except Exception:
            return (pre_scale,)
        try:
            return (Float8AllGatherMetadata(pre_scale),)
        except TypeError:
            return None

    if is_5arg:

        def _fsdp_pre_all_gather(
            self: Any,
            mesh: Any,
            orig_size: Any,
            contiguous_orig_stride: Any,
            module: Any,
            mp_policy: Any,
        ) -> Any:
            pre_data = getattr(self, "_precomputed_fp8_data", None)
            pre_scale = getattr(self, "_precomputed_scale", None)
            get_step = get_step_provider(self)
            tag = getattr(self, "_fp8_step_tag", -1)
            cur_step = int(get_step()) if get_step is not None else None
            mesh_sz = int(mesh.size()) if hasattr(mesh, "size") else 1
            even_dim0 = (
                pre_data is not None
                and orig_size is not None
                and len(orig_size) >= 1
                and int(pre_data.shape[0]) * mesh_sz == int(orig_size[0])
            )
            if (
                pre_data is not None
                and pre_scale is not None
                and cur_step is not None
                and tag == cur_step
                and even_dim0
            ):
                meta = _build_ao_hit_metadata(pre_scale)
                if meta is not None:
                    return (pre_data,), meta
            return base_cls.fsdp_pre_all_gather(
                self, mesh, orig_size, contiguous_orig_stride, module, mp_policy
            )
    else:

        def _fsdp_pre_all_gather(self: Any, mesh: Any) -> Any:  # type: ignore[misc]
            pre_data = getattr(self, "_precomputed_fp8_data", None)
            pre_scale = getattr(self, "_precomputed_scale", None)
            get_step = get_step_provider(self)
            tag = getattr(self, "_fp8_step_tag", -1)
            cur_step = int(get_step()) if get_step is not None else None
            if (
                pre_data is not None
                and pre_scale is not None
                and cur_step is not None
                and tag == cur_step
            ):
                return (pre_data,), (pre_scale,)
            return base_cls.fsdp_pre_all_gather(self, mesh)

    def _reduce_ex(self: Any, _proto: int) -> Any:
        raw = torch.Tensor._make_subclass(
            torch.Tensor, self.detach(), require_grad=bool(self.requires_grad)
        )
        state = {
            k: v
            for k, v in getattr(self, "__dict__", {}).items()
            if k
            not in (
                "_precomputed_fp8_data",
                "_precomputed_scale",
                "_fp8_step_tag",
                "_zipsr_" + "get_step",
            )
        }
        return (_rebuild_precomputed_fp8_weight, (base_cls, raw, state))

    cls_name = f"_ZipSRPrecomputed_{base_cls.__name__}"
    sub_cls = type(
        cls_name,
        (base_cls,),
        {
            "__module__": __name__,
            "__qualname__": cls_name,
            "__doc__": "Skips `hp_tensor_and_scale_to_float8` when ZipSR epilogue cache is fresh.",
            "__reduce_ex__": _reduce_ex,
            "attach_zipsr_cache": _ao_attach_zipsr_cache,
            "set_zipsr_precomputed": _ao_set_zipsr_precomputed,
            "invalidate_zipsr_cache": _ao_invalidate_zipsr_cache,
            "fsdp_pre_all_gather": _fsdp_pre_all_gather,
        },
    )
    globals()[cls_name] = sub_cls
    _PRECOMPUTED_FP8_CLS_CACHE[base_cls] = sub_cls
    return sub_cls


def _allocate_epilogue_buffers(
    p_local: torch.Tensor,
    mode: str,
    *,
    scale_is_inv: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
]:
    fp8_dt = _require_fp8_dtype()
    dev = p_local.device
    shape = tuple(int(d) for d in p_local.shape)
    validate_fp8_epilogue_shape(mode, shape)
    if mode == "mxfp8_ue8m0_rowwise":
        r, c = shape
        r_data = torch.empty((r, c), dtype=fp8_dt, device=dev)
        r_scale = torch.full((r, c // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev)
        return r_data, r_scale, None, None, None, False
    if mode == "mxfp8_ue8m0_dual":
        r, c = shape
        r_data = torch.empty((r, c), dtype=fp8_dt, device=dev)
        r_scale = torch.full((r, c // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev)
        c_data = torch.empty((c, r), dtype=fp8_dt, device=dev)
        c_scale = torch.full((c, r // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev)
        return r_data, r_scale, c_data, c_scale, None, False
    if mode == "fp8_rowwise":
        r, c = shape
        r_data = torch.empty((r, c), dtype=fp8_dt, device=dev)
        r_scale = torch.ones((r,), dtype=torch.float32, device=dev)
        amax = torch.zeros((r,), dtype=torch.float32, device=dev)
        return r_data, r_scale, None, None, amax, True
    if mode == "fp8_tensorwise":
        r_data = torch.empty(shape, dtype=fp8_dt, device=dev)
        r_scale = torch.ones((1,), dtype=torch.float32, device=dev)
        amax = torch.zeros((1,), dtype=torch.float32, device=dev)
        return r_data, r_scale, None, None, amax, True
    raise ValueError(f"Unsupported mode={mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}")


def _default_torchao_predicate(module: nn.Module) -> bool:
    """Match only real `torchao` FP8/MX linear layers — never plain `nn.Linear` (`lm_head`)."""
    cls_name = module.__class__.__name__
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    w_loc = unwrap_local(w)
    if w_loc.ndim != 2 or w_loc.dtype != torch.bfloat16:
        return False
    if "Float8Linear" in cls_name or "MXLinear" in cls_name:
        return True
    return type(w_loc).__name__ == "WeightWithDynamicFloat8CastTensor"


def _iter_te_weight_specs(mod: nn.Module) -> list[tuple[str, str]]:
    """Return `(param_attr, ws_key)` specs for supported TE modules; empty when `is_fsdp2=True`."""
    if getattr(mod, "is_fsdp2", False):
        return []
    cls_name = mod.__class__.__name__
    raw_names = dict.fromkeys((*getattr(mod, "_parameters", {}).keys(), *vars(mod).keys()))
    indexed: list[tuple[int, str]] = []
    for name in raw_names:
        m = _TE_WEIGHT_INDEX_RE.match(name)
        if m is not None and isinstance(getattr(mod, name, None), torch.Tensor):
            indexed.append((int(m.group(1)), name))
    indexed.sort()
    if cls_name == "LayerNormMLP":
        return [
            (k, k)
            for k in ("fc1_weight", "fc2_weight")
            if isinstance(getattr(mod, k, None), torch.Tensor)
        ]
    if cls_name == "GroupedLinear":
        if indexed:
            return [(name, name) for _idx, name in indexed]
        if isinstance(getattr(mod, "weight", None), torch.Tensor):
            return [("weight", "weight")]
        return []
    ws_map = getattr(mod, "_fp8_workspaces", None)
    ws_dict = ws_map if isinstance(ws_map, dict) else None
    has_ws = bool(ws_dict)
    if isinstance(getattr(mod, "weight", None), torch.Tensor) and (
        not has_ws or (ws_dict is not None and "weight" in ws_dict)
    ):
        return [("weight", "weight")]
    cands = [
        k for k in ("fc1_weight", "fc2_weight") if isinstance(getattr(mod, k, None), torch.Tensor)
    ] + [name for _idx, name in indexed]
    return [(k, k) for k in cands if (not has_ws or (ws_dict is not None and k in ws_dict))]


def _default_te_predicate(module: nn.Module) -> bool:
    if getattr(module, "is_fsdp2", False):
        return False
    if not _iter_te_weight_specs(module):
        return False
    if hasattr(module, "_fp8_workspaces"):
        return True
    cls_name = module.__class__.__name__
    return cls_name in ("Linear", "GroupedLinear", "LayerNormLinear", "LayerNormMLP")


def _bind_optimizer_fp8_registry(optimizer: Any) -> dict[int, FP8EpilogueTarget]:
    if not hasattr(optimizer, "_global_step"):
        optimizer._global_step = 0
    reg = getattr(optimizer, "_fp8_epilogue_targets", None)
    if reg is None or not isinstance(reg, dict):
        reg = {}
        optimizer._fp8_epilogue_targets = reg
    return reg


def attach_torchao_fp8_epilogue(
    model: nn.Module,
    optimizer: Any,
    *,
    mode: str = "mxfp8_ue8m0_rowwise",
    scale_is_inv: bool = False,
    module_predicate: Callable[[nn.Module], bool] | None = None,
    allow_shadow_cache: bool = False,
    warn_small_dim: bool = True,
) -> FP8EpilogueHandle:
    """Attach zero-fork `torchao` FP8/MXFP8 epilogue cache targets to matching linear layers.

    On plain non-FSDP `Float8Linear` / `MXLinear` weights (not `WeightWithDynamicFloat8CastTensor`),
    upstream `torchao` cannot consume `_zipsr_cached_fp8`; fails closed with `ValueError` unless
    `allow_shadow_cache=True` is explicitly set (Live SM120 fix + `RT030-16`).
    """
    from ..core.config import validate_config_matrix

    validate_config_matrix(
        m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), fp8_epilogue=True
    )
    if mode not in SUPPORTED_FP8_EPILOGUE_MODES:
        raise ValueError(
            f"Unsupported fp8 epilogue mode {mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}"
        )
    pred = module_predicate if module_predicate is not None else _default_torchao_predicate
    ao_base_cls: type[Any] | None = None
    try:
        from torchao.float8.fsdp_utils import (
            WeightWithDynamicFloat8CastTensor,
        )

        ao_base_cls = WeightWithDynamicFloat8CastTensor
    except Exception:
        ao_base_cls = None
    ao_sub_cls = make_precomputed_fp8_weight_cls(ao_base_cls) if ao_base_cls is not None else None

    # Validate all matched modules BEFORE mutating optimizer._fp8_epilogue_targets.
    matched: list[tuple[nn.Module, torch.Tensor, torch.Tensor, bool]] = []
    for mod in model.modules():
        if not pred(mod):
            continue
        w = getattr(mod, "weight", None)
        if not isinstance(w, torch.Tensor):
            continue
        w_loc = unwrap_local(w)
        is_ao_dyn = ao_base_cls is not None and isinstance(w_loc, ao_base_cls)
        if is_ao_dyn and mode.startswith("mxfp8"):
            raise ValueError(
                f"WeightWithDynamicFloat8CastTensor produces Float8Tensor scales; "
                f"mode={mode!r} is incompatible (use 'fp8_tensorwise' or 'fp8_rowwise')."
            )
        if not is_ao_dyn and not allow_shadow_cache:
            raise ValueError(
                f"Module {mod.__class__.__name__} uses non-FSDP2 weight type {type(w_loc).__name__}, "
                "which upstream torchao does not bypass via _zipsr_cached_fp8 (would allocate dead FP8 "
                "buffers and de-fuse multi-tensor ZipSR kernels). Pass allow_shadow_cache=True to opt in "
                "for testing/debugging."
            )
        validate_fp8_epilogue_shape(mode, tuple(int(d) for d in w_loc.shape))
        matched.append((mod, w, w_loc, is_ao_dyn))

    _maybe_warn_small_mxfp8_dim(
        mode,
        [tuple(int(d) for d in w_loc.shape) for _, _, w_loc, _ in matched],
        warn_small_dim=warn_small_dim,
    )

    if any(not is_ao_dyn for _, _, _, is_ao_dyn in matched) and allow_shadow_cache:
        warnings.warn(
            "attach_torchao_fp8_epilogue(..., allow_shadow_cache=True) attached shadow FP8 buffers "
            "to non-WeightWithDynamicFloat8CastTensor layer(s); upstream torchao will still cast dynamically.",
            UserWarning,
            stacklevel=2,
        )

    reg = _bind_optimizer_fp8_registry(optimizer)
    targets: list[FP8EpilogueTarget] = []
    hook_handles: list[Any] = []
    on_detach: list[Callable[[], None]] = []

    for mod, w, w_loc, is_ao_dyn in matched:
        r_data, r_scale, c_data, c_scale, amax, delayed = _allocate_epilogue_buffers(
            w_loc, mode, scale_is_inv=scale_is_inv
        )
        tgt = FP8EpilogueTarget(
            param=w,
            mode=mode,
            scale_is_inv=bool(scale_is_inv),
            fresh_step=-1,
            row_data=r_data,
            row_scale=r_scale,
            col_data=c_data,
            col_scale=c_scale,
            amax_buf=amax,
            delayed_scale_update=delayed,
        )
        if is_ao_dyn and ao_base_cls is not None and ao_sub_cls is not None:
            _bind_ao_loc_to_target(w_loc, tgt, optimizer, ao_base_cls, ao_sub_cls)

        reg[id(w)] = tgt
        targets.append(tgt)

        def _pre_hook(
            m: nn.Module,
            _args: tuple[Any, ...],
            t: FP8EpilogueTarget = tgt,
            opt: Any = optimizer,
            registry: dict[int, FP8EpilogueTarget] = reg,
        ) -> None:
            _rebind_target_if_assigned(m, t, registry, invalidate_on_change=True)
            if t.is_fresh(_current_param_step(opt, t.param)):
                set_cached_fp8(m, (t.row_data, t.row_scale))
            else:
                clear_cached_fp8(m)

        def _load_post(
            m: nn.Module,
            _incompatible: Any,
            t: FP8EpilogueTarget = tgt,
            registry: dict[int, FP8EpilogueTarget] = reg,
        ) -> None:
            _rebind_target_if_assigned(m, t, registry, invalidate_on_change=True)
            t.invalidate()

        hook_handles.append(mod.register_forward_pre_hook(_pre_hook))
        hook_handles.append(mod.register_load_state_dict_post_hook(_load_post))

        def _clear_cached_fp8(m: nn.Module = mod) -> None:
            clear_cached_fp8(m)

        on_detach.append(_clear_cached_fp8)

    return FP8EpilogueHandle(optimizer, targets, hook_handles, on_detach=on_detach)


def _unbind_target(target: FP8EpilogueTarget) -> None:
    target.row_data = None
    target.row_scale = None
    target.col_data = None
    target.col_scale = None
    target.swizzle_32_4_4 = False
    target._te_unswizzle_ws = None
    target.invalidate()


def _swizzled_numel(rows: int, cols: int) -> int:
    return ((rows + 127) // 128) * ((cols + 3) // 4) * 512


def _unswizzle_te_workspace(t: FP8EpilogueTarget, _step: int) -> None:
    ws_ref = t._te_unswizzle_ws
    if ws_ref is None:
        return
    ws = ws_ref() if isinstance(ws_ref, weakref.ReferenceType) else ws_ref
    if ws is not None and bool(getattr(ws, "_with_gemm_swizzled_scales", False)):
        ws._with_gemm_swizzled_scales = False


def _bind_te_workspace(
    mod: nn.Module,
    target: FP8EpilogueTarget,
    *,
    unswizzle_te_scales: bool = False,
    swizzle_te_scales: bool = False,
    allow_pad_zero: bool = True,
) -> bool:
    if swizzle_te_scales and unswizzle_te_scales:
        raise ValueError("Cannot pass both swizzle_te_scales=True and unswizzle_te_scales=True.")
    if getattr(mod, "is_fsdp2", False):
        _unbind_target(target)
        _warn_te_once(
            "is_fsdp2",
            "TransformerEngine module has is_fsdp2=True; refusing to bind FP8 workspace (fail-closed).",
        )
        return False
    ws_map = getattr(mod, "_fp8_workspaces", None)
    if not isinstance(ws_map, dict):
        _unbind_target(target)
        return False
    ws = ws_map.get(target.te_workspace_key)
    if ws is None:
        _unbind_target(target)
        return False
    if getattr(getattr(ws, "_quantizer", None), "with_2d_quantization", False):
        _unbind_target(target)
        _warn_te_once(
            "with_2d_quantization",
            "TransformerEngine workspace uses with_2d_quantization=True; refusing to bind FP8 workspace.",
        )
        return False
    is_swizzled = bool(getattr(ws, "_with_gemm_swizzled_scales", False))
    use_swizzle = is_swizzled and swizzle_te_scales
    if is_swizzled and not unswizzle_te_scales and not swizzle_te_scales:
        _unbind_target(target)
        _warn_te_once(
            "gemm_swizzled_scales",
            "TransformerEngine workspace has _with_gemm_swizzled_scales=True; refusing to bind linear "
            "MXFP8 scales (pass unswizzle_te_scales=True or swizzle_te_scales=True).",
        )
        return False
    fp8_dt = _require_fp8_dtype()
    shape = tuple(int(d) for d in unwrap_local(target.param).shape)
    try:
        validate_fp8_epilogue_shape(target.mode, shape)
    except ValueError:
        _unbind_target(target)
        return False
    rows, cols = shape
    had_bound = target.row_data is not None
    old_swizzle = target.swizzle_32_4_4
    old_ptrs = (
        target.row_data.data_ptr() if target.row_data is not None else 0,
        target.row_scale.data_ptr() if target.row_scale is not None else 0,
        target.col_data.data_ptr() if target.col_data is not None else 0,
        target.col_scale.data_ptr() if target.col_scale is not None else 0,
    )
    if target.mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        r_d = _as_fp8_view(getattr(ws, "_rowwise_data", None), fp8_dt)
        r_s = getattr(ws, "_rowwise_scale_inv", None)
        row_blocks = cols // MXFP8_BLOCK_SIZE
        if (
            r_d is None
            or r_d.ndim != 2
            or tuple(int(d) for d in r_d.shape) != (rows, cols)
            or not isinstance(r_s, torch.Tensor)
            or r_s.dtype != torch.uint8
            or not r_s.is_contiguous()
        ):
            _unbind_target(target)
            return False
        if use_swizzle:
            exp_r_shape = (((rows + 127) // 128) * 128, ((row_blocks + 3) // 4) * 4)
            if r_s.ndim != 2 or tuple(int(d) for d in r_s.shape) != exp_r_shape:
                _unbind_target(target)
                return False
            r_s_view = r_s
        elif r_s.ndim != 2 or int(r_s.shape[0]) < rows or int(r_s.shape[1]) != row_blocks:
            _unbind_target(target)
            return False
        else:
            r_s_view = r_s[:rows, :]
        if target.mode == "mxfp8_ue8m0_rowwise":
            target.row_data = r_d
            target.row_scale = r_s_view
            target.col_data = None
            target.col_scale = None
        else:
            c_d = _as_fp8_view(getattr(ws, "_columnwise_data", None), fp8_dt)
            c_s = getattr(ws, "_columnwise_scale_inv", None)
            if (
                c_d is None
                or c_d.ndim != 2
                or not isinstance(c_s, torch.Tensor)
                or c_s.dtype != torch.uint8
                or not c_s.is_contiguous()
            ):
                _unbind_target(target)
                return False
            c_d_shape = tuple(int(d) for d in c_d.shape)
            col_blocks = rows // MXFP8_BLOCK_SIZE
            if use_swizzle:
                c_nrb, c_ncb = (cols + 127) // 128, (col_blocks + 3) // 4
                c_s_shape = tuple(int(d) for d in c_s.shape) if c_s.ndim == 2 else ()
                if c_d_shape == (rows, cols) and c_s_shape == (c_ncb * 4, c_nrb * 128):
                    target.col_transposed = False
                    target.col_data = c_d
                    target.col_scale = c_s
                elif c_d_shape == (cols, rows) and c_s_shape == (c_nrb * 128, c_ncb * 4):
                    target.col_transposed = True
                    target.col_data = c_d
                    target.col_scale = c_s
                else:
                    _unbind_target(target)
                    return False
            elif c_s.ndim != 2:
                _unbind_target(target)
                return False
            else:
                c_s_rows, c_s_cols = int(c_s.shape[0]), int(c_s.shape[1])
                if c_d_shape == (rows, cols) and c_s_rows >= col_blocks and c_s_cols == cols:
                    target.col_transposed = False
                    target.col_data = c_d
                    target.col_scale = c_s[:col_blocks, :]
                elif c_d_shape == (cols, rows) and (c_s_rows, c_s_cols) == (cols, col_blocks):
                    target.col_transposed = True
                    target.col_data = c_d
                    target.col_scale = c_s
                else:
                    _unbind_target(target)
                    return False
            target.row_data = r_d
            target.row_scale = r_s_view
    else:
        d = _as_fp8_view(getattr(ws, "_data", None), fp8_dt)
        s = getattr(ws, "_scale_inv", None)
        if d is None or not isinstance(s, torch.Tensor):
            _unbind_target(target)
            return False
        target.row_data = d
        target.row_scale = s
    new_ptrs = (
        target.row_data.data_ptr() if target.row_data is not None else 0,
        target.row_scale.data_ptr() if target.row_scale is not None else 0,
        target.col_data.data_ptr() if target.col_data is not None else 0,
        target.col_scale.data_ptr() if target.col_scale is not None else 0,
    )
    target.swizzle_32_4_4 = bool(use_swizzle and target.mode in _TE_SUPPORTED_MODES)
    if had_bound and (new_ptrs != old_ptrs or old_swizzle != target.swizzle_32_4_4):
        target.invalidate()
    if target.swizzle_32_4_4:
        row_blocks = cols // MXFP8_BLOCK_SIZE
        if (
            allow_pad_zero
            and (
                not had_bound
                or not old_swizzle
                or new_ptrs[1] != old_ptrs[1]
                or target.fresh_step < 0
            )
            and target.row_scale is not None
            and (rows % 128 != 0 or row_blocks % 4 != 0)
        ):
            target.row_scale.zero_()
        if target.mode == "mxfp8_ue8m0_dual" and target.col_scale is not None:
            col_blocks = rows // MXFP8_BLOCK_SIZE
            if (
                allow_pad_zero
                and (
                    not had_bound
                    or not old_swizzle
                    or new_ptrs[3] != old_ptrs[3]
                    or target.fresh_step < 0
                )
                and (cols % 128 != 0 or col_blocks % 4 != 0)
            ):
                target.col_scale.zero_()
        target._te_unswizzle_ws = None
        target._on_fresh[:] = [cb for cb in target._on_fresh if cb is not _unswizzle_te_workspace]
    elif unswizzle_te_scales:
        target._te_unswizzle_ws = _weak_or_ref(ws)
        if _unswizzle_te_workspace not in target._on_fresh:
            target._on_fresh.append(_unswizzle_te_workspace)
    else:
        target._te_unswizzle_ws = None
        target._on_fresh[:] = [cb for cb in target._on_fresh if cb is not _unswizzle_te_workspace]
    return True


def invalidate_te_fp8_targets(handle: FP8EpilogueHandle) -> None:
    """Reset TE epilogue cache tags (call after `reset_fp8_meta_tensors()` or checkpoint load)."""
    handle.invalidate_all()


def attach_te_fp8_epilogue(
    model: nn.Module,
    optimizer: Any,
    *,
    mode: str = "mxfp8_ue8m0_dual",
    scale_is_inv: bool = True,
    module_predicate: Callable[[nn.Module], bool] | None = None,
    unswizzle_te_scales: bool = False,
    swizzle_te_scales: bool = False,
    warn_small_dim: bool = True,
) -> FP8EpilogueHandle:
    """Attach warmup-aware zero-fork `TransformerEngine` MXFP8 workspace cache hooks.

    Restricted in `v0.2.1` to exact per-step block-scaled `mxfp8_ue8m0_*` modes (`RT030-03`).
    Delayed-scale `fp8_rowwise` / `fp8_tensorwise` fail closed with `ValueError` so TE's
    `fp8_meta["scaling_fwd"]` `amax_history` / `_scale_inv` are never silently frozen.
    """
    if swizzle_te_scales and unswizzle_te_scales:
        raise ValueError("Cannot pass both swizzle_te_scales=True and unswizzle_te_scales=True.")
    from ..core.config import validate_config_matrix

    validate_config_matrix(
        m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), fp8_epilogue=True
    )
    if mode not in _TE_SUPPORTED_MODES:
        raise ValueError(
            f"attach_te_fp8_epilogue supports exact block-scaled modes {_TE_SUPPORTED_MODES} only "
            f"(got mode={mode!r}; delayed-scale FP8 is rejected to avoid freezing TE amax_history/_scale_inv)."
        )
    pred = module_predicate if module_predicate is not None else _default_te_predicate

    # Validate all matched module weight specs BEFORE mutating optimizer._fp8_epilogue_targets.
    matched: list[tuple[nn.Module, list[tuple[str, str, torch.Tensor]]]] = []
    for mod in model.modules():
        if not pred(mod):
            continue
        specs = _iter_te_weight_specs(mod)
        if not specs:
            continue
        mod_entries: list[tuple[str, str, torch.Tensor]] = []
        for param_attr, ws_key in specs:
            w = getattr(mod, param_attr, None)
            if not isinstance(w, torch.Tensor):
                continue
            validate_fp8_epilogue_shape(mode, tuple(int(d) for d in unwrap_local(w).shape))
            mod_entries.append((param_attr, ws_key, w))
        if mod_entries:
            matched.append((mod, mod_entries))

    _maybe_warn_small_mxfp8_dim(
        mode,
        [
            tuple(int(d) for d in unwrap_local(w).shape)
            for _, entries in matched
            for _, _, w in entries
        ],
        warn_small_dim=warn_small_dim,
    )

    reg = _bind_optimizer_fp8_registry(optimizer)
    targets: list[FP8EpilogueTarget] = []
    hook_handles: list[Any] = []

    for mod, mod_entries in matched:
        mod_targets: list[FP8EpilogueTarget] = []
        for param_attr, ws_key, w in mod_entries:
            tgt = FP8EpilogueTarget(
                param=w,
                mode=mode,
                scale_is_inv=bool(scale_is_inv),
                fresh_step=-1,
                delayed_scale_update=False,
                te_workspace_key=ws_key,
                te_param_attr=param_attr,
            )
            _bind_te_workspace(
                mod,
                tgt,
                unswizzle_te_scales=unswizzle_te_scales,
                swizzle_te_scales=swizzle_te_scales,
            )
            reg[id(w)] = tgt
            targets.append(tgt)
            mod_targets.append(tgt)

        mod_targets_t = tuple(mod_targets)

        def _te_pre_hook(
            m: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            mod_ts: tuple[FP8EpilogueTarget, ...] = mod_targets_t,
            opt: Any = optimizer,
            registry: dict[int, FP8EpilogueTarget] = reg,
            unswizzle: bool = unswizzle_te_scales,
            swizzle: bool = swizzle_te_scales,
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            all_bound = True
            all_fresh = True
            for t in mod_ts:
                _rebind_target_if_assigned(
                    m, t, registry, invalidate_on_change=True, param_attr=t.te_param_attr
                )
                ok = _bind_te_workspace(
                    m,
                    t,
                    unswizzle_te_scales=unswizzle,
                    swizzle_te_scales=swizzle,
                    allow_pad_zero=(kwargs.get("is_first_microbatch") is not False),
                )
                if not ok:
                    all_bound = False
                    all_fresh = False
                    continue
                cur_step = _current_param_step(opt, t.param)
                if not (cur_step >= 1 and t.is_fresh(cur_step)):
                    all_fresh = False
            if getattr(m, "fuse_wgrad_accumulation", False):
                return args, kwargs
            if all_bound and all_fresh:
                new_kw = dict(kwargs)
                new_kw["is_first_microbatch"] = False
                return args, new_kw
            return args, kwargs

        def _te_post_hook(
            m: nn.Module,
            _args: tuple[Any, ...],
            _output: Any,
            mod_ts: tuple[FP8EpilogueTarget, ...] = mod_targets_t,
            registry: dict[int, FP8EpilogueTarget] = reg,
            unswizzle: bool = unswizzle_te_scales,
            swizzle: bool = swizzle_te_scales,
        ) -> None:
            for t in mod_ts:
                _rebind_target_if_assigned(
                    m, t, registry, invalidate_on_change=False, param_attr=t.te_param_attr
                )
                if t.row_data is None:
                    _bind_te_workspace(
                        m,
                        t,
                        unswizzle_te_scales=unswizzle,
                        swizzle_te_scales=swizzle,
                        allow_pad_zero=False,
                    )

        def _te_load_post(
            m: nn.Module,
            _incompatible: Any,
            mod_ts: tuple[FP8EpilogueTarget, ...] = mod_targets_t,
            registry: dict[int, FP8EpilogueTarget] = reg,
        ) -> None:
            for t in mod_ts:
                _rebind_target_if_assigned(
                    m, t, registry, invalidate_on_change=True, param_attr=t.te_param_attr
                )
                t.invalidate()

        hook_handles.append(mod.register_forward_pre_hook(_te_pre_hook, with_kwargs=True))
        hook_handles.append(mod.register_forward_hook(_te_post_hook))
        hook_handles.append(mod.register_load_state_dict_post_hook(_te_load_post))

    return FP8EpilogueHandle(optimizer, targets, hook_handles)


__all__ = [
    "FP8EpilogueHandle",
    "FP8EpilogueTarget",
    "attach_te_fp8_epilogue",
    "attach_torchao_fp8_epilogue",
    "invalidate_te_fp8_targets",
    "make_precomputed_fp8_weight_cls",
]
