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
"""`ZipSRPlugin` extension protocol and zero-upward-coupling monitor/controller contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class StepContext:
    """Eager outer-step context passed to `ZipSRPlugin` hooks (never traced into Triton)."""

    step: int
    loss: float | None = None
    has_nonfinite: bool = False
    skip_step: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParamStepStats:
    """Optional lightweight per-parameter statistics emitted to `ZipSRPlugin.on_param_post_step`."""

    sub_ulp_hits: int = 0
    total_elems: int = 0
    cautious_active: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ZipSRPlugin(Protocol):
    """Composable optimizer extension protocol invoked at eager `step()` boundaries."""

    name: str

    def on_attach(self, optimizer: Any) -> None: ...

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None: ...

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None: ...

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    def on_detach(self, optimizer: Any) -> None: ...


@runtime_checkable
class StepControllerProtocol(Protocol):
    """Typed contract implemented by `ZipsrEmb32StepController` / `GradPipeline`."""

    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None: ...


@runtime_checkable
class MonitorHookProtocol(Protocol):
    """Callback bundle registered by `zipsr_adamw.monitor` so `core` never imports it."""

    def active_monitor_step(self, optimizer: Any) -> int | Any: ...

    def begin_opt_monitor(
        self,
        optimizer: Any,
        *,
        fallback_monitor: Any = None,
    ) -> None: ...

    def finish_opt_monitor(
        self,
        optimizer: Any,
        use_flush: bool = True,
        *,
        fallback_monitor: Any = None,
    ) -> None: ...

    def record_optimizer_step_stats(
        self,
        monitor: Any,
        *,
        step: int | Any,
        st: dict[str, Any] | None = None,
        lr_scale: Any = None,
        active_mask: Any = None,
    ) -> None: ...


_ACTIVE_MONITOR_PROVIDER: MonitorHookProtocol | None = None


def set_active_monitor_provider(provider: MonitorHookProtocol | None) -> None:
    """Register (or clear) the active monitor hook provider from `runtime`/`monitor`."""
    global _ACTIVE_MONITOR_PROVIDER
    _ACTIVE_MONITOR_PROVIDER = provider


def get_active_monitor_provider() -> MonitorHookProtocol | None:
    """Return the currently registered monitor hook provider (or `None`)."""
    return _ACTIVE_MONITOR_PROVIDER


def active_monitor_step(optimizer: Any) -> int | Any:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is None:
        return int(getattr(optimizer, "_monitor_step_idx", 0))
    return prov.active_monitor_step(optimizer)


def begin_opt_monitor(optimizer: Any, *, fallback_monitor: Any = None) -> None:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is not None:
        prov.begin_opt_monitor(optimizer, fallback_monitor=fallback_monitor)


def finish_opt_monitor(
    optimizer: Any,
    use_flush: bool = True,
    *,
    fallback_monitor: Any = None,
) -> None:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is not None:
        prov.finish_opt_monitor(optimizer, use_flush=use_flush, fallback_monitor=fallback_monitor)


def record_optimizer_step_stats(
    monitor: Any,
    *,
    step: int | Any,
    st: dict[str, Any] | None = None,
    lr_scale: Any = None,
    active_mask: Any = None,
) -> None:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is not None:
        prov.record_optimizer_step_stats(
            monitor,
            step=step,
            st=st,
            lr_scale=lr_scale,
            active_mask=active_mask,
        )


_EMB_ROWV_OPS: tuple[Callable[..., dict[str, Any]], Callable[..., str]] | None = None


def register_emb_rowv_ops(
    init_fn: Callable[..., dict[str, Any]],
    launch_fn: Callable[..., str],
) -> None:
    """Register `runtime.kernels.triton_emb_rowv` ops without `core -> runtime` imports."""
    global _EMB_ROWV_OPS
    _EMB_ROWV_OPS = (init_fn, launch_fn)


def get_emb_rowv_ops() -> tuple[Callable[..., dict[str, Any]], Callable[..., str]]:
    """Return registered `(init_emb_rowv_state, launch_emb_rowv_int8_m_step)` callables."""
    if _EMB_ROWV_OPS is None:
        raise RuntimeError(
            "row_v_int8_m embedding ops are not registered. Import "
            "`zipsr_adamw.runtime.kernels.triton_emb_rowv` or construct via "
            "`from zipsr_adamw import ZipSRAdamW` / `build_zipsr_adamw` / `build_zipsr_preset`."
        )
    return _EMB_ROWV_OPS


_FP8_EPILOGUE_LAUNCHER: Callable[..., str] | None = None
_TARGET_EMA_LAUNCHER: Callable[..., tuple[str, Any]] | None = None
_DELTA_EPILOGUE_LAUNCHER: Callable[..., Any] | None = None


def register_fp8_epilogue_launcher(fn: Callable[..., str]) -> None:
    """Register `runtime.kernels.triton_fp8_epilogue` launcher without `core -> runtime` imports."""
    global _FP8_EPILOGUE_LAUNCHER
    _FP8_EPILOGUE_LAUNCHER = fn


def get_fp8_epilogue_launcher() -> Callable[..., str]:
    """Return registered `launch_zipsr_fp8_epilogue_step` wrapper."""
    if _FP8_EPILOGUE_LAUNCHER is None:
        raise RuntimeError(
            "FP8/MXFP8 epilogue launcher is not registered. Import "
            "`zipsr_adamw.runtime.kernels.triton_fp8_epilogue` or attach via "
            "`zipsr_adamw.runtime.fp8_cache`."
        )
    return _FP8_EPILOGUE_LAUNCHER


def register_target_ema_launcher(fn: Callable[..., tuple[str, Any]]) -> None:
    """Register `runtime.kernels.triton_target_ema_epilogue` launcher without `core -> runtime` imports."""
    global _TARGET_EMA_LAUNCHER
    _TARGET_EMA_LAUNCHER = fn


def get_target_ema_launcher() -> Callable[..., tuple[str, Any]]:
    """Return registered `launch_zipsr_target_ema_step` wrapper."""
    if _TARGET_EMA_LAUNCHER is None:
        raise RuntimeError(
            "Target-EMA epilogue launcher is not registered. Import "
            "`zipsr_adamw.runtime.kernels.triton_target_ema_epilogue` or attach via "
            "`zipsr_adamw.runtime.target_ema`."
        )
    return _TARGET_EMA_LAUNCHER


def register_delta_epilogue_launcher(fn: Callable[..., Any]) -> None:
    """Register `runtime.kernels.triton_delta_epilogue` launcher without `core -> runtime` imports."""
    global _DELTA_EPILOGUE_LAUNCHER
    _DELTA_EPILOGUE_LAUNCHER = fn


def get_delta_epilogue_launcher() -> Callable[..., Any]:
    """Return registered `launch_zipsr_delta_epilogue_step` wrapper."""
    if _DELTA_EPILOGUE_LAUNCHER is None:
        raise RuntimeError(
            "Delta epilogue launcher is not registered. Import "
            "`zipsr_adamw.runtime.kernels.triton_delta_epilogue` or `zipsr_adamw.runtime.delta_sync`."
        )
    return _DELTA_EPILOGUE_LAUNCHER


__all__ = [
    "MonitorHookProtocol",
    "ParamStepStats",
    "StepContext",
    "StepControllerProtocol",
    "ZipSRPlugin",
    "active_monitor_step",
    "begin_opt_monitor",
    "finish_opt_monitor",
    "get_active_monitor_provider",
    "get_delta_epilogue_launcher",
    "get_emb_rowv_ops",
    "get_fp8_epilogue_launcher",
    "get_target_ema_launcher",
    "record_optimizer_step_stats",
    "register_delta_epilogue_launcher",
    "register_emb_rowv_ops",
    "register_fp8_epilogue_launcher",
    "register_target_ema_launcher",
    "set_active_monitor_provider",
]
