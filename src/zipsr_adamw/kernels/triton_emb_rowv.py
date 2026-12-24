# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""PEP 562 compat shim for `row_v_int8_m` (runtime ops removed in v0.3.0)."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

from ..core.grouping_policy import (  # noqa: F401
    EMB_ROWV_BLOCK_C,
    EMB_STATE_MODE_ALIASES,
    RLVR_PRESET_DEFAULTS,
    SUPPORTED_EMB_STATE_MODES,
    SUPPORTED_PRESETS,
    normalize_emb_state_mode,
    resolve_preset,
)

if TYPE_CHECKING:
    _emb_row_v_fp32_m_int8_kernel: Any
    init_emb_rowv_state: Any
    launch_emb_rowv_int8_m_step: Any
    step_emb_rowv_int8_m_eager: Any

_RT_MOD = "zipsr_adamw.runtime.kernels.triton_emb_rowv"
_RT_EXPORTS = frozenset({"_emb_row_v_fp32_m_int8_kernel", "init_emb_rowv_state", "launch_emb_rowv_int8_m_step", "step_emb_rowv_int8_m_eager"})  # fmt: skip
__all__ = ["EMB_ROWV_BLOCK_C", "EMB_STATE_MODE_ALIASES", "RLVR_PRESET_DEFAULTS", "SUPPORTED_EMB_STATE_MODES", "SUPPORTED_PRESETS", "normalize_emb_state_mode", "resolve_preset"]  # fmt: skip


def __getattr__(name: str) -> Any:
    if name not in _RT_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(f"`{__name__}.{name}` is deprecated and will be removed in v0.3.0; import from `{_RT_MOD}` instead.", FutureWarning, stacklevel=2)  # fmt: skip
    return getattr(importlib.import_module(_RT_MOD), name)


def __dir__() -> list[str]:
    return sorted(k for k in globals() if k not in _RT_EXPORTS)
