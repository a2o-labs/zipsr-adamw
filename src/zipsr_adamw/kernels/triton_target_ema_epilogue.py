# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""PEP 562 compat shim -> `runtime.kernels.triton_target_ema_epilogue` (removed in v0.3.0)."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

_TARGET = "zipsr_adamw.runtime.kernels.triton_target_ema_epilogue"
_CACHE_KEYS: set[str] = set()
__all__: list[str] = []


def __getattr__(name: str) -> Any:
    mod = importlib.import_module(_TARGET)
    if not hasattr(mod, name):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(f"`{__name__}.{name}` is deprecated and will be removed in v0.3.0; import from `{_TARGET}` instead.", FutureWarning, stacklevel=2)  # fmt: skip
    _CACHE_KEYS.add(name)
    return globals().setdefault(name, getattr(mod, name))


def __dir__() -> list[str]:
    return sorted(k for k in globals() if k not in _CACHE_KEYS)
