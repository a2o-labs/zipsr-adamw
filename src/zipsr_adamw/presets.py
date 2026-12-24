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
"""Deprecated PEP 562 shim; import from `zipsr_adamw.runtime.presets` (removed in v0.3.0)."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .runtime.presets import PRESET_ALIASES as PRESET_ALIASES
    from .runtime.presets import PRESET_CONFIGS as PRESET_CONFIGS
    from .runtime.presets import build_zipsr_preset as build_zipsr_preset
    from .runtime.presets import resolve_domain_preset as resolve_domain_preset

_TARGET = "zipsr_adamw.runtime.presets"
_DEPRECATED = frozenset(
    {
        "PRESET_ALIASES",
        "PRESET_CONFIGS",
        "build_zipsr_preset",
        "resolve_domain_preset",
    }
)
__all__: list[str] = []


def __getattr__(name: str) -> Any:
    mod = importlib.import_module(_TARGET)
    if not hasattr(mod, name):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warnings.warn(
        f"`{__name__}.{name}` is deprecated and will be removed in v0.3.0; "
        f"import from `{_TARGET}` instead.",
        FutureWarning,
        stacklevel=2,
    )
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(k for k in globals() if k not in _DEPRECATED)
