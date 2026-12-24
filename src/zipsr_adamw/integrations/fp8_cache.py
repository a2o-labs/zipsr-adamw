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
"""Deprecated PEP 562 shim; import from `zipsr_adamw.runtime.fp8_cache` (removed in v0.3.0)."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..runtime.fp8_cache import FP8EpilogueHandle as FP8EpilogueHandle
    from ..runtime.fp8_cache import FP8EpilogueTarget as FP8EpilogueTarget
    from ..runtime.fp8_cache import attach_te_fp8_epilogue as attach_te_fp8_epilogue
    from ..runtime.fp8_cache import attach_torchao_fp8_epilogue as attach_torchao_fp8_epilogue
    from ..runtime.fp8_cache import invalidate_te_fp8_targets as invalidate_te_fp8_targets
    from ..runtime.fp8_cache import (
        make_precomputed_fp8_weight_cls as make_precomputed_fp8_weight_cls,
    )

_TARGET = "zipsr_adamw.runtime.fp8_cache"
_DEPRECATED = frozenset(
    {
        "FP8EpilogueHandle",
        "FP8EpilogueTarget",
        "attach_te_fp8_epilogue",
        "attach_torchao_fp8_epilogue",
        "invalidate_te_fp8_targets",
        "make_precomputed_fp8_weight_cls",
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
