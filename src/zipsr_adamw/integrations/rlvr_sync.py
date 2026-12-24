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
"""Deprecated PEP 562 shim; import from `zipsr_adamw.runtime.rlvr_sync` (removed in v0.3.0)."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..runtime.rlvr_sync import FlattenedTensorMetadata as FlattenedTensorMetadata
    from ..runtime.rlvr_sync import ZipSRFlattenedTensorBucket as ZipSRFlattenedTensorBucket
    from ..runtime.rlvr_sync import ZipSRWeightSync as ZipSRWeightSync
    from ..runtime.rlvr_sync import default_moe_weight_mapper as default_moe_weight_mapper
    from ..runtime.rlvr_sync import sr_cast_fp32_to_bf16 as sr_cast_fp32_to_bf16

_TARGET = "zipsr_adamw.runtime.rlvr_sync"
_DEPRECATED = frozenset(
    {
        "FlattenedTensorMetadata",
        "ZipSRFlattenedTensorBucket",
        "ZipSRWeightSync",
        "default_moe_weight_mapper",
        "sr_cast_fp32_to_bf16",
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
