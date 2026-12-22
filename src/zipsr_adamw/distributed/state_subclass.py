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
"""Backward-compatible re-export shim; canonical module is `zipsr_adamw.core.state_subclass`."""

from __future__ import annotations

from typing import Any

from ..core import state_subclass as _canonical
from ..core.state_subclass import (
    TORCHAO_BASE_AVAILABLE,
    ZipSRState4Bit,
    is_zipsr_state_4bit,
    wrap_local_state_for_dtensor,
)


def __getattr__(name: str) -> Any:
    return getattr(_canonical, name)


__all__ = [
    "TORCHAO_BASE_AVAILABLE",
    "ZipSRState4Bit",
    "is_zipsr_state_4bit",
    "wrap_local_state_for_dtensor",
]
