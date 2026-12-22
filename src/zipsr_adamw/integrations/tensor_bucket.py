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
"""Backward-compatible re-export shim; canonical module is `zipsr_adamw.runtime.tensor_bucket`."""

from __future__ import annotations

from typing import Any

from ..runtime import tensor_bucket as _canonical
from ..runtime.tensor_bucket import (
    FlattenedTensorMetadata,
    ZipSRFlattenedTensorBucket,
    _ipc_shareable_allocations,
    pack_flattened_bucket_payloads,
    resolve_sglang_bucket_primitives,
)


def __getattr__(name: str) -> Any:
    return getattr(_canonical, name)


__all__ = [
    "FlattenedTensorMetadata",
    "ZipSRFlattenedTensorBucket",
    "_ipc_shareable_allocations",
    "pack_flattened_bucket_payloads",
    "resolve_sglang_bucket_primitives",
]
