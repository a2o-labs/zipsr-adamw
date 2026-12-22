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
"""Lazy PEP 562 compatibility shim; canonical module is `integrations/muon/triton_muon_int8.py`."""

from __future__ import annotations

import importlib
from typing import Any

_TARGET_MODULE = "zipsr_adamw.integrations.muon.triton_muon_int8"

_EXPORT_NAMES = (
    "MUON_INT8_BLOCK_SIZE",
    "_muon_bf16_sr_writeback_kernel",
    "_muon_int8_momentum_prepare_kernel",
    "compute_muon_trunk_bytes_per_param",
    "decode_e8m0_to_f32",
    "encode_f32_to_e8m0",
    "launch_muon_bf16_sr_writeback",
    "launch_muon_int8_prepare",
)

__all__ = list(_EXPORT_NAMES)


def _load_target() -> Any:
    return importlib.import_module(_TARGET_MODULE)


def __getattr__(name: str) -> Any:
    mod = _load_target()
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(dir(_load_target())))
