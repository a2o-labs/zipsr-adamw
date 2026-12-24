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
"""Thin public re-export facade for `zipsr_adamw.runtime.ema` (zero deprecation warnings)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .runtime.ema import (
    EDM2_MAX_SIGMA_REL,
    DecaySchedule,
    EMAMode,
    HostEDM2MultiEMA,
    HostPolyakEMA,
    ShadowAggregator,
    SWAWeightMode,
    _HostEMADCPStateful,
    _materialize_dtensor,
    _unwrap_local,
    edm2_exp_to_std,
    edm2_std_to_exp,
)

if TYPE_CHECKING:
    from .runtime.ema.aggregators import _MAX_SCRATCH_F32_ELEMS as _MAX_SCRATCH_F32_ELEMS

__all__ = [
    "EDM2_MAX_SIGMA_REL",
    "DecaySchedule",
    "EMAMode",
    "HostEDM2MultiEMA",
    "HostPolyakEMA",
    "SWAWeightMode",
    "ShadowAggregator",
    "_HostEMADCPStateful",
    "_materialize_dtensor",
    "_unwrap_local",
    "edm2_exp_to_std",
    "edm2_std_to_exp",
]
