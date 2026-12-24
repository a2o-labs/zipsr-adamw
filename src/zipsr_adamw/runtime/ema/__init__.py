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
"""Modular `0 B` GPU VRAM pinned-host EMA / Polyak / SWA / EDM2 subpackage."""

from __future__ import annotations

from .aggregators import (
    _MAX_SCRATCH_F32_ELEMS,
    ExponentialMovingAggregator,
    PolyakWindowAggregator,
    ShadowAggregator,
    WeightedSWAAggregator,
    _align_up,
    _BaseShadowAggregator,
    _merge_weight_spans,
    create_shadow_aggregator,
)
from .dcp import (
    _HostEMADCPStateful,
    _materialize_dtensor,
    _materialize_window_stack,
    _shift_placements_for_window_dim,
    _unwrap_local,
)
from .engine import HostPolyakEMA
from .multi_ema import HostEDM2MultiEMA
from .schedules import (
    EDM2_MAX_SIGMA_REL,
    DecaySchedule,
    EMAMode,
    SWAWeightMode,
    edm2_exp_to_std,
    edm2_std_to_exp,
    effective_ema_decay,
    swa_effective_weight,
)

__all__ = [
    "EDM2_MAX_SIGMA_REL",
    "DecaySchedule",
    "EMAMode",
    "ExponentialMovingAggregator",
    "HostEDM2MultiEMA",
    "HostPolyakEMA",
    "PolyakWindowAggregator",
    "SWAWeightMode",
    "ShadowAggregator",
    "WeightedSWAAggregator",
    "_BaseShadowAggregator",
    "_HostEMADCPStateful",
    "_MAX_SCRATCH_F32_ELEMS",
    "_align_up",
    "_materialize_dtensor",
    "_materialize_window_stack",
    "_merge_weight_spans",
    "_shift_placements_for_window_dim",
    "_unwrap_local",
    "create_shadow_aggregator",
    "edm2_exp_to_std",
    "edm2_std_to_exp",
    "effective_ema_decay",
    "swa_effective_weight",
]
