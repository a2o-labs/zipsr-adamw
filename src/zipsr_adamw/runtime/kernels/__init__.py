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
"""Runtime Triton kernels kept outside `core/` to preserve the layer LOC budget."""

from __future__ import annotations

from .triton_emb_rowv import (
    EMB_ROWV_BLOCK_C,
    EMB_STATE_MODE_ALIASES,
    RLVR_PRESET_DEFAULTS,
    SUPPORTED_EMB_STATE_MODES,
    SUPPORTED_PRESETS,
    _emb_row_v_fp32_m_int8_kernel,
    init_emb_rowv_state,
    launch_emb_rowv_int8_m_step,
    normalize_emb_state_mode,
    resolve_preset,
    step_emb_rowv_int8_m_eager,
)

__all__ = [
    "EMB_ROWV_BLOCK_C",
    "EMB_STATE_MODE_ALIASES",
    "RLVR_PRESET_DEFAULTS",
    "SUPPORTED_EMB_STATE_MODES",
    "SUPPORTED_PRESETS",
    "_emb_row_v_fp32_m_int8_kernel",
    "init_emb_rowv_state",
    "launch_emb_rowv_int8_m_step",
    "normalize_emb_state_mode",
    "resolve_preset",
    "step_emb_rowv_int8_m_eager",
]
