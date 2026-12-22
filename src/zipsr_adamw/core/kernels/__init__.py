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
"""Unified single Triton device core x 3 addressing shells x `tl.constexpr EPILOGUE` (`R1`)."""

from __future__ import annotations

from .shells import (
    _MOE3D_CUSTOM_OP_MODE,
    _TRITON_OP_MODE,
    _step_moe3d_captured_impl,
    _step_single_captured_impl,
    _step_single_impl,
    check_epilogue_supported,
    zipsr_moe3d_shell_kernel,
    zipsr_multitensor_shell_kernel,
    zipsr_mxfp8_dual_shell_kernel,
    zipsr_single_shell_kernel,
)
from .step_device import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_FP8_MXFP8,
    EPILOGUE_MONITOR,
    EPILOGUE_NONE,
    EPILOGUE_TARGET_EMA,
    FP8_SUBMODE_FP8_ROWWISE,
    FP8_SUBMODE_FP8_TENSORWISE,
    FP8_SUBMODE_MXFP8_DUAL_ROW,
    FP8_SUBMODE_MXFP8_ROWWISE,
    _f32_to_e8m0_rceil_triton,
    _pack_kahan_i8_sr_triton,
    _zipsr_adamw_block_step_device,
)

__all__ = [
    "EPILOGUE_DIRTY_XOR_DELTA",
    "EPILOGUE_FP8_MXFP8",
    "EPILOGUE_MONITOR",
    "EPILOGUE_NONE",
    "EPILOGUE_TARGET_EMA",
    "FP8_SUBMODE_FP8_ROWWISE",
    "FP8_SUBMODE_FP8_TENSORWISE",
    "FP8_SUBMODE_MXFP8_DUAL_ROW",
    "FP8_SUBMODE_MXFP8_ROWWISE",
    "_MOE3D_CUSTOM_OP_MODE",
    "_TRITON_OP_MODE",
    "_f32_to_e8m0_rceil_triton",
    "_pack_kahan_i8_sr_triton",
    "_step_moe3d_captured_impl",
    "_step_single_captured_impl",
    "_step_single_impl",
    "_zipsr_adamw_block_step_device",
    "check_epilogue_supported",
    "zipsr_moe3d_shell_kernel",
    "zipsr_multitensor_shell_kernel",
    "zipsr_mxfp8_dual_shell_kernel",
    "zipsr_single_shell_kernel",
]
