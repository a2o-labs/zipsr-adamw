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
"""Triton v3 kernel wrappers for ZipSR-AdamW (single, multi-tensor, and MoE 3D/4D)."""

from .triton_moe3d import (
    derive_expert_seed,
    detect_active_expert_mask,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
    moe_expert_state_geometry,
    step_moe3d_cpu_ref,
    view_moe_experts_2d,
    zipsr_adamw_4bit_moe3d_v3_kernel,
)
from .triton_muon_int8 import (
    MUON_INT8_BLOCK_SIZE,
    compute_muon_trunk_bytes_per_param,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8_prepare,
)
from .triton_v3 import (
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    BackendProfile,
    build_zipsr_v3_l1_tables,
    launch_zipsr_multitensor_step,
    launch_zipsr_single_step,
    resolve_backend_profile,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)

__all__ = [
    "BackendProfile",
    "DEFAULT_BLOCKS_PER_PROGRAM",
    "MUON_INT8_BLOCK_SIZE",
    "TRITON_ZIPSR_AVAILABLE",
    "WEIGHT_MODE_BF16_INT8_KAHAN",
    "WEIGHT_MODE_BF16_RTN_ECO050",
    "WEIGHT_MODE_BF16_SR_NOECO",
    "WEIGHT_MODE_FP32_MASTER",
    "build_zipsr_v3_l1_tables",
    "compute_muon_trunk_bytes_per_param",
    "derive_expert_seed",
    "detect_active_expert_mask",
    "init_moe3d_expert_state",
    "launch_muon_bf16_sr_writeback",
    "launch_muon_int8_prepare",
    "launch_zipsr_moe3d_step",
    "launch_zipsr_multitensor_step",
    "launch_zipsr_single_step",
    "moe_expert_state_geometry",
    "resolve_backend_profile",
    "step_moe3d_cpu_ref",
    "triton_launch_kwargs",
    "validate_triton_kernel_dtypes",
    "view_moe_experts_2d",
    "zipsr_adamw_4bit_moe3d_v3_kernel",
]
