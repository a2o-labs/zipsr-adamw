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
"""Modular core internals for `ZipSRAdamW` (schema, CPU/eager kernels, dispatch, plugin, metadata)."""

from __future__ import annotations

from .grouping_policy import (
    ArchProfile,
    GroupingPolicy,
    get_arch_profile,
    list_arch_profiles,
    register_arch_profile,
)
from .plugin import ParamStepStats, StepContext, StepControllerProtocol, ZipSRPlugin
from .runtime_meta import (
    RuntimeAttachmentRegistry,
    StagedParamTags,
    get_param_name,
    get_param_role_flags,
    register_param_names_in_groups,
)
from .schema import (
    SUPPORTED_MODES,
    ZIPSR_STATE_SCHEMA_VERSION,
    build_state_meta,
    deserialize_load_state_dict,
    migrate_v1_state_dict,
    resolve_logical_param_shape,
    serialize_state_dict,
    validate_group_hparams,
    validate_state_meta,
    validate_state_tensor_dtypes,
)
from .step_cpu import (
    apply_cautious_block128,
    flush_fp32_foreach_bucket,
    is_zero_lr,
    step_fp32_state_param,
    step_quant_cpu_or_eager,
    writeback_bf16_policy,
)

__all__ = [
    "ArchProfile",
    "GroupingPolicy",
    "ParamStepStats",
    "RuntimeAttachmentRegistry",
    "SUPPORTED_MODES",
    "StagedParamTags",
    "StepContext",
    "StepControllerProtocol",
    "ZIPSR_STATE_SCHEMA_VERSION",
    "ZipSRPlugin",
    "apply_cautious_block128",
    "build_state_meta",
    "deserialize_load_state_dict",
    "flush_fp32_foreach_bucket",
    "get_arch_profile",
    "get_param_name",
    "get_param_role_flags",
    "is_zero_lr",
    "list_arch_profiles",
    "migrate_v1_state_dict",
    "register_arch_profile",
    "register_param_names_in_groups",
    "resolve_logical_param_shape",
    "serialize_state_dict",
    "step_fp32_state_param",
    "step_quant_cpu_or_eager",
    "validate_group_hparams",
    "validate_state_meta",
    "validate_state_tensor_dtypes",
    "writeback_bf16_policy",
]
