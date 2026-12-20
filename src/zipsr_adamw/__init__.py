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
"""ZipSR-AdamW: masterless BF16 + 4-bit stochastic-rounded AdamW optimizer."""

from __future__ import annotations

from .controller import DEFAULT_TRANSIENT_FP32_MIN_GA, ZipsrEmb32StepController
from .distributed import (
    CPUOffloadZipSR,
    DDPTransientFP32GradController,
    ZipSRState4Bit,
    wrap_local_state_for_dtensor,
)
from .grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    is_1d_norm_module,
    is_embedding_module,
    match_exempt_cautious_param_ids,
    match_exempt_cautious_param_names,
    promote_embeddings_and_norms_to_fp32,
    split_zipsr_param_groups,
)
from .integrations import (
    MuonWithZipSRAux,
    newton_schulz_5,
    split_muon_and_zipsr_param_groups,
)
from .kernels import (
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    build_zipsr_v3_l1_tables,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from .losses import (
    chunked_linear_cross_entropy,
    chunked_lm_head_cross_entropy,
    chunked_per_token_logps_and_entropy,
)
from .optim import (
    SUPPORTED_MODES,
    ZIPSR_STATE_SCHEMA_VERSION,
    ZipSRAdamW,
    ZipSRBundle,
    ZIPSRSynthAdamW,
    build_zipsr_adamw,
    migrate_v1_state_dict,
)
from .quant import (
    ADAMW4BIT_BLOCK_SIZE,
    ADAMW4BIT_MIN_NUMEL,
    DYN4_LEVELS_TUPLE,
    GUARDED_ABSMAX_EPS,
    NF4_LEVELS_TUPLE,
    dyn4_sr_prob_and_quant_l1_nodiv_cpu,
    dyn4_sr_prob_and_quant_lut_ref,
    dyn4_sr_prob_and_quant_nodiv,
)
from .seed import (
    compute_ddp_sr_step_seed,
    derive_hsdp_sr_seed,
    extract_dtensor_shard_coord,
    fold_seed_to_i32,
    split_seed64_to_u32_pair,
    to_signed_i64,
)

__version__ = "0.1.1"

__all__ = [
    "ADAMW4BIT_BLOCK_SIZE",
    "ADAMW4BIT_MIN_NUMEL",
    "DEFAULT_BLOCKS_PER_PROGRAM",
    "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS",
    "DEFAULT_TRANSIENT_FP32_MIN_GA",
    "CPUOffloadZipSR",
    "DDPTransientFP32GradController",
    "DYN4_LEVELS_TUPLE",
    "GUARDED_ABSMAX_EPS",
    "MuonWithZipSRAux",
    "NF4_LEVELS_TUPLE",
    "SUPPORTED_MODES",
    "TRITON_ZIPSR_AVAILABLE",
    "ZIPSRSynthAdamW",
    "ZIPSR_STATE_SCHEMA_VERSION",
    "ZipSRAdamW",
    "ZipSRBundle",
    "ZipSRState4Bit",
    "ZipsrEmb32StepController",
    "__version__",
    "build_zipsr_adamw",
    "build_zipsr_v3_l1_tables",
    "chunked_linear_cross_entropy",
    "chunked_lm_head_cross_entropy",
    "chunked_per_token_logps_and_entropy",
    "compute_ddp_sr_step_seed",
    "derive_hsdp_sr_seed",
    "dyn4_sr_prob_and_quant_l1_nodiv_cpu",
    "dyn4_sr_prob_and_quant_lut_ref",
    "dyn4_sr_prob_and_quant_nodiv",
    "extract_dtensor_shard_coord",
    "fold_seed_to_i32",
    "is_1d_norm_module",
    "is_embedding_module",
    "match_exempt_cautious_param_ids",
    "match_exempt_cautious_param_names",
    "migrate_v1_state_dict",
    "newton_schulz_5",
    "promote_embeddings_and_norms_to_fp32",
    "split_muon_and_zipsr_param_groups",
    "split_seed64_to_u32_pair",
    "split_zipsr_param_groups",
    "to_signed_i64",
    "triton_launch_kwargs",
    "validate_triton_kernel_dtypes",
    "wrap_local_state_for_dtensor",
]
