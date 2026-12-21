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
"""Clean-room checkpoint delta export, lossless ULP-diff codec, and merge utilities."""

from __future__ import annotations

from .apply import apply_delta, export_delta, merge_delta
from .formats import (
    SUPPORTED_DELTA_FORMATS,
    VLLM_MAX_LORA_RANKS,
    build_peft_adapter_config,
    decode_bitdelta,
    decode_lora_sparse,
    encode_bitdelta,
    encode_lora_sparse,
    pack_ulp_diff_bytes,
    unpack_ulp_diff_bytes,
    validate_vllm_rank,
)
from .svd import choose_rank_for_energy, randomized_svd_lowrank

__all__ = [
    "SUPPORTED_DELTA_FORMATS",
    "VLLM_MAX_LORA_RANKS",
    "apply_delta",
    "build_peft_adapter_config",
    "choose_rank_for_energy",
    "decode_bitdelta",
    "decode_lora_sparse",
    "encode_bitdelta",
    "encode_lora_sparse",
    "export_delta",
    "merge_delta",
    "pack_ulp_diff_bytes",
    "randomized_svd_lowrank",
    "unpack_ulp_diff_bytes",
    "validate_vllm_rank",
]
