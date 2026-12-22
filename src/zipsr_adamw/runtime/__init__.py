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
"""Runtime orchestration layer (builder, presets, grad pipeline, FP8 cache, target EMA, RLVR sync)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "FP8EpilogueHandle": (".fp8_cache", "FP8EpilogueHandle"),
    "FP8EpilogueTarget": (".fp8_cache", "FP8EpilogueTarget"),
    "FlattenedTensorMetadata": (".tensor_bucket", "FlattenedTensorMetadata"),
    "GradPipeline": (".grad_pipeline", "GradPipeline"),
    "PRESET_CONFIGS": (".presets", "PRESET_CONFIGS"),
    "TargetEMAEpilogueHandle": (".target_ema", "TargetEMAEpilogueHandle"),
    "TargetEMAEpilogueTarget": (".target_ema", "TargetEMAEpilogueTarget"),
    "ZipSRBundle": (".builder", "ZipSRBundle"),
    "ZipSRFlattenedTensorBucket": (".tensor_bucket", "ZipSRFlattenedTensorBucket"),
    "ZipSRWeightSync": (".rlvr_sync", "ZipSRWeightSync"),
    "attach_target_encoder_ema_epilogue": (".target_ema", "attach_target_encoder_ema_epilogue"),
    "attach_te_fp8_epilogue": (".fp8_cache", "attach_te_fp8_epilogue"),
    "attach_torchao_fp8_epilogue": (".fp8_cache", "attach_torchao_fp8_epilogue"),
    "build_zipsr_adamw": (".builder", "build_zipsr_adamw"),
    "build_zipsr_preset": (".presets", "build_zipsr_preset"),
    "default_moe_weight_mapper": (".rlvr_sync", "default_moe_weight_mapper"),
    "invalidate_te_fp8_targets": (".fp8_cache", "invalidate_te_fp8_targets"),
    "make_precomputed_fp8_weight_cls": (".fp8_cache", "make_precomputed_fp8_weight_cls"),
    "pack_flattened_bucket_payloads": (".tensor_bucket", "pack_flattened_bucket_payloads"),
    "resolve_domain_preset": (".presets", "resolve_domain_preset"),
    "sr_cast_fp32_to_bf16": (".rlvr_sync", "sr_cast_fp32_to_bf16"),
    "unfreeze_module_for_zipsr": (".builder", "unfreeze_module_for_zipsr"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
