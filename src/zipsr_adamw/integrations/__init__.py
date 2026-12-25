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
"""Framework integration adapters for TorchTitan, Accelerate, HF Trainer, TRL, verl, Axolotl, and LLaMA-Factory.

Uses lazy PEP 562 `__getattr__` so importing `zipsr_adamw` or `zipsr_adamw.integrations`
never eagerly imports optional third-party frameworks (`axolotl`, `vllm`, `sglang`, `trl`, `verl`).
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AccelerateZipSRBridge": (".accelerate", "AccelerateZipSRBridge"),
    "DiffusersHostEMAAdapter": (".diffusers", "DiffusersHostEMAAdapter"),
    "DiffusersZipSRBundle": (".diffusers", "DiffusersZipSRBundle"),
    "FP8EpilogueHandle": ("..runtime.fp8_cache", "FP8EpilogueHandle"),
    "FP8EpilogueTarget": ("..runtime.fp8_cache", "FP8EpilogueTarget"),
    "FlattenedTensorMetadata": ("..runtime.tensor_bucket", "FlattenedTensorMetadata"),
    "LeRobotHostEMA": (".lerobot", "LeRobotHostEMA"),
    "MuonWithZipSRAux": (".muon", "MuonWithZipSRAux"),
    "SUPPORTED_FP8_EPILOGUE_MODES": (
        "..runtime.kernels.triton_fp8_epilogue",
        "SUPPORTED_FP8_EPILOGUE_MODES",
    ),
    "SUPPORTED_TARGET_EMA_MODES": (
        "..runtime.kernels.triton_target_ema_epilogue",
        "SUPPORTED_TARGET_EMA_MODES",
    ),
    "TargetEMAEpilogueHandle": ("..runtime.target_ema", "TargetEMAEpilogueHandle"),
    "TargetEMAEpilogueTarget": ("..runtime.target_ema", "TargetEMAEpilogueTarget"),
    "ZipSRAxolotlPlugin": (".axolotl", "ZipSRAxolotlPlugin"),
    "ZipSRFlattenedTensorBucket": ("..runtime.tensor_bucket", "ZipSRFlattenedTensorBucket"),
    "ZipSRHostOptimizer": (".megatrain", "ZipSRHostOptimizer"),
    "ZipSRLeRobotOptimizer": (".lerobot", "ZipSRLeRobotOptimizer"),
    "ZipSRMultimodalOptimizerCallback": (".ms_swift", "ZipSRMultimodalOptimizerCallback"),
    "ZipSROptimizerFactory": (".hf_trainer", "ZipSROptimizerFactory"),
    "ZipSRTRLConfig": (".trl", "ZipSRTRLConfig"),
    "ZipSRTailSwitchCallback": (".tail_switch", "ZipSRTailSwitchCallback"),
    "ZipSRTitanConfig": (".torchtitan", "ZipSRTitanConfig"),
    "ZipSRTitanOptimizer": (".torchtitan", "ZipSRTitanOptimizer"),
    "ZipSRTrainerMixin": (".hf_trainer", "ZipSRTrainerMixin"),
    "ZipSRVerlAdamW": (".verl", "ZipSRVerlAdamW"),
    "ZipSRWeightSync": ("..runtime.rlvr_sync", "ZipSRWeightSync"),
    "attach_target_encoder_ema_epilogue": (
        "..runtime.target_ema",
        "attach_target_encoder_ema_epilogue",
    ),
    "attach_te_fp8_epilogue": ("..runtime.fp8_cache", "attach_te_fp8_epilogue"),
    "attach_torchao_fp8_epilogue": ("..runtime.fp8_cache", "attach_torchao_fp8_epilogue"),
    "attach_zipsr_to_megatrain": (".megatrain", "attach_zipsr_to_megatrain"),
    "build_diffusers_zipsr_bundle": (".diffusers", "build_diffusers_zipsr_bundle"),
    "build_lerobot_zipsr_bundle": (".lerobot", "build_lerobot_zipsr_bundle"),
    "build_llamafactory_zipsr_optimizer": (".llamafactory", "build_llamafactory_zipsr_optimizer"),
    "build_verl_tier0_config": (".verl", "build_verl_tier0_config"),
    "compute_chunked_ce_loss": (".hf_trainer", "compute_chunked_ce_loss"),
    "default_moe_weight_mapper": ("..runtime.rlvr_sync", "default_moe_weight_mapper"),
    "invalidate_te_fp8_targets": ("..runtime.fp8_cache", "invalidate_te_fp8_targets"),
    "make_precomputed_fp8_weight_cls": ("..runtime.fp8_cache", "make_precomputed_fp8_weight_cls"),
    "make_zipsr_factory": (".hf_trainer", "make_zipsr_factory"),
    "make_zipsr_grpo_trainer_cls": (".trl", "make_zipsr_grpo_trainer_cls"),
    "make_zipsr_sft_trainer_cls": (".trl", "make_zipsr_sft_trainer_cls"),
    "newton_schulz_5": (".muon", "newton_schulz_5"),
    "patch_llamafactory_custom_trainer": (".llamafactory", "patch_llamafactory_custom_trainer"),
    "quantize_mxfp8_ue8m0_dual_ref": (
        "..runtime.kernels.triton_fp8_epilogue",
        "quantize_mxfp8_ue8m0_dual_ref",
    ),
    "quantize_mxfp8_ue8m0_rowwise_ref": (
        "..runtime.kernels.triton_fp8_epilogue",
        "quantize_mxfp8_ue8m0_rowwise_ref",
    ),
    "register_lerobot_zipsr_optimizer": (".lerobot", "register_lerobot_zipsr_optimizer"),
    "register_llamafactory_v1_plugin": (".llamafactory", "register_llamafactory_v1_plugin"),
    "register_ms_swift_optimizer": (".ms_swift", "register_ms_swift_optimizer"),
    "resolve_base_and_lm_head": (".hf_trainer", "resolve_base_and_lm_head"),
    "split_muon_and_zipsr_param_groups": (".muon", "split_muon_and_zipsr_param_groups"),
    "sr_cast_fp32_to_bf16": ("..runtime.rlvr_sync", "sr_cast_fp32_to_bf16"),
    "tag_lerobot_policy_for_zipsr": (".lerobot", "tag_lerobot_policy_for_zipsr"),
    "tag_verl_model_for_zipsr": (".verl", "tag_verl_model_for_zipsr"),
    "unfreeze_lerobot_stage": (".lerobot", "unfreeze_lerobot_stage"),
    "unfreeze_llamafactory_stage": (".llamafactory", "unfreeze_llamafactory_stage"),
    "verl_chunked_logps_entropy": (".verl", "verl_chunked_logps_entropy"),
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
