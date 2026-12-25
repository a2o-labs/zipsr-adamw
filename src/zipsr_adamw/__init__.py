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
"""ZipSR-AdamW: masterless BF16 + 4-bit stochastic-rounded AdamW optimizer.

Uses lazy PEP 562 `__getattr__` so `import zipsr_adamw` avoids eagerly cascading into
optional integrations (`axolotl`, `torchao`, `vllm`, `sglang`, `trl`, `verl`, `bitsandbytes`).
"""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .anchor import HostAnchorW0 as HostAnchorW0
    from .core.state_subclass import ZipSRState4Bit as ZipSRState4Bit
    from .distributed.layer_pager import LayerPagedZipSR as LayerPagedZipSR
    from .ema import HostPolyakEMA as HostPolyakEMA
    from .fast_full_ft import enable_fast_full_ft as enable_fast_full_ft
    from .grouping import split_zipsr_param_groups as split_zipsr_param_groups
    from .integrations.muon import MuonWithZipSRAux as MuonWithZipSRAux
    from .losses import chunked_linear_cross_entropy as chunked_linear_cross_entropy
    from .monitor import ZipSRMonitor as ZipSRMonitor
    from .optim import ZipSRAdamW as ZipSRAdamW
    from .runtime.builder import ZipSRBundle as ZipSRBundle
    from .runtime.builder import build_zipsr_adamw as build_zipsr_adamw
    from .runtime.presets import build_zipsr_preset as build_zipsr_preset

__version__ = "0.2.8.5"

_PUBLIC_EXPORTS: dict[str, tuple[str, str]] = {
    "HostAnchorW0": (".anchor", "HostAnchorW0"),
    "HostPolyakEMA": (".ema", "HostPolyakEMA"),
    "LayerPagedZipSR": (".distributed.layer_pager", "LayerPagedZipSR"),
    "MuonWithZipSRAux": (".integrations.muon", "MuonWithZipSRAux"),
    "ZipSRAdamW": (".optim", "ZipSRAdamW"),
    "ZipSRBundle": (".runtime.builder", "ZipSRBundle"),
    "ZipSRMonitor": (".monitor", "ZipSRMonitor"),
    "ZipSRState4Bit": (".core.state_subclass", "ZipSRState4Bit"),
    "build_zipsr_adamw": (".runtime.builder", "build_zipsr_adamw"),
    "build_zipsr_preset": (".runtime.presets", "build_zipsr_preset"),
    "chunked_linear_cross_entropy": (".losses", "chunked_linear_cross_entropy"),
    "enable_fast_full_ft": (".fast_full_ft", "enable_fast_full_ft"),
    "split_zipsr_param_groups": (".grouping", "split_zipsr_param_groups"),
}

_COMPAT_EXPORTS: dict[str, tuple[str, str]] = {
    "ADAMW4BIT_BLOCK_SIZE": (".quant", "ADAMW4BIT_BLOCK_SIZE"),
    "ADAMW4BIT_MIN_NUMEL": (".quant", "ADAMW4BIT_MIN_NUMEL"),
    "ArchProfile": (".core.grouping_policy", "ArchProfile"),
    "AsyncDMAEngine": (".runtime.host_dma", "AsyncDMAEngine"),
    "AsyncZipSRCheckpointAdapter": (".distributed.async_dcp", "AsyncZipSRCheckpointAdapter"),
    "CPUOffloadZipSR": (".distributed.cpu_offload", "CPUOffloadZipSR"),
    "CallbackSink": (".monitor", "CallbackSink"),
    "DDPTransientFP32GradController": (
        ".distributed.ddp_controller",
        "DDPTransientFP32GradController",
    ),
    "DEFAULT_BLOCKS_PER_PROGRAM": (".kernels.backend", "DEFAULT_BLOCKS_PER_PROGRAM"),
    "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS": (".grouping", "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS"),
    "DEFAULT_TRANSIENT_FP32_MIN_GA": (".controller", "DEFAULT_TRANSIENT_FP32_MIN_GA"),
    "DYN4_LEVELS_TUPLE": (".quant", "DYN4_LEVELS_TUPLE"),
    "DualPagedMoEHandle": (".distributed.moe_weight_hooks", "DualPagedMoEHandle"),
    "ExpertLRUCache": (".distributed.moe_weight_hooks", "ExpertLRUCache"),
    "ExpertPagedZipSR": (".distributed.expert_pager", "ExpertPagedZipSR"),
    "FP8EpilogueTarget": (".runtime.fp8_cache", "FP8EpilogueTarget"),
    "FSDP2StepInBackwardController": (
        ".distributed.fsdp2_controller",
        "FSDP2StepInBackwardController",
    ),
    "FastFullFTBundle": (".fast_full_ft", "FastFullFTBundle"),
    "FlattenedTensorMetadata": (".runtime.tensor_bucket", "FlattenedTensorMetadata"),
    "GUARDED_ABSMAX_EPS": (".quant", "GUARDED_ABSMAX_EPS"),
    "GradPipeline": (".runtime.grad_pipeline", "GradPipeline"),
    "GroupingPolicy": (".core.grouping_policy", "GroupingPolicy"),
    "HSDPReplicaHashPatrol": (".distributed.replica_patrol", "HSDPReplicaHashPatrol"),
    "HostEDM2MultiEMA": (".ema", "HostEDM2MultiEMA"),
    "HostMemoryBudget": (".runtime.host_dma", "HostMemoryBudget"),
    "MONITOR_METRIC_KEYS": (".monitor", "MONITOR_METRIC_KEYS"),
    "NF4_LEVELS_TUPLE": (".quant", "NF4_LEVELS_TUPLE"),
    "PRESET_CONFIGS": (".runtime.presets", "PRESET_CONFIGS"),
    "ParamOverrideRule": (".grouping", "ParamOverrideRule"),
    "PinnedSlabArena": (".runtime.host_dma", "PinnedSlabArena"),
    "PrometheusOTelSink": (".monitor", "PrometheusOTelSink"),
    "SUPPORTED_FP8_EPILOGUE_MODES": (
        ".runtime.kernels.triton_fp8_epilogue",
        "SUPPORTED_FP8_EPILOGUE_MODES",
    ),
    "SUPPORTED_MODES": (".core.schema", "SUPPORTED_MODES"),
    "TRITON_ZIPSR_AVAILABLE": (".kernels.backend", "TRITON_ZIPSR_AVAILABLE"),
    "TargetEMAEpilogueHandle": (".runtime.target_ema", "TargetEMAEpilogueHandle"),
    "WandBSink": (".monitor", "WandBSink"),
    "ZIPSRSynthAdamW": (".optim", "ZIPSRSynthAdamW"),
    "ZIPSR_STATE_SCHEMA_VERSION": (".core.schema", "ZIPSR_STATE_SCHEMA_VERSION"),
    "ZeroSyncInBackwardClipper": (".distributed.fsdp2_controller", "ZeroSyncInBackwardClipper"),
    "ZipSRFSDP2LMHead": (".losses", "ZipSRFSDP2LMHead"),
    "ZipSRFlattenedTensorBucket": (".runtime.tensor_bucket", "ZipSRFlattenedTensorBucket"),
    "ZipSRHostOptimizer": (".integrations.megatrain", "ZipSRHostOptimizer"),
    "ZipSRPlugin": (".core.plugin", "ZipSRPlugin"),
    "ZipSRWeightSync": (".runtime.rlvr_sync", "ZipSRWeightSync"),
    "ZipsrEmb32StepController": (".controller", "ZipsrEmb32StepController"),
    "activation_offload_context": (".fast_full_ft", "activation_offload_context"),
    "attach_dual_paged_moe_hooks": (".distributed.moe_weight_hooks", "attach_dual_paged_moe_hooks"),
    "attach_target_encoder_ema_epilogue": (
        ".runtime.target_ema",
        "attach_target_encoder_ema_epilogue",
    ),
    "attach_te_fp8_epilogue": (".runtime.fp8_cache", "attach_te_fp8_epilogue"),
    "attach_torchao_fp8_epilogue": (".runtime.fp8_cache", "attach_torchao_fp8_epilogue"),
    "attach_zipsr_to_megatrain": (".integrations.megatrain", "attach_zipsr_to_megatrain"),
    "build_zipsr_mp_policy_kwargs": (".distributed.mesh4d", "build_zipsr_mp_policy_kwargs"),
    "build_zipsr_v3_l1_tables": (".kernels.backend", "build_zipsr_v3_l1_tables"),
    "chunked_lm_head_cross_entropy": (".losses", "chunked_lm_head_cross_entropy"),
    "chunked_per_token_logps_and_entropy": (".losses", "chunked_per_token_logps_and_entropy"),
    "clip_grad_norm_4d_mesh": (".distributed.mesh4d", "clip_grad_norm_4d_mesh"),
    "compute_ddp_sr_step_seed": (".seed", "compute_ddp_sr_step_seed"),
    "compute_muon_trunk_bytes_per_param": (
        ".integrations.muon.triton_muon_int8",
        "compute_muon_trunk_bytes_per_param",
    ),
    "compute_tensor_fnv64_xor_ref": (".distributed.replica_patrol", "compute_tensor_fnv64_xor_ref"),
    "default_moe_weight_mapper": (".runtime.rlvr_sync", "default_moe_weight_mapper"),
    "derive_hsdp_sr_seed": (".seed", "derive_hsdp_sr_seed"),
    "dyn4_sr_prob_and_quant_l1_nodiv_cpu": (".quant", "dyn4_sr_prob_and_quant_l1_nodiv_cpu"),
    "dyn4_sr_prob_and_quant_lut_ref": (".quant", "dyn4_sr_prob_and_quant_lut_ref"),
    "dyn4_sr_prob_and_quant_nodiv": (".quant", "dyn4_sr_prob_and_quant_nodiv"),
    "edm2_exp_to_std": (".ema", "edm2_exp_to_std"),
    "edm2_std_to_exp": (".ema", "edm2_std_to_exp"),
    "estimate_checkpoint_compression_vs_fp32": (
        ".distributed.async_dcp",
        "estimate_checkpoint_compression_vs_fp32",
    ),
    "estimate_megatrain_vs_zipsr_host_ram": (
        ".distributed.layer_pager",
        "estimate_megatrain_vs_zipsr_host_ram",
    ),
    "estimate_moe_host_ram_bytes": (".distributed.expert_pager", "estimate_moe_host_ram_bytes"),
    "extract_dtensor_shard_coord": (".seed", "extract_dtensor_shard_coord"),
    "fold_seed_to_i32": (".seed", "fold_seed_to_i32"),
    "get_arch_profile": (".core.grouping_policy", "get_arch_profile"),
    "is_1d_norm_module": (".grouping", "is_1d_norm_module"),
    "is_adaln_module": (".grouping", "is_adaln_module"),
    "is_embedding_module": (".grouping", "is_embedding_module"),
    "is_moe_grouped_tensor": (".grouping", "is_moe_grouped_tensor"),
    "launch_zipsr_moe3d_step": (".kernels.triton_moe3d", "launch_zipsr_moe3d_step"),
    "list_arch_profiles": (".core.grouping_policy", "list_arch_profiles"),
    "match_exempt_cautious_param_ids": (".grouping", "match_exempt_cautious_param_ids"),
    "match_exempt_cautious_param_names": (".grouping", "match_exempt_cautious_param_names"),
    "migrate_v1_state_dict": (".core.schema", "migrate_v1_state_dict"),
    "newton_schulz_5": (".integrations.muon", "newton_schulz_5"),
    "promote_embeddings_and_norms_to_fp32": (".grouping", "promote_embeddings_and_norms_to_fp32"),
    "quantize_mxfp8_ue8m0_dual_ref": (
        ".runtime.kernels.triton_fp8_epilogue",
        "quantize_mxfp8_ue8m0_dual_ref",
    ),
    "quantize_mxfp8_ue8m0_rowwise_ref": (
        ".runtime.kernels.triton_fp8_epilogue",
        "quantize_mxfp8_ue8m0_rowwise_ref",
    ),
    "register_arch_profile": (".core.grouping_policy", "register_arch_profile"),
    "split_muon_and_zipsr_param_groups": (
        ".integrations.muon",
        "split_muon_and_zipsr_param_groups",
    ),
    "split_zipsr_named_params": (".grouping", "split_zipsr_named_params"),
    "split_seed64_to_u32_pair": (".seed", "split_seed64_to_u32_pair"),
    "sr_cast_fp32_to_bf16": (".runtime.rlvr_sync", "sr_cast_fp32_to_bf16"),
    "step_moe3d_cpu_ref": (".kernels.triton_moe3d", "step_moe3d_cpu_ref"),
    "tag_zipsr_param_groups": (".grouping", "tag_zipsr_param_groups"),
    "to_signed_i64": (".seed", "to_signed_i64"),
    "triton_launch_kwargs": (".kernels.backend", "triton_launch_kwargs"),
    "unfreeze_module_for_zipsr": (".runtime.builder", "unfreeze_module_for_zipsr"),
    "validate_or_rescale_ema_norm_for_world_size": (
        ".distributed.fsdp2_controller",
        "validate_or_rescale_ema_norm_for_world_size",
    ),
    "validate_triton_kernel_dtypes": (".kernels.backend", "validate_triton_kernel_dtypes"),
    "wise_ft_blend": (".anchor", "wise_ft_blend"),
    "wrap_local_state_for_dtensor": (".core.state_subclass", "wrap_local_state_for_dtensor"),
}

_EXPORTS: dict[str, tuple[str, str]] = {**_PUBLIC_EXPORTS, **_COMPAT_EXPORTS}

__all__ = sorted(["__version__", *_PUBLIC_EXPORTS.keys()])


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    if name in _COMPAT_EXPORTS:
        warnings.warn(
            f"`zipsr_adamw.{name}` is deprecated and will be removed in v0.3.0; "
            f"import `{attr_name}` from `zipsr_adamw{mod_name}` instead.",
            FutureWarning,
            stacklevel=2,
        )
    mod = importlib.import_module(mod_name, __name__)
    if name == "ZipSRAdamW":
        importlib.import_module(".runtime.kernels.triton_emb_rowv", __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted({k for k in globals() if k not in _COMPAT_EXPORTS} | set(__all__))
