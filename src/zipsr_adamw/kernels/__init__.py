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
"""Lazy PEP 562 namespace for Triton v3 kernels (single, multi-tensor, MoE 3D/4D, Muon)."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BackendProfile": (".backend", "BackendProfile"),
    "DEFAULT_BLOCKS_PER_PROGRAM": (".backend", "DEFAULT_BLOCKS_PER_PROGRAM"),
    "TRITON_ZIPSR_AVAILABLE": (".backend", "TRITON_ZIPSR_AVAILABLE"),
    "WEIGHT_MODE_BF16_INT8_KAHAN": (".backend", "WEIGHT_MODE_BF16_INT8_KAHAN"),
    "WEIGHT_MODE_BF16_RTN_ECO050": (".backend", "WEIGHT_MODE_BF16_RTN_ECO050"),
    "WEIGHT_MODE_BF16_SR_NOECO": (".backend", "WEIGHT_MODE_BF16_SR_NOECO"),
    "WEIGHT_MODE_FP32_MASTER": (".backend", "WEIGHT_MODE_FP32_MASTER"),
    "build_zipsr_v3_l1_tables": (".backend", "build_zipsr_v3_l1_tables"),
    "derive_expert_seed": (".triton_moe3d", "derive_expert_seed"),
    "detect_active_expert_mask": (".triton_moe3d", "detect_active_expert_mask"),
    "init_moe3d_expert_state": (".triton_moe3d", "init_moe3d_expert_state"),
    "launch_zipsr_moe3d_step": (".triton_moe3d", "launch_zipsr_moe3d_step"),
    "launch_zipsr_multitensor_step": (".triton_v3", "launch_zipsr_multitensor_step"),
    "launch_zipsr_single_step": (".triton_v3", "launch_zipsr_single_step"),
    "moe_expert_state_geometry": (".triton_moe3d", "moe_expert_state_geometry"),
    "resolve_backend_profile": (".backend", "resolve_backend_profile"),
    "step_moe3d_cpu_ref": (".triton_moe3d", "step_moe3d_cpu_ref"),
    "triton_launch_kwargs": (".backend", "triton_launch_kwargs"),
    "validate_triton_kernel_dtypes": (".backend", "validate_triton_kernel_dtypes"),
    "view_moe_experts_2d": (".triton_moe3d", "view_moe_experts_2d"),
    "zipsr_adamw_4bit_moe3d_v3_kernel": (".triton_moe3d", "zipsr_adamw_4bit_moe3d_v3_kernel"),
}

_MUON_TARGET = "zipsr_adamw.integrations.muon.triton_muon_int8"
_COMPAT_EXPORTS: dict[str, tuple[str, str]] = {
    "MUON_INT8_BLOCK_SIZE": (_MUON_TARGET, "MUON_INT8_BLOCK_SIZE"),
    "compute_muon_trunk_bytes_per_param": (_MUON_TARGET, "compute_muon_trunk_bytes_per_param"),
    "launch_muon_bf16_sr_writeback": (_MUON_TARGET, "launch_muon_bf16_sr_writeback"),
    "launch_muon_int8_prepare": (_MUON_TARGET, "launch_muon_int8_prepare"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    compat = _COMPAT_EXPORTS.get(name)
    if compat is not None:
        mod_name, attr_name = compat
        warnings.warn(
            f"`{__name__}.{name}` is deprecated and will be removed in v0.3.0; "
            f"import from `{mod_name}` instead.",
            FutureWarning,
            stacklevel=2,
        )
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({k for k in globals() if k not in _COMPAT_EXPORTS} | set(__all__))
