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
"""Distributed state subclasses, host/expert offloaders, and step-in-backward controllers.

Uses lazy PEP 562 `__getattr__` to avoid circular imports with `optim.py` and keep
`import zipsr_adamw` lightweight.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AsyncZipSRCheckpointAdapter": (".async_dcp", "AsyncZipSRCheckpointAdapter"),
    "CPUOffloadZipSR": (".cpu_offload", "CPUOffloadZipSR"),
    "DDPTransientFP32GradController": (".ddp_controller", "DDPTransientFP32GradController"),
    "DualPagedMoEHandle": (".moe_weight_hooks", "DualPagedMoEHandle"),
    "ExpertLRUCache": (".moe_weight_hooks", "ExpertLRUCache"),
    "ExpertPagedZipSR": (".expert_pager", "ExpertPagedZipSR"),
    "FSDP2StepInBackwardController": (".fsdp2_controller", "FSDP2StepInBackwardController"),
    "HSDPReplicaHashPatrol": (".replica_patrol", "HSDPReplicaHashPatrol"),
    "LayerPagedZipSR": (".layer_pager", "LayerPagedZipSR"),
    "TORCHAO_BASE_AVAILABLE": (".state_subclass", "TORCHAO_BASE_AVAILABLE"),
    "ZeroSyncInBackwardClipper": (".fsdp2_controller", "ZeroSyncInBackwardClipper"),
    "ZipSRState4Bit": (".state_subclass", "ZipSRState4Bit"),
    "attach_dual_paged_moe_hooks": (".moe_weight_hooks", "attach_dual_paged_moe_hooks"),
    "build_zipsr_mp_policy_kwargs": (".mesh4d", "build_zipsr_mp_policy_kwargs"),
    "clip_grad_norm_4d_mesh": (".mesh4d", "clip_grad_norm_4d_mesh"),
    "compute_tensor_fnv64_xor_ref": (".replica_patrol", "compute_tensor_fnv64_xor_ref"),
    "estimate_checkpoint_compression_vs_fp32": (
        ".async_dcp",
        "estimate_checkpoint_compression_vs_fp32",
    ),
    "estimate_megatrain_vs_zipsr_host_ram": (
        ".layer_pager",
        "estimate_megatrain_vs_zipsr_host_ram",
    ),
    "estimate_moe_host_ram_bytes": (".expert_pager", "estimate_moe_host_ram_bytes"),
    "validate_or_rescale_ema_norm_for_world_size": (
        ".fsdp2_controller",
        "validate_or_rescale_ema_norm_for_world_size",
    ),
    "wrap_local_state_for_dtensor": (".state_subclass", "wrap_local_state_for_dtensor"),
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
