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
"""Shared fixtures and non-vacuous Triton zero-spill assertions for `tests/gpu/`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
import torch

from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.backend import iter_triton_compiled_kernels, scan_kernel_spills


def assert_triton_zero_spills(compiled: Any, label: str = "kernel") -> None:
    """Assert zero register/scratch/local-memory spills on CUDA/PTX and ROCm/AMDGCN builds."""
    spills, issues = scan_kernel_spills(compiled)
    assert spills == 0 and not issues, f"{label}: Triton spills detected: {issues}"


def assert_kernels_compiled_zero_spills(kernels: Sequence[Any], label: str = "kernels") -> int:
    """Fail closed if 0 compiled kernels exist in `device_caches`/`cache`, else check all."""
    total = 0
    for kern in kernels:
        compiled_list = iter_triton_compiled_kernels(kern)
        k_name = getattr(kern, "__name__", label)
        for comp in compiled_list:
            assert_triton_zero_spills(comp, f"{label}:{k_name}")
            total += 1
    assert total > 0, (
        f"{label}: expected >= 1 compiled Triton kernel in device_caches/cache, found 0"
    )
    return total


@pytest.fixture(scope="session")
def gpu_device() -> torch.device:
    if not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE):
        pytest.skip("Requires CUDA/ROCm GPU and Triton")
    return torch.device("cuda", 0)


@pytest.fixture(scope="session")
def is_hip(gpu_device: torch.device) -> bool:
    _ = gpu_device
    return bool(getattr(torch.version, "hip", None))


@pytest.fixture(scope="session")
def cuda_cc(gpu_device: torch.device, is_hip: bool) -> tuple[int, int]:
    _ = gpu_device
    if is_hip:
        return (0, 0)
    return tuple(int(x) for x in torch.cuda.get_device_capability(0))


@pytest.fixture(scope="session")
def assert_zero_spills() -> Any:
    return assert_triton_zero_spills


@pytest.fixture(scope="session")
def assert_kernel_spills() -> Any:
    return assert_kernels_compiled_zero_spills
