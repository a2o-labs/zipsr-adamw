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
"""GPU-only M3.3 FNV-1a-64 XOR hash patrol parity, collision, and zero-spill tests."""

from __future__ import annotations

import pytest
import torch

from zipsr_adamw.distributed.replica_patrol import (
    _compute_tensor_hash,
    compute_tensor_fnv64_xor_ref,
    triton_bf16_fnv64_hash_kernel,
)
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((129,), torch.bfloat16),
        ((512, 1024), torch.bfloat16),
        ((256, 513), torch.float32),
    ],
)
def test_fnv64_xor_parity_and_1ulp_gpu(
    gpu_device: torch.device, shape: tuple[int, ...], dtype: torch.dtype, assert_kernel_spills
) -> None:
    salt = 0x517CC1B727220A95
    t = torch.randn(shape, dtype=dtype, device=gpu_device)
    h_gpu = int(_compute_tensor_hash(t, param_salt=salt, use_triton=True).item())
    h_cpu = int(compute_tensor_fnv64_xor_ref(t.cpu(), param_salt=salt).item())
    assert h_gpu == h_cpu

    t_flip = t.clone()
    view_dt = torch.int16 if dtype == torch.bfloat16 else torch.int32
    t_flip.view(view_dt).reshape(-1)[0] ^= 1
    h_flip = int(_compute_tensor_hash(t_flip, param_salt=salt, use_triton=True).item())
    assert h_flip != h_gpu

    assert_kernel_spills((triton_bf16_fnv64_hash_kernel,), "triton_bf16_fnv64_hash_kernel")


def test_fnv64_16m_paired_flip_no_collision_gpu(gpu_device: torch.device) -> None:
    n = 16_777_235
    a = torch.zeros(n, dtype=torch.bfloat16, device=gpu_device)
    b = torch.zeros(n, dtype=torch.bfloat16, device=gpu_device)
    h_clean = int(
        (
            _compute_tensor_hash(a, param_salt=0x1111, use_triton=True)
            ^ _compute_tensor_hash(b, param_salt=0x2222, use_triton=True)
        ).item()
    )
    a[16_777_219] = 1.0
    b[0] = 1.0
    h_corr = int(
        (
            _compute_tensor_hash(a, param_salt=0x1111, use_triton=True)
            ^ _compute_tensor_hash(b, param_salt=0x2222, use_triton=True)
        ).item()
    )
    assert h_clean != h_corr
