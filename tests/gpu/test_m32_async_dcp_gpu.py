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
"""GPU-only M3.2 async DCP double-buffer staging, fence drain, and cross-load tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def test_async_dcp_pinned_fence_and_cross_load_gpu(
    gpu_device: torch.device, tmp_path: Path
) -> None:
    model = nn.Sequential(
        nn.Linear(512, 512, bias=False).to(device=gpu_device, dtype=torch.bfloat16)
    )
    opt = ZipSRAdamW(model.parameters(), lr=1e-2, min_numel=128, capturable=True, use_triton=True)
    x = torch.randn(4, 512, device=gpu_device, dtype=torch.bfloat16)
    model(x).float().sum().backward()
    opt.step()
    torch.cuda.synchronize()

    adapter = AsyncZipSRCheckpointAdapter(model, opt, use_pinned_mem=True)
    try:
        c0 = str(tmp_path / "c0")
        c1 = str(tmp_path / "c1")
        f0 = adapter.async_save(c0)
        f1 = adapter.async_save(c1)
        p = model[0].weight
        # step_single_param must drain pending H2 fences before mutating weights.
        opt.step_single_param(p, grad_override=torch.ones_like(p) * 0.01)
        assert len(adapter._pending_fences) == 0
        if f0 is not None:
            f0.result()
        if f1 is not None:
            f1.result()

        # Cross-load capturable=True -> capturable=False on GPU.
        m2 = nn.Sequential(
            nn.Linear(512, 512, bias=False).to(device=gpu_device, dtype=torch.bfloat16)
        )
        opt2 = ZipSRAdamW(
            m2.parameters(), lr=1e-2, min_numel=128, capturable=False, use_triton=True
        )
        ad2 = AsyncZipSRCheckpointAdapter(m2, opt2, use_pinned_mem=True)
        try:
            ad2.load(c1)
            assert isinstance(opt2.state[m2[0].weight]["step"], int)
            assert torch.isfinite(m2[0].weight.float()).all()
        finally:
            ad2.close()

        # Exact 0.0 round-trip weight diff check.
        c2 = str(tmp_path / "c2")
        f2 = adapter.async_save(c2)
        if f2 is not None:
            f2.result()
        ref_w = p.detach().clone()
        with torch.no_grad():
            p.zero_()
        adapter.load(c2)
        assert float((p - ref_w).abs().max().item()) == 0.0
    finally:
        adapter.close()
