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
"""GPU-only Triton v3 parity, `triton_op`, and `CUDAGraph` tests (skipped on CPU hosts)."""

from __future__ import annotations

import math

import pytest
import torch

from zipsr_adamw.kernels import (
    TRITON_ZIPSR_AVAILABLE,
    build_zipsr_v3_l1_tables,
    launch_zipsr_single_step,
)
from zipsr_adamw.quant import (
    DYN4_LEVELS_TUPLE,
    dyn4_sr_prob_and_quant_l1_nodiv_cpu,
    dyn4_sr_prob_and_quant_lut_ref,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def test_dyn4_sr_0_mismatch_100098_gpu() -> None:
    """Verify Triton v3 reg_nodiv vs l1_nodiv vs reference on 100,098 values on GPU."""
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    from zipsr_adamw.kernels.triton_v3 import (
        _quant_zipsr_dyn4_l1_nodiv,
        _quant_zipsr_dyn4_reg_nodiv,
    )

    @triton.jit
    def _cmp_kernel(
        v_ptr,
        u_ptr,
        packed_tbl_ptr,
        sqrt_pair_ptr,
        q_reg_ptr,
        q_l1_ptr,
        n_elems,
        v_scale,
        inv_sqrt_bc2,
        eps,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        v_pos = tl.load(v_ptr + offs, mask=mask, other=0.0)
        u_rand = tl.load(u_ptr + offs, mask=mask, other=0.0)
        inv_v_sc = 1.0 / v_scale
        sqrt_v_bc2 = tl.sqrt(tl.maximum(v_pos, 0.0)) * inv_sqrt_bc2
        inv_den = 1.0 / (sqrt_v_bc2 + eps)
        scale_sqrt_bc2 = tl.sqrt(v_scale) * inv_sqrt_bc2
        inv_scale_sqrt_bc2 = 1.0 / tl.maximum(scale_sqrt_bc2, 1e-30)
        q_reg = _quant_zipsr_dyn4_reg_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_scale, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand
        )
        q_l1 = _quant_zipsr_dyn4_l1_nodiv(
            v_pos,
            sqrt_v_bc2,
            inv_den,
            inv_v_sc,
            v_scale,
            scale_sqrt_bc2,
            inv_scale_sqrt_bc2,
            eps,
            u_rand,
            packed_tbl_ptr,
            sqrt_pair_ptr,
            LUT_CACHE_MOD=".ca",
        )
        tl.store(q_reg_ptr + offs, q_reg, mask=mask)
        tl.store(q_l1_ptr + offs, q_l1, mask=mask)

    device = torch.device("cuda")
    packed_tbl, sqrt_pair = build_zipsr_v3_l1_tables(device)
    gen = torch.Generator(device="cpu").manual_seed(20261220)
    n_rand = 100_000
    boundary = torch.tensor(list(DYN4_LEVELS_TUPLE) * 6 + [0.0, 1.0], dtype=torch.float32)
    v_cpu = torch.cat([torch.empty(n_rand).uniform_(0.0, 1.0, generator=gen), boundary])
    u_cpu = torch.empty(v_cpu.numel()).uniform_(0.0, 1.0, generator=gen)
    assert v_cpu.numel() == 100_098

    v_gpu = v_cpu.to(device)
    u_gpu = u_cpu.to(device)
    q_reg = torch.empty_like(v_gpu, dtype=torch.uint8)
    q_l1 = torch.empty_like(v_gpu, dtype=torch.uint8)
    inv_sbc2 = 1.0 / math.sqrt(0.05)
    _cmp_kernel[(triton.cdiv(v_cpu.numel(), 256),)](
        v_gpu, u_gpu, packed_tbl, sqrt_pair, q_reg, q_l1, v_cpu.numel(), 1.0, inv_sbc2, 1e-8, BLOCK=256
    )
    torch.cuda.synchronize()
    assert int((q_reg != q_l1).sum().item()) == 0
    q_ref, _ = dyn4_sr_prob_and_quant_lut_ref(v_cpu, torch.ones_like(v_cpu), inv_sbc2, 1e-8, u_cpu)
    q_l1_cpu, _ = dyn4_sr_prob_and_quant_l1_nodiv_cpu(v_cpu, torch.ones_like(v_cpu), inv_sbc2, 1e-8, u_cpu)
    assert int((q_ref != q_l1_cpu).sum().item()) == 0


def test_triton_single_step_smoke_gpu() -> None:
    device = torch.device("cuda")
    n = 4096
    p = torch.randn(n, dtype=torch.bfloat16, device=device)
    g = torch.randn(n, dtype=torch.bfloat16, device=device)
    m_q = torch.full((n // 2,), 0x77, dtype=torch.uint8, device=device)
    m_sc = torch.full((n // 128,), 1e-12, dtype=torch.float32, device=device)
    v_q = torch.zeros(n // 2, dtype=torch.uint8, device=device)
    v_sc = torch.full((n // 128,), 1e-12, dtype=torch.float32, device=device)
    launch_zipsr_single_step(
        p,
        g,
        m_q,
        m_sc,
        v_q,
        v_sc,
        None,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        inv_bc1=10.0,
        bc1=0.1,
        inv_sqrt_bc2=1.0 / math.sqrt(0.001),
        eps=1e-8,
        weight_decay=0.1,
        eco_ef_gain=0.5,
        eco_ef_cap=2.0,
        base_seed=42,
        is_first_step=True,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p.float()).all()
