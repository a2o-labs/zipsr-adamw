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
"""GPU-only v0.2.3 Wave 2 fused Triton Target-Encoder EMA parity, CUDAGraph, and zero-spill tests."""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
import torch

from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.runtime.kernels.triton_target_ema_epilogue import (
    launch_zipsr_target_ema_step,
    step_target_ema_eager,
    zipsr_adamw_4bit_target_ema_v3_kernel,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def _make_qstate_gpu(p: torch.Tensor, *, with_kahan: bool) -> dict[str, Any]:
    n = int(p.numel())
    nb = n // 128
    st: dict[str, Any] = {
        "step": 0,
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8, device=p.device),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8, device=p.device),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
    }
    if with_kahan:
        st["kahan_i8"] = torch.zeros_like(p, dtype=torch.int8)
    return st


@pytest.mark.parametrize("target_mode", ["bf16_sr", "bf16_kahan_sr"])
@pytest.mark.parametrize("m_nf4_sr", [False, True])
@pytest.mark.parametrize("weight_mode", [1, 2])
def test_target_ema_triton_vs_eager_parity_and_zero_spills_gpu(
    gpu_device: torch.device,
    assert_kernel_spills: Any,
    target_mode: str,
    m_nf4_sr: bool,
    weight_mode: int,
) -> None:
    torch.manual_seed(7)
    p = torch.randn(32, 128, dtype=torch.bfloat16, device=gpu_device)
    g = torch.randn(32, 128, dtype=torch.bfloat16, device=gpu_device)
    tgt = torch.randn(32, 128, dtype=torch.bfloat16, device=gpu_device)
    st = _make_qstate_gpu(p, with_kahan=(weight_mode == 2))

    p_ref, t_ref, st_ref = p.clone(), tgt.clone(), copy.deepcopy(st)
    tk_ref = step_target_ema_eager(
        p_ref,
        g,
        t_ref,
        st_ref,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=weight_mode,
        m_nf4_sr=m_nf4_sr,
        base_seed=19,
    )
    backend, tk_gpu = launch_zipsr_target_ema_step(
        p,
        g,
        tgt,
        st,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=weight_mode,
        m_nf4_sr=m_nf4_sr,
        base_seed=19,
    )
    assert backend == "triton_target_ema"
    assert torch.equal(p, p_ref)
    assert torch.equal(tgt, t_ref)
    if target_mode == "bf16_kahan_sr":
        assert tk_gpu is not None and tk_ref is not None
        assert torch.equal(tk_gpu, tk_ref)
    assert_kernel_spills([zipsr_adamw_4bit_target_ema_v3_kernel], "target_ema_v3")


def test_target_ema_tau_09999_zero_stall_and_guards_gpu(gpu_device: torch.device) -> None:
    tau = 0.9999
    n_steps = 200
    n_el = 8192
    w_stu = torch.full((n_el,), 1.2, dtype=torch.bfloat16, device=gpu_device)
    g_zero = torch.zeros((n_el,), dtype=torch.bfloat16, device=gpu_device)
    t_rtn = torch.full((n_el,), 1.0, dtype=torch.bfloat16, device=gpu_device)
    for _ in range(n_steps):
        t_rtn = (tau * t_rtn.float() + (1.0 - tau) * w_stu.float()).to(torch.bfloat16)
    assert float((t_rtn.float() - 1.0).abs().max().item()) == 0.0

    expected = (tau**n_steps) * 1.0 + (1.0 - (tau**n_steps)) * float(w_stu[0].float().item())
    t_sr = torch.full((n_el,), 1.0, dtype=torch.bfloat16, device=gpu_device)
    st_sr = _make_qstate_gpu(w_stu, with_kahan=False)
    p_sr = w_stu.clone()
    for _ in range(n_steps):
        launch_zipsr_target_ema_step(
            p_sr, g_zero, t_sr, st_sr, tau=tau, target_mode="bf16_sr", lr=0.0, weight_decay=0.0
        )
    assert abs(float(t_sr.float().mean().item()) - expected) < 0.0015

    # NaN tau leaves Target untouched; lr_scale=0.0 leaves Student & Target untouched.
    t_before = t_sr.clone()
    p_before = p_sr.clone()
    g_nz = torch.randn_like(p_sr)
    launch_zipsr_target_ema_step(
        p_sr, g_nz, t_sr, st_sr, tau=float("nan"), target_mode="bf16_sr", lr=1e-3
    )
    assert torch.equal(t_sr, t_before)
    assert not torch.equal(p_sr, p_before)

    p_skip = p_sr.clone()
    t_skip = t_sr.clone()
    ls_zero = torch.tensor(0.0, dtype=torch.float32, device=gpu_device)
    launch_zipsr_target_ema_step(
        p_sr, g_nz, t_sr, st_sr, tau=0.5, target_mode="bf16_sr", lr=1e-3, lr_scale=ls_zero
    )
    assert torch.equal(p_sr, p_skip)
    assert torch.equal(t_sr, t_skip)


def test_target_ema_cudagraph_100_step_replay_gpu(
    gpu_device: torch.device, assert_kernel_spills: Any
) -> None:
    if not hasattr(torch.cuda, "CUDAGraph"):
        pytest.skip("CUDAGraph unavailable")
    p = torch.full((4096,), 1.0, dtype=torch.bfloat16, device=gpu_device)
    g = torch.zeros((4096,), dtype=torch.bfloat16, device=gpu_device)
    tgt = torch.full((4096,), 0.0, dtype=torch.bfloat16, device=gpu_device)
    st = _make_qstate_gpu(p, with_kahan=True)
    st["step"] = torch.tensor(0.0, dtype=torch.float32, device=gpu_device)
    tau_t = torch.tensor(0.99, dtype=torch.float32, device=gpu_device)
    lr_t = torch.tensor(0.0, dtype=torch.float32, device=gpu_device)

    # Warmup compile before capture.
    launch_zipsr_target_ema_step(
        p,
        g,
        tgt,
        st,
        tau=tau_t,
        target_mode="bf16_sr",
        lr=lr_t,
        weight_decay=0.0,
        weight_mode=2,
        capturable=True,
    )
    torch.cuda.synchronize(gpu_device)
    with torch.no_grad():
        tgt.zero_()
        st["step"].zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_zipsr_target_ema_step(
            p,
            g,
            tgt,
            st,
            tau=tau_t,
            target_mode="bf16_sr",
            lr=lr_t,
            weight_decay=0.0,
            weight_mode=2,
            capturable=True,
        )
    expected = 0.0
    for step in range(100):
        cur_tau = 0.99 if step < 50 else 0.95
        tau_t.fill_(cur_tau)
        graph.replay()
        expected = cur_tau * expected + (1.0 - cur_tau) * 1.0
    torch.cuda.synchronize(gpu_device)
    got = float(tgt.float().mean().item())
    assert math.isfinite(got) and abs(got - expected) < 0.02
    assert_kernel_spills([zipsr_adamw_4bit_target_ema_v3_kernel], "target_ema_v3_graph")
