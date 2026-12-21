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
"""GPU-only M3.4 monitor alignment, MoE3D lazy Kahan, CUDAGraph replay, and zero-spill tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW, ZipSRMonitor, build_zipsr_adamw
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.triton_moe3d import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
    zipsr_adamw_4bit_moe3d_v3_kernel,
)
from zipsr_adamw.monitor import CallbackSink

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def test_controller_monitor_alignment_and_sib_gpu(gpu_device: torch.device) -> None:
    rows: list[dict[str, float]] = []
    mon = ZipSRMonitor(
        device=gpu_device, flush_every=1, sinks=[CallbackSink(lambda r, step=0: rows.append(r))]
    )
    model = nn.Sequential(
        nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16)
    )
    bundle = build_zipsr_adamw(
        model, lr=1e-2, max_grad_norm=0.5, cast_2d_to_bf16=False, monitor=mon
    )
    model[0].weight.grad = torch.ones_like(model[0].weight) * 10.0
    bundle.controller.step()
    model[0].weight.grad = torch.full_like(model[0].weight, float("nan"))
    bundle.controller.step()
    model[0].weight.grad = torch.ones_like(model[0].weight) * 0.001
    bundle.controller.step()
    torch.cuda.synchronize()
    mon.drain()
    assert len(rows) == 3
    assert rows[0]["zipsr/lagged_clip_triggered"] == 1.0
    assert rows[1]["zipsr/nonfinite_step_flag"] == 1.0
    assert rows[2]["zipsr/nonfinite_step_flag"] == 0.0

    sib_rows: list[dict[str, float]] = []
    mon_s = ZipSRMonitor(
        device=gpu_device, flush_every=1, sinks=[CallbackSink(lambda r, step=0: sib_rows.append(r))]
    )
    m_s = nn.Sequential(nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16))
    b_s = build_zipsr_adamw(
        m_s,
        lr=1e-2,
        step_in_backward=True,
        lagged_global_clip=True,
        max_grad_norm=1.0,
        cast_2d_to_bf16=False,
        monitor=mon_s,
    )
    m_s(torch.randn(2, 128, device=gpu_device, dtype=torch.bfloat16)).float().sum().backward()
    b_s.controller.step()
    torch.cuda.synchronize()
    mon_s.drain()
    assert len(sib_rows) == 1


def test_moe3d_lazy_kahan_fltmax_nan_and_zero_spills_gpu(
    gpu_device: torch.device, assert_kernel_spills
) -> None:
    w_m = nn.Parameter(torch.randn(8, 256, 128, device=gpu_device, dtype=torch.bfloat16))
    g_m = torch.zeros_like(w_m)
    g_m[:2].normal_()
    st_k = init_moe3d_expert_state(w_m, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN, device=gpu_device)
    st_k.pop("kahan_i8", None)
    launch_zipsr_moe3d_step(
        w_m, g_m, st_k, lr=1e-3, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN, capturable=True
    )
    torch.cuda.synchronize()
    assert "kahan_i8" in st_k and st_k["kahan_i8"].dtype == torch.int8
    assert st_k["kahan_i8"].data_ptr() != w_m.data_ptr()

    w_g = nn.Parameter(torch.randn(4, 128, 64, device=gpu_device, dtype=torch.bfloat16))
    g_g = torch.randn_like(w_g)
    st_g = init_moe3d_expert_state(w_g, device=gpu_device)
    launch_zipsr_moe3d_step(
        w_g,
        g_g,
        st_g,
        lr=torch.tensor(1e-3, device=gpu_device),
        lr_scale=torch.tensor(3.4028234663852886e38, device=gpu_device),
        capturable=True,
    )
    launch_zipsr_moe3d_step(
        w_g, g_g, st_g, lr=torch.tensor(float("nan"), device=gpu_device), capturable=True
    )
    torch.cuda.synchronize()
    assert int(st_g["expert_steps"].sum().item()) == 0

    assert_kernel_spills((zipsr_adamw_4bit_moe3d_v3_kernel,), "zipsr_adamw_4bit_moe3d_v3_kernel")


def test_moe3d_and_opt_cudagraph_200_step_replay_gpu(
    gpu_device: torch.device, is_hip: bool
) -> None:
    try:
        w_cg = nn.Parameter(torch.randn(8, 256, 128, device=gpu_device, dtype=torch.bfloat16))
        w_cg_init = w_cg.detach().clone()
        g_cg = torch.zeros_like(w_cg)
        g_cg[:2].normal_(std=0.1)
        mask_cg = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool, device=gpu_device)
        lr_t = torch.tensor(1e-2, dtype=torch.float32, device=gpu_device)
        st_cg = init_moe3d_expert_state(w_cg, device=gpu_device)
        mon_cg = ZipSRMonitor(device=gpu_device, ring_capacity=64, flush_every=1000)
        step_t = torch.tensor(0, dtype=torch.int64, device=gpu_device)
        mon_row = mon_cg.ring[0]
        mon_cnt = mon_cg.counts[0]
        mon_cg.begin_step(step_t)
        launch_zipsr_moe3d_step(
            w_cg,
            g_cg,
            st_cg,
            lr=lr_t,
            capturable=True,
            active_expert_mask=mask_cg,
            monitor_row=mon_row,
            monitor_cnt=mon_cnt,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_t.add_(1)
            mon_cg.begin_step(step_t)
            launch_zipsr_moe3d_step(
                w_cg,
                g_cg,
                st_cg,
                lr=lr_t,
                capturable=True,
                active_expert_mask=mask_cg,
                monitor_row=mon_row,
                monitor_cnt=mon_cnt,
            )
        for _ in range(200):
            graph.replay()
        torch.cuda.synchronize()
        assert float((w_cg[2:] - w_cg_init[2:]).abs().max().item()) == 0.0
        assert (
            int(
                ((w_cg[:2] - w_cg_init[:2]).abs().reshape(2, -1).max(dim=-1).values == 0)
                .sum()
                .item()
            )
            == 0
        )
        assert bool(torch.all(st_cg["expert_steps"][:2] == 201).item())
        assert bool(torch.all(st_cg["expert_steps"][2:] == 0).item())
        assert len(mon_cg.drain()) >= 20

        mon_o = ZipSRMonitor(device=gpu_device, ring_capacity=64, flush_every=1000)
        m_o = nn.Sequential(
            nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16)
        )
        opt_o = ZipSRAdamW(
            m_o.parameters(),
            lr=1e-2,
            min_numel=128,
            capturable=True,
            use_triton=True,
            monitor=mon_o,
        )
        m_o[0].weight.grad = torch.ones_like(m_o[0].weight) * 0.1
        opt_o.step()
        torch.cuda.synchronize()
        g_o = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_o):
            opt_o.step()
        for _ in range(20):
            g_o.replay()
        torch.cuda.synchronize()
        assert len(mon_o.drain()) >= 20
    except Exception as exc:
        if is_hip:
            pytest.skip(
                f"HIPGraph capture unsupported on this ROCm driver: {type(exc).__name__}: {exc}"
            )
        raise
