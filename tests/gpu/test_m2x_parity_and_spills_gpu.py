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
"""GPU-only M2.1-M2.6 and Scope B parity, continuity, and zero-spill tests."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from zipsr_adamw import HostPolyakEMA, ZipSRAdamW
from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.distributed.expert_pager import ExpertPagedZipSR
from zipsr_adamw.distributed.layer_pager import LayerPagedZipSR
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.rlvr_sync import (
    _sr_cast_fp32_to_bf16_triton_kernel,
    sr_cast_fp32_to_bf16,
)
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.triton_muon_int8 import (
    _muon_bf16_sr_writeback_kernel,
    _muon_int8_momentum_prepare_kernel,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8_prepare,
)
from zipsr_adamw.losses import chunked_per_token_logps_and_entropy

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def _check_kernel_cache_spills(kern: object, label: str, assert_kernel_spills) -> None:
    assert_kernel_spills((kern,), label)


def test_m21_expert_pager_pinned_smoke_gpu(gpu_device: torch.device) -> None:
    class _MoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(128, 128, bias=False)
            self.experts = nn.Parameter(torch.randn(4, 128, 128) * 0.02)

    model = _MoE().to(device=gpu_device, dtype=torch.bfloat16)
    opt = ExpertPagedZipSR(
        model.parameters(),
        page_mode="states_only",
        model=model,
        pin_memory=True,
        host_ram_budget_gb=16.0,
        lr=1e-3,
        min_numel=128,
    )
    try:
        x = torch.randn(2, 128, device=gpu_device, dtype=torch.bfloat16)
        loss = model.gate(x).float().sum() + (model.experts[:2].float() * 0.01).sum()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        assert torch.isfinite(model.experts.float()).all()
    finally:
        opt.detach_moe_hooks()


def test_m22_synthetic_adamw_convert_continuity_gpu(
    gpu_device: torch.device, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(128, 128, bias=False),
        nn.LayerNorm(128),
        nn.Linear(128, 128, bias=False),
    ).to(device=gpu_device, dtype=torch.float32)
    adamw = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    for _ in range(2):
        x = torch.randn(4, 128, device=gpu_device)
        model(x).pow(2).mean().backward()
        adamw.step()
        adamw.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    in_pt = tmp_path / "adamw.pt"
    out_pt = tmp_path / "zipsr.pt"
    torch.save(adamw.state_dict(), in_pt)
    rc = convert_main(
        ["from-adamw", "--in", str(in_pt), "--out", str(out_pt), "--mode", "bf16_sr_noeco"]
    )
    assert rc == 0

    w_handoff = model[0].weight.detach().clone()
    opt_z = ZipSRAdamW(model.parameters(), lr=1e-3, mode="bf16_sr_noeco", min_numel=128)
    z_sd = torch.load(out_pt, map_location=gpu_device, weights_only=True)
    opt_z.load_state_dict(z_sd)
    assert float((model[0].weight - w_handoff).abs().max().item()) == 0.0
    x = torch.randn(4, 128, device=gpu_device)
    model(x).pow(2).mean().backward()
    opt_z.step()
    torch.cuda.synchronize()
    assert torch.isfinite(model[0].weight).all()


def test_m23_sr_cast_parity_decorrelation_and_zero_spills_gpu(
    gpu_device: torch.device, assert_kernel_spills
) -> None:
    torch.manual_seed(11)
    x = torch.randn(65_536, dtype=torch.float32, device=gpu_device)
    g0 = sr_cast_fp32_to_bf16(x, seed=123, step=1, shard_index=0, use_fused_triton=True)
    c0 = sr_cast_fp32_to_bf16(x.cpu(), seed=123, step=1, shard_index=0, use_fused_triton=False)
    assert torch.equal(g0.cpu().view(torch.int16), c0.view(torch.int16))
    g0_rep = sr_cast_fp32_to_bf16(x, seed=123, step=1, shard_index=0, use_fused_triton=True)
    assert torch.equal(g0.view(torch.int16), g0_rep.view(torch.int16))
    g1 = sr_cast_fp32_to_bf16(x, seed=123, step=1, shard_index=1, use_fused_triton=True)
    assert not torch.equal(g0.view(torch.int16), g1.view(torch.int16))
    _check_kernel_cache_spills(
        _sr_cast_fp32_to_bf16_triton_kernel,
        "_sr_cast_fp32_to_bf16_triton_kernel",
        assert_kernel_spills,
    )


@pytest.mark.parametrize("shape", [(128, 128), (256, 128), (128, 256)])
@pytest.mark.parametrize("scale_dtype", ("fp32", "e8m0"))
def test_m25_muon_int8_kernels_and_neg_mm_01_gpu(
    gpu_device: torch.device,
    shape: tuple[int, int],
    scale_dtype: str,
    assert_kernel_spills,
) -> None:
    rows, cols = shape
    n_blk = (cols + 127) // 128
    torch.manual_seed(5)
    g = torch.randn(rows, cols, device=gpu_device, dtype=torch.bfloat16)
    mq_g = torch.zeros(rows, cols, device=gpu_device, dtype=torch.int8)
    ms_dt = torch.float32 if scale_dtype == "fp32" else torch.uint8
    ms_g = torch.zeros(rows, n_blk, device=gpu_device, dtype=ms_dt)
    out_g = torch.empty_like(g)
    launch_muon_int8_prepare(
        g, mq_g, ms_g, out_g, beta=0.95, is_first=True, scale_dtype=scale_dtype, use_triton=True
    )

    mq_c = torch.zeros_like(mq_g, device="cpu")
    ms_c = torch.zeros_like(ms_g, device="cpu")
    out_c = torch.empty_like(out_g, device="cpu")
    launch_muon_int8_prepare(
        g.cpu(),
        mq_c,
        ms_c,
        out_c,
        beta=0.95,
        is_first=True,
        scale_dtype=scale_dtype,
        use_triton=False,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_g.float()).all()
    assert float((out_g.cpu().float() - out_c.float()).abs().max().item()) <= 1e-2

    p = torch.randn(rows, cols, device=gpu_device, dtype=torch.bfloat16)
    launch_muon_bf16_sr_writeback(
        p,
        out_g,
        lr=0.02,
        eff_lr=0.02,
        weight_decay=0.1,
        base_seed=7,
        step_counter=1,
        use_triton=True,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p.float()).all()
    _check_kernel_cache_spills(
        _muon_int8_momentum_prepare_kernel,
        "_muon_int8_momentum_prepare_kernel",
        assert_kernel_spills,
    )
    _check_kernel_cache_spills(
        _muon_bf16_sr_writeback_kernel,
        "_muon_bf16_sr_writeback_kernel",
        assert_kernel_spills,
    )

    toy = nn.Sequential(nn.Linear(128, 128, bias=False).to(device=gpu_device, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="NEG-MM-01"):
        MuonWithZipSRAux(toy, muon_momentum_mode="4bit")  # type: ignore[arg-type]


def test_m26_layer_paged_smoke_gpu(gpu_device: torch.device) -> None:
    model = nn.Sequential(
        nn.Linear(128, 128, bias=False),
        nn.Linear(128, 128, bias=False),
    ).to(device=gpu_device, dtype=torch.bfloat16)
    opt = LayerPagedZipSR(model, layers=list(model), pin_memory=True, lr=1e-3, min_numel=128)
    try:
        x = torch.randn(2, 128, device=gpu_device, dtype=torch.bfloat16)
        model(x).float().sum().backward()
        opt.step()
        torch.cuda.synchronize()
        assert torch.isfinite(model[0].weight.float()).all()
    finally:
        opt.detach_layer_hooks()


def test_scope_b_softcap_and_ema_0b_vram_gpu(gpu_device: torch.device) -> None:
    torch.manual_seed(7)
    b, t, h, v, sc = 2, 32, 128, 4096, 30.0
    hid = torch.randn(b, t, h, device=gpu_device, dtype=torch.float32, requires_grad=True)
    head = nn.Linear(h, v, bias=False, device=gpu_device, dtype=torch.float32)
    ids = torch.randint(0, v, (b, t), device=gpu_device)
    ids[0, -1] = -100
    lp_c, ent_c = chunked_per_token_logps_and_entropy(
        hid, head, ids, compute_entropy=True, chunk_size=8, logit_softcapping=sc
    )
    wl, we = torch.randn_like(lp_c), torch.randn_like(ent_c)
    (lp_c * wl + ent_c * we).sum().backward()
    gh_c, gw_c = hid.grad.detach().clone(), head.weight.grad.detach().clone()

    hr = hid.detach().clone().requires_grad_(True)
    wr = head.weight.detach().clone().requires_grad_(True)
    z = sc * torch.tanh(F.linear(hr[:, :-1, :], wr) / sc)
    lpr = F.log_softmax(z, dim=-1)
    tgt = ids[:, 1:]
    val = tgt != -100
    stgt = torch.where(val, tgt, torch.zeros_like(tgt))
    lp_r = torch.where(val, lpr.gather(-1, stgt.unsqueeze(-1)).squeeze(-1), torch.zeros_like(lp_c))
    pr = lpr.exp()
    ent_r = torch.where(val, -(pr * lpr).sum(dim=-1), torch.zeros_like(ent_c))
    (lp_r * wl + ent_r * we).sum().backward()
    assert (
        max(
            float((lp_c - lp_r).abs().max().item()),
            float((ent_c - ent_r).abs().max().item()),
            float((gh_c - hr.grad).abs().max().item()),
            float((gw_c - wr.grad).abs().max().item()),
        )
        < 1e-4
    )

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(128, 64)
            self.proj = nn.Linear(64, 128, bias=False)
            self.norm = nn.LayerNorm(64)

    em = _M().to(device=gpu_device, dtype=torch.bfloat16)
    gc.collect()
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(gpu_device)
    ema = HostPolyakEMA(em, decay=0.5, update_every=1, async_cpu_thread=False, restore_row_rms=True)
    mem_after = torch.cuda.memory_allocated(gpu_device)
    assert int(mem_after - mem_before) <= 0
    ema.close()
