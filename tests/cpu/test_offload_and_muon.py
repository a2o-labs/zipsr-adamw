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
"""CPU unit tests for v0.2 preview modules: `CPUOffloadZipSR` and `MuonWithZipSRAux`."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import (
    CPUOffloadZipSR,
    MuonWithZipSRAux,
    ZipSRAdamW,
    ZipsrEmb32StepController,
    build_zipsr_adamw,
    newton_schulz_5,
    split_muon_and_zipsr_param_groups,
)
from zipsr_adamw.distributed import CPUOffloadZipSR as DistCPUOffloadZipSR
from zipsr_adamw.integrations import MuonWithZipSRAux as IntMuonWithZipSRAux


def test_exports_and_7b_budget_estimate() -> None:
    assert CPUOffloadZipSR is DistCPUOffloadZipSR
    assert MuonWithZipSRAux is IntMuonWithZipSRAux
    est = CPUOffloadZipSR.estimate_offload_bytes(7_000_000_000, weight_bpp=2.0, state_bpp=1.0625)
    assert est["state_device_gib"] == 0.0
    assert est["weight_device_gb"] == pytest.approx(14.0, abs=1e-6)
    assert est["state_host_gb"] == pytest.approx(7.4375, abs=1e-4)


def test_cpu_offload_isolation_parity_step_in_backward_and_state_dict() -> None:
    torch.manual_seed(123)
    m_ref = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    m_off = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    m_off.load_state_dict(m_ref.state_dict())

    opt_ref = ZipSRAdamW(m_ref.parameters(), lr=1e-2, weight_decay=0.05, use_triton=False)
    opt_off = CPUOffloadZipSR(
        m_off.parameters(), lr=1e-2, weight_decay=0.05, use_triton=False, pin_memory=True
    )

    for s in range(10):
        x = torch.randn(
            4, 64, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(500 + s)
        )
        m_ref(x).float().pow(2).mean().backward()
        opt_ref.step()
        opt_ref.zero_grad(set_to_none=True)

        m_off(x).float().pow(2).mean().backward()
        opt_off.step()
        opt_off.zero_grad(set_to_none=True)

        assert len(opt_off.base_optimizer.state) == 0

    assert torch.equal(m_ref.weight, m_off.weight)

    acct = opt_off.report_device_vs_host_bytes()
    assert acct["state_device_bytes"] == 0
    assert acct["state_host_bytes"] == 2048 + 2048 + 32 * 4 + 32 * 4
    assert acct["num_host_state_params"] == 1

    # Schema v2 state_dict roundtrip stays host-resident
    sd = opt_off.state_dict()
    assert sd["zipsr_meta"]["schema_version"] == 2
    m_res = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    m_res.load_state_dict(m_off.state_dict())
    opt_res = CPUOffloadZipSR(m_res.parameters(), lr=1e-2, weight_decay=0.05, use_triton=False)
    opt_res.load_state_dict(sd)
    assert len(opt_res.base_optimizer.state) == 0
    assert opt_res.report_device_vs_host_bytes()["state_host_bytes"] == acct["state_host_bytes"]

    x_next = torch.randn(4, 64, dtype=torch.bfloat16)
    m_off(x_next).float().pow(2).mean().backward()
    opt_off.step()
    m_res(x_next).float().pow(2).mean().backward()
    opt_res.step()
    assert torch.equal(m_off.weight, m_res.weight)

    # Subclass state accounting
    p_sub = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_sub = CPUOffloadZipSR([p_sub], lr=1e-3, state_format="subclass", use_triton=False)
    p_sub.grad = torch.randn_like(p_sub)
    opt_sub.step()
    acct_sub = opt_sub.report_device_vs_host_bytes()
    assert acct_sub["state_device_bytes"] == 0
    assert acct_sub["state_host_bytes"] == 2048 + 2048 + 32 * 4 + 32 * 4

    # step_single_param + ZipsrEmb32StepController(step_in_backward=True)
    m_sib = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    w_init = m_sib.weight.detach().clone()
    b_sib = build_zipsr_adamw(m_sib, lr=1e-2, use_triton=False, create_step_controller=False)
    off_sib = CPUOffloadZipSR(b_sib.optimizer, pin_memory=True)
    ctl = ZipsrEmb32StepController(m_sib, off_sib, step_in_backward=True)  # type: ignore[arg-type]
    m_sib(torch.randn(2, 64, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    ctl.step()
    assert float((m_sib.weight.float() - w_init.float()).abs().max().item()) > 0.0
    assert len(off_sib.base_optimizer.state) == 0


def test_newton_schulz_5_orthogonalization_wide_and_tall() -> None:
    torch.manual_seed(7)
    for shape in ((32, 64), (64, 32)):
        g = torch.randn(*shape, dtype=torch.float32)
        ortho = newton_schulz_5(g, steps=5)
        assert ortho.shape == shape
        svals = torch.linalg.svdvals(ortho)
        assert float(svals.min().item()) > 0.65
        assert float(svals.max().item()) < 1.35


class _MiniTransformerMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(128, 64)
        self.norm = nn.RMSNorm(64)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(64, 4, bias=False)
        self.mlp.gate_proj = nn.Linear(64, 128, bias=False)
        self.mlp.up_proj = nn.Linear(64, 128, bias=False)
        self.mlp.down_proj = nn.Linear(128, 64, bias=False)
        self.experts_w1 = nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16))
        self.lm_head = nn.Linear(64, 128, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.embed_tokens(idx)).to(dtype=self.mlp.gate_proj.weight.dtype)
        gate_w = (
            self.mlp.gate(h.to(dtype=self.mlp.gate.weight.dtype))
            .mean(dim=-1, keepdim=True)
            .to(dtype=h.dtype)
        )
        h_ff = torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
        out = self.mlp.down_proj(h_ff) + gate_w * 0.0 + self.experts_w1.sum() * 0.0
        return self.lm_head(out.to(dtype=self.lm_head.weight.dtype)).float()


def test_muon_with_zipsr_aux_grouping_convergence_lr_and_resume() -> None:
    torch.manual_seed(42)
    m = _MiniTransformerMoE()
    for mod in (m.mlp.gate_proj, m.mlp.up_proj, m.mlp.down_proj, m.mlp.gate, m.lm_head):
        mod.weight.data = mod.weight.data.to(dtype=torch.bfloat16)

    muon_grps, aux_grps, _emb_ids, _norm_ids = split_muon_and_zipsr_param_groups(m)
    muon_names = set(muon_grps[0]["param_names"])
    aux_names = {n for g in aux_grps for n in g["param_names"]}

    assert muon_names == {
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    }
    assert {
        "embed_tokens.weight",
        "norm.weight",
        "mlp.gate.weight",
        "experts_w1",
        "lm_head.weight",
    }.issubset(aux_names)

    opt = MuonWithZipSRAux(m, muon_lr=0.05, aux_lr=5e-3, weight_decay=0.01, use_triton=False)
    assert opt.aux_optimizer.emb_state_fp32 is False
    assert opt.aux_optimizer.cautious_2d_only is True

    # LRScheduler passthrough by live group-dict reference
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    init_muon_lr = opt._muon_groups[0]["lr"]
    init_aux_lr = opt.aux_optimizer.param_groups[0]["lr"]

    m_clone = _MiniTransformerMoE()
    for mod in (
        m_clone.mlp.gate_proj,
        m_clone.mlp.up_proj,
        m_clone.mlp.down_proj,
        m_clone.mlp.gate,
        m_clone.lm_head,
    ):
        mod.weight.data = mod.weight.data.to(dtype=torch.bfloat16)
    m_clone.load_state_dict(m.state_dict())
    opt_clone = MuonWithZipSRAux(
        m_clone, muon_lr=0.05, aux_lr=5e-3, weight_decay=0.01, use_triton=False
    )

    idx = torch.randint(0, 128, (2, 8))
    loss_first = None
    loss_last = None
    saved_sd: dict[str, Any] | None = None
    for s in range(10):
        loss = m(idx).pow(2).mean()
        if s == 0:
            loss_first = float(loss.item())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        loss_last = float(loss.item())
        if s == 4:
            saved_sd = opt.state_dict()
            assert "muon" in saved_sd and "aux" in saved_sd
            assert saved_sd["aux"]["zipsr_meta"]["schema_version"] == 2
            opt_clone.load_state_dict(saved_sd)
            m_clone.load_state_dict(m.state_dict())

    assert opt._muon_groups[0]["lr"] == pytest.approx(init_muon_lr * 0.25)
    assert opt.aux_optimizer.param_groups[0]["lr"] == pytest.approx(init_aux_lr * 0.25)
    assert loss_first is not None and loss_last is not None and loss_last < loss_first

    # Post-resume parity check after aligning both model weights and optimizer state at step 10
    assert saved_sd is not None
    m_clone.load_state_dict(m.state_dict())
    opt_c2 = MuonWithZipSRAux(
        m_clone, muon_lr=0.05, aux_lr=5e-3, weight_decay=0.01, use_triton=False
    )
    opt_c2.load_state_dict(opt.state_dict())
    x2 = torch.randint(0, 128, (2, 8))
    m(x2).pow(2).mean().backward()
    opt.step()
    m_clone(x2).pow(2).mean().backward()
    opt_c2.step()
    for p1, p2 in zip(m.parameters(), m_clone.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_muon_with_zipsr_aux_external_muon_passthrough() -> None:
    calls: dict[str, int] = {"step": 0, "zero_grad": 0, "state_dict": 0, "load_state_dict": 0}

    class _FakeMuon:
        def __init__(self, groups: list[dict[str, Any]]) -> None:
            self.param_groups = groups
            self.loaded = False

        def step(self) -> None:
            calls["step"] += 1
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        p.data.add_(p.grad, alpha=-g["lr"])

        def zero_grad(self, set_to_none: bool = True) -> None:
            calls["zero_grad"] += 1
            for g in self.param_groups:
                for p in g["params"]:
                    if set_to_none:
                        p.grad = None
                    elif p.grad is not None:
                        p.grad.zero_()

        def state_dict(self) -> dict[str, Any]:
            calls["state_dict"] += 1
            return {"tag": "fake_muon"}

        def load_state_dict(self, sd: dict[str, Any]) -> None:
            calls["load_state_dict"] += 1
            self.loaded = sd.get("tag") == "fake_muon"

    m = _MiniTransformerMoE()
    for mod in (m.mlp.gate_proj, m.mlp.up_proj, m.mlp.down_proj, m.mlp.gate, m.lm_head):
        mod.weight.data = mod.weight.data.to(dtype=torch.bfloat16)

    opt = MuonWithZipSRAux(
        m,
        muon_lr=0.01,
        aux_lr=1e-3,
        use_triton=False,
        muon_optimizer_factory=lambda groups: _FakeMuon(groups),
    )
    assert opt.external_muon is not None
    opt.param_groups[0]["lr"] = 0.02
    assert opt.external_muon.param_groups[0]["lr"] == pytest.approx(0.02)

    m(torch.randint(0, 128, (2, 8))).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    sd = opt.state_dict()
    opt.load_state_dict(sd)

    assert calls == {"step": 1, "zero_grad": 1, "state_dict": 1, "load_state_dict": 1}
    assert opt.external_muon.loaded is True
