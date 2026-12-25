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
"""CPU regression suite for `M2.1` (`ExpertPagedZipSR(page_mode="weights_and_states")`)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.distributed import ExpertPagedZipSR
from zipsr_adamw.distributed.cpu_offload import SLAB_ALIGNMENT_BYTES


class _MockQwen3MoeExperts(nn.Module):
    """Minimal `Qwen3MoeExperts`-style 3D MoE module (`gate_up_proj [E, 2F, D]`, `down_proj [E, D, F]`)."""

    def __init__(
        self,
        num_experts: int = 8,
        d_model: int = 16,
        d_ff: int = 16,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, 2 * d_ff, d_model, dtype=dtype) * 0.1
        )
        self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_ff, dtype=dtype) * 0.1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        h_2d = hidden_states.reshape(-1, self.d_model)
        tk_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        tk_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(h_2d, dtype=torch.float32)
        for eid in range(self.num_experts):
            t_idx, k_idx = torch.nonzero(tk_idx == eid, as_tuple=True)
            if t_idx.numel() == 0:
                continue
            x_e = h_2d[t_idx].float()
            gu = x_e @ self.gate_up_proj[eid].float().t()
            g, u = gu[:, : self.d_ff], gu[:, self.d_ff :]
            y_e = (F.silu(g) * u) @ self.down_proj[eid].float().t()
            out.index_add_(0, t_idx, tk_w[t_idx, k_idx].float().unsqueeze(-1) * y_e)
        return out.to(dtype=hidden_states.dtype).view(orig_shape)


class _TinyMoEModel(nn.Module):
    def __init__(self, num_experts: int = 8, d_model: int = 16, d_ff: int = 16) -> None:
        super().__init__()
        self.proj_in = nn.Linear(d_model, d_model, bias=False)
        self.experts = _MockQwen3MoeExperts(num_experts=num_experts, d_model=d_model, d_ff=d_ff)
        self.proj_out = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        h = self.proj_in(x)
        if use_ckpt:
            h = checkpoint(self.experts, h, top_k_index, top_k_weights, use_reentrant=True)
        else:
            h = self.experts(h, top_k_index, top_k_weights)
        return self.proj_out(h)


def _make_dual_pager(
    model: nn.Module,
    *,
    lr: float = 5e-3,
    weight_decay: float = 0.1,
    hot_cache_experts: int = 0,
    grad_accum: int = 1,
    host_ram_budget_gb: float = 112.0,
) -> tuple[ZipSRAdamW, ExpertPagedZipSR]:
    opt = ZipSRAdamW(
        model,
        lr=lr,
        weight_decay=weight_decay,
        mode="bf16_sr_noeco",
        use_triton=False,
        expert_chunked_3d=True,
    )
    pager = ExpertPagedZipSR(
        opt,
        page_mode="weights_and_states",
        model=model,
        cold_weight_dtype="bf16",
        hot_cache_experts=hot_cache_experts,
        grad_accum=grad_accum,
        host_ram_budget_gb=host_ram_budget_gb,
        pin_memory=False,
    )
    return opt, pager


def test_sentinel_alignment_cold_invariance_state_dict_and_detach() -> None:
    torch.manual_seed(7)
    model = _TinyMoEModel(num_experts=8, d_model=16, d_ff=16)
    gu_orig = model.experts.gate_up_proj.detach().clone()
    dn_orig = model.experts.down_proj.detach().clone()

    _opt, pager = _make_dual_pager(model, lr=5e-3, weight_decay=0.2)
    gu_p = model.experts.gate_up_proj
    dn_p = model.experts.down_proj
    assert gu_p.data.numel() == 0
    assert dn_p.data.numel() == 0
    assert pager.host_weights[gu_p].shape == gu_orig.shape
    assert pager.host_weights[dn_p].shape == dn_orig.shape
    assert pager.host_weights[gu_p].data_ptr() % SLAB_ALIGNMENT_BYTES == 0
    assert pager.host_weights[dn_p].data_ptr() % SLAB_ALIGNMENT_BYTES == 0

    # Route ONLY experts [0, 2]; experts [1, 3, 4, 5, 6, 7] MUST remain strictly cold!
    x = torch.randn(2, 4, 16)
    tk_idx = torch.tensor([[[0, 2], [2, 0], [0, 2], [2, 0]], [[0, 2], [0, 2], [2, 0], [2, 0]]])
    tk_w = torch.full((2, 4, 2), 0.5)
    loss = model(x, tk_idx, tk_w).pow(2).mean()
    loss.backward()
    # RT20-02: backward queues sparse pending grads; weights stay untouched until pager.step().
    assert torch.equal(pager.host_weights[gu_p], gu_orig)
    assert torch.equal(pager.host_weights[dn_p], dn_orig)
    pager.step()

    # Active experts updated; cold experts bit-exact 0.0 diff & step == 0!
    gu_st = pager.host_state[gu_p]
    dn_st = pager.host_state[dn_p]
    for cold_e in (1, 3, 4, 5, 6, 7):
        assert int(gu_st["expert_steps"][cold_e].item()) == 0
        assert int(dn_st["expert_steps"][cold_e].item()) == 0
        assert torch.equal(pager.host_weights[gu_p][cold_e], gu_orig[cold_e])
        assert torch.equal(pager.host_weights[dn_p][cold_e], dn_orig[cold_e])
    for hot_e in (0, 2):
        assert int(gu_st["expert_steps"][hot_e].item()) == 1
        assert int(dn_st["expert_steps"][hot_e].item()) == 1
        assert not torch.equal(pager.host_weights[gu_p][hot_e], gu_orig[hot_e])

    # model.state_dict() substitutes full [E, ...] host weights (NOT 0-element sentinels!).
    sd = model.state_dict()
    assert sd["experts.gate_up_proj"].shape == gu_orig.shape
    assert sd["experts.down_proj"].shape == dn_orig.shape
    assert torch.equal(sd["experts.gate_up_proj"], pager.host_weights[gu_p])

    # load_state_dict copies full weights back into host storage cleanly.
    perturbed = copy.deepcopy(sd)
    perturbed["experts.gate_up_proj"].fill_(0.25)
    model.load_state_dict(perturbed)
    assert torch.allclose(pager.host_weights[gu_p], torch.full_like(gu_orig, 0.25))

    # detach() cleanly restores full parameters on device.
    pager.detach_moe_hooks()
    assert model.experts.gate_up_proj.shape == gu_orig.shape
    assert model.experts.down_proj.shape == dn_orig.shape
    assert torch.allclose(model.experts.gate_up_proj.data, torch.full_like(gu_orig, 0.25))


def test_forward_backward_parity_and_monotonic_loss_decrease() -> None:
    torch.manual_seed(13)
    ref_model = _TinyMoEModel(num_experts=6, d_model=16, d_ff=16)
    paged_model = copy.deepcopy(ref_model)
    x = torch.randn(2, 5, 16)
    target = torch.zeros_like(x)
    tk_idx = torch.tensor(
        [[[0, 1], [1, 2], [2, 3], [0, 3], [1, 3]], [[0, 2], [1, 2], [0, 1], [2, 3], [0, 3]]]
    )
    tk_w = torch.full((2, 5, 2), 0.5)

    # Exact forward + input-grad parity before stepping.
    x_ref = x.clone().requires_grad_(True)
    x_pag = x.clone().requires_grad_(True)
    y_ref = ref_model(x_ref, tk_idx, tk_w)
    _opt, pager = _make_dual_pager(paged_model, lr=2e-2, weight_decay=0.0)
    y_pag = paged_model(x_pag, tk_idx, tk_w)
    assert torch.allclose(y_ref, y_pag, atol=1e-5, rtol=1e-5)

    y_ref.pow(2).mean().backward()
    y_pag.pow(2).mean().backward()
    assert torch.allclose(x_ref.grad, x_pag.grad, atol=1e-5, rtol=1e-5)

    # 10-step convergence (0 NaN, monotonic decrease).
    losses: list[float] = []
    for _ in range(10):
        loss = (paged_model(x, tk_idx, tk_w) - target).pow(2).mean()
        assert torch.isfinite(loss).item()
        losses.append(float(loss.item()))
        loss.backward()
        pager.step()
        pager.zero_grad(set_to_none=True)
    assert losses[-1] < losses[0]
    assert all(losses[i + 1] <= losses[i] + 1e-4 for i in range(len(losses) - 1))


def test_grad_ckpt_double_forward_and_lru_cache_and_grad_accum() -> None:
    torch.manual_seed(21)
    x = torch.randn(2, 4, 16, requires_grad=True)
    tk_idx = torch.tensor([[[0, 1], [0, 1], [2, 3], [2, 3]], [[0, 1], [2, 3], [0, 1], [2, 3]]])
    tk_w = torch.full((2, 4, 2), 0.5)

    # 1) grad_ckpt=True keeps max_pinned_layers_seen <= 1 and registers bwd_pin_hits > 0.
    m_ckpt = _TinyMoEModel(num_experts=8, d_model=16, d_ff=16)
    _opt_c, p_ckpt = _make_dual_pager(m_ckpt, lr=1e-2)
    loss = m_ckpt(x, tk_idx, tk_w, use_ckpt=True).pow(2).mean()
    loss.backward()
    st_c = p_ckpt.report_expert_paging_stats()
    assert st_c["max_pinned_layers_seen"] <= 1
    assert st_c["bwd_pin_hits"] >= 1

    # 2) hot_cache_experts > 0 produces lru_hits > 0 and lowers weight_bytes_transferred.
    m_cold = _TinyMoEModel(num_experts=8, d_model=16, d_ff=16)
    m_hot = copy.deepcopy(m_cold)
    _oc, p_no_lru = _make_dual_pager(m_cold, hot_cache_experts=0)
    _oh, p_lru = _make_dual_pager(m_hot, hot_cache_experts=16)
    for _ in range(3):
        m_cold(x.detach(), tk_idx, tk_w).pow(2).mean().backward()
        m_hot(x.detach(), tk_idx, tk_w).pow(2).mean().backward()
    s_no = p_no_lru.report_expert_paging_stats()
    s_lru = p_lru.report_expert_paging_stats()
    assert s_lru["lru_hits"] > 0
    assert s_lru["weight_bytes_transferred"] < s_no["weight_bytes_transferred"]
    assert s_lru["device_lru_bytes"] > 0
    assert s_lru["host_weight_bytes"] > 0

    # 3) grad_accum=2 defers updates from microstep 0 -> microstep 1!
    m_ga = _TinyMoEModel(num_experts=8, d_model=16, d_ff=16)
    gu_orig = m_ga.experts.gate_up_proj.detach().clone()
    _og, p_ga = _make_dual_pager(m_ga, grad_accum=2, lr=1e-2)
    (m_ga(x.detach(), tk_idx, tk_w).pow(2).mean() * 0.5).backward()
    assert p_ga.host_state.get(m_ga.experts.gate_up_proj) is None
    assert torch.equal(p_ga.host_weights[m_ga.experts.gate_up_proj], gu_orig)

    (m_ga(x.detach(), tk_idx, tk_w).pow(2).mean() * 0.5).backward()
    assert torch.equal(p_ga.host_weights[m_ga.experts.gate_up_proj], gu_orig)
    p_ga.step()
    assert int(p_ga.host_state[m_ga.experts.gate_up_proj]["expert_steps"][0].item()) == 1
    assert not torch.equal(p_ga.host_weights[m_ga.experts.gate_up_proj][0], gu_orig[0])
    assert torch.equal(p_ga.host_weights[m_ga.experts.gate_up_proj][7], gu_orig[7])


def test_fail_closed_ram_budget_and_fp8_disabled() -> None:
    m = _TinyMoEModel(num_experts=8, d_model=16, d_ff=16)
    opt = ZipSRAdamW(m, use_triton=False, expert_chunked_3d=True)
    with (
        pytest.raises(ValueError, match="BF16 cold weights"),
        pytest.warns(FutureWarning, match="v0.4"),
    ):
        ExpertPagedZipSR(
            opt,
            page_mode="weights_and_states",
            model=m,
            cold_weight_dtype="fp8_e4m3",
            pin_memory=False,
        )
    with pytest.raises(MemoryError, match="weights="):
        ExpertPagedZipSR(
            opt, page_mode="weights_and_states", model=m, host_ram_budget_gb=1e-9, pin_memory=False
        )
