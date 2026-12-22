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
"""CPU regression tests for `v0.2.0` Track 1 blockers (`RT20-01`..`RT20-05`)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.distributed import ExpertPagedZipSR
from zipsr_adamw.distributed.cpu_offload import _AlignedSlabPool
from zipsr_adamw.distributed.moe_weight_hooks import (
    _offsets_to_topk_index_weights,
    attach_dual_paged_moe_hooks,
)


class _Experts(nn.Module):
    def __init__(self, num_experts: int = 8, d_model: int = 16, d_ff: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_ff, d_model) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * 0.05)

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
        for eid in range(self.gate_up_proj.shape[0]):
            t_idx, k_idx = torch.nonzero(tk_idx == eid, as_tuple=True)
            if t_idx.numel() == 0:
                continue
            x_e = h_2d[t_idx].float()
            gu = x_e @ self.gate_up_proj[eid].float().t()
            h = F.silu(gu[:, : self.d_ff]) * gu[:, self.d_ff :]
            y_e = h @ self.down_proj[eid].float().t()
            out.index_add_(0, t_idx, tk_w[t_idx, k_idx].float().unsqueeze(-1) * y_e)
        return out.to(dtype=hidden_states.dtype).view(orig_shape)


class _TinyMoE(nn.Module):
    def __init__(self, num_experts: int = 8, d_model: int = 16, d_ff: int = 16) -> None:
        super().__init__()
        self.lin = nn.Linear(d_model, d_model, bias=False)
        self.experts = _Experts(num_experts=num_experts, d_model=d_model, d_ff=d_ff)

    def forward(
        self,
        x: torch.Tensor,
        tk_idx: torch.Tensor,
        tk_w: torch.Tensor,
        *,
        use_ckpt: bool = False,
        use_reentrant: bool = False,
    ) -> torch.Tensor:
        h = self.lin(x)
        if use_ckpt:
            h = checkpoint(self.experts, h, tk_idx, tk_w, use_reentrant=use_reentrant)
        else:
            h = self.experts(h, tk_idx, tk_w)
        return h


def _setup_pager(model: nn.Module, **kw: object) -> ExpertPagedZipSR:
    return ExpertPagedZipSR(
        model,
        model=model,
        page_mode="weights_and_states",
        pin_memory=False,
        use_triton=False,
        **kw,  # type: ignore[arg-type]
    )


def test_rt20_01_load_state_dict_invalidates_lru_and_rejects_assign_true() -> None:
    torch.manual_seed(0)
    m = _TinyMoE()
    pager = _setup_pager(m, hot_cache_experts=16, lr=1e-3, weight_decay=0.0)
    x = torch.randn(2, 4, 16)
    tk_idx = torch.zeros(2, 4, 1, dtype=torch.int64)
    tk_w = torch.ones(2, 4, 1)

    # Warm LRU cache.
    _ = m(x, tk_idx, tk_w)
    assert pager._lru_cache.cur_bytes > 0

    sd = m.state_dict()
    sd_new = copy.deepcopy(sd)
    sd_new["experts.gate_up_proj"].fill_(0.5)
    sd_new["experts.down_proj"].fill_(0.5)
    m.load_state_dict(sd_new)
    assert pager._lru_cache.cur_bytes == 0

    # Forward output must reflect loaded 0.5 weights exactly (0.0 diff vs fresh ref).
    y_paged = m(x, tk_idx, tk_w)
    m_ref = _TinyMoE()
    m_ref.load_state_dict(sd_new)
    y_ref = m_ref(x, tk_idx, tk_w)
    assert torch.allclose(y_paged, y_ref, atol=0.0, rtol=0.0)

    # Backward + step must NOT overwrite loaded 0.5 weights with stale cache.
    y_paged.pow(2).mean().backward()
    pager.step()
    gu_mean = float(pager.host_weights[m.experts.gate_up_proj][0].float().mean().item())
    assert abs(gu_mean - 0.5) < 0.05

    # assign=True fails closed clearly.
    with pytest.raises(RuntimeError, match="assign=True"):
        m.load_state_dict(sd_new, assign=True)


def test_rt20_02_autograd_grad_zero_mutation_nan_defer_and_ddp_guard() -> None:
    torch.manual_seed(1)
    m = _TinyMoE()
    pager = _setup_pager(m, lr=1e-2, weight_decay=0.1)
    gu_p = m.experts.gate_up_proj
    gu_orig = pager.host_weights[gu_p].clone()

    x = torch.randn(2, 4, 16, requires_grad=True)
    tk_idx = torch.zeros(2, 4, 1, dtype=torch.int64)
    tk_w = torch.ones(2, 4, 1)
    y = m(x, tk_idx, tk_w)
    gx = torch.autograd.grad(y.sum(), x)[0]
    assert torch.isfinite(gx).all()
    assert gu_p not in pager._pending_sparse_grads
    assert torch.equal(pager.host_weights[gu_p], gu_orig)
    assert pager.host_state.get(gu_p) is None

    # NaN backward must NOT poison host_weights before pager.step(); zero_grad clears it!
    y2 = m(x.detach(), tk_idx, tk_w)
    y2.backward(torch.full_like(y2, float("nan")))
    assert torch.equal(pager.host_weights[gu_p], gu_orig)
    assert gu_p in pager._pending_sparse_grads
    pager.zero_grad(set_to_none=True)
    assert not pager._pending_sparse_grads
    assert not pager._grad_accum_bufs
    assert not pager._layer_micro_step
    pager.step()
    assert torch.equal(pager.host_weights[gu_p], gu_orig)

    # DDP detection fails closed (using monkeypatched class check without initializing NCCL).
    class _FakeDDP(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.module = inner

    orig_ddp = torch.nn.parallel.DistributedDataParallel
    torch.nn.parallel.DistributedDataParallel = _FakeDDP  # type: ignore[misc]
    try:
        with pytest.raises(RuntimeError, match="DistributedDataParallel"):
            attach_dual_paged_moe_hooks(_FakeDDP(_TinyMoE()), pager)
    finally:
        torch.nn.parallel.DistributedDataParallel = orig_ddp  # type: ignore[misc]


def test_rt20_03_use_reentrant_false_pin_hits_and_no_grad_no_poison() -> None:
    torch.manual_seed(2)
    m = _TinyMoE()
    pager = _setup_pager(m, lr=1e-3)
    x = torch.randn(2, 4, 16, requires_grad=True)
    tk_idx = torch.tensor([[[0], [1], [0], [1]], [[0], [1], [0], [1]]])
    tk_w = torch.ones(2, 4, 1)

    # no_grad() eval must NOT poison _ckpt_layers.
    with torch.no_grad():
        _ = m(x.detach(), tk_idx, tk_w)
    assert len(pager._ckpt_layers) == 0

    # Modern default use_reentrant=False checkpoint gets bwd_pin_hits >= 1!
    loss = m(x, tk_idx, tk_w, use_ckpt=True, use_reentrant=False).pow(2).mean()
    loss.backward()
    assert pager.bwd_pin_hits >= 1
    assert pager.max_pinned_layers_seen <= 1
    pager.step()
    assert len(pager._ckpt_layers) == 0
    assert len(pager._bwd_weight_pin) == 0
    assert len(pager._fwd_seen_layers) == 0


def test_rt20_04_auto_bind_bfloat16_alias_router_and_byte_reporting() -> None:
    torch.manual_seed(3)
    m = _TinyMoE()
    # Auto-bind model when passed positionally; accept "bfloat16" alias.
    pager = ExpertPagedZipSR(
        m,
        page_mode="weights_and_states",
        cold_weight_dtype="bfloat16",
        hot_cache_experts=4,
        pin_memory=False,
        use_triton=False,
    )
    from zipsr_adamw.core.runtime_meta import get_expert_pager

    assert pager.cold_weight_dtype == "bf16"
    assert not hasattr(m, "_zipsr_expert_pager")
    assert get_expert_pager(m) is pager
    expected_hw = sum(int(t.numel() * t.element_size()) for t in pager.host_weights.values())
    assert expected_hw > 0

    # model.to(bfloat16) syncs host_weights dtype on next forward!
    m.to(dtype=torch.bfloat16)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    # Negative -1 padding must NOT crash index_select.
    tk_idx = torch.tensor([[[0], [-1], [1], [-1]], [[-1], [0], [-1], [1]]])
    tk_w = torch.tensor([[[1.0], [0.0], [1.0], [0.0]], [[0.0], [1.0], [0.0], [1.0]]])
    out = m(x, tk_idx, tk_w)
    assert torch.isfinite(out).all()
    assert pager.host_weights[m.experts.gate_up_proj].dtype == torch.bfloat16

    rep = pager.report_device_vs_host_bytes()
    assert rep["host_weight_bytes"] == expected_hw // 2  # cast fp32 -> bf16!
    assert rep["param_host_bytes"] >= rep["host_weight_bytes"]
    assert rep["device_lru_bytes"] > 0

    # Missing model with ZipSRAdamW fails closed unless defer_hook_attach=True.
    opt_only = ZipSRAdamW(_TinyMoE(), use_triton=False, expert_chunked_3d=True)
    with pytest.raises(ValueError, match="requires model"):
        ExpertPagedZipSR(opt_only, page_mode="weights_and_states", pin_memory=False)

    # Dropped tail tokens get idx=-1, weight=0.0; non-monotonic offsets raise ValueError.
    idx_o, w_o = _offsets_to_topk_index_weights(6, torch.tensor([2, 4]))
    assert idx_o[4:, 0].tolist() == [-1, -1]
    assert w_o[4:, 0].tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        _offsets_to_topk_index_weights(6, torch.tensor([4, 2]))

    pager.detach_moe_hooks()
    assert not hasattr(m, "_zipsr_expert_pager")
    assert get_expert_pager(m) is None


def test_rt20_05_aligned_slab_pool_protects_pinned_slots_on_resize() -> None:
    pool = _AlignedSlabPool(prefetch_depth=2)
    dev = torch.device("cpu")
    idx0, h0, _d0 = pool.acquire_slot(dev, 4096, need_device=False, use_pin_memory=False)
    v0 = h0.view(torch.float32, (64,))
    v0.fill_(7.0)
    assert h0.cursor > 0

    # Request a much larger slot while idx0 is protected by an active prefetch.
    idx1, h1, _d1 = pool.acquire_slot(
        dev, 65536, slot_idx=0, need_device=False, use_pin_memory=False, pinned_slots={idx0}
    )
    assert idx1 != idx0
    assert h1.cap_bytes >= 65536
    # Slot idx0 MUST NOT be replaced or drained!
    got0 = pool.get_slot(dev, idx0)
    assert got0 is not None and got0[0] is h0
    assert got0[0].cursor == h0.cursor
    assert float(v0[0].item()) == 7.0

    # When ALL slots are pinned, pool grows a fresh slot instead of clobbering either.
    idx2, _h2, _d2 = pool.acquire_slot(
        dev, 4096, need_device=False, use_pin_memory=False, pinned_slots={idx0, idx1}
    )
    assert idx2 not in (idx0, idx1)
    assert pool.get_slot(dev, idx0)[0] is h0  # type: ignore[index]
    assert pool.get_slot(dev, idx1)[0] is h1  # type: ignore[index]
