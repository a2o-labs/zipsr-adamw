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
"""CPU regression tests for async_dcp world_size=1 PG guard, is_norm exemption, and slab bytes."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.distributed.cpu_offload import CPUOffloadZipSR
from zipsr_adamw.distributed.expert_pager import ExpertPagedZipSR
from zipsr_adamw.grouping import split_zipsr_param_groups


def test_async_dcp_world_size_1_skips_gloo_pg_and_forces_no_dist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    new_group_calls: list[dict[str, Any]] = []
    save_calls: list[dict[str, Any]] = []
    async_save_calls: list[dict[str, Any]] = []
    load_calls: list[dict[str, Any]] = []
    fake_pg = object()

    def _fake_new_group(*args: Any, **kwargs: Any) -> object:
        new_group_calls.append({"args": args, "kwargs": kwargs})
        return fake_pg

    def _fake_dcp_save(*args: Any, **kwargs: Any) -> dict[str, Any]:
        save_calls.append({"args": args, "kwargs": kwargs})
        return {}

    def _fake_dcp_async_save(*args: Any, **kwargs: Any) -> Future[Any]:
        async_save_calls.append({"args": args, "kwargs": kwargs})
        fut: Future[Any] = Future()
        fut.set_result({})
        return fut

    def _fake_dcp_load(*args: Any, **kwargs: Any) -> None:
        load_calls.append({"args": args, "kwargs": kwargs})

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "new_group", _fake_new_group)
    monkeypatch.setattr(dist, "destroy_process_group", lambda *_a, **_kw: None)
    monkeypatch.setattr(dcp, "save", _fake_dcp_save)
    monkeypatch.setattr(dcp, "load", _fake_dcp_load)

    # Case 1: world_size=1 under an active distributed PG must NOT call new_group or collectives.
    m1 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    opt1 = ZipSRAdamW(m1.parameters(), lr=1e-3, use_triton=False, quiet_startup_summary=True)
    m1.weight.grad = torch.randn_like(m1.weight)
    opt1.step()

    ad1 = AsyncZipSRCheckpointAdapter(m1, opt1, world_size=1, use_pinned_mem=False)
    try:
        assert new_group_calls == []
        assert ad1._ckpt_pg is None

        # Path 1a: with dist.is_initialized()=True, must NOT call dcp.async_save (CPU-backend assert);
        # route through _bg_save -> dcp.save(..., process_group=None, no_dist=True).
        monkeypatch.setattr(dcp, "async_save", _fake_dcp_async_save, raising=False)
        h_async = ad1.async_save(tmp_path / "ckpt_ws1_async")
        h_async.result(timeout=10)
        assert len(async_save_calls) == 0
        assert len(save_calls) == 1
        assert save_calls[-1]["kwargs"]["no_dist"] is True
        assert save_calls[-1]["kwargs"]["process_group"] is None

        # Path 1a-off: with dist.is_initialized()=False, dcp.async_save is entered safely.
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        h_async_off = ad1.async_save(tmp_path / "ckpt_ws1_async_off")
        h_async_off.result(timeout=10)
        assert len(async_save_calls) == 1
        assert async_save_calls[-1]["kwargs"]["no_dist"] is True
        assert async_save_calls[-1]["kwargs"]["process_group"] is None
        assert len(save_calls) == 1
        monkeypatch.setattr(dist, "is_initialized", lambda: True)

        # Path 1b: thread-pool dcp.save fallback path
        monkeypatch.delattr(dcp, "async_save", raising=False)
        h_fb = ad1.async_save(tmp_path / "ckpt_ws1_fb")
        h_fb.result(timeout=10)
        assert len(save_calls) == 2
        assert save_calls[-1]["kwargs"]["no_dist"] is True
        assert save_calls[-1]["kwargs"]["process_group"] is None

        ad1.load(tmp_path / "ckpt_ws1_fb")
        assert len(load_calls) == 1
        assert load_calls[-1]["kwargs"]["no_dist"] is True
        assert load_calls[-1]["kwargs"]["process_group"] is None
    finally:
        ad1.close()

    # Case 2: world_size=2 without explicit process_group still creates isolated gloo PG.
    m2 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    opt2 = ZipSRAdamW(m2.parameters(), lr=1e-3, use_triton=False, quiet_startup_summary=True)
    m2.weight.grad = torch.randn_like(m2.weight)
    opt2.step()

    ad2 = AsyncZipSRCheckpointAdapter(m2, opt2, world_size=2, use_pinned_mem=False)
    try:
        assert len(new_group_calls) == 1
        assert new_group_calls[0]["kwargs"].get("backend") == "gloo"
        assert ad2._ckpt_pg is fake_pg

        h2 = ad2.async_save(tmp_path / "ckpt_ws2")
        h2.result(timeout=10)
        assert len(save_calls) == 3
        assert save_calls[-1]["kwargs"]["no_dist"] is False
        assert save_calls[-1]["kwargs"]["process_group"] is fake_pg

        ad2.load(tmp_path / "ckpt_ws2")
        assert len(load_calls) == 2
        assert load_calls[-1]["kwargs"]["no_dist"] is False
        assert load_calls[-1]["kwargs"]["process_group"] is fake_pg

        # Explicit no_dist=True on world_size=2 must force eff_pg=None.
        ad2.load(tmp_path / "ckpt_ws2", no_dist=True)
        assert len(load_calls) == 3
        assert load_calls[-1]["kwargs"]["no_dist"] is True
        assert load_calls[-1]["kwargs"]["process_group"] is None
    finally:
        ad2.close()

    # Case 3: world_size=1 with explicit process_group must stay consistent (never pg!=None + no_dist=True).
    explicit_pg = object()
    ad3 = AsyncZipSRCheckpointAdapter(
        m1, opt1, world_size=1, process_group=explicit_pg, use_pinned_mem=False
    )
    try:
        assert ad3._ckpt_pg is explicit_pg
        monkeypatch.setattr(dcp, "async_save", _fake_dcp_async_save, raising=False)
        prev_saves = len(save_calls)
        h3_async = ad3.async_save(tmp_path / "ckpt_ws1_exp_async")
        h3_async.result(timeout=10)
        assert len(async_save_calls) == 1
        assert len(save_calls) == prev_saves + 1
        assert save_calls[-1]["kwargs"]["no_dist"] is False
        assert save_calls[-1]["kwargs"]["process_group"] is explicit_pg

        monkeypatch.delattr(dcp, "async_save", raising=False)
        prev_saves = len(save_calls)
        h3_fb = ad3.async_save(tmp_path / "ckpt_ws1_exp_fb")
        h3_fb.result(timeout=10)
        assert len(save_calls) == prev_saves + 1
        assert save_calls[-1]["kwargs"]["no_dist"] is False
        assert save_calls[-1]["kwargs"]["process_group"] is explicit_pg

        prev_loads = len(load_calls)
        ad3.load(tmp_path / "ckpt_ws1_exp_fb")
        assert len(load_calls) == prev_loads + 1
        assert load_calls[-1]["kwargs"]["no_dist"] is False
        assert load_calls[-1]["kwargs"]["process_group"] is explicit_pg

        # When dist.is_initialized() flips False, eff_pg must be cleared alongside no_dist=True.
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        prev_saves = len(save_calls)
        h3_off = ad3.async_save(tmp_path / "ckpt_ws1_exp_off")
        h3_off.result(timeout=10)
        assert len(save_calls) == prev_saves + 1
        assert save_calls[-1]["kwargs"]["no_dist"] is True
        assert save_calls[-1]["kwargs"]["process_group"] is None

        prev_loads = len(load_calls)
        ad3.load(tmp_path / "ckpt_ws1_exp_off")
        assert len(load_calls) == prev_loads + 1
        assert load_calls[-1]["kwargs"]["no_dist"] is True
        assert load_calls[-1]["kwargs"]["process_group"] is None
    finally:
        ad3.close()

    # Case 4: world_size=1 without _ckpt_pg + explicit process_group on load(no_dist=False).
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    ad4 = AsyncZipSRCheckpointAdapter(m1, opt1, world_size=1, use_pinned_mem=False)
    try:
        prev_loads = len(load_calls)
        ad4.load(tmp_path / "ckpt_ws1_fb", no_dist=False, process_group=explicit_pg)
        assert len(load_calls) == prev_loads + 1
        assert load_calls[-1]["kwargs"]["no_dist"] is False
        assert load_calls[-1]["kwargs"]["process_group"] is explicit_pg
    finally:
        ad4.close()


def test_grouping_is_norm_sets_cautious_exempt_for_unconventional_names() -> None:
    class _WeirdNormModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nn_rmsnorm = nn.RMSNorm(64)
            self.qwen3_norm = nn.RMSNorm(64)
            self.custom_ln = nn.LayerNorm(64)
            self.proj = nn.Linear(64, 64, bias=False)

    model = _WeirdNormModel()
    q_grps, f_grps, _, _ = split_zipsr_param_groups(
        model, lr=1e-3, weight_decay=0.01, promote_dtypes=False
    )
    by_name: dict[str, dict[str, Any]] = {}
    for g in q_grps + f_grps:
        for nm in g["param_names"]:
            by_name[nm] = g

    for norm_param in (
        "nn_rmsnorm.weight",
        "qwen3_norm.weight",
        "custom_ln.weight",
        "custom_ln.bias",
    ):
        g = by_name[norm_param]
        assert g["zipsr_norm"] is True, norm_param
        assert g["fp32_state"] is True, norm_param
        assert g["cautious_exempt"] is True, norm_param

    proj_g = by_name["proj.weight"]
    assert proj_g["zipsr_norm"] is False
    assert proj_g["fp32_state"] is False
    assert proj_g["cautious_exempt"] is False


def test_cpu_offload_and_pager_report_persistent_state_device_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
    base_opt = ZipSRAdamW(model.parameters(), lr=1e-3, use_triton=False, quiet_startup_summary=True)
    off = CPUOffloadZipSR(base_opt, pin_memory=False)
    try:
        model.weight.grad = torch.randn_like(model.weight)
        off.step()
        monkeypatch.setattr(off._slab_pool, "device_bytes", lambda: 3358720)
        rep = off.report_device_vs_host_bytes()
        assert rep["device_slab_bytes"] == 3358720
        assert rep["state_device_bytes"] == 3358720
        assert rep["persistent_state_device_bytes"] == 0
        assert rep["persistent_state_device_bytes"] == (
            rep["state_device_bytes"] - rep["device_slab_bytes"]
        )
        # Non-zero base_optimizer.state device bytes must flow into persistent_state_device_bytes.
        base_opt.state[model.weight]["mock_dev_buf"] = torch.zeros(1024, dtype=torch.float32)
        rep_nz = off.report_device_vs_host_bytes()
        assert rep_nz["device_slab_bytes"] == 3358720
        assert rep_nz["state_device_bytes"] == 3358720 + 4096
        assert rep_nz["persistent_state_device_bytes"] == 4096
        assert rep_nz["persistent_state_device_bytes"] == (
            rep_nz["state_device_bytes"] - rep_nz["device_slab_bytes"]
        )
    finally:
        off.close()

    class _TinyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.randn(4, 32, 64, dtype=torch.bfloat16) * 0.02)

    moe = _TinyMoE()
    opt_m = ZipSRAdamW(
        [{"params": [moe.experts], "is_moe_grouped": True, "param_names": ["experts"]}],
        profile="moe_sparse",
        lr=1e-3,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        quiet_startup_summary=True,
    )
    with ExpertPagedZipSR(
        opt_m,
        page_mode="states_only",
        model=moe,
        lazy_expert_step=True,
        pin_memory=False,
        hot_cache_experts=0,
        strict_ram_budget=False,
    ) as pager:
        moe.experts.grad = torch.randn_like(moe.experts) * 0.05
        pager.step()
        monkeypatch.setattr(pager._slab_pool, "device_bytes", lambda: 3358720)
        rep_p = pager.report_device_vs_host_bytes()
        assert rep_p["device_slab_bytes"] == 3358720
        assert rep_p["device_lru_bytes"] == 0
        assert rep_p["state_device_bytes"] == 3358720
        assert rep_p["persistent_state_device_bytes"] == 0

        # Non-zero device_lru_bytes + base_optimizer.state device bytes must preserve invariant.
        opt_m.state[moe.experts]["mock_dev_buf"] = torch.zeros(1024, dtype=torch.float32)
        monkeypatch.setattr(pager._lru_cache, "cur_bytes", 65536)
        rep_p_nz = pager.report_device_vs_host_bytes()
        assert rep_p_nz["device_slab_bytes"] == 3358720
        assert rep_p_nz["device_lru_bytes"] == 65536
        assert rep_p_nz["state_device_bytes"] == 3358720 + 4096 + 65536
        assert rep_p_nz["persistent_state_device_bytes"] == 4096 + 65536
        assert rep_p_nz["persistent_state_device_bytes"] == (
            rep_p_nz["state_device_bytes"] - rep_p_nz["device_slab_bytes"]
        )
