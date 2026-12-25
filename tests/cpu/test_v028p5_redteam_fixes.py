# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Regression tests covering v0.2.8 patch 5 red-team P0/P1/P2 fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw.core.config import (
    KernelConfig,
    MoEConfig,
    PrecisionConfig,
    format_startup_summary,
    validate_config_matrix,
)
from zipsr_adamw.core.grouping_policy import is_adaln_module, is_moe_router_2d_param
from zipsr_adamw.core.step_cpu import flush_lazy_expert_decay_state, init_moe3d_expert_state
from zipsr_adamw.core.step_dispatch import _try_dispatch_plugin_mt
from zipsr_adamw.delta.apply import _aggregate_energy_metrics
from zipsr_adamw.delta.svd import randomized_svd_lowrank
from zipsr_adamw.grouping import _check_fp32_non_emb_2d_guard, split_zipsr_param_groups
from zipsr_adamw.kernels import triton_moe3d, triton_v3
from zipsr_adamw.kernels.plugin_api import ZipSRFlatArenaKernelBackend, get_backend_v2_capabilities
from zipsr_adamw.runtime.ema import HostPolyakEMA
from zipsr_adamw.runtime.ema.schedules import swa_effective_weight

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_rt1_p0_1_packaging_includes_arch_profiles() -> None:
    assert '"core/arch_profiles.json"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "include src/zipsr_adamw/core/arch_profiles.json" in (
        REPO_ROOT / "MANIFEST.in"
    ).read_text(encoding="utf-8")


def test_rt2_p0_1_moe3d_lr_times_scale_overflow_guard() -> None:
    # CPU reference (both capturable and non-capturable paths) must skip overflow product.
    for cap in (True, False):
        p = nn.Parameter(torch.ones(2, 1, 128, dtype=torch.bfloat16))
        p_init = p.detach().clone()
        g = torch.ones_like(p)
        st = init_moe3d_expert_state(p, weight_mode=1)
        if isinstance(st["expert_steps"], torch.Tensor):
            st["expert_steps"].zero_()
        triton_moe3d.step_moe3d_cpu_ref(
            p,
            g,
            st,
            lr=torch.tensor(1e25, dtype=torch.float32) if cap else 1e25,
            lr_scale=torch.tensor(1e20, dtype=torch.float32),
            weight_decay=0.1,
            lazy_expert_step=True,
            capturable=cap,
        )
        assert torch.isfinite(p).all()
        assert torch.equal(p, p_init)
        assert int(st["expert_steps"].sum().item()) == 0
        ld = float(
            st["log_decay_acc"].item()
            if isinstance(st["log_decay_acc"], torch.Tensor)
            else st["log_decay_acc"]
        )
        assert ld == 0.0
        assert float(st["expert_log_decay_acc"].abs().sum().item()) == 0.0


def test_rt2_p0_2_and_p1_3_triton_moe3d_eager_log_decay_tensor_and_non_aliased_kahan() -> None:
    p = nn.Parameter(torch.ones(2, 1, 128, dtype=torch.bfloat16))
    g = torch.ones_like(p)
    st = init_moe3d_expert_state(p, weight_mode=1)
    assert isinstance(st["log_decay_acc"], torch.Tensor)
    # Direct contract check on error-hint strings (RT2-P2-10D)
    with pytest.raises(NotImplementedError, match="runtime.kernels.triton_delta_epilogue"):
        triton_moe3d.launch_zipsr_moe3d_step(p, g, st, lr=1e-3, epilogue=4)
    with pytest.raises(NotImplementedError, match="runtime.kernels.triton_delta_epilogue"):
        triton_v3.launch_zipsr_single_step(
            p.view(-1),
            g.view(-1),
            st["m_q"].view(-1),
            st["m_scale"].view(-1),
            st["v_q"].view(-1),
            st["v_scale"].view(-1),
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=1e-8,
            weight_decay=0.1,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            base_seed=0,
            epilogue=4,
        )
    with pytest.raises(NotImplementedError, match="runtime.kernels.triton_delta_epilogue"):
        triton_v3.launch_zipsr_multitensor_step(
            {"entries": []},
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=1e-8,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            epilogue=4,
        )


def test_rt2_p0_2_and_p1_3_triton_branch_ast_and_source_contract() -> None:
    src = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "triton_moe3d.py").read_text(
        encoding="utf-8"
    )
    assert 'state["log_decay_acc"] = l_next_f' not in src
    assert "l_raw.fill_(l_next_f)" in src
    assert "torch.tensor(l_next_f, dtype=torch.float32, device=dev)" in src
    assert 'kahan_arg = kahan_buf if kahan_buf is not None else dummies["dummy_i8"]' in src
    assert "eff_prod_t = eff_lr_t * torch.where(" in src
    assert "safe_lr_sc_t" in src


def test_rt3_p1_1_builder_forwards_profile_and_typed_configs() -> None:
    m = nn.Sequential(nn.Linear(128, 128, bias=False))
    b_rl = build_zipsr_adamw(
        m, profile="rlvr_colocated", lr=5e-6, cast_2d_to_bf16=False, use_triton=False
    )
    assert b_rl.optimizer.profile_name == "rlvr_colocated"
    assert b_rl.optimizer.mode == "bf16_sr_noeco"
    assert b_rl.optimizer.emb_state_mode == "fp32"
    assert b_rl.optimizer.use_cautious is False
    assert b_rl.optimizer.defaults["weight_decay"] == 0.0

    b_moe = build_zipsr_adamw(
        m, profile="moe_sparse", lr=1e-3, cast_2d_to_bf16=False, use_triton=False
    )
    assert b_moe.optimizer.expert_chunked_3d is True
    assert b_moe.optimizer.lazy_expert_step is True
    assert b_moe.optimizer.cold_wd_policy == "lazy_exact"

    b_cfg = build_zipsr_adamw(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=9),
        kernel=KernelConfig(use_triton=False, use_l1_lut=False),
        moe=MoEConfig(expert_chunked_3d=True, lazy_expert_step=True),
        cast_2d_to_bf16=False,
    )
    assert b_cfg.optimizer.mode == "bf16_int8_kahan"
    assert b_cfg.optimizer.philox_rounds == 9
    assert b_cfg.optimizer.use_l1_lut is False
    assert b_cfg.optimizer.expert_chunked_3d is True

    with pytest.raises(ValueError, match="Cannot combine profile"):
        build_zipsr_adamw(m, profile="rlvr_colocated", precision=PrecisionConfig())


def test_rt1_p1_2_p1_3_p2_10_config_fail_closed() -> None:
    m = nn.Linear(128, 128, bias=False)
    with pytest.raises(ValueError, match="Cannot combine profile"):
        ZipSRAdamW(m, profile="rlvr_colocated", precision=PrecisionConfig(), use_triton=False)
    with pytest.raises(ValueError, match="Cannot combine profile"):
        ZipSRAdamW(m, profile="moe_sparse", moe=MoEConfig(), use_triton=False)
    with pytest.raises(ValueError, match="Cannot combine profile"):
        ZipSRAdamW(m, preset="rlvr", precision=PrecisionConfig(), use_triton=False)
    for bad_kw in (
        {"weight_decay": None},
        {"philox_rounds": None},
        {"use_triton": None},
        {"m_codebook": None},
        {"cold_wd_policy": None},
        {"block_size": None},
        {"eco_ef_cap": None},
    ):
        with pytest.raises(ValueError, match="cannot be None"):
            ZipSRAdamW(m, profile="llm_pretrain", **bad_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eco_ef_gain must be >= 0.0"):
        validate_config_matrix(mode="bf16_int8_kahan", eco_ef_gain=-0.1)


def test_rt1_p1_4_empty_param_missing_logical_shape_fails_closed() -> None:
    m = nn.Linear(128, 128, bias=False)
    opt = ZipSRAdamW(m, use_triton=False, quiet_startup_summary=True)
    x = torch.randn(1, 128)
    m(x).sum().backward()
    opt.step()
    sd = opt.state_dict()
    sd["zipsr_meta"].pop("param_shapes", None)
    empty_p = nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
    opt2 = ZipSRAdamW(
        [empty_p], use_triton=False, warn_untagged_params=False, quiet_startup_summary=True
    )
    with pytest.raises(ValueError, match="Missing logical shape"):
        opt2.load_state_dict(sd, strict_meta=False, allow_dcp_stripped=True)


def test_rt1_p1_6_short_param_names_not_truncated() -> None:
    p1 = nn.Parameter(torch.zeros(128, 128))
    p2 = nn.Parameter(torch.zeros(128, 128))
    opt = ZipSRAdamW(
        [{"params": [p1, p2], "param_names": ["first"], "fp32_state": True}],
        use_triton=False,
        quiet_startup_summary=True,
    )
    lines = format_startup_summary(opt, profile_name="test")
    assert "total=0.03M" in lines[0]
    ratio = _check_fp32_non_emb_2d_guard(
        [{"params": [p1, p2], "param_names": ["first"], "fp32_state": True}],
        max_ratio=1.0,
        action="ignore",
    )
    assert math.isclose(ratio, 1.0)


def test_rt2_p1_4_p1_5_p1_6_grouping_safety() -> None:
    assert is_moe_router_2d_param("layers.0.attn.gate.weight", torch.zeros(64, 64)) is False
    assert is_moe_router_2d_param("gate.weight", torch.zeros(64, 64)) is False
    assert is_moe_router_2d_param("layers.0.mlp.gate.weight", torch.zeros(8, 256)) is True
    assert is_moe_router_2d_param("layers.0.router.weight", torch.zeros(8, 256)) is True
    assert is_moe_router_2d_param("layers.0.moe.gate", torch.zeros(8, 256)) is True

    # Global shape (not local shard) controls router 2D threshold & FP32-2D guard.
    class _FakeDTensor:
        def __init__(self, local: torch.Tensor, global_shape: tuple[int, ...]) -> None:
            self._local_tensor = local
            self.shape = torch.Size(global_shape)
            self.ndim = len(global_shape)

        def numel(self) -> int:
            return math.prod(self.shape)

    big_dt = _FakeDTensor(torch.zeros(64, 512), (512, 512))
    assert is_moe_router_2d_param("layers.0.mlp.gate.weight", big_dt) is False  # type: ignore[arg-type]
    r_guard = _check_fp32_non_emb_2d_guard(
        [
            {"params": [big_dt], "param_names": ["a"], "fp32_state": True},
            {"params": [torch.zeros(512, 512)], "param_names": ["b"], "fp32_state": False},
        ],
        max_ratio=1.0,
        action="ignore",
    )
    assert math.isclose(r_guard, 0.5)

    class DiTBlockWithAdaLayerNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(128, 128, bias=False)

    assert is_adaln_module(DiTBlockWithAdaLayerNorm()) is False

    class AdaLayerNormWithEmbed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 64)
            self.linear = nn.Linear(64, 64, bias=False)

    class _Wrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = AdaLayerNormWithEmbed()
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(64, 8, bias=False)
            self.a_log = nn.Parameter(torch.zeros(8))

    w = _Wrap()
    _q, _f, emb_ids, norm_ids = split_zipsr_param_groups(
        w, lr=1e-3, promote_dtypes=False, fp32_guard_action="ignore"
    )
    assert id(w.norm.emb.weight) in emb_ids
    assert id(w.norm.emb.weight) not in norm_ids

    q_np, f_np, _e_np, n_np = split_zipsr_param_groups(
        w, lr=1e-3, promote_norms=False, promote_dtypes=False, fp32_guard_action="ignore"
    )
    assert not n_np
    by_nm = {nm: g for g in (q_np + f_np) for nm in g["param_names"]}
    assert by_nm["mlp.gate.weight"]["fp32_state"] is False
    assert by_nm["norm.linear.weight"]["fp32_state"] is False


def test_rt2_p1_7_state_dict_capture_reject_and_lazy_flush_skip() -> None:
    p = nn.Parameter(torch.ones(2, 1, 128, dtype=torch.bfloat16))
    st = init_moe3d_expert_state(p, weight_mode=1)
    st["log_decay_acc"] = torch.tensor(0.0, dtype=torch.float32)
    assert flush_lazy_expert_decay_state(p, st) == 0

    opt = ZipSRAdamW(
        [{"params": [p], "is_moe_grouped": True}],
        weight_decay=0.1,
        min_numel=128,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        use_triton=False,
        quiet_startup_summary=True,
    )
    p.grad = torch.ones_like(p)
    opt.step()
    assert "expert_log_decay_acc" in opt.state[p] and "log_decay_acc" in opt.state[p]
    with patch("zipsr_adamw.optim._is_cuda_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            opt.state_dict()


def test_rt2_p1_8_flat_arena_dispatch_advances_step_and_records_stats() -> None:
    recorded: list[int] = []

    class _FakeMonitor:
        enabled = True

    class _FakeArenaBackend:
        name = "fake_arena"
        priority = 10
        supports_pdl = False
        supports_negative_lr_skip = True
        scalar_abi = "plugin_0d"

        def supports(self, **_kw: Any) -> bool:
            return True

        def step_single(self, **_kw: Any) -> None:
            raise AssertionError("should dispatch flat arena")

        def prepare_flat_arena(
            self, m_items: list[dict[str, Any]], *, device: torch.device | str, is_cap: bool
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any | None
        ]:
            del m_items, is_cap
            return (
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.zeros(1, device=device),
                None,
                None,
                None,
            )

        def step_flat_arena(self, *_args: Any, **_kw: Any) -> None:
            return None

    bk = _FakeArenaBackend()
    assert isinstance(bk, ZipSRFlatArenaKernelBackend)
    assert get_backend_v2_capabilities(bk)["supports_prepare_flat_arena"] is True

    opt = type(
        "O", (), {"_plugin_backend": bk, "_plugin_backend_active": True, "monitor": _FakeMonitor()}
    )()
    step_ok = torch.tensor(0.0)
    step_bad = torch.tensor(0.0)
    m_items = [
        {
            "p_local": torch.zeros(128),
            "g_local": torch.zeros(128),
            "eff_mode": 1,
            "use_cautious": True,
            "lr_t": torch.tensor(1e-3),
            "step_t": step_ok,
            "st": {},
        },
        {
            "p_local": torch.zeros(128),
            "g_local": torch.zeros(128),
            "eff_mode": 1,
            "use_cautious": True,
            "lr_t": torch.tensor(-1.0),
            "step_t": step_bad,
            "st": {},
        },
    ]
    with (
        patch("zipsr_adamw.core.step_dispatch._resolve_plugin_for_call", return_value=bk),
        patch(
            "zipsr_adamw.core.step_dispatch.record_optimizer_step_stats",
            side_effect=lambda *_a, **_k: recorded.append(1),
        ),
    ):
        assert (
            _try_dispatch_plugin_mt(
                opt, m_items, is_cap=True, dev=torch.device("cpu"), stream_key=0
            )
            is True
        )
    assert float(step_ok.item()) == 1.0
    assert float(step_bad.item()) == 0.0
    assert len(recorded) == 2


def test_rt3_p1_4_p1_5_p1_6_p2_11_ema_fixes() -> None:
    m = nn.Linear(64, 64, bias=False)
    for swa_m in ("tail_uniform", "poly_suffix", "inv_lr"):
        ema = HostPolyakEMA(
            m, mode="swa", swa_weight_mode=swa_m, update_every=10, async_cpu_thread=False
        )
        with pytest.raises(ValueError, match="progress/lr source"):
            ema.on_attach(object())
        ema.close()

    ema_tail = HostPolyakEMA(
        m, mode="swa", swa_weight_mode="tail_uniform", update_every=10, async_cpu_thread=False
    )
    fired: list[int] = []
    for step in range(1, 101):
        u = 0.50 if step < 80 else 0.80
        if ema_tail.update(progress=u):
            fired.append(step)
    assert fired == [80, 90, 100]
    assert ema_tail.num_updates == 3
    ema_tail.close()

    for bad_p in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError):
            swa_effective_weight("tail_uniform", 1, None, progress=bad_p)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        swa_effective_weight("inv_lr", 1, None, progress=0.8, lr=float("nan"), lr_max=1e-3)
    with pytest.raises(ValueError):
        swa_effective_weight("inv_lr", 1, None, progress=0.8, lr=0.0, lr_max=float("inf"))

    # Tied embeddings deduplicated in check_host_ram_for_ema precheck.
    class _Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(16, 16)
            self.head = nn.Linear(16, 16, bias=False)
            self.head.weight = self.emb.weight

    seen_ram: list[int] = []
    with patch(
        "zipsr_adamw.runtime.ema.engine.check_host_ram_for_ema", side_effect=seen_ram.append
    ):
        e_tied = HostPolyakEMA(_Tied(), async_cpu_thread=False)
        e_tied.close()
    assert seen_ram == [16 * 16 * 4]


def test_rt3_p2_8_p2_9_delta_subnormal_and_inf_metrics() -> None:
    x = torch.eye(8, dtype=torch.float64) * 5e-324
    _, _, st = randomized_svd_lowrank(x, rank=1)
    assert math.isfinite(st["rho_r"])
    assert math.isclose(st["rho_r"], 0.125, rel_tol=1e-6)

    agg = _aggregate_energy_metrics(
        [
            ("a", 0.5, float("inf"), float("inf"), float("inf")),
            ("b", 0.9, 1.0, 2.0, 1.0),
        ]
    )
    assert math.isfinite(agg["rho_r_global"])
    assert math.isclose(agg["rho_r_global"], 0.5)
    json.dumps(agg, allow_nan=False)


def test_rt1_p1_5_and_rt3_p1_3_docs_synced() -> None:
    for rel in ("llms.txt", "docs/llms.txt", "docs/index.html"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "v0.2.8.4" in txt and "v0.2.8.5" in txt
    pr_dir = REPO_ROOT / "docs" / "upstream_prs"
    for p in sorted(pr_dir.glob("*.md")):
        if p.name == "verl_v1_pr.md":
            continue
        txt = p.read_text(encoding="utf-8")
        assert "v0.2.8` patch `5`" in txt, p.name
        assert "to `v0.2.9` `profile=`" not in txt, p.name
