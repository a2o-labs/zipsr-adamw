# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""CPU regression tests for typed Configs, 5 profiles, Keep-7-Default, weights_only=True & DCP."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.config import (
    PROFILE_SPECS,
    KernelConfig,
    MoEConfig,
    PrecisionConfig,
    validate_config_matrix,
)


def _walk_has_dataclass(obj: Any) -> bool:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return True
    if isinstance(obj, dict):
        return any(_walk_has_dataclass(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_walk_has_dataclass(v) for v in obj)
    return False


def test_five_profiles_keep7_default_and_rlvr_safety() -> None:
    expected = {"llm_pretrain", "llm_sft", "vla_continuous", "rlvr_colocated", "moe_sparse"}
    assert set(PROFILE_SPECS.keys()) == expected
    assert PrecisionConfig().philox_rounds == 7
    for name, spec in PROFILE_SPECS.items():
        assert spec["philox_rounds"] == 7, f"{name} must keep philox_rounds=7"
    m = nn.Linear(128, 128, bias=False)
    o_rl = ZipSRAdamW(m, profile="rlvr_colocated", use_triton=False, quiet_startup_summary=True)
    assert o_rl.mode == "bf16_sr_noeco"
    assert o_rl.emb_state_mode == "fp32"
    assert o_rl.use_cautious is False
    assert o_rl.defaults["weight_decay"] == 0.0
    assert o_rl.philox_rounds == 7

    o_moe = ZipSRAdamW(m, profile="moe_sparse", use_triton=False, quiet_startup_summary=True)
    assert o_moe.expert_chunked_3d is True
    assert o_moe.lazy_expert_step is True
    assert o_moe.cold_wd_policy == "lazy_exact"
    assert o_moe.philox_rounds == 7

    with pytest.warns(UserWarning, match="bf16_int8_kahan"):
        ZipSRAdamW(m, lr=1e-5, profile="llm_sft", use_triton=False, quiet_startup_summary=True)
    with pytest.warns(UserWarning, match="HostPolyakEMA"):
        ZipSRAdamW(m, profile="vla_continuous", use_triton=False, quiet_startup_summary=True)


def test_config_precedence_conflicts_and_matrix_validation() -> None:
    m = nn.Linear(128, 128, bias=False)
    o_ovr = ZipSRAdamW(
        m, profile="rlvr_colocated", use_cautious=True, use_triton=False, quiet_startup_summary=True
    )
    assert o_ovr.use_cautious is True

    o_cfg = ZipSRAdamW(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=10),
        kernel=KernelConfig(use_triton=False, use_l1_lut=False),
        moe=MoEConfig(expert_chunked_3d=True, lazy_expert_step=True),
        quiet_startup_summary=True,
    )
    assert o_cfg.mode == "bf16_int8_kahan"
    assert o_cfg.philox_rounds == 10
    assert o_cfg.use_l1_lut is False
    assert o_cfg.expert_chunked_3d is True

    with pytest.raises(ValueError, match="Conflicting mode"):
        ZipSRAdamW(
            m,
            precision=PrecisionConfig(mode="bf16_int8_kahan"),
            mode="bf16_sr_noeco",
            use_triton=False,
        )
    with pytest.raises(ValueError, match="Conflicting philox_rounds"):
        ZipSRAdamW(
            m,
            precision=PrecisionConfig(philox_rounds=10),
            philox_rounds=7,
            use_triton=False,
        )
    with pytest.raises(ValueError, match="Cannot combine profile"):
        ZipSRAdamW(m, profile="rlvr_colocated", preset="rlvr", use_triton=False)
    with pytest.raises(ValueError, match="m_codebook='nf4'"):
        validate_config_matrix(m_codebook="dyn_signed", fp8_epilogue=True)
    with pytest.raises(ValueError, match="BF16 weight modes"):
        validate_config_matrix(weight_mode=0, epilogue=4)
    with pytest.raises(ValueError, match="lagged_global_clip"):
        validate_config_matrix(step_in_backward=True, max_grad_norm=1.0, lagged_global_clip=False)


def test_weights_only_and_dcp_flatten_roundtrip(tmp_path: Path) -> None:
    m = nn.Sequential(nn.Linear(128, 128, bias=False), nn.Linear(128, 64, bias=False)).to(
        torch.bfloat16
    )
    opt = ZipSRAdamW(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=7),
        kernel=KernelConfig(use_triton=False),
        quiet_startup_summary=True,
    )
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    m(x).sum().backward()
    opt.step()

    sd = opt.state_dict()
    assert not _walk_has_dataclass(sd["param_groups"])
    assert not _walk_has_dataclass(sd["zipsr_meta"])
    assert "param_shapes" in sd["zipsr_meta"]
    for st in sd["state"].values():
        assert "param_shape" not in st
        for v in st.values():
            assert isinstance(v, (torch.Tensor, int, float))
    for shapes in sd["zipsr_meta"]["param_shapes"].values():
        assert isinstance(shapes, list) and all(isinstance(d, int) for d in shapes)

    # Zero custom add_safe_globals required for packed state_dict under weights_only=True.
    ckpt = tmp_path / "opt_packed.pt"
    torch.save(sd, ckpt)
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    opt2 = ZipSRAdamW(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=7),
        kernel=KernelConfig(use_triton=False),
        quiet_startup_summary=True,
    )
    opt2.load_state_dict(loaded)

    # PyTorch DCP get_optimizer_state_dict with flatten_optimizer_state_dict=True and False.
    try:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_optimizer_state_dict,
        )
    except Exception:
        pytest.skip("torch.distributed.checkpoint.state_dict unavailable")
    for flat in (True, False):
        dcp_sd = get_optimizer_state_dict(
            m, opt, options=StateDictOptions(flatten_optimizer_state_dict=flat)
        )
        assert isinstance(dcp_sd, dict)
