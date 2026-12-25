# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""CPU regression tests for FSDP2 MRO unwrapping, nn.RMSNorm, 2D MoE router, FLUX guard, 3-line summary."""

from __future__ import annotations

import logging

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.grouping_policy import is_1d_norm_module, is_adaln_module
from zipsr_adamw.grouping import split_zipsr_param_groups


class _FSDPModule(nn.Module):
    pass


class _Qwen3RMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))


class _AdaLayerNormZero(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d, d * 6, bias=True)
        self.norm = nn.LayerNorm(d)


def _wrap_fsdp2(mod: nn.Module) -> nn.Module:
    orig_cls = type(mod)
    fsdp_cls = type(f"FSDP{orig_cls.__name__}", (_FSDPModule, orig_cls), {})
    fsdp_cls.__bases__ = (orig_cls,)
    # Recreate authentic FSDP2 base order: [FSDP<Orig>, FSDPModule, Orig, ...]
    fsdp_cls2 = type(f"FSDP{orig_cls.__name__}", (_FSDPModule, orig_cls), {})
    mod.__class__ = fsdp_cls2
    return mod


def test_fsdp2_mro_and_rmsnorm_detection() -> None:
    if hasattr(nn, "RMSNorm"):
        rn = nn.RMSNorm(64)
        assert is_1d_norm_module(rn)
        # Rename class via dynamic FSDP2 subclass
        f_rn = type("FSDPRMSNorm", (_FSDPModule, nn.RMSNorm), {})
        inst = nn.RMSNorm(64)
        inst.__class__ = f_rn
        assert is_1d_norm_module(inst)

    q3 = _Qwen3RMSNorm(64)
    f_q3 = type("FSDPQwen3RMSNorm", (_FSDPModule, _Qwen3RMSNorm), {})
    q3.__class__ = f_q3
    assert is_1d_norm_module(q3)

    adaln = _AdaLayerNormZero(64)
    f_adaln = type("FSDPAdaLayerNormZero", (_FSDPModule, _AdaLayerNormZero), {})
    adaln.__class__ = f_adaln
    assert is_adaln_module(adaln)


def test_moe_2d_router_fp32_and_cautious_exempt() -> None:
    class _ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(64, 256)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(256, 8, bias=False)
            self.mlp.proj = nn.Linear(256, 256, bias=False)

    m = _ToyMoE()
    q_grps, f_grps, _, _ = split_zipsr_param_groups(
        m, lr=1e-3, promote_dtypes=False, max_fp32_non_emb_2d_ratio=1.0, fp32_guard_action="ignore"
    )
    all_grps = q_grps + f_grps
    gate_grp = next(
        g for g in all_grps if any(n.endswith("mlp.gate.weight") for n in g["param_names"])
    )
    proj_grp = next(
        g for g in all_grps if any(n.endswith("mlp.proj.weight") for n in g["param_names"])
    )
    assert gate_grp["fp32_state"] is True
    assert gate_grp["cautious_exempt"] is True
    assert proj_grp["fp32_state"] is False
    assert proj_grp["cautious_exempt"] is False


def test_flux_adaln_large_2d_not_promoted_and_guard_warns_or_raises() -> None:
    class _SyntheticFlux(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.double_blocks = nn.ModuleList([nn.Module()])
            self.double_blocks[0].norm1 = _AdaLayerNormZero(512)  # 512*3072 = 1.57M >= 1M
            self.double_blocks[0].attn = nn.Linear(512, 512, bias=False)

    m = _SyntheticFlux()
    q_grps, f_grps, _, _ = split_zipsr_param_groups(
        m, lr=1e-3, promote_dtypes=False, adaln_fp32_max_numel=1_048_576, fp32_guard_action="raise"
    )
    all_grps = q_grps + f_grps
    big_grp = next(
        g for g in all_grps if any(n.endswith("norm1.linear.weight") for n in g["param_names"])
    )
    assert big_grp["fp32_state"] is False

    # Force high FP32-2D ratio by lowering threshold -> warn or raise with Top-3 patterns.
    with pytest.warns(UserWarning, match="fp32_non_emb_2d_ratio="):
        split_zipsr_param_groups(
            m, lr=1e-3, promote_dtypes=False, adaln_fp32_max_numel=None, fp32_guard_action="warn"
        )
    with pytest.raises(ValueError, match="norm1.linear.weight"):
        split_zipsr_param_groups(
            m, lr=1e-3, promote_dtypes=False, adaln_fp32_max_numel=None, fp32_guard_action="raise"
        )


def test_rank0_three_line_startup_summary(caplog: pytest.LogCaptureFixture) -> None:
    m = nn.Sequential(nn.Linear(256, 256, bias=False), nn.Linear(256, 128, bias=False))
    with caplog.at_level(logging.INFO, logger="zipsr_adamw"):
        ZipSRAdamW(m, profile="llm_pretrain", use_triton=False, rank=0)
    msgs = [r.getMessage() for r in caplog.records if r.name == "zipsr_adamw"]
    assert len(msgs) == 3
    assert msgs[0].startswith("ZipSRAdamW[profile=llm_pretrain mode=bf16_sr_noeco")
    assert "memory estimate:" in msgs[1]
    assert "top FP32-2D:" in msgs[2]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="zipsr_adamw"):
        ZipSRAdamW(m, profile="llm_pretrain", use_triton=False, rank=1)
    assert not [r for r in caplog.records if r.name == "zipsr_adamw"]
