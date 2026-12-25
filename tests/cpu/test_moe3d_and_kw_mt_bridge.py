# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""CPU regression tests for MoE3D bad-lr guard, state_dict auto-flush, and _KwMultiTensorBridge."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.step_cpu import init_moe3d_expert_state, step_moe3d_cpu_ref
from zipsr_adamw.kernels.plugin_api import adapt_kw_multitensor_backend


def test_moe3d_negative_and_overflow_tensor_lr_do_not_advance_state() -> None:
    p = torch.randn(4, 16, 16, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    st = init_moe3d_expert_state(p)
    assert "log_decay_acc" in st and "expert_log_decay_acc" in st
    p0 = p.clone()
    for bad_val in (-1e-3, float("inf"), float("nan"), 3.5e38):
        step_moe3d_cpu_ref(
            p,
            g,
            st,
            lr=torch.tensor(bad_val, dtype=torch.float32),
            weight_decay=0.1,
            capturable=True,
            lazy_expert_step=True,
        )
    assert int(st["expert_steps"].sum().item()) == 0
    assert float(st["log_decay_acc"].item()) == 0.0
    assert float(st["expert_log_decay_acc"].abs().sum().item()) == 0.0
    assert torch.equal(p, p0)


def test_moe3d_state_dict_auto_flushes_lazy_exact_wd() -> None:
    class _MoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts_w13 = nn.Parameter(torch.ones(2, 64, 64, dtype=torch.bfloat16))

    m = _MoE()
    opt = ZipSRAdamW(
        m,
        lr=1e-2,
        weight_decay=0.1,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        use_triton=False,
        quiet_startup_summary=True,
    )
    g = torch.zeros_like(m.experts_w13)
    g[0] = 0.5  # Expert 1 stays cold
    m.experts_w13.grad = g
    opt.step()
    opt.step()
    st = opt.state[m.experts_w13]
    assert float(st["log_decay_acc"].item()) < 0.0
    assert float(st["expert_log_decay_acc"][1].item()) == 0.0

    # Calling state_dict() must automatically flush pending lazy WD on cold expert 1.
    _sd = opt.state_dict()
    assert math.isclose(
        float(st["expert_log_decay_acc"][1].item()),
        float(st["log_decay_acc"].item()),
        rel_tol=1e-6,
        abs_tol=1e-6,
    )


def test_kw_multitensor_bridge_forwards_kahan_and_keys_cache() -> None:
    calls: list[dict[str, object]] = []

    class _FakeKwPlugin:
        name = "fake_kw_mt"
        priority = 10
        min_mt = 1

        def supports(self, **kw: object) -> bool:
            return True

        def step_single(self, **kw: object) -> None:
            pass

        def prepare_multi(
            self,
            *,
            params: list[torch.Tensor],
            grads: list[torch.Tensor],
            m_qs: list[torch.Tensor],
            v_qs: list[torch.Tensor],
            m_scales: list[torch.Tensor],
            v_scales: list[torch.Tensor],
            kahan_i8s: list[torch.Tensor | None],
            param_ids: list[int],
            weight_mode: int | None,
            use_cautious: bool,
        ) -> dict[str, object]:
            rec = {
                "has_kahan": kahan_i8s[0] is not None,
                "weight_mode": weight_mode,
                "use_cautious": use_cautious,
            }
            calls.append(rec)
            return rec

        def step_multi(self, **kw: object) -> None:
            pass

    wrapped = adapt_kw_multitensor_backend(_FakeKwPlugin())
    p = torch.randn(128, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    k = torch.zeros(128, dtype=torch.int8)
    st = {
        "m_q": torch.zeros(64, dtype=torch.uint8),
        "v_q": torch.zeros(64, dtype=torch.uint8),
        "m_scale": torch.ones(1, dtype=torch.float32),
        "v_scale": torch.ones(1, dtype=torch.float32),
        "kahan_i8": k,
    }
    h = wrapped.prepare_multi([p], [st], device="cpu", grads=[g], param_ids=[0])
    sc = (
        torch.tensor(1e-3),
        torch.tensor(1.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
    )
    wrapped.step_multi(
        h,
        [g],
        lr_t=sc[0],
        inv_bc1_t=sc[1],
        inv_bc2_t=sc[2],
        step_t=sc[3],
        weight_mode=2,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        wds=[0.0],
        seeds_u64=[1],
        use_cautious=True,
    )
    wrapped.step_multi(
        h,
        [g],
        lr_t=sc[0],
        inv_bc1_t=sc[1],
        inv_bc2_t=sc[2],
        step_t=sc[3],
        weight_mode=1,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        wds=[0.0],
        seeds_u64=[1],
        use_cautious=False,
    )
    assert len(calls) == 2
    assert calls[0] == {"has_kahan": True, "weight_mode": 2, "use_cautious": True}
    assert calls[1] == {"has_kahan": True, "weight_mode": 1, "use_cautious": False}
