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
"""CPU unit & statistical tests for v0.2.3 Wave 2 (EDM2 Host EMA + Target-Encoder EMA)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import (
    HostEDM2MultiEMA,
    HostPolyakEMA,
    TargetEMAEpilogueHandle,
    ZipSRAdamW,
    attach_target_encoder_ema_epilogue,
    edm2_exp_to_std,
    edm2_std_to_exp,
)
from zipsr_adamw.ema import EDM2_MAX_SIGMA_REL
from zipsr_adamw.kernels.triton_target_ema_epilogue import (
    launch_zipsr_target_ema_step,
    step_target_ema_eager,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def _make_qstate(p: torch.Tensor, *, with_kahan: bool = False) -> dict[str, Any]:
    n = int(p.numel())
    nb = n // 128
    st: dict[str, Any] = {
        "step": 0,
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8, device=p.device),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8, device=p.device),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
    }
    if with_kahan:
        st["kahan_i8"] = torch.zeros_like(p, dtype=torch.int8)
    return st


def test_wave2_exports_and_edm2_cubic_accuracy() -> None:
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    for sym in ("HostEDM2MultiEMA", "attach_target_encoder_ema_epilogue"):
        assert sym in zipsr_adamw.__all__
    for sym in ("TargetEMAEpilogueHandle", "edm2_exp_to_std", "edm2_std_to_exp"):
        assert sym in zipsr_adamw._COMPAT_EXPORTS
        assert hasattr(zipsr_adamw, sym)

    for s_rel in (0.01, 0.05, 0.10, 0.20, 12.0**-0.5):
        gamma = edm2_std_to_exp(s_rel)
        s_rt = edm2_exp_to_std(gamma)
        assert abs(s_rt - s_rel) < 1e-13, f"s_rel={s_rel} gamma={gamma} roundtrip={s_rt}"

    assert abs(edm2_std_to_exp(0.10) - 6.94) < 0.02
    assert abs(edm2_std_to_exp(0.05) - 16.97) < 0.02

    with pytest.raises(ValueError, match="sigma_rel"):
        edm2_std_to_exp(0.0)
    with pytest.raises(ValueError, match="sigma_rel"):
        edm2_std_to_exp(EDM2_MAX_SIGMA_REL + 0.01)
    with pytest.raises(ValueError, match="gamma"):
        edm2_exp_to_std(-0.1)


def test_edm2_power_diffusers_power_and_update_after_step() -> None:
    m = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)

    # Inconsistent sigma_rel + gamma fails closed.
    with pytest.raises(ValueError, match="Inconsistent EDM2"):
        HostPolyakEMA(m, mode="edm2_power", sigma_rel=0.05, gamma=6.94, async_cpu_thread=False)

    # update_every > 1 matches discrete formula (1 - t_delta / t_next) ** (gamma + 1).
    gamma = edm2_std_to_exp(0.10)
    ema = HostPolyakEMA(
        m,
        mode="edm2_power",
        sigma_rel=0.10,
        update_every=4,
        update_after_step=2,
        async_cpu_thread=False,
    )
    expected = 1.0
    for step in range(1, 21):
        with torch.no_grad():
            m.weight.fill_(float(step) * 0.5 + 1.0)
        ran = ema.update(step=step)
        assert ran == (step % 4 == 0)
        if ran:
            if step <= 2:
                d = 0.0
            else:
                t_next = float(max(1, step - 2))
                t_delta = float(min(4, max(1, step - 2)))
                d = (1.0 - t_delta / t_next) ** (gamma + 1.0)
            expected = d * expected + (1.0 - d) * (float(step) * 0.5 + 1.0)
            got = float(ema.get_shadow("weight")[0, 0].item())
            assert abs(got - expected) < 1e-5, f"step={step} got={got} expected={expected}"
    ema.close()

    # diffusers_power + update_after_step + min_decay clamping.
    with torch.no_grad():
        m.weight.fill_(0.0)
    ema_d = HostPolyakEMA(
        m,
        mode="ema",
        decay=0.9,
        decay_schedule="diffusers_power",
        inv_gamma=1.0,
        power=0.75,
        min_decay=0.1,
        update_after_step=3,
        update_every=1,
        async_cpu_thread=False,
    )
    assert ema_d._effective_ema_decay(1, step_count=2) == 0.0
    assert ema_d._effective_ema_decay(4, step_count=4) == pytest.approx(
        0.1
    )  # s=0 -> 0 clamped to min_decay
    d_s10 = ema_d._effective_ema_decay(10, step_count=10)
    ref_s10 = max(0.1, min(0.9, 1.0 - (1.0 + 6.0 / 1.0) ** (-0.75)))
    assert abs(d_s10 - ref_s10) < 1e-12
    ema_d.close()

    # fixed schedule ignores warmup_steps.
    ema_f = HostPolyakEMA(
        m,
        mode="ema",
        decay=0.85,
        decay_schedule="fixed",
        warmup_steps=100,
        update_every=1,
        async_cpu_thread=False,
    )
    assert ema_f._effective_ema_decay(1, step_count=1) == pytest.approx(0.85)
    ema_f.close()


def test_host_edm2_multi_ema_and_legacy_golden_compat(tmp_path: Path) -> None:
    m = nn.Sequential(nn.Linear(16, 16, bias=False))
    with torch.no_grad():
        m[0].weight.fill_(1.0)
    multi = HostEDM2MultiEMA(m, stds=(0.05, 0.10), update_every=2, async_cpu_thread=False)
    mem = multi.report_memory_bytes()
    assert mem["gpu_persistent_bytes"] == 0
    assert mem["gpu_scratch_bytes"] == 0
    assert mem["num_profiles"] == 2

    for step in range(1, 11):
        with torch.no_grad():
            m[0].weight.fill_(1.0 + 0.25 * step)
        multi.update(step=step)
    s05 = float(multi.get_ema(0.05).get_shadow("0.weight")[0, 0].item())
    s10 = float(multi.get_ema(0.10).get_shadow("0.weight")[0, 0].item())
    # Smaller sigma_rel -> larger gamma -> smaller decay -> tracks newer values faster.
    assert s05 > s10

    # Pure JSON-safe primitive state_dict round-trip under weights_only=True.
    sd = multi.state_dict()
    sd_path = tmp_path / "multi_ema.pt"
    torch.save(sd, sd_path)
    loaded_sd = torch.load(sd_path, map_location="cpu", weights_only=True)
    multi2 = HostEDM2MultiEMA(m, stds=(0.05, 0.10), update_every=2, async_cpu_thread=False)
    multi2.load_state_dict(loaded_sd)
    assert abs(float(multi2.get_ema(0.05).get_shadow("0.weight")[0, 0].item()) - s05) == 0.0
    assert abs(float(multi2.get_ema(0.10).get_shadow("0.weight")[0, 0].item()) - s10) == 0.0

    # Hot-unfreeze registration works cleanly.
    extra = nn.Linear(8, 8, bias=False)
    added = multi2.register_module(extra, prefix="extra")
    assert added == ["extra.weight"]
    with multi2.swap_for_eval(0.10):
        assert float(m[0].weight[0, 0].item()) == pytest.approx(s10, abs=1e-6)
    multi2.close()
    multi.close()

    # Legacy v0.2.2 EMA dict missing new EDM2 keys loads with 0.0 diff.
    raw_golden = json.loads((FIXTURES_DIR / "golden_v021_full.json").read_text(encoding="utf-8"))
    ema_meta = raw_golden["ema"]
    assert "sigma_rel" not in ema_meta and "decay_schedule" not in ema_meta
    tiny = nn.Linear(4, 4, bias=False)
    ema_leg = HostPolyakEMA(tiny, mode="ema", decay=0.5, update_every=1, async_cpu_thread=False)
    legacy_sd = {
        "mode": "ema",
        "decay": 0.5,
        "update_every": 1,
        "warmup_steps": 0,
        "window_size": 16,
        "num_updates": 3,
        "call_count": 3,
        "last_step": 3,
        "restore_row_rms": False,
        "shadows": {"weight": torch.full((4, 4), 2.5, dtype=torch.float32)},
        "window_bufs": {},
    }
    ema_leg.load_state_dict(legacy_sd)
    assert ema_leg.decay_schedule == "linear_warmup"
    assert ema_leg.sigma_rel is None
    assert ema_leg.gamma is None
    assert ema_leg.update_after_step == 0
    assert float((ema_leg.get_shadow("weight") - 2.5).abs().max().item()) == 0.0
    ema_leg.close()


@pytest.mark.parametrize("target_mode", ["bf16_sr", "bf16_kahan_sr"])
@pytest.mark.parametrize("m_nf4_sr", [False, True])
def test_target_ema_eager_parity_and_guards(target_mode: str, m_nf4_sr: bool) -> None:
    torch.manual_seed(123)
    p = torch.randn(16, 32, dtype=torch.bfloat16)
    g = torch.randn(16, 32, dtype=torch.bfloat16)
    tgt = torch.randn(16, 32, dtype=torch.bfloat16)
    st = _make_qstate(p, with_kahan=True)

    p_ref, t_ref, st_ref = p.clone(), tgt.clone(), copy.deepcopy(st)
    tk_ref = step_target_ema_eager(
        p_ref,
        g,
        t_ref,
        st_ref,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=2,
        m_nf4_sr=m_nf4_sr,
        base_seed=42,
    )
    backend, tk_out = launch_zipsr_target_ema_step(
        p,
        g,
        tgt,
        st,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=2,
        m_nf4_sr=m_nf4_sr,
        base_seed=42,
        use_triton=False,
    )
    assert backend == "cpu_ref_target_ema"
    assert torch.equal(p, p_ref)
    assert torch.equal(tgt, t_ref)
    if target_mode == "bf16_kahan_sr":
        assert tk_out is not None and tk_ref is not None
        assert torch.equal(tk_out, tk_ref)
    else:
        assert tk_out is None

    # Invalid tau (NaN / Inf / < 0 / > 1): Student updates, Target untouched.
    for bad_tau in (float("nan"), float("inf"), -0.1, 1.1):
        p_b, t_b, st_b = p.clone(), tgt.clone(), copy.deepcopy(st)
        tk_b = tk_out.clone() if tk_out is not None else None
        p_before = p_b.clone()
        t_before = t_b.clone()
        step_target_ema_eager(
            p_b,
            g,
            t_b,
            st_b,
            tau=bad_tau,
            target_mode=target_mode,
            tgt_kahan=tk_b,
            lr=1e-3,
            weight_mode=2,
            m_nf4_sr=m_nf4_sr,
            base_seed=42,
        )
        assert not torch.equal(p_b, p_before)
        assert torch.equal(t_b, t_before)
        if tk_b is not None and tk_out is not None:
            assert torch.equal(tk_b, tk_out)

    # Skipped / non-finite lr_scale=0.0, NaN, Inf, -1.0 and bad lr: BOTH Student, state, Target untouched.
    for bad_ls in (0.0, float("nan"), float("inf"), -1.0):
        p_s, t_s, st_s = p.clone(), tgt.clone(), copy.deepcopy(st)
        tk_s = tk_out.clone() if tk_out is not None else None
        ls_t = torch.tensor(bad_ls, dtype=torch.float32)
        step_target_ema_eager(
            p_s,
            g,
            t_s,
            st_s,
            tau=0.996,
            target_mode=target_mode,
            tgt_kahan=tk_s,
            lr=1e-3,
            weight_mode=2,
            m_nf4_sr=m_nf4_sr,
            lr_scale=ls_t,
            base_seed=42,
        )
        assert torch.equal(p_s, p)
        assert torch.equal(t_s, tgt)
        assert st_s["step"] == st["step"]
        if tk_s is not None and tk_out is not None:
            assert torch.equal(tk_s, tk_out)

    for bad_lr in (float("nan"), float("inf"), -1e-3):
        p_s, t_s, st_s = p.clone(), tgt.clone(), copy.deepcopy(st)
        step_target_ema_eager(
            p_s,
            g,
            t_s,
            st_s,
            tau=0.996,
            target_mode=target_mode,
            lr=bad_lr,
            weight_mode=2,
            m_nf4_sr=m_nf4_sr,
            base_seed=42,
        )
        assert torch.equal(p_s, p)
        assert torch.equal(t_s, tgt)
        assert st_s["step"] == st["step"]


def test_target_ema_tau_09999_zero_stall_vs_bf16_rtn() -> None:
    tau = 0.9999
    n_steps = 200
    n_el = 8192
    w_stu = torch.full((n_el,), 1.2, dtype=torch.bfloat16)
    g_zero = torch.zeros((n_el,), dtype=torch.bfloat16)
    exact_expected = (tau**n_steps) * 1.0 + (1.0 - (tau**n_steps)) * float(w_stu[0].float().item())

    # Naive BF16-RTN freezes 100% at tau=0.9999.
    t_rtn = torch.full((n_el,), 1.0, dtype=torch.bfloat16)
    for _ in range(n_steps):
        t_rtn = (tau * t_rtn.float() + (1.0 - tau) * w_stu.float()).to(torch.bfloat16)
    assert float((t_rtn.float() - 1.0).abs().max().item()) == 0.0

    # Target BF16-SR and BF16-Kahan-SR both track unbiased mean with zero stall.
    t_sr = torch.full((n_el,), 1.0, dtype=torch.bfloat16)
    st_sr = _make_qstate(w_stu.clone(), with_kahan=False)
    t_kh = torch.full((n_el,), 1.0, dtype=torch.bfloat16)
    st_kh = _make_qstate(w_stu.clone(), with_kahan=True)
    tk_kh: torch.Tensor | None = torch.zeros((n_el,), dtype=torch.int8)

    p_sr = w_stu.clone()
    p_kh = w_stu.clone()
    for _ in range(n_steps):
        step_target_ema_eager(
            p_sr,
            g_zero,
            t_sr,
            st_sr,
            tau=tau,
            target_mode="bf16_sr",
            lr=0.0,
            weight_decay=0.0,
            weight_mode=1,
            base_seed=777,
        )
        tk_kh = step_target_ema_eager(
            p_kh,
            g_zero,
            t_kh,
            st_kh,
            tau=tau,
            target_mode="bf16_kahan_sr",
            tgt_kahan=tk_kh,
            lr=0.0,
            weight_decay=0.0,
            weight_mode=2,
            base_seed=777,
        )

    assert tk_kh is not None
    sr_mean = float(t_sr.float().mean().item())
    kh_eff = t_kh.float() + (tk_kh.float() / 127.0) * (2.0**-8)
    kh_mean = float(kh_eff.mean().item())
    assert abs(sr_mean - exact_expected) < 0.0015, f"sr_mean={sr_mean} expected={exact_expected}"
    assert abs(kh_mean - exact_expected) < 0.0001, f"kh_mean={kh_mean} expected={exact_expected}"
    assert sr_mean > 1.002 and kh_mean > 1.002
    sr_rms = math.sqrt(float(((t_sr.float() - exact_expected) ** 2).mean().item()))
    kh_rms = math.sqrt(float(((kh_eff - exact_expected) ** 2).mean().item()))
    assert kh_rms < sr_rms * 0.05


def test_attach_target_encoder_ema_integration_and_guards() -> None:
    class _Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
            self.norm = nn.LayerNorm(64).to(torch.float32)
            self.register_buffer("step_buf", torch.zeros(1, dtype=torch.int64))

    class _Wrapped(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    stu_inner = _Encoder()
    tgt_inner = copy.deepcopy(stu_inner)
    for p in tgt_inner.parameters():
        p.requires_grad_(False)
    predictor = nn.Linear(64, 64, bias=False).to(torch.bfloat16)

    # Validation guards before mutation.
    opt_bad = ZipSRAdamW(stu_inner.parameters(), lr=1e-3, min_numel=128)
    tgt_trainable = copy.deepcopy(stu_inner)
    with pytest.raises(ValueError, match="requires_grad=False"):
        attach_target_encoder_ema_epilogue(stu_inner, tgt_trainable, opt_bad)
    assert not opt_bad._target_ema_targets

    with pytest.raises(ValueError, match="data_ptr"):
        tgt_alias = copy.deepcopy(stu_inner)
        for p in tgt_alias.parameters():
            p.requires_grad_(False)
        tgt_alias.proj.weight = nn.Parameter(stu_inner.proj.weight, requires_grad=False)
        attach_target_encoder_ema_epilogue(stu_inner, tgt_alias, opt_bad)
    assert not opt_bad._target_ema_targets

    tgt_extra = copy.deepcopy(stu_inner)
    for p in tgt_extra.parameters():
        p.requires_grad_(False)
    tgt_extra.extra = nn.Parameter(torch.zeros(4), requires_grad=False)
    with pytest.raises(ValueError, match="strict_pairs=True"):
        attach_target_encoder_ema_epilogue(stu_inner, tgt_extra, opt_bad, strict_pairs=True)
    assert not opt_bad._target_ema_targets

    # Wrapper prefix stripping + unmatched predictor + 1D FP32 norm at tau=0.9999.
    with torch.no_grad():
        stu_inner.proj.weight.fill_(1.0)
        tgt_inner.proj.weight.fill_(0.0)
        stu_inner.norm.weight.fill_(1.0)
        tgt_inner.norm.weight.fill_(0.0)
        stu_inner.step_buf.fill_(7)
    opt = ZipSRAdamW(
        list(stu_inner.parameters()) + list(predictor.parameters()),
        lr=0.0,
        weight_decay=0.0,
        min_numel=128,
        mode="bf16_sr_noeco",
    )
    stu_wrap = _Wrapped(stu_inner)
    handle = attach_target_encoder_ema_epilogue(
        stu_wrap, tgt_inner, opt, tau=0.9999, target_mode="bf16_sr"
    )
    assert isinstance(handle, TargetEMAEpilogueHandle)
    assert set(handle.paired_names) == {"proj.weight", "norm.weight", "norm.bias"}
    assert id(predictor.weight) not in opt._target_ema_targets

    tau_ptr_before = handle.tau_tensor.data_ptr()
    handle.set_tau(0.9999)
    assert handle.tau_tensor.data_ptr() == tau_ptr_before
    assert handle.get_tau() == pytest.approx(0.9999)

    for _ in range(5):
        stu_inner.proj.weight.grad = torch.zeros_like(stu_inner.proj.weight)
        stu_inner.norm.weight.grad = torch.zeros_like(stu_inner.norm.weight)
        stu_inner.norm.bias.grad = torch.zeros_like(stu_inner.norm.bias)
        predictor.weight.grad = torch.randn_like(predictor.weight)
        opt.step()
    # Step 1 initializes optimizer state and returns early when lr=0.0; steps 2..5 run 4 EMA updates.
    expected_norm = 1.0 - (0.9999**4)
    assert float(tgt_inner.norm.weight[0].item()) == pytest.approx(expected_norm, abs=1e-6)
    assert handle.sync_frozen_buffers() == 1
    assert int(tgt_inner.step_buf.item()) == 7

    handle.detach()
    handle.detach()  # idempotent
    assert not opt._target_ema_targets
