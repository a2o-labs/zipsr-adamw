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
"""CPU regression tests for v0.2.5 ValsAI (`Loch Ericht` + `Vals RSI Index`) hardening."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import (
    HostAnchorW0,
    HSDPReplicaHashPatrol,
    ZipSRAdamW,
    build_zipsr_adamw,
    build_zipsr_preset,
    compute_tensor_fnv64_xor_ref,
    wise_ft_blend,
)
from zipsr_adamw.cli import calc
from zipsr_adamw.grouping import split_zipsr_named_params


def test_fnv64_signed_zero_canonicalization_and_integer_preservation() -> None:
    import zipsr_adamw

    assert zipsr_adamw.__version__ == "0.2.8.6"
    # BF16 / FP16: 8 signed zeros (-0.0 = 0x8000) vs +0.0 (0x0000).
    for dt in (torch.bfloat16, torch.float16):
        t_pos = torch.zeros(128, dtype=dt)
        t_neg = t_pos.clone()
        t_neg.view(torch.int16)[:8] = torch.tensor([-32768] * 8, dtype=torch.int16)
        h_pos = compute_tensor_fnv64_xor_ref(t_pos, param_salt=7, canonicalize_signed_zero=True)
        h_neg = compute_tensor_fnv64_xor_ref(t_neg, param_salt=7, canonicalize_signed_zero=True)
        assert torch.equal(h_pos, h_neg), f"Expected signed-zero parity for {dt}"
        h_neg_strict = compute_tensor_fnv64_xor_ref(
            t_neg, param_salt=7, canonicalize_signed_zero=False
        )
        assert not torch.equal(h_pos, h_neg_strict), f"Expected strict hash diff for {dt}"
        # 1-ULP flip still triggers hash mismatch.
        t_ulp = t_pos.clone()
        t_ulp.view(torch.int16)[3] = 1
        assert not torch.equal(
            h_pos,
            compute_tensor_fnv64_xor_ref(t_ulp, param_salt=7, canonicalize_signed_zero=True),
        )

    # FP32: 0x80000000 (-0.0) vs 0x00000000 (+0.0).
    f32_pos = torch.zeros(128, dtype=torch.float32)
    f32_neg = f32_pos.clone()
    f32_neg.view(torch.int32)[:8] = -(1 << 31)
    assert torch.equal(
        compute_tensor_fnv64_xor_ref(f32_pos, param_salt=11, canonicalize_signed_zero=True),
        compute_tensor_fnv64_xor_ref(f32_neg, param_salt=11, canonicalize_signed_zero=True),
    )
    assert not torch.equal(
        compute_tensor_fnv64_xor_ref(f32_pos, param_salt=11, canonicalize_signed_zero=False),
        compute_tensor_fnv64_xor_ref(f32_neg, param_salt=11, canonicalize_signed_zero=False),
    )

    # FP64: -0.0 vs +0.0.
    f64_pos = torch.zeros(32, dtype=torch.float64)
    f64_neg = f64_pos.clone()
    f64_neg.view(torch.int64)[:8] = -(1 << 63)
    assert torch.equal(
        compute_tensor_fnv64_xor_ref(f64_pos, param_salt=13, canonicalize_signed_zero=True),
        compute_tensor_fnv64_xor_ref(f64_neg, param_salt=13, canonicalize_signed_zero=True),
    )

    # FP8 e4m3fn: 0x80 (-0.0) vs 0x00 (+0.0) when available.
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is not None:
        p8 = torch.zeros(32, dtype=fp8_dt)
        n8 = p8.clone()
        n8.view(torch.uint8)[:4] = 0x80
        assert torch.equal(
            compute_tensor_fnv64_xor_ref(p8, param_salt=17, canonicalize_signed_zero=True),
            compute_tensor_fnv64_xor_ref(n8, param_salt=17, canonicalize_signed_zero=True),
        )
        assert not torch.equal(
            compute_tensor_fnv64_xor_ref(p8, param_salt=17, canonicalize_signed_zero=False),
            compute_tensor_fnv64_xor_ref(n8, param_salt=17, canonicalize_signed_zero=False),
        )

    # Integer tensors must NEVER canonicalize 0x8000 / 0x80000000.
    i16_z = torch.zeros(32, dtype=torch.int16)
    i16_s = i16_z.clone()
    i16_s[0] = -32768
    assert not torch.equal(
        compute_tensor_fnv64_xor_ref(i16_z, canonicalize_signed_zero=True),
        compute_tensor_fnv64_xor_ref(i16_s, canonicalize_signed_zero=True),
    )
    i32_z = torch.zeros(32, dtype=torch.int32)
    i32_s = i32_z.clone()
    i32_s[0] = -(1 << 31)
    assert not torch.equal(
        compute_tensor_fnv64_xor_ref(i32_z, canonicalize_signed_zero=True),
        compute_tensor_fnv64_xor_ref(i32_s, canonicalize_signed_zero=True),
    )

    # HSDPReplicaHashPatrol defaults to canonicalize_signed_zero=True.
    patrol = HSDPReplicaHashPatrol(use_triton=False)
    assert patrol.canonicalize_signed_zero is True
    p_pos = torch.zeros(128, dtype=torch.bfloat16)
    p_neg = p_pos.clone()
    p_neg.view(torch.int16)[:8] = -32768
    assert torch.equal(patrol.compute_local_hash([p_pos]), patrol.compute_local_hash([p_neg]))
    patrol_strict = HSDPReplicaHashPatrol(use_triton=False, canonicalize_signed_zero=False)
    assert not torch.equal(
        patrol_strict.compute_local_hash([p_pos]), patrol_strict.compute_local_hash([p_neg])
    )
    patrol.close()
    patrol_strict.close()


def test_nonfinite_lr_scale_and_zero_lr_kahan_noop() -> None:
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW(
        [w],
        lr=1e-3,
        weight_decay=0.0,
        mode="bf16_int8_kahan",
        use_triton=False,
        warn_untagged_params=False,
    )
    # Seed state with one valid step so kahan_i8 is non-zero.
    w.grad = torch.randn_like(w) * 0.1
    opt.step()

    w_ref = w.detach().view(torch.int16).clone()
    k_ref = opt.state[w]["kahan_i8"].clone()
    s_ref = int(opt.state[w]["step"])

    # Zero-LR + zero-WD Kahan step must leave (w, kahan_i8) bit-for-bit untouched.
    opt.param_groups[0]["lr"] = 0.0
    w.grad = torch.ones_like(w) * 0.5
    opt.step()
    assert torch.equal(w.detach().view(torch.int16), w_ref)
    assert torch.equal(opt.state[w]["kahan_i8"], k_ref)

    # Non-finite / zero lr_scale values must fail closed without touching weights, kahan, or step.
    opt.param_groups[0]["lr"] = 1e-3
    s_before_nf = torch.tensor(float(opt.state[w]["step"]), dtype=torch.float32)
    opt.state[w]["step"] = s_before_nf.clone()
    for bad in (float("inf"), float("-inf"), float("nan"), 0.0):
        opt.step_single_param(
            w,
            grad_override=torch.ones_like(w),
            lr_scale=torch.tensor(bad, dtype=torch.float32),
        )
        assert torch.equal(w.detach().view(torch.int16), w_ref), f"Weight mutated on bad={bad}"
        assert torch.equal(opt.state[w]["kahan_i8"], k_ref), f"Kahan mutated on bad={bad}"
        assert float(opt.state[w]["step"].item()) == float(s_ref + 1), (
            f"Step mutated on bad={bad}: {opt.state[w]['step']}"
        )


def test_host_anchor_skips_cold_moe_experts_and_preset() -> None:
    torch.manual_seed(42)

    class _MiniMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 128).to(torch.bfloat16)
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.experts = nn.Module()
            self.layers[0].mlp.experts.gate_up_proj = nn.Parameter(
                torch.randn(16, 16, 16, dtype=torch.bfloat16) * 0.05
            )

    model = _MiniMoE()
    w_init = model.layers[0].mlp.experts.gate_up_proj.detach().view(torch.int16).clone()
    bundle = build_zipsr_preset(
        model,
        "moe_agent_posttrain",
        lr=1e-3,
        cast_2d_to_bf16=False,
        use_triton=False,
        anchor_kwargs={"anchor_decay": 100.0, "pull_every": 1, "storage_dtype": "nf4_block128"},
    )
    assert bundle.optimizer.mode == "bf16_int8_kahan"
    assert bundle.optimizer.use_cautious is False
    assert bundle.optimizer.emb_state_mode == "row_v_int8_m"
    assert bundle.optimizer.expert_chunked_3d is True
    assert bundle.optimizer.lazy_expert_step is True
    assert bundle.anchor is not None
    assert bundle.anchor.storage_dtype == "nf4_block128"
    assert bundle.anchor.skip_cold_experts is True

    # Step ONLY experts [2, 7].
    p = model.layers[0].mlp.experts.gate_up_proj
    g = torch.zeros_like(p)
    g[2].fill_(0.5)
    g[7].fill_(-0.5)
    p.grad = g
    bundle.optimizer.step()
    w_after_step = p.detach().clone()

    res = bundle.anchor.apply_pull(bundle.optimizer, force=True)
    assert res["pulled"] is True
    assert res["cold_experts_skipped"] == 14
    w_after_pull = p.detach()

    cold_ids = [i for i in range(16) if i not in (2, 7)]
    assert torch.equal(w_after_pull.view(torch.int16)[cold_ids], w_init[cold_ids])
    for eid in (2, 7):
        assert not torch.equal(w_after_pull[eid], w_after_step[eid])
    bundle.anchor.close()

    # Verify alias and skip_cold_experts=False behavior.
    model2 = _MiniMoE()
    b2 = build_zipsr_preset(
        model2,
        "agent_posttrain",
        lr=1e-3,
        cast_2d_to_bf16=False,
        use_triton=False,
        anchor_kwargs={
            "anchor_decay": 100.0,
            "pull_every": 1,
            "storage_dtype": "nf4_block128",
            "skip_cold_experts": False,
        },
    )
    p2 = model2.layers[0].mlp.experts.gate_up_proj
    g2 = torch.zeros_like(p2)
    g2[2].fill_(0.5)
    p2.grad = g2
    b2.optimizer.step()
    assert b2.anchor is not None
    res2 = b2.anchor.apply_pull(b2.optimizer, force=True)
    assert res2["cold_experts_skipped"] == 0
    b2.anchor.close()


def test_wise_ft_blend_and_anchor_dual_paged_sentinel() -> None:
    torch.manual_seed(7)

    class _PagedStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
            self.experts._zipsr_host_weight = torch.randn(4, 16, 16, dtype=torch.bfloat16)  # type: ignore[attr-defined]

    m = _PagedStub()
    w0 = m.experts._zipsr_host_weight.clone()  # type: ignore[attr-defined]
    anchor = HostAnchorW0(m, storage_dtype="bf16", anchor_decay=0.5, pull_every=1)
    assert "experts" in anchor.tracked_names()
    m.experts._zipsr_host_weight.add_(1.0)  # type: ignore[attr-defined]
    res_b = wise_ft_blend(m, anchor, alpha=0.5, mode="linear")
    assert res_b["n_blended"] == 1
    diff = (m.experts._zipsr_host_weight.float() - (w0.float() + 0.5)).abs().max().item()  # type: ignore[attr-defined]
    assert diff < 0.05
    anchor.close()


def test_qwen36_mtp_norms_adaln_builder_and_calc_specs() -> None:
    named = [
        ("mtp.pre_fc_norm_embedding.weight", torch.empty(128, dtype=torch.bfloat16, device="meta")),
        ("mtp.pre_fc_norm_hidden.weight", torch.empty(128, dtype=torch.bfloat16, device="meta")),
    ]
    for _n, t in named:
        t.requires_grad_(True)
    _q, f_grps, _e, norm_ids = split_zipsr_named_params(named, lr=1e-4, weight_decay=0.1)
    assert len(norm_ids) == 2
    assert sum(len(g["params"]) for g in f_grps) == 2
    assert all(g["fp32_state"] is True and g["weight_decay"] == 0.0 for g in f_grps)

    # build_zipsr_adamw forwards adaln_fp32_max_numel.
    class AdaLayerNormZero(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(1024, 1536, bias=False)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = AdaLayerNormZero()

    class _DiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_Block()])

    m_dit = _DiT()
    b_quant = build_zipsr_adamw(
        m_dit,
        lr=1e-4,
        cast_2d_to_bf16=False,
        use_triton=False,
        adaln_fp32_max_numel=1_048_576,
    )
    grp_q = next(
        g
        for g in b_quant.optimizer.param_groups
        if id(m_dit.transformer_blocks[0].norm1.linear.weight) in {id(p) for p in g["params"]}
    )
    assert grp_q["fp32_state"] is False
    assert grp_q["cautious_exempt"] is False

    # Calculator entries for Qwen3.5-4B and Qwen3.6-35B-A3B.
    r35 = calc.evaluate_config(
        "qwen3.5-4b", gpu="96g", ram="128g", seq_len=256, bs=2, grad_ckpt_arg="true"
    )
    assert r35["provenance"] == "measured"
    assert r35["vram_gib"]["zipsr_alloc"] == pytest.approx(34.678)
    assert r35["vram_gib"]["zipsr_reserved"] == pytest.approx(39.031)
    assert r35["persistent_bpp"]["zipsr_adamw"] == pytest.approx(3.06)

    r35_extrap = calc.evaluate_config(
        "qwen3.5-4b", gpu="96g", ram="128g", seq_len=1024, bs=1, grad_ckpt_arg="true"
    )
    assert r35_extrap["provenance"] == "analytical"
    assert any("248K-vocab" in w for w in r35_extrap["warnings"])

    r36_96 = calc.evaluate_config("qwen3.6-35b-a3b", gpu="96g", ram="128g", seq_len=1024, bs=1)
    assert r36_96["is_moe"] is True
    assert r36_96["recommended_mode"] == 'ExpertPaged("states_only")'
    assert r36_96["fits"] is True
    r36_24 = calc.evaluate_config("qwen3.6-35b-a3b", gpu="24g", ram="128g", seq_len=1024, bs=1)
    assert r36_24["recommended_mode"] == 'ExpertPaged("weights_and_states")'
    assert r36_24["host_ram_needed_gb"] == pytest.approx(105.6)
    assert r36_24["fits"] is True


def test_redteam_v025_regressions() -> None:
    # RT1: step_cpu Kahan zero-LR with non-zero weight_decay (decay == 1.0 under float32!).
    w = nn.Parameter(torch.tensor([[1.0078125] * 16] * 8, dtype=torch.bfloat16))
    opt = ZipSRAdamW(
        [w],
        lr=1e-3,
        weight_decay=0.01,
        mode="bf16_int8_kahan",
        use_triton=False,
        warn_untagged_params=False,
    )
    w.grad = torch.ones_like(w) * 0.01
    opt.step()
    opt.state[w]["kahan_i8"].fill_(127)
    w_ref = w.detach().view(torch.int16).clone()
    k_ref = opt.state[w]["kahan_i8"].clone()
    opt.param_groups[0]["lr"] = 0.0
    w.grad = torch.ones_like(w)
    opt.step()
    assert torch.equal(w.detach().view(torch.int16), w_ref)
    assert torch.equal(opt.state[w]["kahan_i8"], k_ref)

    # RT1: unguarded invalid lr leaves weights, state, and step untouched when lr_scale is None.
    step_before = int(opt.state[w]["step"])
    for bad_lr in (float("nan"), float("inf"), float("-inf"), -1e-3, 3.4028234663852886e38):
        opt.param_groups[0]["lr"] = bad_lr
        w.grad = torch.ones_like(w)
        opt.step()
        assert torch.equal(w.detach().view(torch.int16), w_ref), f"Weight mutated on lr={bad_lr}"
        assert torch.equal(opt.state[w]["kahan_i8"], k_ref), f"Kahan mutated on lr={bad_lr}"
        assert int(opt.state[w]["step"]) == step_before, f"Step mutated on lr={bad_lr}"

    # RT1: step_fp8_epilogue_cpu_ref must NOT overwrite FP8 buffers when lr_scale skips.
    from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import step_fp8_epilogue_cpu_ref

    p8 = torch.randn(32, 128, dtype=torch.bfloat16)
    g8 = torch.randn_like(p8)
    st8 = {
        "step": 0,
        "m_q": torch.zeros(32 * 64, dtype=torch.uint8),
        "m_scale": torch.full((32,), 1e-6, dtype=torch.float32),
        "v_q": torch.zeros(32 * 64, dtype=torch.uint8),
        "v_scale": torch.full((32,), 1e-6, dtype=torch.float32),
    }
    row_data = torch.full((32, 128), 7, dtype=torch.uint8)
    row_scale = torch.full((32, 4), 123, dtype=torch.uint8)
    step_fp8_epilogue_cpu_ref(
        p8,
        g8,
        st8,
        mode="mxfp8_ue8m0_rowwise",
        row_data=row_data,
        row_scale=row_scale,
        lr=1e-3,
        lr_scale=torch.tensor(0.0, dtype=torch.float32),
    )
    assert torch.all(row_data == 7)
    assert torch.all(row_scale == 123)
    assert float(st8["step"].item()) == 0.0

    # RT2-1: unfreeze_module_for_zipsr must NOT re-promote giant repeating-block AdaLayerNorm*.
    from zipsr_adamw.fast_full_ft import enable_fast_full_ft
    from zipsr_adamw.runtime.builder import unfreeze_module_for_zipsr

    class AdaLayerNormZero(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(1024, 1536, bias=False)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = AdaLayerNormZero()

    class _DiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(128, 128, bias=False)
            self.transformer_blocks = nn.ModuleList([_Block()])

    m_unfr = _DiT()
    for p in m_unfr.transformer_blocks.parameters():
        p.requires_grad_(False)
    b_unfr = build_zipsr_adamw(m_unfr, lr=1e-4, cast_2d_to_bf16=False, use_triton=False)
    unfreeze_module_for_zipsr(
        m_unfr,
        "transformer_blocks",
        b_unfr.optimizer,
        adaln_fp32_max_numel=1_048_576,
        cast_2d_to_bf16=False,
    )
    ada_w = m_unfr.transformer_blocks[0].norm1.linear.weight
    ada_grp = next(
        g for g in b_unfr.optimizer.param_groups if id(ada_w) in {id(p) for p in g["params"]}
    )
    assert ada_grp["fp32_state"] is False
    assert ada_grp["zipsr_norm"] is False
    assert ada_grp["cautious_exempt"] is False

    # RT2-3 & RT2-4: dual-paged Kahan stale residual clearing + wise_ft_blend flush/cache invalidation.
    class _CacheStub:
        def __init__(self) -> None:
            self.cleared = 0

        def clear(self) -> None:
            self.cleared += 1

    class _PagerStub:
        def __init__(self) -> None:
            self.flushed = 0
            self._lru_cache = _CacheStub()
            self._bwd_weight_pin = {"k": "v"}

        def flush_async(self) -> None:
            self.flushed += 1

    class _DualPagedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
            self.experts._zipsr_host_weight = torch.ones(2, 8, 8, dtype=torch.bfloat16)  # type: ignore[attr-defined]
            self._zipsr_expert_pager = _PagerStub()

    dm = _DualPagedModel()
    anc = HostAnchorW0(dm, storage_dtype="bf16", anchor_decay=100.0, pull_every=1)
    dm.experts._zipsr_host_weight.fill_(2.0)  # type: ignore[attr-defined]

    class _FakeOpt:
        def __init__(self, p: nn.Parameter) -> None:
            self.param_groups = [{"params": [p], "lr": 1e-2}]
            self.state = {p: {"kahan_i8": torch.full((2 * 8 * 8,), 127, dtype=torch.int8)}}
            self.host_state = None
            self._lru_cache = _CacheStub()
            self._bwd_weight_pin = {"x": 1}

    fake_opt = _FakeOpt(dm.experts)
    anc.apply_pull(fake_opt, force=True)
    assert not torch.all(fake_opt.state[dm.experts]["kahan_i8"] == 127)
    assert fake_opt._lru_cache.cleared == 1
    assert len(fake_opt._bwd_weight_pin) == 0

    wise_ft_blend(dm, anc, alpha=0.5, mode="linear")
    assert dm._zipsr_expert_pager.flushed == 1
    assert dm._zipsr_expert_pager._lru_cache.cleared == 1
    assert len(dm._zipsr_expert_pager._bwd_weight_pin) == 0

    # RT3-P2: legacy HostAnchorW0 state_dict without skip_cold_experts loads cleanly.
    sd_legacy = anc.state_dict()
    sd_legacy.pop("skip_cold_experts", None)
    anc.skip_cold_experts = False
    anc.load_state_dict(sd_legacy)
    assert anc.skip_cold_experts is False
    anc.close()

    # RT2-5 & RT2-6: preset fail-closed on step_in_backward=True; Wave 2 enables fast_full_ft composition.
    m_small = nn.Sequential(nn.Linear(128, 128, bias=False))
    with pytest.raises(ValueError, match="step_in_backward"):
        build_zipsr_preset(m_small, "moe_agent_posttrain", step_in_backward=True)
    b_sib = enable_fast_full_ft(
        m_small,
        preset="moe_agent_posttrain",
        use_liger=False,
        step_in_backward=True,
        cast_2d_to_bf16=False,
        use_triton=False,
    )
    assert b_sib.controller is not None and b_sib.anchor is not None
    b_sib.detach()
    b_paged = enable_fast_full_ft(
        m_small,
        preset="moe_agent_posttrain",
        use_liger=False,
        consumer_vram_gb=8.0,
        layers=list(m_small),
        check_host_ram=False,
        pin_memory=False,
        demote_to_bf16=False,
        use_triton=False,
    )
    assert b_paged.anchor is not None
    b_paged.detach()
    b_fft = enable_fast_full_ft(
        m_small,
        preset="moe_agent_posttrain",
        use_liger=False,
        cast_2d_to_bf16=False,
        use_triton=False,
    )
    assert b_fft.anchor is not None
    b_fft.anchor.close()
    b_fft_off = enable_fast_full_ft(
        m_small,
        preset="moe_agent_posttrain",
        use_liger=False,
        anchor_decay=0.0,
        cast_2d_to_bf16=False,
        use_triton=False,
    )
    assert b_fft_off.anchor is None
