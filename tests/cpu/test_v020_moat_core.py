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
"""CPU regression tests for v0.2.0.dev0 moat pillars (EMA, MoE3D, pager, RT-12, PR packs)."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
import zipsr_adamw.distributed as zdist
from zipsr_adamw import (
    ExpertPagedZipSR,
    FSDP2StepInBackwardController,
    HostPolyakEMA,
    ZeroSyncInBackwardClipper,
    ZipSRAdamW,
    estimate_moe_host_ram_bytes,
    validate_or_rescale_ema_norm_for_world_size,
)
from zipsr_adamw.kernels import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    init_moe3d_expert_state,
    step_moe3d_cpu_ref,
    view_moe_experts_2d,
    zipsr_adamw_4bit_moe3d_v3_kernel,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_host_polyak_ema_modes_swap_state_dict_and_dcp_stateful() -> None:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 4, bias=True))
    m[0].weight.data.fill_(1.0)
    m[0].bias.data.fill_(0.0)

    # 1. EMA with update_every=2 and warmup_steps=0.
    ema = HostPolyakEMA(m, decay=0.5, mode="ema", update_every=2, async_cpu_thread=True)
    try:
        mem = ema.report_memory_bytes()
        assert mem["gpu_persistent_bytes"] == 0 and mem["gpu_scratch_bytes"] == 0
        assert mem["host_shadow_bytes"] == (32 + 4) * 4

        m[0].weight.data.fill_(3.0)
        assert ema.update() is False  # skipped (call 1 % 2 != 0)
        assert ema.update() is True  # applied (call 2 % 2 == 0): 0.5*1 + 0.5*3 = 2.0
        assert torch.allclose(ema.get_shadow("0.weight"), torch.full((4, 8), 2.0))

        # swap_for_eval normal exit & exception rollback restore exact training weights.
        w_train = m[0].weight.detach().clone()
        with ema.swap_for_eval():
            assert torch.allclose(m[0].weight, torch.full((4, 8), 2.0))
        assert torch.equal(m[0].weight, w_train)

        with pytest.raises(RuntimeError, match="eval_boom"):
            with ema.swap_for_eval():
                assert torch.allclose(m[0].weight, torch.full((4, 8), 2.0))
                raise RuntimeError("eval_boom")
        assert torch.equal(m[0].weight, w_train)

        # state_dict / load_state_dict roundtrip.
        sd = ema.state_dict()
        m[0].weight.data.fill_(10.0)
        ema.update()
        ema.update()
        assert float(ema.get_shadow("0.weight")[0, 0].item()) > 2.0
        ema.load_state_dict(sd)
        assert torch.allclose(ema.get_shadow("0.weight"), torch.full((4, 8), 2.0))

        # as_dcp_stateful returns plain CPU FP32 shadow clone (never mutates live state).
        stateful = ema.as_dcp_stateful()
        dcp_sd = stateful.state_dict()
        assert "0.weight" in dcp_sd["shadows"]
        dcp_sd["shadows"]["0.weight"].fill_(7.0)
        stateful.load_state_dict(dcp_sd)
        assert torch.allclose(ema.get_shadow("0.weight"), torch.full((4, 8), 7.0))
        assert ema.get_shadow("0.weight").device.type == "cpu"
        assert ema.get_shadow("0.weight").dtype is torch.float32
    finally:
        ema.close()

    # 2. polyak_window (window_size=2): average of last 2 snapshots.
    mp = nn.Linear(4, 2, bias=False)
    mp.weight.data.fill_(0.0)
    pw = HostPolyakEMA(
        mp, mode="polyak_window", window_size=2, update_every=1, async_cpu_thread=False
    )
    try:
        for val in (2.0, 4.0, 10.0):
            mp.weight.data.fill_(val)
            pw.update()
        assert torch.allclose(pw.get_shadow("weight"), torch.full((2, 4), 7.0))
        pw_sd = pw.state_dict()
        mp.weight.data.fill_(20.0)
        pw.update()
        assert torch.allclose(pw.get_shadow("weight"), torch.full((2, 4), 15.0))
        pw.load_state_dict(pw_sd)
        assert torch.allclose(pw.get_shadow("weight"), torch.full((2, 4), 7.0))
    finally:
        pw.close()

    # 3. swa: equal-weight running mean (2, 4, 9) -> 5.0.
    ms = nn.Linear(4, 2, bias=False)
    swa = HostPolyakEMA(ms, mode="swa", update_every=1, async_cpu_thread=False)
    try:
        for val in (2.0, 4.0, 9.0):
            ms.weight.data.fill_(val)
            swa.update()
        assert torch.allclose(swa.get_shadow("weight"), torch.full((2, 4), 5.0))
    finally:
        swa.close()


def test_triton_moe3d_3d_4d_tail_mask_scale_isolation_and_lazy_step() -> None:
    torch.manual_seed(0)
    # 3D [E=4, O=13, I=11] -> expert_numel=143 (not divisible by 128!).
    p3 = nn.Parameter(torch.randn(4, 13, 11, dtype=torch.bfloat16))
    p3_init = p3.detach().clone()
    st3 = init_moe3d_expert_state(p3, weight_mode=WEIGHT_MODE_BF16_SR_NOECO)
    assert st3["m_q"].shape == (4, 2, 64)
    assert st3["m_scale"].shape == (4, 2)
    assert st3["expert_steps"].shape == (4,)

    # Expert 0 gets huge spike (1000.0); expert 1 gets normal grad; experts 2 & 3 are cold (0.0).
    g3 = torch.zeros_like(p3)
    g3[0].fill_(1000.0)
    g3[1].fill_(0.1)
    updated = step_moe3d_cpu_ref(
        p3,
        g3,
        st3,
        lr=1e-2,
        weight_decay=0.5,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        lazy_expert_step=True,
    )
    assert updated == 2
    assert torch.equal(p3[2:], p3_init[2:])  # 0.0 drift on cold experts even with wd=0.5!
    assert st3["expert_steps"].tolist() == [1, 1, 0, 0]

    # Scale isolation: expert 1 scale is NOT polluted by expert 0's 1000.0 spike.
    p1_iso = nn.Parameter(p3_init[1:2].clone())
    st1_iso = init_moe3d_expert_state(p1_iso, weight_mode=WEIGHT_MODE_BF16_SR_NOECO)
    step_moe3d_cpu_ref(
        p1_iso,
        g3[1:2].clone(),
        st1_iso,
        lr=1e-2,
        weight_decay=0.5,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        lazy_expert_step=True,
    )
    assert float(st3["m_scale"][0].max().item()) > 10.0 * float(st3["m_scale"][1].max().item())
    assert torch.allclose(st3["m_scale"][1], st1_iso["m_scale"][0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(st3["v_scale"][1], st1_iso["v_scale"][0], atol=1e-6, rtol=1e-6)

    # 4D TorchTitan layout [E=3, 2, F=9, D=17] -> expert_numel=306 (tail 50 elements) across all 4 modes.
    for wmode in (
        WEIGHT_MODE_FP32_MASTER,
        WEIGHT_MODE_BF16_SR_NOECO,
        WEIGHT_MODE_BF16_INT8_KAHAN,
        WEIGHT_MODE_BF16_RTN_ECO050,
    ):
        dt = torch.float32 if wmode == WEIGHT_MODE_FP32_MASTER else torch.bfloat16
        p4 = nn.Parameter(torch.randn(3, 2, 9, 17, dtype=dt))
        p4_init = p4.detach().clone()
        st4 = init_moe3d_expert_state(p4, weight_mode=wmode)
        g4 = torch.zeros_like(p4)
        g4[0] = torch.randn_like(g4[0])
        g4[2] = torch.randn_like(g4[2])
        u = step_moe3d_cpu_ref(
            p4,
            g4,
            st4,
            lr=1e-2,
            weight_decay=0.2,
            eco_ef_gain=0.5,
            weight_mode=wmode,
            lazy_expert_step=True,
        )
        assert u == 2
        assert torch.equal(p4[1], p4_init[1])
        assert st4["expert_steps"].tolist() == [1, 0, 1]
        assert torch.isfinite(p4).all()

    # Per-expert bc1_e/bc2_e parity via ZipSRAdamW(expert_chunked_3d=True, lazy_expert_step=True).
    p_moe = nn.Parameter(
        torch.randn(4, 32, 32, dtype=torch.bfloat16)
    )  # numel=4096 -> quantized 4-bit
    p_moe_ref = nn.Parameter(p_moe.detach().clone())
    opt_moe = ZipSRAdamW(
        [p_moe],
        lr=1e-2,
        weight_decay=0.1,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        warn_untagged_params=False,
    )
    opt_ref = ZipSRAdamW(
        [p_moe_ref],
        lr=1e-2,
        weight_decay=0.1,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        warn_untagged_params=False,
    )
    g_ref_last: torch.Tensor | None = None
    for step_i in range(3):
        g = torch.zeros_like(p_moe)
        g[0] = torch.randn_like(g[0])
        if step_i == 2:
            g[1] = torch.randn_like(g[1])
            g_ref_last = g[1].clone()
        p_moe.grad = g
        opt_moe.step()
    assert opt_moe.state[p_moe]["expert_steps"].tolist() == [3, 1, 0, 0]
    assert torch.equal(p_moe[2:], p_moe_ref[2:])
    # Expert 1 activated only on step 2 (t_e=1) matches standalone t_e=1 update bit-for-bit.
    assert g_ref_last is not None
    g_solo = torch.zeros_like(p_moe_ref)
    g_solo[1] = g_ref_last
    p_moe_ref.grad = g_solo
    opt_ref.step()
    assert torch.equal(p_moe[1], p_moe_ref[1])
    # Verify ZipSRAdamW state_dict roundtrip accepts MoE3D shapes + expert_steps.
    sd = opt_moe.state_dict()
    opt_reload = ZipSRAdamW(
        [p_moe_ref],
        lr=1e-2,
        weight_decay=0.1,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        warn_untagged_params=False,
    )
    opt_reload.load_state_dict(sd)
    assert opt_reload.state[p_moe_ref]["expert_steps"].tolist() == [3, 1, 0, 0]
    assert view_moe_experts_2d(p_moe)[1:] == (4, 1024)


def test_triton_moe3d_offline_hip_gfx1101_compile() -> None:
    if not TRITON_ZIPSR_AVAILABLE:
        pytest.skip("triton not installed")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    src = ASTSource(
        fn=zipsr_adamw_4bit_moe3d_v3_kernel,
        signature={
            "p_ptr": "*bf16",
            "g_ptr": "*bf16",
            "m_q_ptr": "*u8",
            "m_scale_ptr": "*fp32",
            "v_q_ptr": "*u8",
            "v_scale_ptr": "*fp32",
            "kahan_ptr": "*bf16",
            "active_expert_mask_ptr": "*u8",
            "expert_steps_ptr": "*i64",
            "expert_id_map_ptr": "*i64",
            "lr_scale_ptr": "*fp32",
            "expert_numel": "i32",
            "blocks_per_expert": "i32",
            "lr": "fp32",
            "beta1": "fp32",
            "beta2": "fp32",
            "eps": "fp32",
            "weight_decay": "fp32",
            "eco_ef_gain": "fp32",
            "eco_ef_cap": "fp32",
            "base_seed_u64": "u64",
            "packed_tbl_ptr": "*fp32",
            "sqrt_pair_u64_ptr": "*u64",
            "lr_ptr": "*fp32",
            "monitor_row_ptr": "*fp32",
            "monitor_cnt_ptr": "*fp32",
        },
        constexprs={
            "BLOCKS_PER_PROGRAM": 4,
            "WEIGHT_MODE": 1,
            "USE_CAUTIOUS": True,
            "M_STOCHASTIC": False,
            "USE_L1_LUT": True,
            "HAS_ACTIVE_MASK": True,
            "HAS_EXPERT_ID_MAP": False,
            "HAS_LR_SCALE": False,
            "SPARSE_PG_INDEXING": False,
            "PHILOX_ROUNDS": 7,
            "LUT_CACHE_MOD": ".ca",
            "CAPTURED_TENSORS": False,
            "EPILOGUE": 0,
            "M_CODEBOOK": 0,
        },
    )
    compiled = triton.compile(src, target=GPUTarget("hip", "gfx1101", 32))
    assert compiled is not None


def test_sm120_moe3d_tail_0x77_expert_id_map_and_ema_scratch_reuse() -> None:
    # Change 3B: [16, 53, 71] unaligned tail pads NF4 invalid lanes with code 7 (0x77) and Dyn4 with 0 (0x00).
    torch.manual_seed(0)
    p_tail = nn.Parameter(torch.randn(16, 53, 71, dtype=torch.bfloat16))
    g_tail = torch.randn_like(p_tail)
    st_tail = init_moe3d_expert_state(p_tail, weight_mode=WEIGHT_MODE_BF16_SR_NOECO)
    step_moe3d_cpu_ref(p_tail, g_tail, st_tail, lr=1e-2, lazy_expert_step=False)
    e_numel = 53 * 71
    b_per_e = (e_numel + 127) // 128
    for e_idx in range(16):
        m_bytes = st_tail["m_q"][e_idx].reshape(-1)
        v_bytes = st_tail["v_q"][e_idx].reshape(-1)
        assert m_bytes.numel() == b_per_e * 64
        # Odd boundary element e_numel-1=3762 -> byte 1881 low nibble valid, high nibble MUST be 7 (0x70) / 0.
        assert (int(m_bytes[e_numel // 2].item()) >> 4) == 7
        assert (int(v_bytes[e_numel // 2].item()) >> 4) == 0
        # Remaining tail bytes strictly 0x77 (m_q) and 0x00 (v_q).
        tail_start = (e_numel // 2) + 1
        assert torch.all(m_bytes[tail_start:] == 0x77)
        assert torch.all(v_bytes[tail_start:] == 0x00)

    # Change 3C: expert_id_map makes compacted slice update match unpaged expert 3 bit-for-bit.
    p_full = nn.Parameter(torch.randn(4, 32, 32, dtype=torch.bfloat16))
    g_full = torch.zeros_like(p_full)
    g_full[3] = torch.randn_like(g_full[3])
    st_full = init_moe3d_expert_state(p_full, weight_mode=WEIGHT_MODE_BF16_SR_NOECO)
    p_sub = nn.Parameter(p_full[3:4].detach().clone())
    g_sub = g_full[3:4].clone()
    st_sub = init_moe3d_expert_state(p_sub, weight_mode=WEIGHT_MODE_BF16_SR_NOECO)
    step_moe3d_cpu_ref(p_full, g_full, st_full, lr=1e-2, base_seed=12345, lazy_expert_step=True)
    step_moe3d_cpu_ref(
        p_sub,
        g_sub,
        st_sub,
        lr=1e-2,
        base_seed=12345,
        lazy_expert_step=False,
        expert_id_map=torch.tensor([3], dtype=torch.int64),
    )
    assert torch.equal(p_sub[0], p_full[3])
    assert torch.equal(st_sub["m_q"][0], st_full["m_q"][3])
    assert torch.equal(st_sub["v_q"][0], st_full["v_q"][3])

    # Change 4: HostPolyakEMA reuses one preallocated CPU FP32 scratch buffer across BF16 updates.
    m_bf16 = nn.Sequential(nn.Linear(32, 16, bias=False), nn.Linear(16, 64, bias=False)).to(
        dtype=torch.bfloat16
    )
    m_bf16[0].weight.data.fill_(0.0)
    m_bf16[1].weight.data.fill_(0.0)
    ema = HostPolyakEMA(m_bf16, decay=0.5, mode="ema", update_every=1, async_cpu_thread=False)
    try:
        mem = ema.report_memory_bytes()
        assert mem["gpu_persistent_bytes"] == 0 and mem["gpu_scratch_bytes"] == 0
        assert mem["host_scratch_bytes"] == (16 * 64) * 4
        assert ema._cpu_f32_scratch is not None
        ptr0 = ema._cpu_f32_scratch.data_ptr()
        for val in (2.0, 4.0, 6.0):
            m_bf16[0].weight.data.fill_(val)
            m_bf16[1].weight.data.fill_(val)
            ema.update()
        assert ema._cpu_f32_scratch.data_ptr() == ptr0
        assert torch.allclose(ema.get_shadow("1.weight"), torch.full((64, 16), 4.25), atol=1e-5)
    finally:
        ema.close()


def test_expert_paged_zipsr_cold_skip_and_30b_80b_budget() -> None:
    torch.manual_seed(0)
    moe = nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))
    moe_init = moe.detach().clone()
    base = ZipSRAdamW(
        [moe],
        lr=1e-2,
        weight_decay=0.2,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        warn_untagged_params=False,
    )
    pager = ExpertPagedZipSR(
        base, page_mode="states_only", pin_memory=False, lazy_skip_cold_experts=True
    )
    g = torch.zeros_like(moe)
    g[0] = torch.randn_like(g[0])
    g[2] = torch.randn_like(g[2])
    moe.grad = g
    pager.step()

    stats = pager.report_expert_paging_stats()
    assert stats["experts_total_seen"] == 4
    assert stats["experts_active_transferred"] == 2
    assert stats["experts_cold_skipped"] == 2
    assert stats["cold_skip_fraction"] == pytest.approx(0.5)
    assert stats["bytes_skipped_estimate"] > 0
    assert torch.equal(moe[1], moe_init[1]) and torch.equal(moe[3], moe_init[3])

    # 30B-A3B fits inside 128 GB RAM (~91.9 GB, > 3.7x smaller than FP32 OOM 360 GB).
    b30 = estimate_moe_host_ram_bytes(30_000_000_000)
    assert b30["weight_gb"] == pytest.approx(60.0)
    assert b30["state_gb"] == pytest.approx(31.875)
    assert b30["combined_persistent_gb"] == pytest.approx(91.875)
    assert b30["fits_128gb"] is True
    assert b30["compression_vs_fp32_oom"] > 3.7
    assert b30["recommended_mode"] == "weights_and_states"

    # 80B BF16 (~160 GB weights) exceeds 128 GB RAM and emits explicit warning.
    with pytest.warns(UserWarning, match=r"128\.0 GB.*nvme_spill_dir"):
        b80 = estimate_moe_host_ram_bytes(80_000_000_000)
    assert b80["weight_gb"] == pytest.approx(160.0)
    assert b80["fits_128gb"] is False
    assert b80["recommended_mode"] == "nvme_spill_or_fp8_cold_weights"

    # Unimplemented modes fail closed with NotImplementedError; weights_and_states (BF16) is enabled in v0.2.0.dev7.
    _ws_pager = ExpertPagedZipSR(
        ZipSRAdamW(
            [nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))],
            warn_untagged_params=False,
            use_triton=False,
            expert_chunked_3d=True,
        ),
        page_mode="weights_and_states",
        defer_hook_attach=True,
        pin_memory=False,
    )
    assert _ws_pager.page_mode == "weights_and_states"
    with (
        pytest.raises(ValueError, match="BF16 cold weights"),
        pytest.warns(FutureWarning, match="v0.4"),
    ):
        ExpertPagedZipSR(
            ZipSRAdamW(
                [nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))],
                warn_untagged_params=False,
                use_triton=False,
            ),
            page_mode="weights_and_states",
            cold_weight_dtype="fp8_e4m3",
        )
    with (
        pytest.raises(ValueError, match="nvme_spill_dir"),
        pytest.warns(FutureWarning, match="v0.4"),
    ):
        ExpertPagedZipSR(
            ZipSRAdamW(
                [nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))],
                warn_untagged_params=False,
                use_triton=False,
            ),
            page_mode="states_only",
            nvme_spill_dir="/tmp/unimplemented_nvme_spill",
        )

    # Fail-closed MemoryError when states_only persistent bytes > budget and nvme_spill_dir is None.
    with pytest.raises(MemoryError, match="nvme_spill_dir"):
        ExpertPagedZipSR(
            ZipSRAdamW(
                [nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))],
                warn_untagged_params=False,
                use_triton=False,
            ),
            page_mode="states_only",
            host_ram_budget_gb=1e-6,
            nvme_spill_dir=None,
        )


def test_rt12_fixes_and_public_graduation() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.6"
    assert "HostPolyakEMA" in zipsr_adamw.__all__, "Missing public export: HostPolyakEMA"
    for sym in (
        "ExpertPagedZipSR",
        "FSDP2StepInBackwardController",
        "estimate_moe_host_ram_bytes",
        "ZeroSyncInBackwardClipper",
        "validate_or_rescale_ema_norm_for_world_size",
    ):
        assert sym in zipsr_adamw._COMPAT_EXPORTS, f"Missing compat export: {sym}"
        assert hasattr(zipsr_adamw, sym)
    assert FSDP2StepInBackwardController in (
        zipsr_adamw.FSDP2StepInBackwardController,
        zdist.FSDP2StepInBackwardController,
    )
    assert ZeroSyncInBackwardClipper in (
        zipsr_adamw.ZeroSyncInBackwardClipper,
        zdist.ZeroSyncInBackwardClipper,
    )

    # RT-12 #1: step_with_probe subclass byte accounting includes ema_grad_norm (4B) + ema_norm_step (8B) = 12B.
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt = ZipSRAdamW(
        [p], lr=1e-3, state_format="subclass", use_triton=False, warn_untagged_params=False
    )
    p.grad = torch.randn_like(p)
    probe_no_ema = opt.step_with_probe()
    opt.state[p]["ema_grad_norm"] = torch.tensor(1.5, dtype=torch.float32)
    opt.state[p]["ema_norm_step"] = torch.tensor(4, dtype=torch.int64)
    p.grad = torch.randn_like(p)
    probe_with_ema = opt.step_with_probe()
    assert probe_with_ema["state_bytes"] - probe_no_ema["state_bytes"] == 12

    # RT-12 #2: load_state_dict validates ema_grad_norm (0-D fp32) & ema_norm_step (0-D int64).
    sd_ok = opt.state_dict()
    opt.load_state_dict(sd_ok)
    assert opt.state[p]["ema_grad_norm"].dtype is torch.float32
    assert opt.state[p]["ema_norm_step"].dtype is torch.int64

    sd_bad_dt = copy.deepcopy(sd_ok)
    next(iter(sd_bad_dt["state"].values()))["ema_grad_norm"] = torch.tensor(
        1.0, dtype=torch.float16
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        opt.load_state_dict(sd_bad_dt)

    sd_bad_step_dt = copy.deepcopy(sd_ok)
    next(iter(sd_bad_step_dt["state"].values()))["ema_norm_step"] = torch.tensor(
        1, dtype=torch.int32
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        opt.load_state_dict(sd_bad_step_dt)

    sd_bad_ndim = copy.deepcopy(sd_ok)
    next(iter(sd_bad_ndim["state"].values()))["ema_grad_norm"] = torch.tensor(
        [1.0], dtype=torch.float32
    )
    with pytest.raises(ValueError, match="0-D"):
        opt.load_state_dict(sd_bad_ndim)

    # RT-12 #3: world-size-aware DCP resharding guard/scaling for shard-local ema_grad_norm.
    sd_ws = copy.deepcopy(sd_ok)
    sd_ws["zipsr_meta"]["ema_world_size"] = 4
    with pytest.raises(ValueError, match="world_size mismatch"):
        validate_or_rescale_ema_norm_for_world_size(
            copy.deepcopy(sd_ws), target_world_size=1, mode="raise"
        )
    sd_rescaled = validate_or_rescale_ema_norm_for_world_size(
        copy.deepcopy(sd_ws), target_world_size=1, mode="rescale"
    )
    assert float(
        next(iter(sd_rescaled["state"].values()))["ema_grad_norm"].item()
    ) == pytest.approx(3.0, rel=1e-6)
    assert sd_rescaled["zipsr_meta"]["ema_world_size"] == 1
    sd_reset = validate_or_rescale_ema_norm_for_world_size(
        copy.deepcopy(sd_ws), target_world_size=1, mode="reset"
    )
    assert "ema_grad_norm" not in next(iter(sd_reset["state"].values()))

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=1),
        pytest.warns(UserWarning, match="ema_world_size=4"),
    ):
        opt.load_state_dict(sd_ws)


def test_upstream_pr_draft_packs_exist_and_clean() -> None:
    expected = ("pytorch_ao_rfc.md", "hf_trl_issue_and_pr.md", "axolotl_pr.md", "verl_v1_pr.md")
    forbidden = ("setup_" + "forge", "scratch" + "pad", "loop_" + "gates")
    for fname in expected:
        p = REPO_ROOT / "docs" / "upstream_prs" / fname
        assert p.is_file(), f"Missing PR draft: {p}"
        text = p.read_text(encoding="utf-8")
        assert len(text) > 500
        assert "a2o-labs/zipsr-adamw" in text
        for tok in forbidden:
            assert tok not in text, f"Forbidden token {tok!r} in {p}"


def test_v020dev3_real_2026_moe_grouping_f01_f05() -> None:
    from zipsr_adamw.grouping import (
        is_moe_grouped_tensor,
        split_zipsr_named_params,
        split_zipsr_param_groups,
    )

    class _Qwen4MoeTextExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.zeros(16, 256, 128, dtype=torch.bfloat16))

    class _MiniCPM5MoeExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Parameter(torch.zeros(16, 256, 128, dtype=torch.bfloat16))

    class _Hybrid2026Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # F-03: non-standard nn.Embedding attribute name
            self.custom_tok_table = nn.Embedding(32, 16)
            # F-01 + F-04: conv1d, shortconv, vision pos table, 5D patch_embed
            self.linear_attn = nn.Module()
            self.linear_attn.conv1d = nn.Conv1d(8192, 8192, kernel_size=4, groups=8192, bias=False)
            self.linear_attn.in_proj_a = nn.Linear(16, 16, bias=False)
            self.linear_attn.in_proj_b = nn.Linear(16, 16, bias=False)
            self.conv = nn.Module()
            self.conv.conv = nn.Conv1d(2048, 2048, kernel_size=3, groups=2048, bias=False)
            self.vision_tower = nn.Module()
            self.vision_tower.patch_embedder = nn.Module()
            self.vision_tower.patch_embedder.position_embedding_table = nn.Parameter(
                torch.zeros(2, 10240, 1152, dtype=torch.bfloat16)
            )
            self.visual = nn.Module()
            self.visual.patch_embed = nn.Module()
            self.visual.patch_embed.proj = nn.Conv3d(3, 1152, kernel_size=(2, 16, 16), bias=False)
            # Real grouped 3D MoE experts
            self.qwen_experts = _Qwen4MoeTextExperts()
            self.minicpm_experts = _MiniCPM5MoeExperts()
            # F-02 + F-04 + F-06
            self.mlp = nn.Module()
            self.mlp.shared_expert_gate = nn.Linear(16, 16, bias=False)
            self.mlp.gate_proj = nn.Linear(16, 32, bias=False)
            self.per_layer_input_gate = nn.Linear(16, 16, bias=False)
            self.self_attn = nn.Module()
            self.self_attn.q_gate_proj = nn.Linear(16, 32, bias=False)

    def _group_map(
        q_groups: list[dict[str, object]], f_groups: list[dict[str, object]]
    ) -> dict[str, dict[str, object]]:
        out: dict[str, dict[str, object]] = {}
        for grp in q_groups + f_groups:
            names = grp["param_names"]
            assert isinstance(names, list)
            for nm in names:
                out[str(nm)] = grp
        return out

    model = _Hybrid2026Model()
    q_grps, f_grps, _emb_ids, _norm_ids = split_zipsr_param_groups(
        model, lr=1e-3, weight_decay=0.1, promote_dtypes=False
    )
    by_name = _group_map(q_grps, f_grps)

    # F-01: conv1d, conv.conv, position_embedding_table, 5D patch_embed NEVER enter moe3d or ExpertPagedZipSR.
    opt = ZipSRAdamW(q_grps + f_grps, lr=1e-3, use_triton=False, expert_chunked_3d=True)
    pager = ExpertPagedZipSR(opt, page_mode="states_only", pin_memory=False)
    for bad_name in (
        "linear_attn.conv1d.weight",
        "conv.conv.weight",
        "vision_tower.patch_embedder.position_embedding_table",
        "visual.patch_embed.proj.weight",
    ):
        grp = by_name[bad_name]
        names = grp["param_names"]
        params = grp["params"]
        assert isinstance(names, list) and isinstance(params, list)
        p = params[names.index(bad_name)]
        assert grp["is_moe_grouped"] is False, f"{bad_name} misclassified as MoE"
        assert opt._should_use_moe3d(p, grp) is False, f"{bad_name} entered _should_use_moe3d"
        assert pager._is_moe_grouped_param(p, grp) is False, f"{bad_name} entered ExpertPagedZipSR"

    # Also verify bare untagged conv1d [8192,1,4] & 5D [1152,3,2,16,16] rejected even with expert_chunked_3d=True.
    bare_conv = nn.Parameter(torch.zeros(8192, 1, 4, dtype=torch.bfloat16))
    bare_5d = nn.Parameter(torch.zeros(1152, 3, 2, 16, 16, dtype=torch.bfloat16))
    bare_opt = ZipSRAdamW(
        [bare_conv, bare_5d],
        lr=1e-3,
        use_triton=False,
        expert_chunked_3d=True,
        warn_untagged_params=False,
    )
    bare_pager = ExpertPagedZipSR(bare_opt, page_mode="states_only", pin_memory=False)
    assert bare_opt._should_use_moe3d(bare_conv, bare_opt.param_groups[0]) is False
    assert bare_opt._should_use_moe3d(bare_5d, bare_opt.param_groups[0]) is False
    assert bare_pager._is_moe_grouped_param(bare_conv, bare_opt.param_groups[0]) is False
    assert bare_pager._is_moe_grouped_param(bare_5d, bare_opt.param_groups[0]) is False

    # F-04: conv1d gets fp32_state=True and cautious_exempt=True; Conv* modules get fp32_state=True.
    assert by_name["linear_attn.conv1d.weight"]["fp32_state"] is True
    assert by_name["linear_attn.conv1d.weight"]["cautious_exempt"] is True
    assert by_name["conv.conv.weight"]["fp32_state"] is True
    assert by_name["visual.patch_embed.proj.weight"]["fp32_state"] is True

    # Real grouped 3D experts DO get is_moe_grouped=True and enter moe3d + ExpertPagedZipSR.
    for good_name in ("qwen_experts.gate_up_proj", "minicpm_experts.down_proj"):
        grp = by_name[good_name]
        names = grp["param_names"]
        params = grp["params"]
        assert isinstance(names, list) and isinstance(params, list)
        p = params[names.index(good_name)]
        assert grp["is_moe_grouped"] is True
        assert opt._should_use_moe3d(p, grp) is True
        assert pager._is_moe_grouped_param(p, grp) is True

    # Direct helper check on synthetic 3D position table with non-expert module.
    assert (
        is_moe_grouped_tensor(
            "vision_tower.patch_embedder.position_embedding_table",
            model.vision_tower.patch_embedder.position_embedding_table,
        )
        is False
    )

    # F-02 + F-03 + F-04: cautious exemptions (incl. arbitrary nn.Embedding name).
    for ex_name in (
        "custom_tok_table.weight",
        "mlp.shared_expert_gate.weight",
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
        "per_layer_input_gate.weight",
    ):
        assert by_name[ex_name]["cautious_exempt"] is True, f"Expected cautious_exempt on {ex_name}"

    # F-06: dot-segment safety preserved on gate_proj / gate_up_proj / q_gate_proj.
    for non_ex_name in (
        "mlp.gate_proj.weight",
        "qwen_experts.gate_up_proj",
        "self_attn.q_gate_proj.weight",
    ):
        assert by_name[non_ex_name]["cautious_exempt"] is False, f"{non_ex_name} must NOT be exempt"

    # Named-param-only path: F-03 embeddings + F-04 conv1d/in_proj + F-05 all 2026 norms + suffix fallback.
    norm_tokens = (
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "post_feedforward_layernorm_1",
        "post_feedforward_layernorm_2",
        "hc_norm",
        "norm_conv",
        "norm_key",
        "norm_query",
        "operator_norm",
        "post_operator_norm",
        "post_ffn_norm",
        "embedding_norm",
        "q_layernorm",
        "k_layernorm",
        "q_a_layernorm",
        "kv_a_layernorm",
        "norm_f",
        "enorm",
        "hnorm",
    )
    named_items: list[tuple[str, torch.Tensor]] = [
        ("backbone.embeddings.weight", nn.Parameter(torch.zeros(32, 16))),
        ("model.embed_tokens_per_layer.weight", nn.Parameter(torch.zeros(32, 16))),
        ("model.ngram_embedding.weight", nn.Parameter(torch.zeros(32, 16))),
        ("model.layers.0.shared_expert_gate.weight", nn.Parameter(torch.zeros(16, 16))),
        ("model.layers.0.linear_attn.conv1d.weight", nn.Parameter(torch.zeros(8192, 1, 4))),
        ("model.layers.0.linear_attn.in_proj_a.weight", nn.Parameter(torch.zeros(16, 16))),
        ("model.layers.0.linear_attn.in_proj_b.weight", nn.Parameter(torch.zeros(16, 16))),
        ("model.layers.0.per_layer_input_gate.weight", nn.Parameter(torch.zeros(16, 16))),
        ("model.layers.0.mlp.gate_proj.weight", nn.Parameter(torch.zeros(32, 16))),
        ("model.layers.0.experts.gate_up_proj", nn.Parameter(torch.zeros(16, 256, 128))),
        ("model.layers.0.self_attn.q_gate_proj.weight", nn.Parameter(torch.zeros(32, 16))),
        ("model.layers.0.novel_custom_norm.weight", nn.Parameter(torch.ones(16))),
        ("model.layers.0.custom_rmsnorm.weight", nn.Parameter(torch.ones(16))),
    ]
    for tok in norm_tokens:
        named_items.append((f"model.layers.0.{tok}.weight", nn.Parameter(torch.ones(16))))

    nq, nf, _ne, _nn = split_zipsr_named_params(named_items, lr=1e-3, weight_decay=0.1)
    n_map = _group_map(nq, nf)
    for emb_name in (
        "backbone.embeddings.weight",
        "model.embed_tokens_per_layer.weight",
        "model.ngram_embedding.weight",
    ):
        assert n_map[emb_name]["zipsr_emb"] is True
        assert n_map[emb_name]["cautious_exempt"] is True
    assert n_map["model.layers.0.shared_expert_gate.weight"]["cautious_exempt"] is True
    assert n_map["model.layers.0.linear_attn.conv1d.weight"]["fp32_state"] is True
    assert n_map["model.layers.0.linear_attn.conv1d.weight"]["cautious_exempt"] is True
    assert n_map["model.layers.0.linear_attn.conv1d.weight"]["is_moe_grouped"] is False
    assert n_map["model.layers.0.linear_attn.in_proj_a.weight"]["cautious_exempt"] is True
    assert n_map["model.layers.0.linear_attn.in_proj_b.weight"]["cautious_exempt"] is True
    assert n_map["model.layers.0.per_layer_input_gate.weight"]["cautious_exempt"] is True
    assert n_map["model.layers.0.mlp.gate_proj.weight"]["cautious_exempt"] is False
    assert n_map["model.layers.0.experts.gate_up_proj"]["cautious_exempt"] is False
    assert n_map["model.layers.0.experts.gate_up_proj"]["is_moe_grouped"] is True
    assert n_map["model.layers.0.self_attn.q_gate_proj.weight"]["cautious_exempt"] is False
    for nm in [f"model.layers.0.{tok}.weight" for tok in norm_tokens] + [
        "model.layers.0.novel_custom_norm.weight",
        "model.layers.0.custom_rmsnorm.weight",
    ]:
        assert n_map[nm]["zipsr_norm"] is True, f"Expected zipsr_norm on {nm}"
        assert n_map[nm]["weight_decay"] == 0.0, f"Expected weight_decay=0 on {nm}"
        assert n_map[nm]["fp32_state"] is True, f"Expected fp32_state on {nm}"
