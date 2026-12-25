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
"""Unit tests for ZipSR-AdamW v0.2.8 patch 4 Four-Pillar features (F1-F4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core import step_dispatch as sd_mod
from zipsr_adamw.core.step_cpu import (
    init_moe3d_expert_state,
    step_moe3d_cpu_ref,
)
from zipsr_adamw.grouping import split_zipsr_param_groups
from zipsr_adamw.kernels import triton_moe3d as moe_mod
from zipsr_adamw.kernels.backend import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_FP32_MASTER,
    is_triton_pdl_safe,
)
from zipsr_adamw.kernels.plugin_api import (
    SUPPORTED_SCALAR_ABIS,
    TritonZipSRKernelBackend,
    ZipSRFlatArenaKernelBackend,
    ZipSRKernelBackend,
    get_backend_v2_capabilities,
)
from zipsr_adamw.runtime.delta_sync import (
    _UNSAFE_REPACKED_MOE_BACKENDS,
    SparseTensorDelta,
    VersionedDeltaRing,
    apply_vllm_sparse_patch,
    compute_layout_signature,
    sglang_zipsr_sparse_weight_loader,
    validate_sparse_delta_layout,
)
from zipsr_adamw.runtime.presets import (
    PRESET_CONFIGS,
    VLA_CONTINUOUS_TOKENS,
    build_zipsr_preset,
)
from zipsr_adamw.runtime.rlvr_sync import (
    ZipSRWeightSync,
)


def _group_map(
    q_grps: list[dict[str, Any]], f_grps: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for kind, grps in (("quant", q_grps), ("fp32", f_grps)):
        for g in grps:
            for p, nm in zip(g["params"], g["param_names"], strict=True):
                out[nm] = {**g, "group_kind": kind, "param_dtype": p.dtype}
    return out


# ---------------------------------------------------------------------------
# F1: MoE layout signature fail-closed guard
# ---------------------------------------------------------------------------


def test_f1_layout_signature_determinism_and_fail_closed_backends() -> None:
    expected_unsafe = {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_CUTLASS",
        "FLASHINFER_TRTLLM",
        "AITER",
    }
    assert _UNSAFE_REPACKED_MOE_BACKENDS == expected_unsafe

    s1 = compute_layout_signature(["b.weight", "a.weight", "a.weight"], moe_backend="triton")
    s2 = compute_layout_signature(["a.weight", "b.weight"], moe_backend="TRITON")
    assert s1 == s2
    assert len(s1["layer_set_hash"]) == 16
    assert s1["moe_backend"] == "TRITON"
    assert s1["w13_layout_tag"] == "canonical_gate_up"
    assert s1["process_weights_applied"] is False
    assert json.loads(json.dumps(s1)) == s1

    for bad_be in sorted(expected_unsafe):
        with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
            validate_sparse_delta_layout(s1, target_moe_backend=bad_be.lower())
        assert (
            validate_sparse_delta_layout(s1, target_moe_backend=bad_be, allow_repack_reload=True)
            is True
        )
        hdr_bad = compute_layout_signature(["a.weight", "b.weight"], moe_backend=bad_be)
        with pytest.raises(ValueError, match=r"4\.6%"):
            validate_sparse_delta_layout(hdr_bad, target_moe_backend="TRITON")

    assert validate_sparse_delta_layout(s1, target_moe_backend="TRITON") is True
    assert validate_sparse_delta_layout(s1, target_moe_backend="BATCHED_TRITON") is True

    with pytest.raises(ValueError, match="layer_set_hash mismatch"):
        validate_sparse_delta_layout(
            s1, target_moe_backend="TRITON", target_layer_names=["a.weight", "c.weight"]
        )
    with pytest.raises(ValueError, match="w13_layout_tag mismatch"):
        validate_sparse_delta_layout(
            s1, target_moe_backend="TRITON", target_w13_layout_tag="interleaved_gate_up"
        )

    # Backward compatibility: legacy header_sig=None remains accepted on safe backends.
    assert validate_sparse_delta_layout(None, target_moe_backend="TRITON") is True
    with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
        validate_sparse_delta_layout(None, target_moe_backend="AITER")


def test_f1_ring_vllm_sglang_and_rlvr_sync_signature_hooks() -> None:
    w = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    sig_ok = compute_layout_signature(["w"], moe_backend="TRITON")
    ring = VersionedDeltaRing(capacity=4)
    delta = SparseTensorDelta(
        "w", torch.tensor([0], dtype=torch.int32), torch.tensor([0x3F80], dtype=torch.uint16)
    )
    rec = ring.push([delta], layout_signature=sig_ok)
    assert rec.layout_signature == sig_ok
    rec_legacy = ring.push([delta])
    assert rec_legacy.layout_signature is None

    # vLLM patch apply hook: mismatch fails closed, unsigned legacy works.
    payload = {
        "w": (torch.tensor([0], dtype=torch.int32), torch.tensor([2.0], dtype=torch.bfloat16))
    }
    assert apply_vllm_sparse_patch({"w": w}, payload, moe_backend="TRITON") == 1
    assert float(w[0].item()) == 2.0
    assert apply_vllm_sparse_patch({"w": w}, payload, moe_backend="TRITON", header_sig=sig_ok) == 1
    with pytest.raises(ValueError, match="layer_set_hash mismatch"):
        apply_vllm_sparse_patch(
            {"w": w},
            payload,
            moe_backend="TRITON",
            header_sig=compute_layout_signature(["other"], moe_backend="TRITON"),
        )

    # SGLang loader hook.
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))

    m = _Tiny()
    assert sglang_zipsr_sparse_weight_loader(m, [("w", payload["w"])], header_sig=sig_ok) == 1
    with pytest.raises(ValueError, match="w13_layout_tag mismatch"):
        sglang_zipsr_sparse_weight_loader(
            m,
            [("w", payload["w"])],
            header_sig=sig_ok,
            target_w13_layout_tag="repacked_cutedsl",
        )

    # ZipSRWeightSync telemetry attaches JSON-safe layout_signature.
    loaded: list[tuple[str, torch.Tensor]] = []

    class _FakeEngine:
        def update_weights_from_tensor(self, tensors: list[tuple[str, torch.Tensor]]) -> None:
            loaded.extend(tensors)

    sync = ZipSRWeightSync(
        m, _FakeEngine(), backend="sglang", transport="colocate_ipc", moe_backend="TRITON"
    )
    stats = sync.push_weights()
    assert stats["layout_signature"]["moe_backend"] == "TRITON"
    assert stats["layout_signature"]["layer_set_hash"] == sig_ok["layer_set_hash"]


# ---------------------------------------------------------------------------
# F2: GDN/Mamba2/SSM/MoE precision islands & VLA continuous presets
# ---------------------------------------------------------------------------


def test_f2_tier1_tier2_precision_islands_and_vla_presets() -> None:
    class _HybridModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            mixer = nn.Module()
            mixer.A_log = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
            mixer.dt_bias = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
            mixer.D = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
            mixer.o_norm = nn.LayerNorm(32, dtype=torch.bfloat16)
            mixer.g_norm = nn.LayerNorm(32, dtype=torch.bfloat16)
            mixer.conv1d = nn.Conv1d(128, 128, kernel_size=4, bias=False, dtype=torch.bfloat16)
            mixer.q_conv1d = nn.Conv1d(128, 128, kernel_size=4, bias=False, dtype=torch.bfloat16)
            mixer.k_conv1d = nn.Conv1d(128, 128, kernel_size=4, bias=False, dtype=torch.bfloat16)
            mixer.v_conv1d = nn.Conv1d(128, 128, kernel_size=4, bias=False, dtype=torch.bfloat16)
            mixer.in_proj_a = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            mixer.in_proj_b = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            mixer.a_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            mixer.b_proj = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
            layer = nn.Module()
            layer.mixer = mixer
            layer.block = nn.Module()
            layer.block.d = nn.Parameter(torch.ones(64, 64, dtype=torch.bfloat16))
            mlp = nn.Module()
            mlp.gate = nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)
            mlp.gate.e_score_correction_bias = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
            mlp.gate_proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
            layer.mlp = mlp
            layer.router = nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)
            self.layers = nn.ModuleList([layer])

    m_def = _HybridModel()
    q_d, f_d, _, _ = split_zipsr_param_groups(
        m_def, lr=1e-3, weight_decay=0.1, promote_dtypes=True, conv_fp32_max_numel=1024
    )
    gd = _group_map(q_d, f_d)

    for nm in (
        "layers.0.mixer.A_log",
        "layers.0.mixer.dt_bias",
        "layers.0.mixer.D",
        "layers.0.mixer.o_norm.weight",
        "layers.0.mixer.g_norm.weight",
        "layers.0.router.weight",
        "layers.0.mlp.gate.weight",
        "layers.0.mlp.gate.e_score_correction_bias",
    ):
        assert gd[nm]["param_dtype"] is torch.float32, nm
        assert gd[nm]["fp32_state"] is True, nm
        assert gd[nm]["cautious_exempt"] is True, nm
        assert gd[nm]["group_kind"] == "fp32", nm

    # Unrelated .d and dense SwiGLU gate_proj MUST NOT be promoted.
    assert gd["layers.0.block.d"]["param_dtype"] is torch.bfloat16
    assert gd["layers.0.block.d"]["fp32_state"] is False
    assert gd["layers.0.mlp.gate_proj.weight"]["param_dtype"] is torch.bfloat16
    assert gd["layers.0.mlp.gate_proj.weight"]["fp32_state"] is False
    assert gd["layers.0.mlp.gate_proj.weight"]["cautious_exempt"] is False

    # Tier-2 default: fp32_state=True, cautious_exempt=True, BF16 weight preserved.
    tier2_names = (
        "layers.0.mixer.conv1d.weight",
        "layers.0.mixer.q_conv1d.weight",
        "layers.0.mixer.k_conv1d.weight",
        "layers.0.mixer.v_conv1d.weight",
        "layers.0.mixer.in_proj_a.weight",
        "layers.0.mixer.in_proj_b.weight",
        "layers.0.mixer.a_proj.weight",
        "layers.0.mixer.b_proj.weight",
    )
    for nm in tier2_names:
        assert gd[nm]["fp32_state"] is True, nm
        assert gd[nm]["cautious_exempt"] is True, nm
        assert gd[nm]["param_dtype"] is torch.bfloat16, nm

    # Tier-2 opt-in promote_ssm_conv_fp32=True promotes weights to FP32.
    m_prom = _HybridModel()
    q_p, f_p, _, _ = split_zipsr_param_groups(
        m_prom,
        lr=1e-3,
        weight_decay=0.1,
        promote_dtypes=True,
        conv_fp32_max_numel=1024,
        promote_ssm_conv_fp32=True,
    )
    gp = _group_map(q_p, f_p)
    for nm in tier2_names:
        assert gp[nm]["param_dtype"] is torch.float32, nm
        assert gp[nm]["group_kind"] == "fp32", nm

    # VLA continuous tokens and presets.
    for tok in (
        "action_head",
        "action_in_proj",
        "action_out_proj",
        "state_proj",
        "time_mlp_in",
        "time_mlp_out",
        "action_time_mlp_in",
        "action_time_mlp_out",
        "unet",
        "diffusion",
        "conv1d",
    ):
        assert tok in VLA_CONTINUOUS_TOKENS
    for preset_name in ("vla_finetune", "diffusion_flow", "looped_tied"):
        assert PRESET_CONFIGS[preset_name]["mode"] == "bf16_int8_kahan"
        assert PRESET_CONFIGS[preset_name]["continuous_tokens"] == VLA_CONTINUOUS_TOKENS
    m_vla = nn.Sequential(nn.Linear(32, 32, bias=False))
    b_loop = build_zipsr_preset(m_vla, "looped_tied", use_triton=False)
    assert b_loop.optimizer.mode == "bf16_int8_kahan"


# ---------------------------------------------------------------------------
# F3: Zero-scan active_expert_mask / tokens_per_expert + lazy_exact WD catch-up
# ---------------------------------------------------------------------------


def test_f3_zero_scan_active_mask_lazy_exact_and_flush() -> None:
    with pytest.raises(ValueError, match="cold_wd_policy"):
        ZipSRAdamW([nn.Parameter(torch.ones(128))], cold_wd_policy="bogus", use_triton=False)

    # 1. Zero-scan tokens_per_expert skips detect_active_expert_mask completely.
    p_tok = nn.Parameter(torch.ones(4, 32, 32, dtype=torch.float32))
    opt_tok = ZipSRAdamW(
        [{"params": [p_tok], "tokens_per_expert": torch.tensor([2, 0, 5, 0])}],
        lr=1e-2,
        weight_decay=0.1,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        warn_untagged_params=False,
    )
    p_tok.grad = torch.ones_like(p_tok)
    with (
        patch.object(
            sd_mod, "detect_active_expert_mask", side_effect=AssertionError("scan called!")
        ),
        patch.object(
            moe_mod, "detect_active_expert_mask", side_effect=AssertionError("scan called!")
        ),
    ):
        opt_tok.step()
    assert opt_tok.state[p_tok]["expert_steps"].tolist() == [1, 0, 1, 0]

    # 2. set_active_expert_mask + lazy_exact matches exact closed-form WD + standalone t_e=1 wake (FP32)
    # and matches dense AdamW g=0 cold experts on flush_lazy_expert_decay().
    torch.manual_seed(0)
    w0 = torch.randn(4, 32, 32, dtype=torch.float32)
    lr, wd = 0.05, 0.2
    p_lazy = nn.Parameter(w0.clone())
    p_dense = nn.Parameter(w0.clone())
    p_wake_ref = nn.Parameter(w0.clone())
    with torch.no_grad():
        p_wake_ref[1].mul_((1.0 - lr * wd) ** 3)
    opt_lazy = ZipSRAdamW(
        [p_lazy],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_dense = ZipSRAdamW(
        [p_dense],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=False,
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_wake_ref = ZipSRAdamW(
        [p_wake_ref],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        use_triton=False,
        warn_untagged_params=False,
    )
    g_wake = torch.randn(32, 32, dtype=torch.float32)
    # Experts 1 & 2 stay cold for 3 steps, then expert 1 wakes on step 4 (per-expert t_e=1).
    for s in range(4):
        g = torch.zeros_like(w0)
        g[0] = torch.randn(32, 32)
        active = torch.tensor([True, False, False, False])
        if s == 3:
            g[1] = g_wake
            active[1] = True
        opt_lazy.set_active_expert_mask(p_lazy, active)
        p_lazy.grad = g.clone()
        p_dense.grad = g.clone()
        with patch.object(
            sd_mod, "detect_active_expert_mask", side_effect=AssertionError("scan called!")
        ):
            opt_lazy.step()
        opt_dense.step()
        if s < 3:
            # Cold experts untouched in HBM before wake-up / flush.
            assert torch.equal(p_lazy[1], w0[1])
            assert torch.equal(p_lazy[2], w0[2])
    g_solo = torch.zeros_like(w0)
    g_solo[1] = g_wake
    p_wake_ref.grad = g_solo
    opt_wake_ref.step()
    assert torch.allclose(p_lazy[1], p_wake_ref[1], atol=1e-6, rtol=1e-6)
    # Expert 2 still cold until flush_lazy_expert_decay(), then matches dense g=0 exactly.
    assert torch.equal(p_lazy[2], w0[2])
    flushed = opt_lazy.flush_lazy_expert_decay()
    assert flushed == 2
    assert torch.allclose(p_lazy[2], p_dense[2], atol=1e-6, rtol=1e-6)
    assert opt_lazy.flush_lazy_expert_decay() == 0

    # 3. BF16 Kahan lazy_exact matches dense (g=0 cold) + Kahan-preserving wake ref (atol <= 1e-3).
    from zipsr_adamw.core.step_cpu import _apply_lazy_wd_to_row, flush_lazy_expert_decay_state

    w0_bf = torch.randn(4, 32, 32, dtype=torch.bfloat16)
    st_kl = init_moe3d_expert_state(w0_bf, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st_kd = init_moe3d_expert_state(w0_bf, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st_kr = init_moe3d_expert_state(w0_bf, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    p_kl, p_kd, p_kr = w0_bf.clone(), w0_bf.clone(), w0_bf.clone()
    _apply_lazy_wd_to_row(p_kr[1].view(-1), (1.0 - lr * wd) ** 3, st_kr["kahan_i8"][1])
    for s in range(4):
        g = torch.zeros_like(w0_bf)
        g[0] = torch.randn(32, 32, dtype=torch.bfloat16)
        if s == 3:
            g[1] = g_wake.to(torch.bfloat16)
        step_moe3d_cpu_ref(
            p_kl,
            g,
            st_kl,
            lr=lr,
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=True,
            cold_wd_policy="lazy_exact",
            capturable=True,
        )
        step_moe3d_cpu_ref(
            p_kd,
            g,
            st_kd,
            lr=lr,
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=False,
            capturable=True,
        )
    g_solo_bf = torch.zeros_like(w0_bf)
    g_solo_bf[1] = g_wake.to(torch.bfloat16)
    step_moe3d_cpu_ref(
        p_kr,
        g_solo_bf,
        st_kr,
        lr=lr,
        weight_decay=wd,
        weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        capturable=True,
    )
    assert float((p_kl[1].float() - p_kr[1].float()).abs().max().item()) <= 1e-3
    assert flush_lazy_expert_decay_state(p_kl, st_kl) == 2
    assert float((p_kl[2].float() - p_kd[2].float()).abs().max().item()) <= 1e-3
    assert math.isclose(
        float(st_kl["log_decay_acc"].item()), 4.0 * math.log1p(-lr * wd), rel_tol=1e-5
    )

    # 4. cold_wd_policy="skip" leaves cold experts untouched across cold steps and wake-up.
    p_skip = nn.Parameter(w0.clone())
    opt_skip = ZipSRAdamW(
        [p_skip],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        use_triton=False,
        warn_untagged_params=False,
    )
    for _s in range(3):
        g = torch.zeros_like(w0)
        g[0] = 1.0
        p_skip.grad = g
        opt_skip.step()
    assert opt_skip.flush_lazy_expert_decay() == 0
    assert torch.equal(p_skip[1:], w0[1:])

    # Sanity check direct FP32 step_moe3d_cpu_ref parity.
    p_ref_a, p_ref_b = w0.clone(), w0.clone()
    st_a = init_moe3d_expert_state(p_ref_a, weight_mode=WEIGHT_MODE_FP32_MASTER)
    st_b = init_moe3d_expert_state(p_ref_b, weight_mode=WEIGHT_MODE_FP32_MASTER)
    g0 = torch.zeros_like(w0)
    g0[0] = 0.5
    step_moe3d_cpu_ref(
        p_ref_a,
        g0,
        st_a,
        lr=0.01,
        weight_decay=0.1,
        weight_mode=WEIGHT_MODE_FP32_MASTER,
        lazy_expert_step=True,
    )
    step_moe3d_cpu_ref(
        p_ref_b,
        g0,
        st_b,
        lr=0.01,
        weight_decay=0.1,
        weight_mode=WEIGHT_MODE_FP32_MASTER,
        lazy_expert_step=False,
    )
    assert torch.equal(p_ref_a[1], w0[1])
    assert not torch.equal(p_ref_b[1], w0[1])


def test_f3_lazy_exact_overflow_skip_does_not_double_decay() -> None:
    """Skipped overflow steps (lr_scale=0/inf) must not apply catch-up or mutate e_acc."""
    torch.manual_seed(7)
    lr = 0.01
    wd = 0.1
    w0 = torch.ones((2, 8, 16), dtype=torch.bfloat16)
    p = w0.clone()
    st = init_moe3d_expert_state(p, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st["step"] = torch.tensor(0.0, dtype=torch.float32)

    g_hot0 = torch.zeros_like(w0)
    g_hot0[0] = 0.5
    # Two valid steps where expert 1 stays cold -> log_decay_acc accumulates 2 steps.
    for _ in range(2):
        step_moe3d_cpu_ref(
            p,
            g_hot0,
            st,
            lr=torch.tensor(lr, dtype=torch.float32),
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=True,
            cold_wd_policy="lazy_exact",
            capturable=True,
            lr_scale=torch.tensor(1.0, dtype=torch.float32),
        )
    expected_ld = 2.0 * math.log1p(-lr * wd)
    assert math.isclose(float(st["log_decay_acc"].item()), expected_ld, rel_tol=1e-5)
    assert float(st["expert_log_decay_acc"][1].item()) == 0.0
    p1_before_skip = p[1].clone()

    # Skipped overflow steps (lr_scale=0.0 and inf) with expert 1 marked active.
    g_hot1 = torch.zeros_like(w0)
    g_hot1[1] = 0.25
    for bad_scale in (0.0, float("inf")):
        step_moe3d_cpu_ref(
            p,
            g_hot1,
            st,
            lr=torch.tensor(lr, dtype=torch.float32),
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=True,
            cold_wd_policy="lazy_exact",
            capturable=True,
            lr_scale=torch.tensor(bad_scale, dtype=torch.float32),
        )
        assert torch.equal(p[1], p1_before_skip)
        assert float(st["expert_log_decay_acc"][1].item()) == 0.0
        assert math.isclose(float(st["log_decay_acc"].item()), expected_ld, rel_tol=1e-5)

    # Next valid step catches up exactly once (3 steps total decay, not 5).
    step_moe3d_cpu_ref(
        p,
        g_hot1,
        st,
        lr=torch.tensor(lr, dtype=torch.float32),
        weight_decay=wd,
        weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        capturable=True,
        lr_scale=torch.tensor(1.0, dtype=torch.float32),
    )
    assert math.isclose(
        float(st["expert_log_decay_acc"][1].item()),
        3.0 * math.log1p(-lr * wd),
        rel_tol=1e-5,
    )
    assert math.isclose(
        float(st["log_decay_acc"].item()),
        3.0 * math.log1p(-lr * wd),
        rel_tol=1e-5,
    )

    # Verify the Triton launch path guards catchup_t with eff_sc_ok / lr_ok_f.
    moe_src = (
        Path(__file__).resolve().parents[2] / "src" / "zipsr_adamw" / "kernels" / "triton_moe3d.py"
    ).read_text(encoding="utf-8")
    assert "torch.where(\n                eff_sc_ok," in moe_src
    assert "if lr_ok_f else torch.ones_like(e_acc)" in moe_src


# ---------------------------------------------------------------------------
# F4: ZipSRKernelBackend v2 flat-arena protocol & safe PDL helper
# ---------------------------------------------------------------------------


def test_f4_pdl_safety_gate_and_v2_flat_arena_protocol() -> None:
    assert is_triton_pdl_safe("cpu", capability=(9, 0), triton_version="3.8.0") is False
    assert is_triton_pdl_safe("cuda", capability=(8, 9), triton_version="3.8.0") is False
    assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.7.9") is False
    assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="dev") is False
    assert (
        is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0", warp_specialize=True)
        is False
    )
    with patch.object(torch.version, "hip", "6.4.43484"):
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0") is False
    with patch.object(torch.version, "hip", None):
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0") is True
        assert is_triton_pdl_safe("cuda", capability=(10, 0), triton_version="3.8.0+git") is True
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.10.1") is True

    assert "plugin_0d" in SUPPORTED_SCALAR_ABIS and "sleek" in SUPPORTED_SCALAR_ABIS
    builtin = TritonZipSRKernelBackend()
    assert builtin.supports_pdl is False
    assert builtin.scalar_abi == "plugin_0d"
    assert isinstance(builtin, ZipSRKernelBackend)
    assert not isinstance(builtin, ZipSRFlatArenaKernelBackend)

    class _V1Plugin:
        name = "mock_v1"
        priority = 1

        def supports(self, **kw: Any) -> bool:
            return True

        def step_single(self, **kw: Any) -> None:
            pass

    v1 = _V1Plugin()
    assert isinstance(v1, ZipSRKernelBackend)
    assert not isinstance(v1, ZipSRFlatArenaKernelBackend)
    assert get_backend_v2_capabilities(v1) == {
        "supports_pdl": False,
        "scalar_abi": "plugin_0d",
        "scalar_abi_known": True,
        "supports_flat_arena": False,
        "supports_prepare_flat_arena": False,
    }

    calls: list[dict[str, Any]] = []

    class _V2ArenaPlugin(_V1Plugin):
        name = "mock_v2"
        supports_pdl = False
        scalar_abi = "sleek"

        def prepare_flat_arena(
            self,
            m_items: list[dict[str, Any]],
            *,
            device: torch.device | str,
            is_cap: bool,
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any | None
        ]:
            del m_items, is_cap
            return (
                torch.zeros(4, dtype=torch.int64, device=device),
                torch.zeros(8, dtype=torch.float32, device=device),
                None,
                None,
                None,
            )

        def step_flat_arena(
            self,
            descriptor_buf: torch.Tensor,
            scalar_arena_buf: torch.Tensor,
            n_tensors: int,
            *,
            seed_ptr_0d: torch.Tensor | None = None,
            active_mask_buf: torch.Tensor | None = None,
            launch_pdl: bool = False,
            fused_epilogue_spec: Any | None = None,
        ) -> None:
            calls.append(
                {
                    "n_tensors": n_tensors,
                    "has_seed": seed_ptr_0d is not None,
                    "has_mask": active_mask_buf is not None,
                    "launch_pdl": launch_pdl,
                    "spec": fused_epilogue_spec,
                }
            )

    v2 = _V2ArenaPlugin()
    assert isinstance(v2, ZipSRKernelBackend)
    assert isinstance(v2, ZipSRFlatArenaKernelBackend)
    assert get_backend_v2_capabilities(v2) == {
        "supports_pdl": False,
        "scalar_abi": "sleek",
        "scalar_abi_known": True,
        "supports_flat_arena": True,
        "supports_prepare_flat_arena": True,
    }
    v2.step_flat_arena(
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(8, dtype=torch.float32),
        2,
        seed_ptr_0d=torch.zeros((), dtype=torch.int64),
        active_mask_buf=torch.ones(2, dtype=torch.uint8),
        launch_pdl=False,
        fused_epilogue_spec={"kind": "none"},
    )
    assert calls == [
        {
            "n_tensors": 2,
            "has_seed": True,
            "has_mask": True,
            "launch_pdl": False,
            "spec": {"kind": "none"},
        }
    ]

    # Ensure zero inline PTX / gdc_wait in kernels/.
    import ast

    kern_dir = Path(__file__).resolve().parents[2] / "src" / "zipsr_adamw" / "kernels"
    for kf in sorted(kern_dir.glob("*.py")):
        tree = ast.parse(kf.read_text(encoding="utf-8"), filename=kf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "inline_asm_elementwise", kf.name
            if isinstance(node, ast.Name):
                assert node.id not in ("inline_asm_elementwise", "gdc_wait"), kf.name
