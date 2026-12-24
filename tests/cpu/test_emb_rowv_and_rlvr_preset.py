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
"""CPU tests for `emb_state_mode='row_v_int8_m'`, `preset='rlvr'`, and `RT022-09` guards."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw.core.grouping_policy import normalize_emb_state_mode
from zipsr_adamw.integrations.trl import ZipSRTRLConfig, _create_zipsr_optimizer_for_trainer
from zipsr_adamw.integrations.verl import (
    ZipSRVerlAdamW,
    build_verl_tier0_config,
    tag_verl_model_for_zipsr,
)
from zipsr_adamw.runtime.kernels.triton_emb_rowv import (
    init_emb_rowv_state,
    step_emb_rowv_int8_m_eager,
)
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import step_fp8_epilogue_cpu_ref


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 128) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(self.embed_tokens(ids)))


@pytest.mark.parametrize("shape", [(17, 128), (19, 300), (32, 768)])
@pytest.mark.parametrize(
    "p_dtype,g_dtype",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_emb_rowv_eager_shapes_zero_rows_and_dynamic_range(
    shape: tuple[int, int], p_dtype: torch.dtype, g_dtype: torch.dtype
) -> None:
    torch.manual_seed(42)
    v_dim, d_dim = shape
    p = (torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.02).to(p_dtype)
    st = init_emb_rowv_state(p, capturable=False)
    for step_idx in range(1, 4):
        g = torch.randn(v_dim, d_dim, dtype=torch.float32)
        g[: v_dim // 2].zero_()
        if v_dim > 2:
            g[-1].mul_(1e3)
            g[-2].mul_(1e-3)
        step_emb_rowv_int8_m_eager(
            p,
            g.to(g_dtype),
            st,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
        )
        assert st["step"] == step_idx
        assert torch.isfinite(p.float()).all()
        assert torch.isfinite(st["v_row"]).all()
        assert torch.isfinite(st["m_scale_i8"]).all()
        assert (st["m_scale_i8"] >= 1e-35).all()


@pytest.mark.parametrize(
    ("v_dim", "d_dim", "expected_bpp"),
    [
        (262_144, 1536, 1.033854),
        (262_144, 8960, 1.031696),
        (50_304, 768, 1.036458),
    ],
)
def test_emb_rowv_exact_theoretical_byte_budget(
    v_dim: int, d_dim: int, expected_bpp: float
) -> None:
    n_blk = math.ceil(d_dim / 128)
    total_bytes = 4 * v_dim + v_dim * d_dim + 4 * v_dim * n_blk
    bpp = total_bytes / (v_dim * d_dim)
    assert round(bpp, 6) == expected_bpp


def test_emb_mode_alias_validation_and_contradictions() -> None:
    assert normalize_emb_state_mode("row_v_fp32_m_int8") == ("row_v_int8_m", False)
    assert normalize_emb_state_mode("row_v_int8_m") == ("row_v_int8_m", False)
    assert normalize_emb_state_mode(None, emb_state_fp32=True) == ("fp32", True)
    assert normalize_emb_state_mode(None, emb_state_fp32=False) == ("4bit", False)

    with pytest.raises(ValueError, match="Unsupported emb_state_mode"):
        normalize_emb_state_mode("int4_magic")
    with pytest.raises(ValueError, match="Contradictory"):
        normalize_emb_state_mode("row_v_int8_m", emb_state_fp32=True)
    with pytest.raises(ValueError, match="Contradictory"):
        normalize_emb_state_mode("4bit", emb_state_fp32=True)
    with pytest.raises(ValueError, match="Unsupported preset"):
        build_zipsr_adamw(_TinyLM(), preset="unknown_preset")


def test_emb_rowv_schema_v2_roundtrip_and_fail_closed() -> None:
    torch.manual_seed(0)
    m = _TinyLM(vocab=32, dim=128)
    bundle = build_zipsr_adamw(m, lr=1e-3, preset="rlvr", cast_2d_to_bf16=False)
    opt = bundle.optimizer
    assert opt.mode == "bf16_int8_kahan"
    assert opt.use_cautious is False
    assert opt.emb_state_mode == "row_v_int8_m"

    ids = torch.randint(0, 32, (2, 4))
    m(ids).float().sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    st_emb = opt.state[m.embed_tokens.weight]
    assert {"v_row", "m_q_i8", "m_scale_i8"} <= set(st_emb.keys())
    assert "m_q" not in st_emb and "v_q" not in st_emb
    sd = opt.state_dict()
    assert sd["zipsr_meta"]["emb_state_mode"] == "row_v_int8_m"

    m2 = _TinyLM(vocab=32, dim=128)
    opt2 = build_zipsr_adamw(m2, lr=1e-3, preset="rlvr", cast_2d_to_bf16=False).optimizer
    opt2.load_state_dict(copy.deepcopy(sd))
    for k in ("v_row", "m_q_i8", "m_scale_i8"):
        diff = float(
            (opt2.state[m2.embed_tokens.weight][k].float() - st_emb[k].float()).abs().max().item()
        )
        assert diff == 0.0

    # Fail-closed on emb_state_mode mismatch and wrong dtype.
    sd_bad_mode = copy.deepcopy(sd)
    sd_bad_mode["zipsr_meta"]["emb_state_mode"] = "4bit"
    with pytest.raises(ValueError, match="emb_state_mode"):
        opt2.load_state_dict(sd_bad_mode)

    sd_bad_dt = copy.deepcopy(sd)
    emb_pid = next(pid for pid, st in sd_bad_dt["state"].items() if "m_q_i8" in st)
    sd_bad_dt["state"][emb_pid]["m_q_i8"] = sd_bad_dt["state"][emb_pid]["m_q_i8"].to(torch.uint8)
    with pytest.raises(ValueError, match="dtype"):
        opt2.load_state_dict(sd_bad_dt)


@pytest.mark.parametrize(
    "bad_scale",
    [0.0, float("nan"), float("inf"), float("-inf"), -1.0],
)
def test_emb_rowv_and_fp8_lr_scale_guards_leave_state_untouched(bad_scale: float) -> None:
    # 1) emb_rowv guard
    p = torch.randn(16, 128, dtype=torch.float32)
    st = init_emb_rowv_state(p, capturable=False)
    g_ok = torch.randn_like(p)
    step_emb_rowv_int8_m_eager(
        p, g_ok, st, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01
    )
    p_ref = p.clone()
    v_ref = st["v_row"].clone()
    m_ref = st["m_q_i8"].clone()
    s_ref = st["m_scale_i8"].clone()
    step_before = (
        int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    )

    g_nan = torch.full_like(p, float("nan"))
    step_emb_rowv_int8_m_eager(
        p,
        g_nan,
        st,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        lr_scale=torch.tensor(bad_scale),
    )
    assert torch.equal(p, p_ref)
    assert torch.equal(st["v_row"], v_ref)
    assert torch.equal(st["m_q_i8"], m_ref)
    assert torch.equal(st["m_scale_i8"], s_ref)
    assert int(st["step"].item()) == step_before

    # 2) RT022-09 FP8 CPU ref guard consistency check
    p_fp8 = torch.randn(64, 128, dtype=torch.bfloat16)
    nb = p_fp8.numel() // 128
    st_fp8 = {
        "step": 0,
        "m_q": torch.full((p_fp8.numel() // 2,), 0x77, dtype=torch.uint8),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32),
        "v_q": torch.zeros((p_fp8.numel() // 2,), dtype=torch.uint8),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32),
    }
    rd = torch.empty((64, 128), dtype=torch.float8_e4m3fn)
    rs = torch.full((64, 4), 127, dtype=torch.uint8)
    step_fp8_epilogue_cpu_ref(
        p_fp8,
        torch.randn_like(p_fp8),
        st_fp8,
        mode="mxfp8_ue8m0_rowwise",
        row_data=rd,
        row_scale=rs,
        lr=1e-3,
    )
    p_snap = p_fp8.clone()
    ms_snap = st_fp8["m_scale"].clone()
    step_fp8_epilogue_cpu_ref(
        p_fp8,
        torch.full_like(p_fp8, float("nan")),
        st_fp8,
        mode="mxfp8_ue8m0_rowwise",
        row_data=rd,
        row_scale=rs,
        lr=1e-3,
        lr_scale=torch.tensor(bad_scale),
    )
    assert torch.isfinite(p_fp8.float()).all()
    assert torch.equal(p_fp8, p_snap)
    assert torch.equal(st_fp8["m_scale"], ms_snap)


def test_rlvr_preset_across_all_surfaces_and_override_precedence() -> None:
    # 1) build_zipsr_adamw + step_in_backward=True
    m = _TinyLM(vocab=32, dim=128)
    b = build_zipsr_adamw(m, lr=1e-3, preset="rlvr", step_in_backward=True, cast_2d_to_bf16=False)
    assert b.optimizer.mode == "bf16_int8_kahan"
    assert b.optimizer.use_cautious is False
    assert b.optimizer.emb_state_mode == "row_v_int8_m"
    m(torch.randint(0, 32, (2, 4))).float().sum().backward()
    b.controller.step()
    assert torch.isfinite(m.embed_tokens.weight).all()
    assert "v_row" in b.optimizer.state[m.embed_tokens.weight]

    # Explicit override precedence
    b_ovr = build_zipsr_adamw(
        _TinyLM(32, 128),
        preset="rlvr",
        mode="bf16_sr_noeco",
        use_cautious=True,
        cast_2d_to_bf16=False,
    )
    assert b_ovr.optimizer.mode == "bf16_sr_noeco"
    assert b_ovr.optimizer.use_cautious is True
    assert b_ovr.optimizer.emb_state_mode == "row_v_int8_m"

    # 2) ZipSRTRLConfig
    class _DummyTrainer:
        model = _TinyLM(32, 128)
        optimizer = None
        args = type(
            "A",
            (),
            {
                "learning_rate": 5e-6,
                "weight_decay": 0.01,
                "adam_beta1": 0.9,
                "adam_beta2": 0.999,
                "adam_epsilon": 1e-8,
                "gradient_accumulation_steps": 1,
            },
        )()

    t = _DummyTrainer()
    opt_trl = _create_zipsr_optimizer_for_trainer(t, ZipSRTRLConfig(preset="rlvr"))
    assert opt_trl.mode == "bf16_int8_kahan"
    assert opt_trl.use_cautious is False
    assert opt_trl.emb_state_mode == "row_v_int8_m"

    # 3) build_verl_tier0_config + ZipSRVerlAdamW
    vcfg = build_verl_tier0_config(preset="rlvr")
    assert vcfg["override_optimizer_config"]["mode"] == "bf16_int8_kahan"
    assert vcfg["override_optimizer_config"]["emb_state_mode"] == "row_v_int8_m"
    assert vcfg["override_optimizer_config"]["use_cautious"] is False

    mv = _TinyLM(32, 128)
    tag_verl_model_for_zipsr(mv)
    opt_v = ZipSRVerlAdamW(mv.parameters(), preset="rlvr", cast_2d_to_bf16=False)
    assert opt_v.mode == "bf16_int8_kahan"
    assert opt_v.use_cautious is False
    assert opt_v.emb_state_mode == "row_v_int8_m"

    # 4) Direct ZipSRAdamW(model, preset="rlvr")
    opt_d = ZipSRAdamW(_TinyLM(32, 128), preset="rlvr")
    assert (
        opt_d.mode == "bf16_int8_kahan"
        and opt_d.use_cautious is False
        and opt_d.emb_state_mode == "row_v_int8_m"
    )
