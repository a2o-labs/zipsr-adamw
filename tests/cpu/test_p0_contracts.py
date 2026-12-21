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
"""CPU contract tests covering all P0-1 blockers for `zipsr-adamw`."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import (
    ZIPSR_STATE_SCHEMA_VERSION,
    ZipSRAdamW,
    ZipsrEmb32StepController,
    build_zipsr_adamw,
    triton_launch_kwargs,
)
from zipsr_adamw.kernels import triton_v3


class _SmallMixedModel(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2, bias=False)
        self.fc2 = nn.Linear(d * 2, d, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.wte(idx)).to(dtype=self.fc1.weight.dtype)
        return self.fc2(torch.relu(self.fc1(h))).float()


def _make_bf16_model(seed: int = 20261220) -> _SmallMixedModel:
    torch.manual_seed(seed)
    m = _SmallMixedModel()
    m.fc1.weight.data = m.fc1.weight.data.to(dtype=torch.bfloat16)
    m.fc2.weight.data = m.fc2.weight.data.to(dtype=torch.bfloat16)
    return m


@pytest.mark.parametrize("mode", ["bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"])
def test_schema_v2_weights_only_20step_0ulp_resume(tmp_path: Path, mode: str) -> None:
    m_cont = _make_bf16_model()
    m_split = _make_bf16_model()
    m_split.load_state_dict(m_cont.state_dict())

    b_cont = build_zipsr_adamw(
        m_cont, mode=mode, lr=1e-3, weight_decay=0.1, use_triton=False, create_step_controller=False
    )
    b_split = build_zipsr_adamw(
        m_split,
        mode=mode,
        lr=1e-3,
        weight_decay=0.1,
        use_triton=False,
        create_step_controller=False,
    )

    batches = [
        torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(100 + s))
        for s in range(20)
    ]

    ckpt_path = tmp_path / f"ckpt_{mode}.pt"
    for s, x in enumerate(batches):
        loss_c = m_cont(x).pow(2).mean()
        loss_c.backward()
        b_cont.optimizer.step()
        b_cont.optimizer.zero_grad(set_to_none=True)

        if s < 10:
            loss_s = m_split(x).pow(2).mean()
            loss_s.backward()
            b_split.optimizer.step()
            b_split.optimizer.zero_grad(set_to_none=True)
            if s == 9:
                sd = b_split.optimizer.state_dict()
                assert sd["zipsr_meta"]["schema_version"] == ZIPSR_STATE_SCHEMA_VERSION == 2
                for key in (
                    "mode",
                    "block_size",
                    "philox_rounds",
                    "use_l1_lut",
                    "use_cautious",
                    "cautious_2d_only",
                    "m_nf4_sr",
                    "emb_state_fp32",
                ):
                    assert key in sd["zipsr_meta"]
                torch.save({"model": m_split.state_dict(), "opt": sd}, ckpt_path)
                m_resumed = _make_bf16_model(seed=7)
                raw = torch.load(ckpt_path, weights_only=True)
                m_resumed.load_state_dict(raw["model"])
                b_resumed = build_zipsr_adamw(
                    m_resumed,
                    mode=mode,
                    lr=1e-3,
                    weight_decay=0.1,
                    use_triton=False,
                    create_step_controller=False,
                )
                b_resumed.optimizer.load_state_dict(raw["opt"])
                # Verify exact state dtypes survived weights_only=True roundtrip
                for st in b_resumed.optimizer.state.values():
                    if "m_q" in st:
                        assert st["m_q"].dtype is torch.uint8
                        assert st["v_q"].dtype is torch.uint8
                        assert st["m_scale"].dtype is torch.float32
                        assert st["v_scale"].dtype is torch.float32
                        if "kahan_i8" in st:
                            assert st["kahan_i8"].dtype is torch.int8
                m_split = m_resumed
                b_split = b_resumed
        else:
            loss_s = m_split(x).pow(2).mean()
            loss_s.backward()
            b_split.optimizer.step()
            b_split.optimizer.zero_grad(set_to_none=True)

    for (nc, pc), (ns, ps) in zip(
        m_cont.named_parameters(), m_split.named_parameters(), strict=True
    ):
        assert nc == ns
        assert torch.equal(pc, ps), f"0-ULP mismatch on {nc} for mode={mode}"


@pytest.mark.parametrize(
    "field,bad_val",
    [
        ("schema_version", 1),
        ("philox_rounds", 10),
        ("use_l1_lut", False),
        ("mode", "bf16_int8_kahan"),
        ("block_size", 64),
    ],
)
def test_schema_v2_tampered_meta_raises_value_error(field: str, bad_val: object) -> None:
    m = _make_bf16_model()
    b = build_zipsr_adamw(m, mode="bf16_sr_noeco", use_triton=False, create_step_controller=False)
    x = torch.randint(0, 128, (2, 8))
    m(x).pow(2).mean().backward()
    b.optimizer.step()
    sd = b.optimizer.state_dict()
    sd["zipsr_meta"][field] = bad_val
    with pytest.raises(ValueError, match="zipsr_meta mismatch"):
        b.optimizer.load_state_dict(sd)


def test_load_state_dict_missing_meta_strict_vs_flat() -> None:
    m = _make_bf16_model()
    b = build_zipsr_adamw(m, mode="bf16_sr_noeco", use_triton=False, create_step_controller=False)
    m(torch.randint(0, 128, (2, 8))).pow(2).mean().backward()
    b.optimizer.step()
    sd = b.optimizer.state_dict()
    sd.pop("zipsr_meta")
    with pytest.raises(ValueError, match="missing required 'zipsr_meta'"):
        b.optimizer.load_state_dict(sd, strict_meta=True, allow_dcp_stripped=False)
    # Default allow_dcp_stripped=True warns once and loads cleanly with dtype/shape checks.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b.optimizer.load_state_dict(sd, strict_meta=True, allow_dcp_stripped=True)
        b.optimizer.load_state_dict(sd, strict_meta=True, allow_dcp_stripped=True)
    assert sum("zipsr_meta" in str(w.message) for w in caught) == 1
    b.optimizer.load_state_dict(sd, strict_meta=False, load_hparams=False)


def test_load_hparams_false_preserves_live_lr_and_wd() -> None:
    m = _make_bf16_model()
    b = build_zipsr_adamw(
        m, lr=1e-3, weight_decay=0.1, use_triton=False, create_step_controller=False
    )
    m(torch.randint(0, 128, (2, 8))).pow(2).mean().backward()
    b.optimizer.step()
    sd = b.optimizer.state_dict()

    for g in b.optimizer.param_groups:
        g["lr"] = 3e-4
        if g["weight_decay"] > 0:
            g["weight_decay"] = 0.05
    b.optimizer.load_state_dict(sd, load_hparams=False)
    assert all(g["lr"] == pytest.approx(3e-4) for g in b.optimizer.param_groups)
    assert any(g["weight_decay"] == pytest.approx(0.05) for g in b.optimizer.param_groups)

    # Also verify Tensor lr is updated in-place via `.fill_()` when load_hparams=True.
    lr_tensor = torch.tensor(3e-4, dtype=torch.float32)
    b.optimizer.param_groups[0]["lr"] = lr_tensor
    b.optimizer.load_state_dict(sd, load_hparams=True)
    assert b.optimizer.param_groups[0]["lr"] is lr_tensor
    assert float(lr_tensor.item()) == pytest.approx(1e-3)


def test_zero_grad_set_to_none_false_preserves_zeroed_grads() -> None:
    m = _make_bf16_model()
    b = build_zipsr_adamw(
        m,
        grad_accum=5,
        use_transient_fp32_grad="auto",
        use_triton=False,
        create_step_controller=True,
    )
    assert b.controller is not None
    assert b.controller.use_transient_fp32_grad is True

    # Hooks are auto-installed in __init__; verify manual native grads stay preserved on set_to_none=False.
    for p in m.parameters():
        p.grad = torch.ones_like(p) * 0.25
    b.controller.accumulate_from_native_grads(clear_native_grads=False)
    assert b.controller.has_transient_grads
    b.optimizer.zero_grad(set_to_none=False)
    assert not b.controller.has_transient_grads
    for p in m.parameters():
        assert p.grad is not None
        assert torch.count_nonzero(p.grad).item() == 0


def test_large_non_multiple_128_warns_once_and_falls_back_to_fp32() -> None:
    p = nn.Parameter(torch.randn(2, 2050, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p], lr=1e-3, use_triton=False, warn_non_multiple="per_param")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            p.grad = torch.randn_like(p)
            opt.step()
    assert len(caught) == 1
    assert "not divisible by block_size=128" in str(caught[0].message)
    assert "exp_avg" in opt.state[p]
    assert opt.state[p]["exp_avg"].dtype is torch.float32


def test_serializable_group_tags_without_build_helper() -> None:
    emb = nn.Parameter(torch.randn(64, 64, dtype=torch.float32))
    mat = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_fp32_emb = ZipSRAdamW(
        [
            {"params": [emb], "zipsr_emb": True, "cautious_exempt": True},
            {"params": [mat], "zipsr_emb": False, "cautious_exempt": False},
        ],
        emb_state_fp32=True,
        use_triton=False,
    )
    emb.grad = torch.randn_like(emb)
    mat.grad = torch.randn_like(mat)
    opt_fp32_emb.step()
    assert "exp_avg" in opt_fp32_emb.state[emb]
    assert "m_q" in opt_fp32_emb.state[mat]

    # Default emb_state_fp32=False keeps FP32 embedding weights with 4-bit moments.
    opt_default = ZipSRAdamW(
        [{"params": [emb], "zipsr_emb": True, "cautious_exempt": True}],
        use_triton=False,
    )
    emb.grad = torch.randn_like(emb)
    opt_default.step()
    assert "m_q" in opt_default.state[emb]


def test_step_closure_and_probe() -> None:
    m = _make_bf16_model()
    b = build_zipsr_adamw(m, use_triton=False, create_step_controller=False)
    x = torch.randint(0, 128, (2, 8))

    def _closure() -> torch.Tensor:
        b.optimizer.zero_grad(set_to_none=True)
        loss = m(x).pow(2).mean()
        loss.backward()
        return loss

    probe = b.optimizer.step_with_probe(closure=_closure)
    assert probe["loss"] is not None
    assert probe["num_quantized_params"] >= 2
    assert probe["state_bytes"] > 0


def test_maxnreg_guard_mock_hip_and_xpu_no_typeerror() -> None:
    triton_v3._WARNED_MAXNREG_DEVICES.clear()
    with patch.object(torch.version, "hip", "6.4.0"):
        with warnings.catch_warnings(record=True) as w_hip:
            warnings.simplefilter("always")
            kw_hip = triton_launch_kwargs("cuda", maxnreg=64)
        assert "maxnreg" not in kw_hip
        # Direction #1 RC-2: HIP/ROCm default num_warps is 1 (RDNA3/4 & CDNA3 profile).
        assert kw_hip["num_warps"] == 1
        assert len(w_hip) == 1

    with patch.object(torch.version, "hip", None):
        with warnings.catch_warnings(record=True) as w_xpu:
            warnings.simplefilter("always")
            kw_xpu = triton_launch_kwargs("xpu", maxnreg=64)
        assert "maxnreg" not in kw_xpu
        assert len(w_xpu) == 1


def test_step_in_backward_and_ddp_conflict_guards() -> None:
    m = _make_bf16_model()
    with pytest.raises(ValueError, match="use_ddp_transient_hook"):
        build_zipsr_adamw(m, use_ddp_transient_hook=True, step_in_backward=True, use_triton=False)

    opt = ZipSRAdamW(m.parameters(), use_triton=False)
    with pytest.raises(ValueError, match="max_grad_norm"):
        ZipsrEmb32StepController(m, opt, step_in_backward=True, max_grad_norm=1.0)
    with pytest.raises(ValueError, match="GradScaler"):
        ZipsrEmb32StepController(m, opt, step_in_backward=True, scaler=object())


def test_auto_transient_fp32_ga_threshold_and_no_double_scale() -> None:
    m = _make_bf16_model()
    b4 = build_zipsr_adamw(m, grad_accum=4, use_transient_fp32_grad="auto", use_triton=False)
    assert b4.controller is not None
    assert b4.controller.use_transient_fp32_grad is False
    assert b4.controller.active_transient_bytes == 0

    b5 = build_zipsr_adamw(m, grad_accum=5, use_transient_fp32_grad="auto", use_triton=False)
    assert b5.controller is not None
    assert b5.controller.use_transient_fp32_grad is True
    assert b5.controller.scale_grads_by_inv_ga is False

    # Verify scale_grads_by_inv_ga=False adds gradients directly without 1/ga^2 double scaling.
    # Use 0.25 (exact in BF16) so 2 microsteps equal 0.5 exactly instead of 0.1.
    p = m.fc1.weight
    p.grad = torch.ones_like(p) * 0.25
    b5.controller.accumulate_from_native_grads(clear_native_grads=True)
    p.grad = torch.ones_like(p) * 0.25
    b5.controller.accumulate_from_native_grads(clear_native_grads=True)
    g_acc = b5.controller.get_transient_grad(p)
    assert g_acc is not None and g_acc.dtype is torch.float32
    assert torch.allclose(g_acc, torch.full_like(p, 0.5, dtype=torch.float32), atol=1e-6)
    b5.controller.sync_transient_to_params()
    assert b5.optimizer._transient_grad_overrides[id(p)] is g_acc


def test_per_param_clip_norm_device_only_no_item() -> None:
    m = nn.Linear(64, 64, bias=False)
    opt = ZipSRAdamW(m.parameters(), use_triton=False)
    ctl = ZipsrEmb32StepController(m, opt, per_param_clip_norm=0.5)
    g = torch.ones_like(m.weight) * 2.0  # norm = 128 >> 0.5
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected .item()")):
        clipped = ctl._clip_per_param_device(g)
    assert float(torch.linalg.vector_norm(clipped).item()) == pytest.approx(0.5, rel=1e-4)
