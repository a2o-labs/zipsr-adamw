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
"""CPU test suite for `zipsr-adamw v0.2.3` Wave 1 multimodal/VLA/DiT grouping & multi-LR."""

from __future__ import annotations

import logging
import warnings

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import (
    HostPolyakEMA,
    ParamOverrideRule,
    ZipSRAdamW,
    build_zipsr_adamw,
    is_adaln_module,
    split_zipsr_named_params,
    split_zipsr_param_groups,
    tag_zipsr_param_groups,
    unfreeze_module_for_zipsr,
)
from zipsr_adamw.grouping import (
    _DIT_COND_FP32_TOKENS,
    _VLA_FP32_HEAD_TOKENS,
    is_modality_fp32_param_name,
)
from zipsr_adamw.kernels.triton_emb_rowv import normalize_emb_state_mode


class AdaLayerNormZero(nn.Module):
    """Minimal Flux/DiT-style AdaLayerNorm with child 2D modulation linear."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.linear = nn.Linear(dim, dim * 6)


class _DummyVLA(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.proj = nn.Linear(dim, dim, bias=False)
        self.vision_tower.register_tokens = nn.Parameter(torch.randn(1, 4, dim))
        self.vision_tower.storage_tokens = nn.Parameter(torch.randn(1, 4, dim))
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(64, dim)
        self.language_model.blk = nn.Linear(dim, dim, bias=False)
        self.language_model.per_layer_projection_norm = nn.LayerNorm(dim)
        self.action_head = nn.Linear(dim, 7, bias=False)
        self.action_out_proj = nn.Linear(dim, 14, bias=False)
        self.norm1 = AdaLayerNormZero(dim)
        self.scale_shift_table = nn.Parameter(torch.randn(2, dim))
        self.mask_tokens = nn.Parameter(torch.randn(1, 2, dim))
        self.predictor_pos_embed = nn.Parameter(torch.randn(1, 8, dim))
        self.img_mod_embed = nn.Parameter(torch.randn(1, 2, dim))
        self.video_mod_embed = nn.Parameter(torch.randn(1, 2, dim))


def test_version_and_wave1_exports_and_rowv_alias() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    assert normalize_emb_state_mode("row_fp32_v_int8_m") == ("row_v_int8_m", False)
    assert normalize_emb_state_mode("row_v_fp32_m_int8") == ("row_v_int8_m", False)
    assert normalize_emb_state_mode("row_v_int8_m") == ("row_v_int8_m", False)

    tiny = nn.Sequential(nn.Embedding(32, 128), nn.Linear(128, 128, bias=False))
    b = build_zipsr_adamw(
        tiny,
        lr=1e-3,
        preset="rlvr",
        emb_state_mode="row_fp32_v_int8_m",
        cast_2d_to_bf16=False,
    )
    assert b.optimizer.mode == "bf16_int8_kahan"
    assert b.optimizer.use_cautious is False
    assert b.optimizer.emb_state_mode == "row_v_int8_m"


def test_param_override_rules_per_group_mode_and_safety_guards() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        ParamOverrideRule(pattern="vision_tower.", lr=1e-5, lr_scale=0.1)

    m = _DummyVLA(dim=128)
    b = build_zipsr_adamw(
        m,
        lr=1e-4,
        mode="bf16_sr_noeco",
        lr_rules={
            "vision_tower.": 1e-5,
            "language_model.blk": {"lr_scale": 0.5, "mode": "bf16_int8_kahan"},
        },
        param_overrides={"action_head.weight": {"lr_scale": 10.0, "weight_decay": 0.05}},
        cast_2d_to_bf16=False,
    )
    opt = b.optimizer
    by_name: dict[str, dict[str, object]] = {}
    for g in opt.param_groups:
        for nm in g["param_names"]:
            by_name[nm] = g

    assert by_name["vision_tower.proj.weight"]["lr"] == pytest.approx(1e-5)
    assert by_name["vision_tower.register_tokens"]["lr"] == pytest.approx(1e-5)
    assert by_name["vision_tower.register_tokens"]["zipsr_emb"] is True
    assert by_name["vision_tower.register_tokens"]["cautious_exempt"] is True
    assert by_name["language_model.blk.weight"]["lr"] == pytest.approx(5e-5)
    assert by_name["language_model.blk.weight"]["mode"] == "bf16_int8_kahan"
    assert by_name["action_head.weight"]["lr"] == pytest.approx(1e-3)
    assert by_name["action_head.weight"]["fp32_state"] is True
    assert by_name["action_head.weight"]["cautious_exempt"] is True
    assert by_name["action_head.weight"]["weight_decay"] == pytest.approx(0.05)

    # Mixed modes produce distinct effective_weight_mode and stay isolated in state_dict roundtrip.
    p_sr = m.vision_tower.proj.weight
    p_kh = m.language_model.blk.weight
    assert opt._effective_weight_mode(
        p_sr.to(torch.bfloat16), by_name["vision_tower.proj.weight"]
    ) != (opt._effective_weight_mode(p_kh.to(torch.bfloat16), by_name["language_model.blk.weight"]))
    # Run one step with BF16 tensors for MT/group mode bucket isolation check.
    p_sr.data = p_sr.data.to(torch.bfloat16)
    p_kh.data = p_kh.data.to(torch.bfloat16)
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    sd = opt.state_dict()
    opt2 = build_zipsr_adamw(
        _DummyVLA(dim=128),
        lr=1e-4,
        mode="bf16_sr_noeco",
        lr_rules={
            "vision_tower.": 1e-5,
            "language_model.blk": {"lr_scale": 0.5, "mode": "bf16_int8_kahan"},
        },
        param_overrides={"action_head.weight": {"lr_scale": 10.0, "weight_decay": 0.05}},
        cast_2d_to_bf16=False,
    ).optimizer
    opt2.load_state_dict(sd)
    assert any(g.get("mode") == "bf16_int8_kahan" for g in opt2.param_groups)

    # Unsafe downgrade raises ValueError.
    with pytest.raises(ValueError, match="cannot force fp32_state=False"):
        build_zipsr_adamw(
            m,
            lr=1e-4,
            lr_rules=[ParamOverrideRule(pattern="action_head.weight", fp32_state=False)],
            cast_2d_to_bf16=False,
        )
    with pytest.raises(ValueError, match="cannot strip cautious_exempt=True"):
        build_zipsr_adamw(
            m,
            lr=1e-4,
            lr_rules=[
                ParamOverrideRule(pattern="vision_tower.register_tokens", cautious_exempt=False)
            ],
            cast_2d_to_bf16=False,
        )
    # Invalid group mode fails validation.
    with pytest.raises(ValueError, match="Unsupported per-group mode"):
        opt.add_param_group({"params": [torch.randn(8, 8, requires_grad=True)], "mode": "bad_mode"})


def test_untagged_raw_multi_group_warning_and_tag_zipsr_param_groups() -> None:
    m = _DummyVLA(dim=128)
    raw = [
        {
            "params": [m.vision_tower.proj.weight, m.vision_tower.register_tokens],
            "lr": 1e-5,
            "weight_decay": 0.02,
            "custom_tag": "vit",
        },
        {
            "params": [
                m.language_model.blk.weight,
                m.language_model.per_layer_projection_norm.weight,
            ],
            "lr": 2e-4,
            "weight_decay": 0.1,
            "custom_tag": "llm",
        },
    ]
    with pytest.warns(UserWarning, match="tag_zipsr_param_groups"):
        ZipSRAdamW(raw, warn_untagged_params=True)

    tagged = tag_zipsr_param_groups(m, raw)
    assert len(tagged) >= 4
    by_name = {nm: g for g in tagged for nm in g["param_names"]}
    assert by_name["vision_tower.proj.weight"]["lr"] == pytest.approx(1e-5)
    assert by_name["vision_tower.proj.weight"]["custom_tag"] == "vit"
    assert by_name["vision_tower.register_tokens"]["zipsr_emb"] is True
    assert by_name["vision_tower.register_tokens"]["cautious_exempt"] is True
    assert by_name["language_model.per_layer_projection_norm.weight"]["zipsr_norm"] is True
    assert by_name["language_model.per_layer_projection_norm.weight"]["weight_decay"] == 0.0
    assert by_name["language_model.blk.weight"]["custom_tag"] == "llm"

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ZipSRAdamW(tagged, warn_untagged_params=True)
    assert not any("raw untagged param_groups" in str(w.message) for w in rec)


def test_hot_unfreeze_ema_register_and_dtensor_auto_upgrade() -> None:
    m = _DummyVLA(dim=128)
    for p in m.vision_tower.parameters():
        p.requires_grad_(False)
    b = build_zipsr_adamw(m, lr=1e-4, cast_2d_to_bf16=False)
    ema = HostPolyakEMA(m, decay=0.9, update_every=1, async_cpu_thread=False)
    tracked_p1 = set(ema._shadows.keys())
    assert not any(k.startswith("vision_tower.") for k in tracked_p1)

    sched = torch.optim.lr_scheduler.ConstantLR(b.optimizer, factor=1.0, total_iters=2)
    with pytest.warns(UserWarning, match="rebuild the LRScheduler"):
        appended = unfreeze_module_for_zipsr(
            m,
            "vision_tower.",
            b.optimizer,
            lr=1e-5,
            ema=ema,
            controller=b.controller,
            scheduler=sched,
        )
    assert appended
    assert all(p.requires_grad for p in m.vision_tower.parameters())
    assert any(k.startswith("vision_tower.") for k in ema._shadows)
    assert ema.report_memory_bytes()["gpu_persistent_bytes"] == 0
    for nm, p in m.vision_tower.named_parameters():
        if nm == "register_tokens":
            g = b.optimizer._param_index_cache[id(p)][0]
            assert g["zipsr_emb"] is True and g["cautious_exempt"] is True
    ema.close()

    def _make_fake_dtensor_param() -> nn.Parameter:
        p = nn.Parameter(torch.randn(16, 16))
        p.device_mesh = "mock_mesh"  # type: ignore[attr-defined]
        p.placements = ()  # type: ignore[attr-defined]
        return p

    # DTensor state_format="auto": upgrade when state empty, fail closed after packed state exists.
    p_plain = nn.Parameter(torch.randn(16, 16))
    opt_auto_empty = ZipSRAdamW([p_plain], state_format="auto", warn_untagged_params=False)
    assert opt_auto_empty.state_format == "packed"
    opt_auto_empty.add_param_group({"params": [_make_fake_dtensor_param()]})
    assert opt_auto_empty.state_format == "subclass"

    p_plain2 = nn.Parameter(torch.randn(16, 16))
    opt_auto_used = ZipSRAdamW([p_plain2], state_format="auto", warn_untagged_params=False)
    p_plain2.grad = torch.randn_like(p_plain2)
    opt_auto_used.step()
    with pytest.raises(ValueError, match="state_format='subclass'"):
        opt_auto_used.add_param_group({"params": [_make_fake_dtensor_param()]})


def test_all_53_modality_tokens_adaln_recurse_and_zero_llm_false_positives() -> None:
    assert len(_VLA_FP32_HEAD_TOKENS) == 18  # 17 upstream + Qwen3-VL deepstack_merger_list
    assert len(_DIT_COND_FP32_TOKENS) == 22  # 17 upstream + 4 FLUX.2 + diffusion_step_encoder

    all_53_names = [
        *[f"model.{tok}.weight" for tok in _VLA_FP32_HEAD_TOKENS],
        *[f"model.{tok}.weight" for tok in _DIT_COND_FP32_TOKENS],
        *[
            "vit.register_tokens",
            "vit.mask_token",
            "vit.mask_tokens",
            "policy.action_queries",
            "vit.spatial_pos_embed",
            "vit.temporal_pos_embed",
            "pred.predictor_pos_embed",
            "enc.encoder_1d_feature_pos_embed",
            "dec.decoder_pos_embed",
            "vit.img_mod_embed",
            "vit.video_mod_embed",
            "enc.position_embedding",
            "vit.storage_tokens",
        ],
        "model.vlln.weight",
        "model.per_layer_projection_norm.weight",
    ]
    assert (
        len(all_53_names) == 55
    )  # 18+22+13+2=55 (incl. vlln, per_layer_projection_norm, diffusion_step_encoder)
    named = [
        (
            nm,
            nn.Parameter(
                torch.randn(128)
                if nm.endswith((".vlln.weight", ".per_layer_projection_norm.weight"))
                else torch.randn(8, 128)
            ),
        )
        for nm in all_53_names
    ]
    q_grps, f_grps, emb_ids, norm_ids = split_zipsr_named_params(named, lr=1e-4)
    assert len(q_grps) == 0, (
        f"Unexpected quantized modality params: {[g['param_names'] for g in q_grps]}"
    )
    for g in f_grps:
        if g["zipsr_norm"]:
            assert g["fp32_state"] is True
        elif not g["zipsr_emb"]:
            assert g["fp32_state"] is True
            assert g["cautious_exempt"] is True
        else:
            assert g["cautious_exempt"] is True

    # Zero false positives on canonical LLM parameter names.
    llm_names = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "transformer.h.0.attn.c_attn.weight",
        "transformer.h.0.mlp.c_fc.weight",
        "transformer.h.0.mlp.c_proj.weight",
    ]
    for nm in llm_names:
        assert not is_modality_fp32_param_name(nm), f"False positive modality match: {nm}"

    # AdaLayerNorm* recurse=True + cast_2d_to_bf16 immunity for learnable 2D/3D tokens.
    m = _DummyVLA(dim=128)
    assert is_adaln_module(m.norm1)
    b = build_zipsr_adamw(m, lr=1e-4, cast_2d_to_bf16=True)
    assert m.norm1.linear.weight.dtype == torch.float32
    assert m.vision_tower.register_tokens.dtype == torch.float32
    assert m.vision_tower.storage_tokens.dtype == torch.float32
    assert m.scale_shift_table.dtype == torch.float32
    assert m.mask_tokens.dtype == torch.float32
    assert m.predictor_pos_embed.dtype == torch.float32
    assert m.img_mod_embed.dtype == torch.float32
    assert m.video_mod_embed.dtype == torch.float32
    assert m.vision_tower.proj.weight.dtype == torch.bfloat16
    assert m.language_model.blk.weight.dtype == torch.bfloat16
    norm_grp = b.optimizer._param_index_cache[id(m.norm1.linear.weight)][0]
    assert norm_grp["zipsr_norm"] is True and norm_grp["cautious_exempt"] is True
    assert norm_grp["weight_decay"] == 0.0


def test_v025_flux_block_proj_out_adaln_size_gate_pusht_and_qwen4_tokens() -> None:
    # 1. FLUX single_transformer_blocks.*.proj_out quantized; top-level proj_out stays FP32.
    named_flux = [
        ("single_transformer_blocks.0.proj_out.weight", nn.Parameter(torch.randn(1024, 2048))),
        ("proj_out.weight", nn.Parameter(torch.randn(64, 1024))),
        ("model.proj_out.weight", nn.Parameter(torch.randn(64, 1024))),
        ("norm_out.linear.weight", nn.Parameter(torch.randn(256, 128))),
        ("transformer_blocks.0.norm_out.linear.weight", nn.Parameter(torch.randn(256, 128))),
        ("unet.diffusion_step_encoder.1.weight", nn.Parameter(torch.randn(128, 512))),
        (
            "layers.0.attn_hyper_connection.block_inject_weight.weight",
            nn.Parameter(torch.randn(128, 128)),
        ),
        (
            "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            nn.Parameter(torch.randn(128, 128)),
        ),
        (
            "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            nn.Parameter(torch.randn(128, 128)),
        ),
        ("layers.0.self_attn.indexer.index_qk_proj.weight", nn.Parameter(torch.randn(128, 128))),
    ]
    q_grps, f_grps, _, _ = split_zipsr_named_params(named_flux, lr=1e-4)
    by_nm: dict[str, dict[str, object]] = {}
    for bkt, grps in (("quant", q_grps), ("fp32", f_grps)):
        for g in grps:
            for nm in g["param_names"]:
                by_nm[nm] = {
                    "bucket": bkt,
                    "fp32_state": g["fp32_state"],
                    "cautious_exempt": g["cautious_exempt"],
                }

    assert by_nm["single_transformer_blocks.0.proj_out.weight"]["bucket"] == "quant"
    assert by_nm["single_transformer_blocks.0.proj_out.weight"]["fp32_state"] is False
    assert by_nm["transformer_blocks.0.norm_out.linear.weight"]["bucket"] == "quant"
    assert by_nm["proj_out.weight"]["fp32_state"] is True
    assert by_nm["model.proj_out.weight"]["fp32_state"] is True
    assert by_nm["norm_out.linear.weight"]["fp32_state"] is True
    assert by_nm["unet.diffusion_step_encoder.1.weight"]["fp32_state"] is True
    for q4_nm in (
        "layers.0.attn_hyper_connection.block_inject_weight.weight",
        "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "layers.0.self_attn.indexer.index_qk_proj.weight",
    ):
        assert by_nm[q4_nm]["cautious_exempt"] is True

    # 2. Repeating-block giant AdaLayerNorm* 2D linear (>= 1M) quantized + cautious_exempt;
    #    its 1D bias and small (< 1M) or top-level AdaLN stay FP32.
    class _FluxStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([nn.Module()])
            self.transformer_blocks[0].norm1 = AdaLayerNormZero(512)  # replaced below
            self.transformer_blocks[0].norm1.linear = nn.Linear(512, 4096)  # 2,097,152 >= 1M
            self.transformer_blocks[0].norm_small = AdaLayerNormZero(128)  # 128*768 = 98,304 < 1M
            self.norm_out = AdaLayerNormZero(512)
            self.norm_out.linear = nn.Linear(512, 4096)  # top-level >= 1M -> stays FP32

    stub = _FluxStub()
    q2, f2, _, _ = split_zipsr_param_groups(stub, lr=2e-5, promote_dtypes=False)
    by2: dict[str, dict[str, object]] = {}
    for bkt, grps in (("quant", q2), ("fp32", f2)):
        for g in grps:
            for nm in g["param_names"]:
                by2[nm] = {
                    "bucket": bkt,
                    "fp32_state": g["fp32_state"],
                    "cautious_exempt": g["cautious_exempt"],
                }

    assert by2["transformer_blocks.0.norm1.linear.weight"]["bucket"] == "quant"
    assert by2["transformer_blocks.0.norm1.linear.weight"]["fp32_state"] is False
    assert by2["transformer_blocks.0.norm1.linear.weight"]["cautious_exempt"] is True
    assert by2["transformer_blocks.0.norm1.linear.bias"]["fp32_state"] is True
    assert by2["transformer_blocks.0.norm_small.linear.weight"]["fp32_state"] is True
    assert by2["norm_out.linear.weight"]["fp32_state"] is True


def test_size_gated_conv_compression() -> None:
    class _ConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_large_1d = nn.Conv1d(128, 256, kernel_size=5, bias=False)  # 163,840 >= 65536
            self.conv_large_3d = nn.Conv3d(64, 64, kernel_size=3, bias=False)  # 110,592 >= 65536
            self.conv_small = nn.Conv1d(16, 32, kernel_size=3, bias=False)  # 1,536 < 65536
            self.conv_dw = nn.Conv2d(256, 256, kernel_size=16, groups=256, bias=False)  # groups>1
            self.patch_embedding = nn.Conv3d(16, 256, kernel_size=(1, 4, 4), bias=False)  # 65,536
            self.final_conv = nn.Conv1d(256, 128, kernel_size=3, bias=False)  # 98,304 always FP32

    net = _ConvNet()
    b = build_zipsr_adamw(net, lr=1e-4, conv_fp32_max_numel=65536, cast_2d_to_bf16=False)
    by_name = {nm: g for g in b.optimizer.param_groups for nm in g["param_names"]}

    for nm in ("conv_large_1d.weight", "conv_large_3d.weight"):
        assert by_name[nm]["fp32_state"] is False
        assert by_name[nm]["cautious_exempt"] is True
        assert by_name[nm]["is_moe_grouped"] is False
    for nm in (
        "conv_small.weight",
        "conv_dw.weight",
        "patch_embedding.weight",
        "final_conv.weight",
    ):
        assert by_name[nm]["fp32_state"] is True
        assert by_name[nm]["is_moe_grouped"] is False

    # Passing conv_fp32_max_numel=None restores strict v0.2.2 all-Conv-FP32 behavior.
    b_none = build_zipsr_adamw(net, lr=1e-4, conv_fp32_max_numel=None, cast_2d_to_bf16=False)
    by_none = {nm: g for g in b_none.optimizer.param_groups for nm in g["param_names"]}
    assert by_none["conv_large_1d.weight"]["fp32_state"] is True
    assert by_none["conv_large_3d.weight"]["fp32_state"] is True


def test_quiet_odd_dim_fallback_modes_and_probe_telemetry(caplog: pytest.LogCaptureFixture) -> None:
    p7 = nn.Parameter(torch.randn(1024, 7))  # 7168 % 128 == 0 -> make odd:
    p_odd1 = nn.Parameter(torch.randn(701, 7))  # 4907 >= 4096, % 128 != 0
    p_odd2 = nn.Parameter(torch.randn(311, 14))  # 4354 >= 4096, % 128 != 0
    del p7

    # Default "summary": zero warnings, 1 debug log, probe counters populated.
    opt = ZipSRAdamW(
        [("act1.weight", p_odd1), ("act2.weight", p_odd2)],
        lr=1e-4,
        warn_non_multiple="summary",
    )
    p_odd1.grad = torch.randn_like(p_odd1)
    p_odd2.grad = torch.randn_like(p_odd2)
    with (
        warnings.catch_warnings(record=True) as rec,
        caplog.at_level(logging.DEBUG, logger="zipsr_adamw"),
    ):
        warnings.simplefilter("always")
        probe = opt.step_with_probe()
    assert not any("not divisible" in str(w.message) for w in rec)
    assert any("odd-dim FP32 fallback: 2 parameter(s)" in r.message for r in caplog.records)
    assert probe["num_odd_dim_fp32_fallback"] == 2
    assert probe["odd_dim_fp32_fallback_bytes"] == (p_odd1.numel() + p_odd2.numel()) * 8

    # "once": exactly one aggregated UserWarning.
    p_a = nn.Parameter(torch.randn(701, 7))
    p_b = nn.Parameter(torch.randn(311, 14))
    opt_once = ZipSRAdamW([p_a, p_b], lr=1e-4, warn_non_multiple="once", warn_untagged_params=False)
    p_a.grad = torch.randn_like(p_a)
    p_b.grad = torch.randn_like(p_b)
    with warnings.catch_warnings(record=True) as rec_once:
        warnings.simplefilter("always")
        opt_once.step()
    odd_ws = [str(w.message) for w in rec_once if "odd-dim FP32 fallback" in str(w.message)]
    assert len(odd_ws) == 1

    # "silent": zero warnings and zero debug logs.
    caplog.clear()
    p_c = nn.Parameter(torch.randn(701, 7))
    opt_sil = ZipSRAdamW([p_c], lr=1e-4, warn_non_multiple="silent", warn_untagged_params=False)
    p_c.grad = torch.randn_like(p_c)
    with (
        warnings.catch_warnings(record=True) as rec_sil,
        caplog.at_level(logging.DEBUG, logger="zipsr_adamw"),
    ):
        warnings.simplefilter("always")
        pr_s = opt_sil.step_with_probe()
    assert not rec_sil
    assert not caplog.records
    assert pr_s["num_odd_dim_fp32_fallback"] == 1
