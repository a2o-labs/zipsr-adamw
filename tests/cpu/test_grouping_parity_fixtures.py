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
"""Golden pre-refactor grouping parity snapshot test across 10 synthetic model families."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.grouping import (
    split_zipsr_named_params,
    split_zipsr_param_groups,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "grouping_parity"


class _RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))


class AdaLayerNormZero(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True, dtype=torch.bfloat16)


class _DummyExperts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w13 = nn.Parameter(torch.zeros(4, 256, 64, dtype=torch.bfloat16))
        self.w2 = nn.Parameter(torch.zeros(4, 64, 128, dtype=torch.bfloat16))
        self.gate_up_proj = nn.Parameter(torch.zeros(4, 2, 128, 64, dtype=torch.bfloat16))
        self.tiny = nn.Parameter(torch.zeros(4, 4, 4, dtype=torch.bfloat16))


def _make_dense_llm(*, tied: bool) -> nn.Module:
    m = nn.Module()
    m.embed_tokens = nn.Embedding(64, 32, dtype=torch.bfloat16)
    m.norm = _RMSNorm(32)
    layer = nn.Module()
    layer.input_layernorm = _RMSNorm(32)
    layer.q_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    layer.k_proj = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
    layer.gate_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    layer.down_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    layer.post_attention_layernorm = nn.LayerNorm(32, dtype=torch.bfloat16)
    m.layers = nn.ModuleList([layer])
    m.lm_head = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    if tied:
        m.lm_head.weight = m.embed_tokens.weight
    return m


def _make_qwen35_nested() -> nn.Module:
    m = nn.Module()
    m.embed_tokens = nn.Embedding(64, 32, dtype=torch.bfloat16)
    m.embed_tokens_per_layer = nn.Embedding(64, 16, dtype=torch.bfloat16)
    m.ngram_embedding = nn.Parameter(torch.zeros(32, 16, dtype=torch.bfloat16))
    layer = nn.Module()
    layer.q_norm = _RMSNorm(16)
    layer.k_norm = _RMSNorm(16)
    layer.per_layer_input_gate = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    layer.per_layer_projection_norm = _RMSNorm(16)
    layer.input_mix_weight_down = nn.Parameter(torch.zeros(32, 8, dtype=torch.bfloat16))
    layer.input_mix_weight_up = nn.Parameter(torch.zeros(8, 32, dtype=torch.bfloat16))
    sc = nn.Module()
    sc.in_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.out_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.conv = nn.Conv1d(32, 32, kernel_size=4, groups=32, dtype=torch.bfloat16)
    layer.short_conv = sc
    m.layers = nn.ModuleList([layer])
    return m


def _make_qwen4_new() -> nn.Module:
    m = nn.Module()
    m.embed_tokens = nn.Embedding(64, 32, dtype=torch.bfloat16)
    m.position_embedding_table = nn.Parameter(torch.zeros(16, 32, dtype=torch.bfloat16))
    layer = nn.Module()
    layer.block_inject_weight = nn.Parameter(torch.zeros(32, 32, dtype=torch.bfloat16))
    layer.index_qk_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    layer.hc_norm = _RMSNorm(32)
    layer.enorm = _RMSNorm(32)
    layer.hnorm = _RMSNorm(32)
    layer.operator_norm = _RMSNorm(32)
    layer.post_operator_norm = _RMSNorm(32)
    layer.post_ffn_norm = _RMSNorm(32)
    layer.shared_expert_gate = nn.Linear(32, 1, bias=False, dtype=torch.bfloat16)
    layer.router = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
    m.layers = nn.ModuleList([layer])
    return m


def _make_vlm() -> nn.Module:
    m = nn.Module()
    vis = nn.Module()
    pe = nn.Module()
    pe.proj = nn.Conv2d(3, 32, kernel_size=4, stride=4, dtype=torch.bfloat16)
    vis.patch_embed = pe
    vis.pos_embed = nn.Parameter(torch.zeros(1, 16, 32, dtype=torch.bfloat16))
    vis.cls_token = nn.Parameter(torch.zeros(1, 1, 32, dtype=torch.bfloat16))
    vis.register_tokens = nn.Parameter(torch.zeros(1, 4, 32, dtype=torch.bfloat16))
    vis.storage_tokens = nn.Parameter(torch.zeros(1, 2, 32, dtype=torch.bfloat16))
    vis.mask_token = nn.Parameter(torch.zeros(1, 1, 32, dtype=torch.bfloat16))
    vis.vlln = _RMSNorm(32)
    m.vision_tower = vis
    m.deepstack_merger_list = nn.ModuleList([nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)])
    m.mm_projector = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    m.embed_tokens = nn.Embedding(64, 64, dtype=torch.bfloat16)
    return m


def _make_dit_diffusion() -> nn.Module:
    m = nn.Module()
    m.t_embedder = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
    m.time_embed = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
    m.timestep_embedder = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.diffusion_step_encoder = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.adaln_modulation = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    m.sigma_embed = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    m.guidance_in = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    m.scale_shift_table = nn.Parameter(torch.zeros(2, 32, dtype=torch.bfloat16))
    m.single_stream_modulation = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    m.norm_out = nn.LayerNorm(32, dtype=torch.bfloat16)
    m.proj_out = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.proj_out_1 = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.proj_out_2 = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    blk = nn.Module()
    blk.norm1 = AdaLayerNormZero(32, 64)
    blk.norm_big = AdaLayerNormZero(1024, 1536)
    blk.proj_out = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    blk.attn_q = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.double_blocks = nn.ModuleList([blk])
    return m


def _make_vla_robotics() -> nn.Module:
    m = nn.Module()
    m.action_in_proj = nn.Linear(17, 32, bias=True, dtype=torch.bfloat16)
    m.action_out_proj = nn.Linear(32, 17, bias=True, dtype=torch.bfloat16)
    m.action_head = nn.Linear(32, 37, bias=False, dtype=torch.bfloat16)
    m.action_encoder = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    m.action_decoder = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    m.state_proj = nn.Linear(14, 32, bias=False, dtype=torch.bfloat16)
    m.proprio_proj = nn.Linear(14, 32, bias=False, dtype=torch.bfloat16)
    m.final_layer = nn.Linear(32, 17, bias=False, dtype=torch.bfloat16)
    m.encoder_robot_state_input_proj = nn.Linear(14, 32, bias=False, dtype=torch.bfloat16)
    m.action_queries = nn.Parameter(torch.zeros(8, 32, dtype=torch.bfloat16))
    m.odd_head = nn.Linear(129, 32, bias=False, dtype=torch.bfloat16)
    m.trunk = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    return m


def _make_moe_3d() -> nn.Module:
    m = nn.Module()
    layer = nn.Module()
    layer.experts = _DummyExperts()
    mlp = nn.Module()
    mlp.gate = nn.Linear(64, 4, bias=False, dtype=torch.bfloat16)
    mlp.gate_proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
    layer.mlp = mlp
    layer.w13 = nn.Parameter(torch.zeros(4, 64, 64, dtype=torch.bfloat16))
    layer.w2 = nn.Parameter(torch.zeros(4, 64, 64, dtype=torch.bfloat16))
    layer.conv1d = nn.Conv1d(32, 32, kernel_size=4, dtype=torch.bfloat16)
    m.layers = nn.ModuleList([layer])
    return m


def _make_ssm_mamba() -> nn.Module:
    m = nn.Module()
    m.A_log = nn.Parameter(torch.zeros(16, 8, dtype=torch.bfloat16))
    m.dt_bias = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    m.in_proj_a = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    m.in_proj_b = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    m.conv1d = nn.Conv1d(32, 32, kernel_size=4, dtype=torch.bfloat16)
    q = nn.Module()
    q.weight = nn.Parameter(torch.zeros(64, 4, dtype=torch.bfloat16))
    m.q_conv1d = q
    m.dconv = nn.Conv1d(16, 16, kernel_size=3, dtype=torch.bfloat16)
    m.causal_conv = nn.Conv1d(16, 16, kernel_size=3, dtype=torch.bfloat16)
    sc = nn.Module()
    sc.in_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.out_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.conv = nn.Parameter(torch.zeros(32, 4, dtype=torch.bfloat16))
    m.short_conv = sc
    m.norm_conv = _RMSNorm(32)
    return m


def _make_conv1d_unet() -> nn.Module:
    m = nn.Module()
    db = nn.Module()
    db.conv_large = nn.Conv1d(256, 256, kernel_size=2, bias=False, dtype=torch.bfloat16)
    db.conv_depthwise = nn.Conv1d(
        256, 256, kernel_size=2, groups=256, bias=False, dtype=torch.bfloat16
    )
    db.conv_small = nn.Conv1d(16, 16, kernel_size=3, bias=True, dtype=torch.bfloat16)
    m.down_blocks = nn.ModuleList([db])
    mb = nn.Module()
    mb.norm = nn.GroupNorm(4, 32, dtype=torch.bfloat16)
    m.mid_block = mb
    m.final_conv = nn.Conv1d(256, 256, kernel_size=2, bias=False, dtype=torch.bfloat16)
    return m


_FAMILIES = {
    "dense_llm_untied": lambda: _make_dense_llm(tied=False),
    "dense_llm_tied": lambda: _make_dense_llm(tied=True),
    "qwen35_nested": _make_qwen35_nested,
    "qwen4_new": _make_qwen4_new,
    "vlm": _make_vlm,
    "dit_diffusion": _make_dit_diffusion,
    "vla_robotics": _make_vla_robotics,
    "moe_3d": _make_moe_3d,
    "ssm_mamba": _make_ssm_mamba,
    "conv1d_unet": _make_conv1d_unet,
}


def _snapshot_family(name: str) -> dict[str, Any]:
    model = _FAMILIES[name]()
    orig_dtypes = {n: str(p.dtype) for n, p in model.named_parameters()}
    shapes = {n: list(p.shape) for n, p in model.named_parameters()}
    q_named, f_named, _, _ = split_zipsr_named_params(
        model.named_parameters(), lr=1e-3, weight_decay=0.1, emb_state_mode="4bit"
    )
    q_mod, f_mod, _, _ = split_zipsr_param_groups(
        model, lr=1e-3, weight_decay=0.1, promote_dtypes=True, emb_state_mode="4bit"
    )

    def _flatten(
        q_grps: list[dict[str, Any]], f_grps: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for kind, grps in (("quant", q_grps), ("fp32", f_grps)):
            for g in grps:
                for p, nm in zip(g["params"], g["param_names"], strict=True):
                    rows.append(
                        {
                            "name": nm,
                            "group_kind": kind,
                            "zipsr_emb": bool(g["zipsr_emb"]),
                            "zipsr_norm": bool(g["zipsr_norm"]),
                            "fp32_state": bool(g["fp32_state"]),
                            "cautious_exempt": bool(g["cautious_exempt"]),
                            "is_moe_grouped": bool(g["is_moe_grouped"]),
                            "emb_state_mode": g["emb_state_mode"],
                            "emb_row_v_int8_m": bool(g.get("emb_row_v_int8_m", False)),
                            "weight_decay": float(g["weight_decay"]),
                            "orig_dtype": orig_dtypes[nm],
                            "post_dtype": str(p.dtype),
                            "shape": shapes[nm],
                            "cast_to_bf16_candidate": bool(
                                p.ndim == 2 and p.is_floating_point() and not g["fp32_state"]
                            ),
                        }
                    )
        rows.sort(key=lambda r: r["name"])
        return rows

    named_rows = _flatten(q_named, f_named)
    mod_rows = _flatten(q_mod, f_mod)

    # Also capture row_v_int8_m variant on module path for complete mode parity.
    model_rv = _FAMILIES[name]()
    q_rv, f_rv, _, _ = split_zipsr_param_groups(
        model_rv, lr=1e-3, weight_decay=0.1, promote_dtypes=False, emb_state_mode="row_v_int8_m"
    )
    rv_rows = _flatten(q_rv, f_rv)
    return {
        "family": name,
        "named_params": named_rows,
        "module_promote_dtypes_true": mod_rows,
        "module_row_v_int8_m": rv_rows,
    }


@pytest.mark.parametrize("family", sorted(_FAMILIES.keys()))
def test_grouping_parity_fixture_exact_match(family: str) -> None:
    fixture_path = FIXTURE_DIR / f"{family}.json"
    assert fixture_path.is_file(), f"Missing grouping parity fixture: {fixture_path}"
    expected = json.loads(fixture_path.read_text(encoding="utf-8"))
    actual = _snapshot_family(family)
    assert actual == expected, f"Grouping parity mismatch on family={family!r}"


def _generate_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for family in sorted(_FAMILIES.keys()):
        snap = _snapshot_family(family)
        out = FIXTURE_DIR / f"{family}.json"
        out.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {out.name} ({len(snap['module_promote_dtypes_true'])} params)")


if __name__ == "__main__":
    _generate_fixtures()
