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
"""CPU regression tests for v0.2.6 P1 subtraction, transparency, Qwen3.5/4 grouping, and delta energy."""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import (
    build_zipsr_adamw,
    split_zipsr_named_params,
    split_zipsr_param_groups,
    tag_zipsr_param_groups,
)
from zipsr_adamw.cli.export_delta import main as export_delta_main
from zipsr_adamw.delta import export_delta, randomized_svd_lowrank

REPO_ROOT = Path(__file__).resolve().parents[2]


class _MixedGroupingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(64, 128)
        self.model.language_model.layers = nn.ModuleList([nn.Module() for _ in range(2)])
        for layer in self.model.language_model.layers:
            layer.attn = nn.Linear(128, 128, bias=False)
            layer.norm = nn.LayerNorm(128)
        self.action_head = nn.Linear(128, 128, bias=False)


def test_build_grouping_summary_logging_opt_out_and_fp32_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    m = _MixedGroupingModel().to(torch.bfloat16)
    with caplog.at_level(logging.INFO, logger="zipsr_adamw"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = build_zipsr_adamw(
                m,
                lr=1e-4,
                emb_state_mode="row_v_int8_m",
                cast_2d_to_bf16=False,
                log_grouping_summary=True,
                fp32_warn_threshold=0.15,
            )

    s = bundle.grouping_summary
    assert s["total_trainable_params"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert (
        s["quant_4bit_params"] + s["row_v_int8_m_params"] + s["fp32_state_params"]
        == s["total_trainable_params"]
    )
    assert sum(s["fp32_breakdown"].values()) == s["fp32_state_params"]
    assert s["row_v_int8_m_params"] == 64 * 128
    assert s["fp32_breakdown"]["modality"] == 128 * 128
    assert len(s["top_fp32_patterns"]) == 3
    assert s["top_fp32_patterns"][0]["pattern"] == "action_head.weight"
    assert s["top_fp32_patterns"][1]["pattern"] == "model.language_model.layers.N.norm.bias"
    assert s["top_fp32_patterns"][2]["pattern"] == "model.language_model.layers.N.norm.weight"

    info_recs = [r for r in caplog.records if r.name == "zipsr_adamw" and r.levelno == logging.INFO]
    assert len(info_recs) == 3, [r.getMessage() for r in info_recs]
    assert "quant_4bit=" in info_recs[0].getMessage()
    assert "fp32 breakdown:" in info_recs[1].getMessage()
    assert "action_head.weight" in info_recs[2].getMessage()

    fp32_warns = [w for w in caught if "fp32_warn_threshold" in str(w.message)]
    assert len(fp32_warns) == 1
    assert "action_head.weight" in str(fp32_warns[0].message)

    # Opt-out of logging and warning suppression via threshold=0 and mode=fp32_master.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="zipsr_adamw"):
        with warnings.catch_warnings(record=True) as caught_off:
            warnings.simplefilter("always")
            bundle_off = build_zipsr_adamw(
                m,
                lr=1e-4,
                emb_state_mode="row_v_int8_m",
                cast_2d_to_bf16=False,
                log_grouping_summary=False,
                fp32_warn_threshold=0.0,
            )
    assert [r for r in caplog.records if r.name == "zipsr_adamw"] == []
    assert [w for w in caught_off if "fp32_warn_threshold" in str(w.message)] == []
    assert bundle_off.grouping_summary["total_trainable_params"] == s["total_trainable_params"]

    with warnings.catch_warnings(record=True) as caught_fp32:
        warnings.simplefilter("always")
        build_zipsr_adamw(
            m,
            lr=1e-4,
            mode="fp32_master",
            cast_2d_to_bf16=False,
            log_grouping_summary=False,
            fp32_warn_threshold=0.15,
        )
    assert [w for w in caught_fp32 if "fp32_warn_threshold" in str(w.message)] == []


def test_qwen35_nested_embed_tokens_and_qwen4_four_tensor_families() -> None:
    class _NestedMM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.embed_tokens = nn.Embedding(64, 128)
            self.lm_head = nn.Linear(128, 64, bias=False)

    m = _NestedMM().to(torch.bfloat16)
    q_grps, f_grps, emb_ids, _ = split_zipsr_param_groups(
        m, lr=2e-5, emb_state_mode="row_v_int8_m", promote_dtypes=False
    )
    by_name = {nm: grp for grp in q_grps + f_grps for nm in grp["param_names"]}
    emb_grp = by_name["model.language_model.embed_tokens.weight"]
    assert id(m.model.language_model.embed_tokens.weight) in emb_ids
    assert emb_grp["zipsr_emb"] is True
    assert emb_grp["is_embedding"] is True
    assert emb_grp["emb_state_mode"] == "row_v_int8_m"
    assert emb_grp["emb_row_v_int8_m"] is True
    assert emb_grp["fp32_state"] is False
    assert emb_grp["cautious_exempt"] is True
    head_grp = by_name["lm_head.weight"]
    assert head_grp["zipsr_emb"] is False
    assert head_grp["is_embedding"] is False
    assert head_grp["emb_state_mode"] is None

    # Verify tag_zipsr_param_groups matches and prevents shadowing reserved keys.
    tagged = tag_zipsr_param_groups(
        m,
        [
            {
                "params": [m.model.language_model.embed_tokens.weight],
                "is_embedding": False,
                "emb_state_mode": None,
            }
        ],
        emb_state_mode="row_v_int8_m",
    )
    assert len(tagged) == 1
    assert tagged[0]["zipsr_emb"] is True
    assert tagged[0]["is_embedding"] is True
    assert tagged[0]["emb_state_mode"] == "row_v_int8_m"
    assert tagged[0]["emb_row_v_int8_m"] is True

    # Verify all 4 Qwen4 tensor families with real shapes.
    named = [
        (
            "model.language_model.embed_tokens.weight",
            torch.empty((64, 128), dtype=torch.bfloat16, requires_grad=True),
        ),
        (
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            torch.empty((4, 8192), dtype=torch.bfloat16, requires_grad=True),
        ),
        (
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            torch.empty((256, 8192), dtype=torch.bfloat16, requires_grad=True),
        ),
        (
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            torch.empty((8192, 256), dtype=torch.bfloat16, requires_grad=True),
        ),
        (
            "model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight",
            torch.empty((640, 2048), dtype=torch.bfloat16, requires_grad=True),
        ),
        (
            "model.language_model.layers.0.self_attn.q_proj.weight",
            torch.empty((128, 128), dtype=torch.bfloat16, requires_grad=True),
        ),
    ]
    nq, nf, _, _ = split_zipsr_named_params(named, lr=2e-5, emb_state_mode="row_v_int8_m")
    nm_map = {nm: grp for grp in nq + nf for nm in grp["param_names"]}
    nm_bucket = {nm: "quant" for grp in nq for nm in grp["param_names"]} | {
        nm: "fp32" for grp in nf for nm in grp["param_names"]
    }

    emb_n = nm_map["model.language_model.embed_tokens.weight"]
    assert (
        emb_n["zipsr_emb"] is True
        and emb_n["is_embedding"] is True
        and emb_n["emb_state_mode"] == "row_v_int8_m"
    )

    bi = nm_map["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"]
    assert (
        nm_bucket["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"]
        == "fp32"
    )
    assert bi["cautious_exempt"] is True and bi["fp32_state"] is True

    iq = nm_map["model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight"]
    assert (
        nm_bucket["model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight"] == "fp32"
    )
    assert iq["cautious_exempt"] is True and iq["fp32_state"] is True

    for mix_name in (
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    ):
        g = nm_map[mix_name]
        assert nm_bucket[mix_name] == "quant"
        assert g["cautious_exempt"] is True and g["fp32_state"] is False

    q_proj = nm_map["model.language_model.layers.0.self_attn.q_proj.weight"]
    assert nm_bucket["model.language_model.layers.0.self_attn.q_proj.weight"] == "quant"
    assert q_proj["cautious_exempt"] is False and q_proj["fp32_state"] is False


def test_export_delta_weighted_energy_metrics_and_extreme_scales(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Huge rank-1 delta (high energy ~1.0) + tiny isotropic delta (low rank-1 energy 1/32).
    huge_delta = torch.zeros((32, 32), dtype=torch.float32)
    huge_delta[0, 0] = 1000.0
    tiny_delta = torch.eye(32, dtype=torch.float32) * 1.0
    base_sd = {
        "layers.0.huge.weight": torch.zeros((32, 32), dtype=torch.float32),
        "layers.0.tiny.weight": torch.zeros((32, 32), dtype=torch.float32),
    }
    ft_sd = {
        "layers.0.huge.weight": huge_delta,
        "layers.0.tiny.weight": tiny_delta,
    }

    expected_kept = 1000.0**2 + 1.0
    expected_total = 1000.0**2 + 32.0
    expected_global = expected_kept / expected_total
    naive_mean = 0.5 * (1.0 + 1.0 / 32.0)
    assert expected_global > 0.9999 and naive_mean < 0.6

    peft_dir = tmp_path / "peft_out"
    m_peft = export_delta(base_sd, ft_sd, peft_dir, fmt="peft-lora", rank=1, dtype="fp32")
    assert m_peft["global_energy_captured"] == pytest.approx(expected_global, rel=1e-6, abs=1e-6)
    assert m_peft["min_layer_energy_captured"] == pytest.approx(1.0 / 32.0, rel=1e-5, abs=1e-5)
    assert m_peft["min_layer_energy_key"] == "layers.0.tiny.weight"
    manifest_disk = json.loads((peft_dir / "delta_manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["global_energy_captured"] == pytest.approx(
        expected_global, rel=1e-6, abs=1e-6
    )
    assert manifest_disk["min_layer_energy_key"] == "layers.0.tiny.weight"

    for fmt, out_name in (
        ("diffusers-lora", "diff.pt"),
        ("comfyui-lora", "comfy.pt"),
        ("lora-sparse", "ls.pt"),
    ):
        res = export_delta(base_sd, ft_sd, tmp_path / out_name, fmt=fmt, rank=1, dtype="fp32")
        assert res["global_energy_captured"] == pytest.approx(expected_global, rel=1e-6, abs=1e-6)
        assert res["min_layer_energy_captured"] == pytest.approx(1.0 / 32.0, rel=1e-5, abs=1e-5)
        assert res["min_layer_energy_key"] == "layers.0.tiny.weight"

    # CLI JSON output surfaces top-level energy metrics.
    base_pt = tmp_path / "base.pt"
    ft_pt = tmp_path / "ft.pt"
    torch.save(base_sd, base_pt)
    torch.save(ft_sd, ft_pt)
    rc = export_delta_main(
        [
            "--base",
            str(base_pt),
            "--ft",
            str(ft_pt),
            "--out",
            str(tmp_path / "cli_diff.pt"),
            "--format",
            "diffusers-lora",
            "--rank",
            "1",
            "--dtype",
            "fp32",
        ]
    )
    assert rc == 0
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["global_energy_captured"] == pytest.approx(expected_global, rel=1e-6, abs=1e-6)
    assert cli_json["min_layer_energy_key"] == "layers.0.tiny.weight"

    # Zero-delta edge case -> global_energy_captured == 1.0, kept_energy == total_energy == 0.0.
    z_out = export_delta(
        base_sd, base_sd, tmp_path / "zero_out", fmt="peft-lora", rank=1, dtype="fp32"
    )
    assert z_out["global_energy_captured"] == 1.0
    assert z_out["min_layer_energy_captured"] == 1.0
    assert z_out["layers"]["layers.0.huge.weight"]["kept_energy"] == 0.0
    assert z_out["layers"]["layers.0.huge.weight"]["total_energy"] == 0.0

    # Extreme scale safety (1e-23, 1e20, and >sqrt(f64_max)=1e200).
    for sc in (1e-23, 1e20):
        x = torch.eye(16, dtype=torch.float64) * sc
        _, _, st = randomized_svd_lowrank(x, rank=4, out_dtype=torch.float64)
        assert st["energy_captured"] == pytest.approx(0.25, rel=1e-6)
        assert math.isfinite(st["kept_energy"]) and st["kept_energy"] > 0.0
        assert math.isfinite(st["total_energy"]) and st["total_energy"] > 0.0
        assert st["kept_energy"] / st["total_energy"] == pytest.approx(0.25, rel=1e-6)

    x_huge = torch.eye(16, dtype=torch.float64) * 1e200
    _, _, st_huge = randomized_svd_lowrank(x_huge, rank=4, out_dtype=torch.float64)
    assert st_huge["energy_captured"] == pytest.approx(0.25, rel=1e-6)
    assert math.isinf(st_huge["kept_energy"]) and math.isinf(st_huge["total_energy"])

    x_tiny = torch.eye(16, dtype=torch.float64) * 1e-200
    _, _, st_tiny = randomized_svd_lowrank(x_tiny, rank=4, out_dtype=torch.float64)
    assert st_tiny["energy_captured"] == pytest.approx(0.25, rel=1e-6)
    assert st_tiny["kept_energy"] == 0.0 and st_tiny["total_energy"] == 0.0


def test_converged_public_all_and_lazy_compat_exports() -> None:
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    assert 35 <= len(zipsr_adamw.__all__) <= 45
    assert set(zipsr_adamw._PUBLIC_EXPORTS).isdisjoint(zipsr_adamw._COMPAT_EXPORTS)
    assert set(zipsr_adamw._EXPORTS) == set(zipsr_adamw._PUBLIC_EXPORTS) | set(
        zipsr_adamw._COMPAT_EXPORTS
    )

    probe = r"""
import sys
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw
assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
for sym in zipsr_adamw._COMPAT_EXPORTS:
    assert hasattr(zipsr_adamw, sym), f"missing compat export {sym}"
print("COMPAT_OK", len(zipsr_adamw.__all__), len(zipsr_adamw._COMPAT_EXPORTS))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "COMPAT_OK" in proc.stdout
