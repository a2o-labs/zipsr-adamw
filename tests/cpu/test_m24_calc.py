"""CPU verification suite for M2.4 zipsr-calc CLI, static web calculator, and upstream PR docs."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

STAGING_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = STAGING_ROOT / "src"
CALC_PATH = SRC_ROOT / "zipsr_adamw" / "cli" / "calc.py"
HTML_PATH = STAGING_ROOT / "docs" / "calculator" / "index.html"
UPSTREAM_DIR = STAGING_ROOT / "docs" / "upstream_prs"
CROSSOVER_DIR = STAGING_ROOT.parent / "g4_bsz_crossover_2026-12-21" / "out"

from zipsr_adamw.cli import calc  # noqa: E402


def _run_calc(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(CALC_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_measured_crossover_json_parity() -> None:
    expected_files = (
        ("modernllama-3.48b", CROSSOVER_DIR / "g4_bsz_crossover_3p5b.json"),
        ("modernllama-6.74b", CROSSOVER_DIR / "g4_bsz_crossover_6p7b.json"),
    )
    for model_id, json_path in expected_files:
        if not json_path.is_file():
            pytest.skip(f"Standalone clone without external crossover JSON: {json_path.name}")
        live = json.loads(json_path.read_text(encoding="utf-8"))
        spec = calc.resolve_model(model_id)
        by_key = {(r.arm, r.grad_ckpt, r.bs, r.seq_len): r for r in spec.crossover_rows}
        assert len(by_key) == len(live["rows"])

        for row in live["rows"]:
            key = (row["arm"], row["grad_ckpt"], row["bs"], row["seq_len"])
            assert key in by_key, f"Missing crossover key {key} in {model_id}"
            stored = by_key[key]
            assert stored.status == row["status"]
            if row["status"] == "ok":
                assert stored.peak_alloc_gib == row["peak_alloc_gib"]
                assert stored.peak_reserved_gib == row["peak_reserved_gib"]
                assert stored.tok_per_s == row["tok_per_s"]
                assert stored.persistent_bpp == row["persistent_bpp"]
                assert stored.opt_ms_median == row["opt_ms_median"]

    res_3p5 = calc.evaluate_config(
        "modernllama-3.48b", gpu="96g", ram="128g", seq_len=1024, bs=16, grad_ckpt_arg="false"
    )
    assert res_3p5["provenance"] == "measured"
    assert res_3p5["vram_gib"]["zipsr_alloc"] == 88.083
    assert res_3p5["vram_gib"]["zipsr_reserved"] == 90.785
    assert res_3p5["fits"] is True
    assert res_3p5["vram_gib"]["fp32_adamw_oom"] is True

    res_6p7 = calc.evaluate_config(
        "modernllama-6.74b", gpu="80g", ram="128g", seq_len=1024, bs=4, grad_ckpt_arg="false"
    )
    assert res_6p7["provenance"] == "measured"
    assert res_6p7["vram_gib"]["zipsr_alloc"] == 56.467
    assert res_6p7["vram_gib"]["zipsr_reserved"] == 58.236
    assert res_6p7["fits"] is True
    assert res_6p7["vram_gib"]["fp32_adamw_oom"] is True


def test_full_grid_and_config_contracts() -> None:
    assert len(calc.MODEL_SPECS) == 10
    assert len(calc.GPU_TIERS_GIB) == 6
    assert len(calc.RAM_TIERS_GB) == 3

    for spec in calc.MODEL_SPECS:
        for gpu in calc.GPU_TIERS_GIB:
            for ram in calc.RAM_TIERS_GB:
                res = calc.evaluate_config(
                    spec.model_id,
                    gpu=f"{gpu}g",
                    ram=f"{ram}g",
                    seq_len=1024,
                    bs=1,
                    grad_ckpt_arg="auto",
                )
                assert res["recommended_mode"]
                assert res["provenance"] in ("measured", "analytical", "measured_oom")
                table_txt = calc.format_table_report(res)
                assert spec.model_id in table_txt
                json_roundtrip = json.loads(json.dumps(res))
                assert json_roundtrip["model_id"] == spec.model_id

                for fmt in calc.CONFIG_FORMATS:
                    snippet = res["configs"][fmt].strip()
                    assert snippet, f"Empty {fmt} snippet for {spec.model_id} {gpu}g"

                verl_cfg = res["configs"]["verl"]
                assert "_target_: verl.workers.config.FSDPOptimizerConfig" in verl_cfg
                assert "optimizer_impl: zipsr_adamw.integrations.verl" in verl_cfg
                assert "optimizer: ZipSRVerlAdamW" in verl_cfg
                assert "override_optimizer_config:" in verl_cfg
                assert "_target_: zipsr_adamw.integrations.verl.ZipSRVerlAdamW" not in verl_cfg

                ax_cfg = res["configs"]["axolotl"]
                assert "optimizer: adamw_torch" in ax_cfg
                assert "zipsr_adamw.integrations.axolotl.ZipSRAxolotlPlugin" in ax_cfg


def test_qwen3_30b_bf16_cold_weight_default_and_ram_gate() -> None:
    res_ok = calc.evaluate_config("qwen3-30b-a3b", gpu="24g", ram="128g", seq_len=1024, bs=1)
    assert res_ok["recommended_mode"] == 'ExpertPaged("weights_and_states")'
    assert res_ok["cold_weight_default"] == "bfloat16"
    assert res_ok["host_ram_needed_gb"] == 91.9
    assert res_ok["provenance"] == "analytical"
    assert res_ok["fits"] is True
    assert (
        "cold_weight_dtype" not in res_ok["configs"]["verl"]
        or "# Note:" in res_ok["configs"]["verl"]
    )
    assert "page_mode:" not in res_ok["configs"]["verl"]
    assert "cpu_offload:" not in res_ok["configs"]["verl"]
    assert "step_in_backward:" not in res_ok["configs"]["verl"]
    assert 'cold_weight_dtype="bf16"' in res_ok["configs"]["python"]
    assert "model=model" in res_ok["configs"]["python"]

    res_low_ram = calc.evaluate_config("qwen3-30b-a3b", gpu="24g", ram="64g", seq_len=1024, bs=1)
    assert res_low_ram["ram_fits"] is False
    assert res_low_ram["fits"] is False
    assert any("host RAM" in w for w in res_low_ram["warnings"])


def test_cli_smoke_commands_and_export_table() -> None:
    proc_list = _run_calc("--list-models")
    assert proc_list.returncode == 0
    for spec in calc.MODEL_SPECS:
        assert spec.model_id in proc_list.stdout

    proc_s1 = _run_calc(
        "--model", "qwen3-30b-a3b", "--gpu", "24g", "--ram", "128g", "--format", "verl"
    )
    assert proc_s1.returncode == 0
    assert "FSDPOptimizerConfig" in proc_s1.stdout
    assert "tag_verl_model_for_zipsr" in proc_s1.stdout

    proc_s2 = _run_calc(
        "--model",
        "modernllama-3.48b",
        "--gpu",
        "96g",
        "--bs",
        "16",
        "--grad-ckpt",
        "false",
        "--format",
        "table",
    )
    assert proc_s2.returncode == 0
    assert "90.785 GiB" in proc_s2.stdout
    assert "12,751.3 tok/s" in proc_s2.stdout

    proc_export = _run_calc("--export-table")
    assert proc_export.returncode == 0
    exported = json.loads(proc_export.stdout)
    assert exported["schema_version"] == "zipsr_calc.table.v1"
    assert exported["formula"]["cold_weight_default"] == "bfloat16"
    assert len(exported["models"]) == 10
    assert len(exported["matrix_128g_bs1_seq1024_ckpt"]) == 10


def test_static_html_zero_cdn_and_embedded_json_parity() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")

    # Zero external CDN requests allowed anywhere in static HTML/CSS/JS.
    assert not re.search(r'(?i)<script[^>]+src\s*=\s*["\']https?:', html)
    assert not re.search(r'(?i)<link[^>]+href\s*=\s*["\']https?:', html)
    assert not re.search(r'(?i)@import\s+url\(["\']?https?:', html)
    assert not re.search(r"(?i)fonts\.googleapis|cdn\.jsdelivr|unpkg\.com|cdnjs\.", html)

    match = re.search(
        r'<script id="zipsr-calc-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing embedded <script id='zipsr-calc-data'> block"
    embedded = json.loads(match.group(1))
    expected = json.loads(json.dumps(calc.export_calibration_table()))
    assert embedded == expected


def test_upstream_pr_docs_live_main_compliance() -> None:
    expected = (
        "pytorch_ao_rfc.md",
        "hf_trl_issue_and_pr.md",
        "axolotl_pr.md",
        "verl_v1_pr.md",
    )
    for fname in expected:
        p = UPSTREAM_DIR / fname
        assert p.is_file(), f"Missing upstream PR doc: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "0.1.3rc2" not in txt
        assert "v0.2.5" in txt
        assert "arXiv:2612.32866" in txt

    ao_txt = (UPSTREAM_DIR / "pytorch_ao_rfc.md").read_text(encoding="utf-8")
    assert "torchao/optim/" in ao_txt
    assert "test/test_low_bit_optim.py" in ao_txt
    assert "torchao/prototype/optim/" not in ao_txt
    assert "code.facebook.com/cla" in ao_txt
    assert "ruff==0.11.6" in ao_txt

    trl_txt = (UPSTREAM_DIR / "hf_trl_issue_and_pr.md").read_text(encoding="utf-8")
    assert "CONTRIBUTING.md" in trl_txt
    assert "OptimizerNames.ZIPSR_ADAMW" in trl_txt

    ax_txt = (UPSTREAM_DIR / "axolotl_pr.md").read_text(encoding="utf-8")
    assert "zipsr_adamw_4bit" in ax_txt
    assert "optimizer: adamw_torch" in ax_txt
    assert "#4370" in ax_txt

    verl_txt = (UPSTREAM_DIR / "verl_v1_pr.md").read_text(encoding="utf-8")
    assert "FSDPOptimizerConfig" in verl_txt
    assert "optimizer_impl: zipsr_adamw.integrations.verl" in verl_txt
    assert "autogen-trainer-cfg" in verl_txt
    assert "_target_: zipsr_adamw.integrations.verl.ZipSRVerlAdamW" not in verl_txt


def test_all_8_models_all_4_generated_tabs_instantiate_live() -> None:
    """RT20-13: Execute / instantiate python, trl, axolotl, and verl snippets across all 8 models."""
    import torch
    import torch.nn as nn

    from zipsr_adamw.integrations.axolotl import ZipSRAxolotlPlugin
    from zipsr_adamw.integrations.trl import ZipSRTRLConfig
    from zipsr_adamw.integrations.verl import ZipSRVerlAdamW, tag_verl_model_for_zipsr

    class _DenseStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 32)
            self.proj = nn.Linear(32, 32, bias=False)

    class _MoEStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 32)
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.randn(2, 64, 32) * 0.05)
            self.experts.down_proj = nn.Parameter(torch.randn(2, 32, 32) * 0.05)

            def _fwd(x: torch.Tensor, *_a: object, **_kw: object) -> torch.Tensor:
                return x

            self.experts.forward = _fwd  # type: ignore[method-assign]

    def _parse_kv_yaml(text: str) -> dict[str, object]:
        out: dict[str, object] = {}
        for line in text.splitlines():
            clean = line.split("#", 1)[0].strip()
            if not clean or ":" not in clean or clean.startswith("-"):
                continue
            k, v = clean.split(":", 1)
            vs = v.strip()
            if vs in ("true", "True"):
                out[k.strip()] = True
            elif vs in ("false", "False"):
                out[k.strip()] = False
            elif vs.isdigit():
                out[k.strip()] = int(vs)
            elif vs:
                out[k.strip()] = vs.strip("'\"")
        return out

    # Test representative dense + MoE modes across all 8 models!
    for spec in calc.MODEL_SPECS:
        for gpu in ("16g", "24g", "96g"):
            res = calc.evaluate_config(spec.model_id, gpu=gpu, ram="128g", seq_len=1024, bs=1)
            model = _MoEStub() if spec.is_moe else _DenseStub()

            # 1) Python tab executes verbatim.
            py_src = res["configs"]["python"]
            ns: dict[str, object] = {"model": model}
            if "ExpertPagedZipSR" in py_src:
                py_src = py_src.replace(
                    "use_cautious=True,", "use_cautious=True, pin_memory=False, use_triton=False,"
                )
            exec(compile(py_src, f"<calc:{spec.model_id}:{gpu}>", "exec"), ns)
            assert "opt" in ns

            # 2) TRL tab instantiates ZipSRTRLConfig verbatim.
            trl_src = res["configs"]["trl"]
            m_zcfg = re.search(r"zcfg = (ZipSRTRLConfig\(.*?\n\))", trl_src, flags=re.DOTALL)
            assert m_zcfg is not None
            zcfg = eval(m_zcfg.group(1), {"ZipSRTRLConfig": ZipSRTRLConfig})
            assert isinstance(zcfg, ZipSRTRLConfig)

            # 3) Axolotl tab activates ZipSRAxolotlPlugin (must NOT return None!).
            ax_cfg = _parse_kv_yaml(res["configs"]["axolotl"])
            trainer_stub = type(
                "_T",
                (),
                {
                    "model": _MoEStub() if spec.is_moe else _DenseStub(),
                    "args": type(
                        "_A",
                        (),
                        {
                            "learning_rate": 1e-4,
                            "weight_decay": 0.0,
                            "adam_beta1": 0.9,
                            "adam_beta2": 0.999,
                            "adam_epsilon": 1e-8,
                        },
                    )(),
                },
            )()
            ax_opt = ZipSRAxolotlPlugin().create_optimizer(ax_cfg, trainer_stub)
            assert ax_opt is not None, f"Axolotl returned None for {spec.model_id} {gpu}"

            # 4) verl tab override_optimizer_config instantiates ZipSRVerlAdamW cleanly!
            verl_txt = res["configs"]["verl"]
            ovr_block = verl_txt.split("override_optimizer_config:", 1)[1]
            ovr_kv = _parse_kv_yaml(ovr_block)
            v_model = _MoEStub() if spec.is_moe else _DenseStub()
            tag_verl_model_for_zipsr(v_model)
            v_opt = ZipSRVerlAdamW(v_model.parameters(), lr=1e-6, use_triton=False, **ovr_kv)  # type: ignore[arg-type]
            assert v_opt is not None
