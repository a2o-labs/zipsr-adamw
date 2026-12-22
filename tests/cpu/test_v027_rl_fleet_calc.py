"""CPU unit tests for zero-torch `zipsr-calc rl-fleet` RL Fleet & Compute Island Sizer."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CALC_PATH = REPO_ROOT / "src" / "zipsr_adamw" / "cli" / "calc.py"
HTML_PATH = REPO_ROOT / "docs" / "calculator" / "index.html"

from zipsr_adamw.cli import calc  # noqa: E402
from zipsr_adamw.cli.calc_spec import (  # noqa: E402
    RLFleetInput,
    rl_fleet_input_from_preset,
    size_rl_fleet,
)


def _run_calc(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(CALC_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_rl_fleet_zero_torch_import() -> None:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src" / "zipsr_adamw" / "cli")
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, calc; "
                "out = calc.size_rl_fleet(calc.rl_fleet_input_from_preset('glm53-750b')); "
                "assert 'torch' not in sys.modules; print(out.trainer_mem_tb)"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert math.isclose(float(proc.stdout.strip()), 3.0469, abs_tol=1e-3)


def test_baseten_ep1_glm53_750b_reproduction() -> None:
    # FP32 AdamW 16 B/p: 750B -> 12.0 TB -> 88 B200, 26 prefill, 400 decode -> 514 sync / ~200 async.
    fp32 = size_rl_fleet(
        rl_fleet_input_from_preset(
            "glm53-750b",
            optimizer_mode="fp32_adamw",
            sync_mode="full_bf16",
            inter_island_bw_gbps=100.0,
        )
    )
    assert math.isclose(fp32.trainer_mem_tb, 12.0, abs_tol=1e-4)
    assert fp32.trainer_gpus_mem_floor == 88
    assert fp32.trainer_gpus_with_headroom == 88
    assert fp32.prefill_gpus == 26
    assert fp32.decode_gpus == 400
    assert fp32.total_gpus == 514
    assert fp32.total_gpus_async == 201
    assert math.isclose(fp32.full_sync_gb, 1500.0, abs_tol=1e-3)
    assert math.isclose(fp32.baseline_mirror_host_gb, 1500.0, abs_tol=1e-3)

    # ZipSR SR (3.0625 B/p -> 2.30 TB) & Kahan (4.0625 B/p -> 3.05 TB) shrink trainer to 24-32 B200 w/ headroom.
    sr = size_rl_fleet(
        rl_fleet_input_from_preset(
            "glm53-750b",
            optimizer_mode="zipsr_sr",
            sync_mode="sparse_xor_zstd",
            flip_ratio=0.02,
            inter_island_bw_gbps=10.0,
        )
    )
    assert math.isclose(sr.trainer_mem_tb, 2.2969, abs_tol=1e-3)
    assert 17 <= sr.trainer_gpus_mem_floor <= 23
    assert sr.trainer_gpus_with_headroom == 24
    assert sr.baseline_mirror_host_gb == 0.0

    kahan = size_rl_fleet(
        rl_fleet_input_from_preset(
            "glm53-750b",
            optimizer_mode="zipsr_kahan",
            sync_mode="sparse_xor_zstd",
            flip_ratio=0.02,
            inter_island_bw_gbps=10.0,
        )
    )
    assert math.isclose(kahan.trainer_mem_tb, 3.0469, abs_tol=1e-3)
    assert kahan.trainer_gpus_mem_floor == 23
    assert kahan.trainer_gpus_with_headroom == 32
    assert kahan.baseline_mirror_host_gb == 0.0

    # Sync wall-clock at 10 / 100 / 400 Gbps (2% flip: 1500 GB full, 90 GB raw, 30 GB zstd).
    for bw, exp_full, exp_raw, exp_zstd in (
        (10.0, 1200.0, 72.0, 24.0),
        (100.0, 120.0, 7.2, 2.4),
        (400.0, 30.0, 1.8, 0.6),
    ):
        r_raw = size_rl_fleet(
            rl_fleet_input_from_preset(
                "glm53-750b",
                optimizer_mode="zipsr_kahan",
                sync_mode="sparse_xor_raw",
                flip_ratio=0.02,
                inter_island_bw_gbps=bw,
            )
        )
        r_zstd = size_rl_fleet(
            rl_fleet_input_from_preset(
                "glm53-750b",
                optimizer_mode="zipsr_kahan",
                sync_mode="sparse_xor_zstd",
                flip_ratio=0.02,
                inter_island_bw_gbps=bw,
            )
        )
        assert math.isclose(r_raw.full_sync_s, exp_full, abs_tol=1e-3)
        assert math.isclose(r_raw.delta_sync_gb, 90.0, abs_tol=1e-3)
        assert math.isclose(r_raw.delta_sync_s, exp_raw, abs_tol=1e-3)
        assert math.isclose(r_zstd.delta_sync_gb, 30.0, abs_tol=1e-3)
        assert math.isclose(r_zstd.delta_sync_s, exp_zstd, abs_tol=1e-3)


def test_kimi_k3_2p8t_and_cli_subcommand() -> None:
    fp32 = size_rl_fleet(rl_fleet_input_from_preset("kimi-k3-2.8t", optimizer_mode="fp32_adamw"))
    sr = size_rl_fleet(rl_fleet_input_from_preset("kimi-k3-2.8t", optimizer_mode="zipsr_sr"))
    kahan = size_rl_fleet(rl_fleet_input_from_preset("kimi-k3-2.8t", optimizer_mode="zipsr_kahan"))
    assert math.isclose(fp32.trainer_mem_tb, 44.8, abs_tol=1e-3)
    assert math.isclose(sr.trainer_mem_tb, 8.575, abs_tol=1e-3)
    assert math.isclose(kahan.trainer_mem_tb, 11.375, abs_tol=1e-3)

    proc_json = _run_calc(
        "rl-fleet",
        "--preset",
        "glm53-750b",
        "--bw-gbps",
        "10",
        "--optimizer-mode",
        "zipsr_kahan",
        "--sync-mode",
        "sparse_xor_zstd",
        "--format",
        "json",
    )
    assert proc_json.returncode == 0, proc_json.stderr
    data = json.loads(proc_json.stdout)
    assert data["trainer_gpus_with_headroom"] == 32
    assert math.isclose(data["delta_sync_s"], 24.0, abs_tol=1e-3)

    proc_tbl = _run_calc("rl-fleet", "--preset", "kimi-k3-2.8t", "--format", "table")
    assert proc_tbl.returncode == 0, proc_tbl.stderr
    assert "11.3750 TB" in proc_tbl.stdout

    # Validation checks fail closed.
    with pytest.raises(ValueError):
        size_rl_fleet(RLFleetInput(flip_ratio=1.5))
    with pytest.raises(ValueError):
        size_rl_fleet(RLFleetInput(gpu_sku="UNKNOWN_GPU"))

    # Embedded HTML carries synced rl_fleet spec and view switch.
    html = HTML_PATH.read_text(encoding="utf-8")
    assert 'data-view="rl"' in html
    m = re.search(
        r'<script id="zipsr-calc-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert m is not None
    embedded = json.loads(m.group(1))
    assert embedded["rl_fleet"] == calc.export_rl_fleet_spec()
