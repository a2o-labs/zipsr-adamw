# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""CPU regression tests for streaming FP64 rSVD spectrum diagnostics & calibrated thresholds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from zipsr_adamw.cli.export_delta import main as export_delta_main
from zipsr_adamw.delta.apply import export_delta
from zipsr_adamw.delta.svd import classify_energy_severity, randomized_svd_lowrank


def test_rsvd_exact_rho_stable_rank_and_erank_bounds() -> None:
    torch.manual_seed(0)
    d = 256
    u, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    s_true = torch.tensor([10.0] + [1.0] * 15 + [0.2] * (d - 16), dtype=torch.float64)
    dw = (u * s_true.unsqueeze(0)) @ v.T

    _, _, st = randomized_svd_lowrank(
        dw, rank=16, oversampling=16, n_iter=2, out_dtype=torch.float64
    )
    e_tot = float((s_true * s_true).sum().item())
    e_top16 = float((s_true[:16] * s_true[:16]).sum().item())
    expected_rho = e_top16 / e_tot
    expected_sr = e_tot / (10.0 * 10.0)
    assert st["rho_r"] == pytest.approx(expected_rho, rel=1e-4, abs=1e-4)
    assert st["eps_r"] == pytest.approx((1.0 - expected_rho) ** 0.5, rel=1e-3, abs=1e-3)
    assert st["stable_rank"] == pytest.approx(expected_sr, rel=1e-4, abs=1e-4)
    assert "effective_rank" not in st
    assert st["erank_upper_bound"] > st["erank_top_r"]


def test_severity_thresholds_and_cli_sidecar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert classify_energy_severity(0.96) == "PASS"
    assert classify_energy_severity(0.90) == "INFO"
    assert classify_energy_severity(0.75) == "WARN"
    assert classify_energy_severity(0.60) == "RED"

    base = {"layers.0.proj.weight": torch.zeros(64, 64, dtype=torch.float32)}
    torch.manual_seed(1)
    ft = {"layers.0.proj.weight": torch.randn(64, 64, dtype=torch.float32)}
    summary = export_delta(
        base, ft, tmp_path / "d.pt", fmt="diffusers-lora", rank=4, warn_energy_threshold=0.85
    )
    assert "rho_r_global" in summary and "eps_r_global" in summary
    assert "worst_layers_top5" in summary and len(summary["worst_layers_top5"]) == 1
    assert summary["energy_severity"] == "RED"
    sidecar = Path(str(tmp_path / "d.pt") + ".spectrum.json")
    assert sidecar.is_file()
    sc_data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert sc_data["rho_r_global"] == pytest.approx(summary["rho_r_global"])

    base_p, ft_p, out_p = tmp_path / "base.pt", tmp_path / "ft.pt", tmp_path / "out.pt"
    torch.save(base, base_p)
    torch.save(ft, ft_p)
    rc = export_delta_main(
        [
            "--base",
            str(base_p),
            "--ft",
            str(ft_p),
            "--out",
            str(out_p),
            "--format",
            "diffusers-lora",
            "--rank",
            "4",
            "--warn-energy-threshold",
            "0.85",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "rho_r_global=" in captured.err
    parsed = json.loads(captured.out)
    assert parsed["energy_severity"] == "RED"
