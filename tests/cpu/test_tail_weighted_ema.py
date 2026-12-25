# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""CPU regression tests for 1x Host RAM online tail-weighted EMA modes & RAM pre-check."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.ema import HostPolyakEMA
from zipsr_adamw.runtime import host_dma


def test_tail_uniform_poly_suffix_and_inv_lr_exact_online_equivalence() -> None:
    vals = [1.0, 2.0, 4.0, 8.0, 16.0]
    progs = [0.2, 0.5, 0.75, 0.9, 1.0]
    lrs = [1.0, 0.5, 0.25, 0.1, 0.0]
    lr_max = 1.0

    # 1. tail_uniform: only u >= 0.75 (indices 2, 3, 4 -> mean of 4, 8, 16 = 28/3)
    m1 = nn.Linear(4, 2, bias=False)
    ema1 = HostPolyakEMA(
        m1, mode="swa", swa_weight_mode="tail_uniform", update_every=1, async_cpu_thread=False
    )
    with torch.no_grad():
        for v, u in zip(vals, progs, strict=True):
            m1.weight.fill_(v)
            ema1.update(progress=u)
    assert torch.allclose(ema1.get_shadow("weight"), torch.full((2, 4), 28.0 / 3.0), atol=1e-5)
    assert ema1.report_memory_bytes()["host_window_bytes"] == 0
    ema1.close()

    # 2. poly_suffix: w = u^4
    m2 = nn.Linear(4, 2, bias=False)
    ema2 = HostPolyakEMA(
        m2, mode="swa", swa_weight_mode="poly_suffix", update_every=1, async_cpu_thread=False
    )
    with torch.no_grad():
        for v, u in zip(vals, progs, strict=True):
            m2.weight.fill_(v)
            ema2.update(progress=u)
    ws = [u**4 for u in progs]
    exp2 = sum(w * v for w, v in zip(ws, vals, strict=True)) / sum(ws)
    assert torch.allclose(ema2.get_shadow("weight"), torch.full((2, 4), exp2), atol=1e-5)
    assert ema2.report_memory_bytes()["host_window_bytes"] == 0
    ema2.close()

    # 3. inv_lr: u >= 0.50, w = 1 / (lr + 0.05 * lr_max)
    m3 = nn.Linear(4, 2, bias=False)
    ema3 = HostPolyakEMA(
        m3, mode="swa", swa_weight_mode="inv_lr", update_every=1, async_cpu_thread=False
    )
    with torch.no_grad():
        for v, u, lr in zip(vals, progs, lrs, strict=True):
            m3.weight.fill_(v)
            ema3.update(progress=u, lr=lr, lr_max=lr_max)
    pairs = [
        (v, 1.0 / (lr + 0.05 * lr_max))
        for v, u, lr in zip(vals, progs, lrs, strict=True)
        if u >= 0.50
    ]
    exp3 = sum(w * v for v, w in pairs) / sum(w for _, w in pairs)
    assert torch.allclose(ema3.get_shadow("weight"), torch.full((2, 4), exp3), atol=1e-4)
    assert ema3.report_memory_bytes()["host_window_bytes"] == 0
    ema3.close()


def test_host_ram_precheck_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_dma, "read_proc_mem_available_bytes", lambda *a, **kw: 1024)
    monkeypatch.setattr(host_dma, "_read_cgroup_remaining_bytes", lambda *a, **kw: None)
    m = nn.Linear(64, 64, bias=False)
    with pytest.raises(MemoryError, match="HostPolyakEMA requires"):
        HostPolyakEMA(m, mode="swa", swa_weight_mode="tail_uniform", async_cpu_thread=False)
