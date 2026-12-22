"""Regression test: `_mt_cache` must release transient grad Tensor refs after multi-tensor launch."""

from __future__ import annotations

import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW


def test_mt_cache_releases_grad_refs_after_step() -> None:
    model = nn.Sequential(
        nn.Linear(128, 64, bias=False).to(dtype=torch.bfloat16),
        nn.Linear(64, 64, bias=False).to(dtype=torch.bfloat16),
    )
    opt = ZipSRAdamW(model.parameters(), lr=1e-3, min_numel=128, use_triton=False)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    opt.zero_grad(set_to_none=True)
    for bucket in opt._mt_cache.values():
        for entry in bucket["entries"]:
            assert entry.get("g") is None, "Stale grad Tensor ref pinned in _mt_cache!"
