"""CPU tests for opt-in cleanroom `m_codebook='dyn_signed'` (v0.2.8 Task A2)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw.kernels.backend import (
    DYN_SIGNED_LEVELS_TUPLE,
    DYN_SIGNED_MIDS_TUPLE,
    quantize_m_rtn_codes,
    quantize_m_sr_codes,
)


def test_m_codebook_validation_and_schema_compat() -> None:
    m = nn.Linear(128, 128, bias=False)
    with pytest.raises(ValueError, match="m_codebook"):
        ZipSRAdamW(m, lr=1e-3, m_codebook="bogus", use_triton=False)

    opt_nf4 = build_zipsr_adamw(m, lr=1e-3, use_triton=False).optimizer
    sd_nf4 = opt_nf4.state_dict()
    # Default NF4 must keep legacy Schema v2 metadata unchanged (zero extra key).
    assert "m_codebook" not in sd_nf4["zipsr_meta"]

    m2 = nn.Linear(128, 128, bias=False)
    opt_ds = build_zipsr_adamw(m2, lr=1e-3, m_codebook="dyn_signed", use_triton=False).optimizer
    assert opt_ds.m_codebook == "dyn_signed"
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    m2(x).float().sum().backward()
    opt_ds.step()
    sd_ds = opt_ds.state_dict()
    assert sd_ds["zipsr_meta"]["m_codebook"] == "dyn_signed"

    # Cross-codebook load_state_dict must fail closed.
    with pytest.raises(ValueError, match="m_codebook"):
        opt_nf4.load_state_dict(sd_ds)
    with pytest.raises(ValueError, match="m_codebook"):
        opt_ds.load_state_dict(sd_nf4)

    # Same-codebook roundtrip succeeds.
    m3 = nn.Linear(128, 128, bias=False)
    opt_ds2 = build_zipsr_adamw(m3, lr=1e-3, m_codebook="dyn_signed", use_triton=False).optimizer
    opt_ds2.load_state_dict(sd_ds)


def test_dynsigned_cpu_quantizers_and_step() -> None:
    mids = torch.tensor(DYN_SIGNED_MIDS_TUPLE, dtype=torch.float32)
    lvls = torch.tensor(DYN_SIGNED_LEVELS_TUPLE, dtype=torch.float32)
    x = torch.linspace(-1.05, 1.05, 1024, dtype=torch.float32)
    ones = torch.ones_like(x)
    c_rtn = quantize_m_rtn_codes(x, ones, "dyn_signed")
    ref_rtn = torch.bucketize(x.clamp(-1.0, 1.0), mids, right=True).to(torch.uint8)
    assert torch.equal(c_rtn, ref_rtn)

    u = torch.rand_like(x)
    c_sr = quantize_m_sr_codes(x, ones, u, "dyn_signed")
    assert int(c_sr.min().item()) >= 0 and int(c_sr.max().item()) <= 15
    assert torch.isfinite(lvls[c_sr.long()]).all()

    # Exact endpoints stay pinned.
    assert (
        int(
            quantize_m_sr_codes(
                torch.tensor([-1.0]), torch.tensor([1.0]), torch.tensor([0.99]), "dyn_signed"
            ).item()
        )
        == 0
    )
    assert (
        int(
            quantize_m_sr_codes(
                torch.tensor([1.0]), torch.tensor([1.0]), torch.tensor([0.0]), "dyn_signed"
            ).item()
        )
        == 15
    )

    # RT1-P1-1: dyn_signed + m_nf4_sr=True fails closed cleanly (asymmetric -0.8875 endpoint).
    m_sr_fail = nn.Linear(128, 64, bias=False)
    with pytest.raises(ValueError, match="dyn_signed"):
        build_zipsr_adamw(
            m_sr_fail, lr=1e-3, m_nf4_sr=True, m_codebook="dyn_signed", use_triton=False
        )

    m = nn.Linear(128, 64, bias=False)
    opt = build_zipsr_adamw(
        m, lr=1e-3, m_nf4_sr=False, m_codebook="dyn_signed", use_triton=False
    ).optimizer
    for _ in range(3):
        x_in = torch.randn(4, 128, dtype=torch.bfloat16)
        m(x_in).float().pow(2).mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert torch.isfinite(m.weight).all()
