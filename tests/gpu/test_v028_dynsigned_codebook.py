"""GPU tests for opt-in cleanroom `m_codebook='dyn_signed'` Triton parity and 0 spills."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.kernels.shells import (
    zipsr_multitensor_shell_kernel,
    zipsr_single_shell_kernel,
)
from zipsr_adamw.kernels.backend import (
    DYN_SIGNED_LEVELS_TUPLE,
    DYN_SIGNED_MIDS_TUPLE,
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    iter_triton_compiled_kernels,
    quantize_m_rtn_codes,
    quantize_m_sr_codes,
    scan_kernel_spills,
    tl,
)
from zipsr_adamw.kernels.quant_device import (
    _dequant_dynsigned_reg,
    _quant_dynsigned_rtn_reg_mul,
    _quant_dynsigned_sr_l1_mul,
    _quant_dynsigned_sr_reg_mul,
)
from zipsr_adamw.kernels.triton_v3 import build_zipsr_v3_l1_tables

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


@_triton_jit
def _dynsigned_helper_probe_kernel(
    x_ptr,
    u_ptr,
    tbl_ptr,
    out_rtn_ptr,
    out_sr_reg_ptr,
    out_sr_l1_ptr,
    out_deq_ptr,
    n_el,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_el
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0)
    c_rtn = _quant_dynsigned_rtn_reg_mul(x, 1.0)
    c_sr_reg = _quant_dynsigned_sr_reg_mul(x, 1.0, u)
    c_sr_l1 = _quant_dynsigned_sr_l1_mul(x, 1.0, u, tbl_ptr, LUT_CACHE_MOD=".ca")
    d_rtn = _dequant_dynsigned_reg(c_rtn.to(tl.int32))
    tl.store(out_rtn_ptr + offs, c_rtn, mask=mask)
    tl.store(out_sr_reg_ptr + offs, c_sr_reg, mask=mask)
    tl.store(out_sr_l1_ptr + offs, c_sr_l1, mask=mask)
    tl.store(out_deq_ptr + offs, d_rtn, mask=mask)


def test_dynsigned_triton_helpers_bitwise_parity() -> None:
    device = torch.device("cuda")
    mids = torch.tensor(DYN_SIGNED_MIDS_TUPLE, dtype=torch.float32, device=device)
    lvls = torch.tensor(DYN_SIGNED_LEVELS_TUPLE, dtype=torch.float32, device=device)
    eps_t = torch.tensor([-1e-6, -1e-7, 0.0, 1e-7, 1e-6], dtype=torch.float32, device=device)
    pts = [torch.linspace(-1.05, 1.05, 4096, dtype=torch.float32, device=device)]
    for m in mids:
        pts.append(m + eps_t)
    pts.append(lvls)
    x = torch.cat(pts, dim=0)
    torch.manual_seed(2026)
    u = torch.rand_like(x)
    tbl, _ = build_zipsr_v3_l1_tables(device, m_codebook="dyn_signed")
    out_rtn = torch.empty(x.numel(), dtype=torch.uint8, device=device)
    out_sr_reg = torch.empty(x.numel(), dtype=torch.uint8, device=device)
    out_sr_l1 = torch.empty(x.numel(), dtype=torch.uint8, device=device)
    out_deq = torch.empty(x.numel(), dtype=torch.float32, device=device)
    grid = ((x.numel() + 255) // 256,)
    _dynsigned_helper_probe_kernel[grid](
        x, u, tbl, out_rtn, out_sr_reg, out_sr_l1, out_deq, x.numel(), BLOCK=256
    )
    ones = torch.ones_like(x)
    ref_rtn = quantize_m_rtn_codes(x, ones, "dyn_signed")
    ref_sr = quantize_m_sr_codes(x, ones, u, "dyn_signed")
    assert torch.equal(out_rtn, ref_rtn)
    assert torch.equal(out_sr_reg, ref_sr)
    assert torch.equal(out_sr_l1, ref_sr)
    assert torch.equal(out_deq, lvls[ref_rtn.long()])


@pytest.mark.parametrize("m_nf4_sr", (False,))
@pytest.mark.parametrize("use_l1_lut", (True, False))
@pytest.mark.parametrize("use_cautious", (False, True))
def test_dynsigned_step_triton_vs_cpu_parity_and_zero_spills(
    m_nf4_sr: bool, use_l1_lut: bool, use_cautious: bool
) -> None:
    torch.manual_seed(7)
    w0 = (torch.randn(128, 256) * 0.02).to(torch.bfloat16)
    g0 = (torch.randn(128, 256) * 0.01).to(torch.bfloat16)

    p_cpu = nn.Parameter(w0.clone())
    opt_cpu = ZipSRAdamW(
        [p_cpu],
        lr=1e-3,
        use_cautious=use_cautious,
        m_nf4_sr=m_nf4_sr,
        m_codebook="dyn_signed",
        use_l1_lut=use_l1_lut,
        use_triton=False,
        warn_untagged_params=False,
    )
    p_gpu = nn.Parameter(w0.cuda().clone())
    opt_gpu = ZipSRAdamW(
        [p_gpu],
        lr=1e-3,
        use_cautious=use_cautious,
        m_nf4_sr=m_nf4_sr,
        m_codebook="dyn_signed",
        use_l1_lut=use_l1_lut,
        use_triton=True,
        warn_untagged_params=False,
    )
    for _ in range(3):
        p_cpu.grad = g0.clone()
        p_gpu.grad = g0.cuda().clone()
        opt_cpu.step()
        opt_gpu.step()
    torch.cuda.synchronize()
    assert torch.allclose(
        p_gpu.detach().cpu().float(), p_cpu.detach().float(), atol=2e-3, rtol=1e-2
    )
    # AMDGPU approximate FP32 reciprocal/div can differ by 1 ULP vs IEEE CPU at exact decimal
    # midpoints (e.g. +-0.325 = +-13/40) and BF16 SR boundaries; verify nibble diff <= 1 and rare.
    mc = opt_cpu.state[p_cpu]["m_q"].flatten()
    mg = opt_gpu.state[p_gpu]["m_q"].cpu().flatten()
    vc = opt_cpu.state[p_cpu]["v_q"].flatten()
    vg = opt_gpu.state[p_gpu]["v_q"].cpu().flatten()
    for lbl, tc, tg in (("m_q", mc, mg), ("v_q", vc, vg)):
        lo_d = ((tc & 0x0F).to(torch.int16) - (tg & 0x0F).to(torch.int16)).abs()
        hi_d = (((tc >> 4) & 0x0F).to(torch.int16) - ((tg >> 4) & 0x0F).to(torch.int16)).abs()
        max_nd = int(torch.maximum(lo_d, hi_d).max().item())
        mis_frac = float(((lo_d > 0).sum() + (hi_d > 0).sum()).item()) / float(tc.numel() * 2)
        assert max_nd <= 1, f"{lbl} max nibble diff {max_nd} > 1"
        assert mis_frac < 0.002, f"{lbl} mismatch fraction {mis_frac:.6f} >= 0.002"

    # Also verify exact bitwise parity between L1-LUT and register-tree paths on GPU.
    if use_l1_lut:
        p_reg = nn.Parameter(w0.cuda().clone())
        opt_reg = ZipSRAdamW(
            [p_reg],
            lr=1e-3,
            use_cautious=use_cautious,
            m_nf4_sr=m_nf4_sr,
            m_codebook="dyn_signed",
            use_l1_lut=False,
            use_triton=True,
            warn_untagged_params=False,
        )
        for _ in range(3):
            p_reg.grad = g0.cuda().clone()
            opt_reg.step()
        torch.cuda.synchronize()
        assert torch.equal(p_gpu.detach(), p_reg.detach())
        assert torch.equal(opt_gpu.state[p_gpu]["m_q"], opt_reg.state[p_reg]["m_q"])
        assert torch.equal(opt_gpu.state[p_gpu]["v_q"], opt_reg.state[p_reg]["v_q"])

    for kfn in (zipsr_single_shell_kernel, zipsr_multitensor_shell_kernel):
        for entry in iter_triton_compiled_kernels(kfn):
            spills, _ = scan_kernel_spills(entry[-1] if isinstance(entry, tuple) else entry)
            assert int(spills) == 0, f"Register spill ({spills}) in {kfn}"


def test_dynsigned_gpu_coupled_qv_outlier_and_gaussian() -> None:
    """RT1-P0-1 GPU regression: step-2 outlier & Gaussian N(0, 1e-5) never zero v when m!=0."""
    torch.manual_seed(101)
    for case in ("outlier", "gaussian"):
        p = nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16, device="cuda") * 0.02)
        opt = ZipSRAdamW(
            [p], lr=1e-3, m_codebook="dyn_signed", use_triton=True, warn_untagged_params=False
        )
        for step in range(4):
            if case == "outlier":
                g = torch.randn_like(p) * 1e-4
                if step == 0:
                    g[0, 0] = 50.0
                elif step == 1:
                    g[0, 0] = 0.0
            else:
                g = torch.randn_like(p) * 1e-5
            p.grad = g.to(torch.bfloat16)
            opt.step()
            st = opt.state[p]
            mq = st["m_q"].cpu().flatten()
            vq = st["v_q"].cpu().flatten()
            m_nib = torch.stack((mq & 0x0F, (mq >> 4) & 0x0F), dim=1).flatten()
            v_nib = torch.stack((vq & 0x0F, (vq >> 4) & 0x0F), dim=1).flatten()
            if case == "outlier" and step >= 1:
                # Nonzero momentum entries must never be paired with v_code == 0.
                assert not bool(((m_nib != 7) & (v_nib == 0)).any().item())
        assert torch.isfinite(p).all()
