"""Unified Red Team regression tests covering RT1, RT2, RT3, RT-B1, and RT-B2 (`v0.2.8`)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ExpertPagedZipSR, LayerPagedZipSR, ZipSRAdamW
from zipsr_adamw.cli.convert import _dequantize_zipsr_state_entry
from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
from zipsr_adamw.delta.apply import export_delta
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.fast_full_ft import FastFullFTBundle
from zipsr_adamw.integrations.torchtitan import ZipSRTitanConfig, ZipSRTitanOptimizer
from zipsr_adamw.kernels.backend import (
    DYN_SIGNED_LEVELS_TUPLE,
    NF4_LEVELS_TUPLE,
    WEIGHT_MODE_BF16_SR_NOECO,
)
from zipsr_adamw.kernels.plugin_api import (
    register_kernel_backend,
    resolve_kernel_backend,
    unregister_kernel_backend,
)
from zipsr_adamw.kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    allocate_delta_buffers,
    launch_zipsr_delta_epilogue_step,
)
from zipsr_adamw.runtime.delta_sync import (
    AnchorFullSyncRequired,
    SparseTensorDelta,
    VersionedDeltaRing,
    apply_vllm_sparse_patch,
    apply_xor_delta_inplace,
    build_vllm_sparse_patch_payload,
    check_sparse_plannable,
    compress_delta_zstd1,
    decompress_delta_zstd1,
    sglang_zipsr_sparse_weight_loader,
)
from zipsr_adamw.runtime.fp8_cache import attach_te_fp8_epilogue, attach_torchao_fp8_epilogue
from zipsr_adamw.runtime.target_ema import attach_target_encoder_ema_epilogue
from zipsr_adamw.testing.backend_conformance import verify_backend_conformance

REPO_ROOT = Path(__file__).resolve().parents[2]


def _alloc_cpu_state(n_el: int) -> dict[str, torch.Tensor]:
    return {
        "step": 0,  # type: ignore[dict-item]
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32),
    }


def test_rt1_coupled_qv_outlier_gaussian_and_sr_reject() -> None:
    # Step-2 outlier and Gaussian N(0, 1e-5) with dyn_signed must couple (q_m != 7 -> q_v >= 1).
    for case in ("outlier", "gaussian"):
        p = nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16) * 0.02)
        opt = ZipSRAdamW(
            [p], lr=1e-3, m_codebook="dyn_signed", use_triton=False, warn_untagged_params=False
        )
        for s in range(4):
            if case == "outlier":
                g = torch.randn_like(p) * 1e-4
                g[0, 0] = 50.0 if s == 0 else (0.0 if s == 1 else 1e-4)
            else:
                g = torch.randn_like(p) * 1e-5
            p.grad = g.to(torch.bfloat16)
            opt.step()
            mq = opt.state[p]["m_q"].flatten()
            vq = opt.state[p]["v_q"].flatten()
            mn = torch.stack((mq & 0x0F, (mq >> 4) & 0x0F), dim=1).flatten()
            vn = torch.stack((vq & 0x0F, (vq >> 4) & 0x0F), dim=1).flatten()
            if case == "outlier" and s >= 1:
                assert not bool(((mn != 7) & (vn == 0)).any().item())
        assert torch.isfinite(p).all()

    # RT1-P1-1: direct step_quant_cpu_or_eager rejects dyn_signed + m_nf4_sr=True.
    with pytest.raises(ValueError, match="dyn_signed"):
        step_quant_cpu_or_eager(
            torch.zeros(128, dtype=torch.bfloat16),
            torch.zeros(128, dtype=torch.bfloat16),
            _alloc_cpu_state(128),
            lr=1e-3, b1=0.9, b2=0.95, eps=1e-8, wd=0.0, base_seed=0, capturable=False,
            use_cautious=True, eff_mode=WEIGHT_MODE_BF16_SR_NOECO, state_format="packed",
            block_size=128, philox_rounds=7, m_nf4_sr=True, eco_ef_gain=0.0, eco_ef_cap=0.15,
            m_codebook="dyn_signed",
        )  # fmt: skip


def test_rt1_subclass_dcp_schema_convert_and_epilogue_guards() -> None:
    # RT1-P0-2: ZipSRState4Bit accepts dyn_signed and uses 0x77 zero nibble.
    z = ZipSRState4Bit.zeros((128,), kind="dyn_signed")
    assert z.kind == "dyn_signed" and int(z.codes[0].item()) == 0x77
    x = torch.linspace(-0.8, 0.8, 128)
    s = ZipSRState4Bit.from_float(x, kind="dyn_signed")
    assert s.kind == "dyn_signed" and torch.allclose(s.dequantize(), x, atol=0.15)

    # RT1-P0-5: cli/convert.py uses active m_codebook LUT (code 0 = -0.8875 vs NF4 -1.0).
    st_c = {
        "step": 1,
        "m_q": torch.zeros(64, dtype=torch.uint8),
        "v_q": torch.zeros(64, dtype=torch.uint8),
        "m_scale": torch.ones(1, dtype=torch.float32),
        "v_scale": torch.ones(1, dtype=torch.float32),
    }
    m_ds, _, _, _ = _dequantize_zipsr_state_entry(st_c, block_size=128, m_codebook="dyn_signed")
    m_nf, _, _, _ = _dequantize_zipsr_state_entry(st_c, block_size=128, m_codebook="nf4")
    assert abs(float(m_ds[0].item()) - DYN_SIGNED_LEVELS_TUPLE[0]) < 1e-6
    assert abs(float(m_nf[0].item()) - NF4_LEVELS_TUPLE[0]) < 1e-6

    # RT1-P0-3: AsyncDCP saves m_codebook & fails closed on mismatch.
    m1 = nn.Linear(128, 128, bias=False)
    o1 = ZipSRAdamW(
        m1, lr=1e-3, m_codebook="dyn_signed", use_triton=False, warn_untagged_params=False
    )
    m1.weight.grad = torch.randn_like(m1.weight)
    o1.step()
    ad1 = AsyncZipSRCheckpointAdapter(m1, o1, world_size=1)
    sd_dcp = ad1.state_dict()
    assert sd_dcp["meta"]["weight"]["m_codebook"] == "dyn_signed"
    m2 = nn.Linear(128, 128, bias=False)
    o2 = ZipSRAdamW(m2, lr=1e-3, m_codebook="nf4", use_triton=False, warn_untagged_params=False)
    ad2 = AsyncZipSRCheckpointAdapter(m2, o2, world_size=1)
    with pytest.raises(ValueError, match="m_codebook"):
        ad2.load_state_dict(sd_dcp)

    # RT1-P1-2: allow_dcp_stripped=True & TorchTitan still validate m_codebook!
    sd_strip = o1.state_dict()
    sd_strip.pop("zipsr_meta")
    m3 = nn.Linear(128, 128, bias=False)
    o3 = ZipSRAdamW(
        m3, lr=1e-3, m_codebook="dyn_signed", use_triton=False, warn_untagged_params=False
    )
    with pytest.raises(ValueError, match="DCP-stripped"):
        o3.load_state_dict(sd_strip, allow_dcp_stripped=True)
    m4 = nn.Linear(128, 128, bias=False)
    ot = ZipSRTitanOptimizer(
        ZipSRTitanConfig(lr=1e-3, use_triton=False), params=[{"params": [m4.weight]}]
    )
    sd_bad = o1.state_dict()
    with pytest.raises(ValueError, match="m_codebook"):
        ot.load_state_dict(sd_bad, strict_meta=False, allow_dcp_stripped=True)

    # RT1-P1-3: FP8/TE/TargetEMA fail closed upfront with ValueError on dyn_signed.
    m_tgt = nn.Linear(128, 128, bias=False)
    with pytest.raises(ValueError, match="nf4"):
        attach_torchao_fp8_epilogue(m1, o1)
    with pytest.raises(ValueError, match="nf4"):
        attach_te_fp8_epilogue(m1, o1)
    with pytest.raises(ValueError, match="nf4"):
        attach_target_encoder_ema_epilogue(m1, m_tgt, o1)


def test_rt2_pager_lifecycle_and_rt1_moe3d_plumbing() -> None:
    # RT2-P1-6: use-after-close guard on LayerPagedZipSR and ExpertPagedZipSR.
    ml = nn.Module()
    ml.layers = nn.ModuleList([nn.Linear(128, 128, bias=False)])
    lp = LayerPagedZipSR(ml, lr=1e-3, pin_memory=False)
    lp.close()
    with pytest.raises(RuntimeError, match="closed"):
        lp.step()

    # RT2-P0-6: defer_hook_attach=True with populated host_weights restores live weights on close().
    mm = nn.Module()
    mm.experts = nn.Module()
    mm.experts.gate_up_proj = nn.Parameter(torch.randn(2, 128, 128) * 0.02)
    orig = mm.experts.gate_up_proj.detach().clone()
    ep = ExpertPagedZipSR(
        mm,
        lr=1e-3,
        page_mode="weights_and_states",
        defer_hook_attach=True,
        m_codebook="dyn_signed",
        pin_memory=False,
        use_triton=False,
    )
    ep.host_weights[mm.experts.gate_up_proj] = orig.clone()
    mm.experts.gate_up_proj.data = torch.empty(0)
    ep.close()
    assert torch.equal(mm.experts.gate_up_proj.data, orig)
    with pytest.raises(RuntimeError, match="closed"):
        ep.step()

    # RT2-P1-7: FastFullFTBundle.detach() calls optimizer.close().
    closed = {"n": 0}
    dummy_opt = types.SimpleNamespace(close=lambda: closed.__setitem__("n", closed["n"] + 1))
    b = FastFullFTBundle(
        model=ml, optimizer=dummy_opt, controller=None, anchor=None, ema=None,
        activation_offload_ctx=lambda: None, liger_applied=False,  # type: ignore[arg-type]
        packing_backend="sdpa", estimated_vram_gb=0.0,
    )  # fmt: skip
    b.detach()
    assert closed["n"] == 1

    # RT1-P0-4: expert_pager forwards m_codebook='dyn_signed' to launch_zipsr_moe3d_step.
    seen_cb: list[str] = []
    from zipsr_adamw.distributed import expert_pager as ep_mod

    orig_launch = ep_mod.launch_zipsr_moe3d_step

    def _spy(*args: object, **kw: object) -> object:
        seen_cb.append(str(kw.get("m_codebook")))
        return orig_launch(*args, **kw)  # type: ignore[arg-type]

    mm2 = nn.Module()
    mm2.experts = nn.Module()
    mm2.experts.gate_up_proj = nn.Parameter(torch.randn(2, 128, 128) * 0.02)
    with patch.object(ep_mod, "launch_zipsr_moe3d_step", side_effect=_spy):
        with ExpertPagedZipSR(
            mm2,
            lr=1e-3,
            page_mode="states_only",
            m_codebook="dyn_signed",
            pin_memory=False,
            use_triton=False,
        ) as ep2:
            g = torch.zeros_like(mm2.experts.gate_up_proj)
            g[0].normal_()
            mm2.experts.gate_up_proj.grad = g
            ep2.step()
    assert seen_cb == ["dyn_signed"]

    # RT2-P0-4: _fetch_active_weight_slice records h_slot.event / d_slot.event in source.
    hook_src = (REPO_ROOT / "src/zipsr_adamw/distributed/moe_weight_hooks.py").read_text("utf-8")
    assert hook_src.count("h_slot.event = ev") >= 2 and hook_src.count("d_slot.event = ev") >= 2


def test_rt3_colab_notebook_and_streaming_export_delta(tmp_path: Path) -> None:
    nb = json.loads(
        (REPO_ROOT / "examples/colab_zipsr_3b_16gb_quickstart.ipynb").read_text("utf-8")
    )
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "including_emulation=False" in all_src
    assert "torch.amp.autocast" in all_src
    assert "masked_fill(attn_mask == 0, -100)" in all_src
    assert "140.9 MiB" in all_src

    # RT3-P0-2: safetensors streaming avoids load_state_dict_source.
    st = pytest.importorskip("safetensors.torch")
    base_p, ft_p = tmp_path / "base.safetensors", tmp_path / "ft.safetensors"
    w0 = torch.randn(32, 32, dtype=torch.bfloat16)
    st.save_file({"layers.0.proj.weight": w0}, str(base_p))
    st.save_file({"layers.0.proj.weight": w0 + 0.01}, str(ft_p))
    with patch(
        "zipsr_adamw.delta.apply.load_state_dict_source",
        side_effect=AssertionError("eager load forbidden for safetensors"),
    ):
        res = export_delta(base_p, ft_p, tmp_path / "out", fmt="peft-lora", rank=8)
    assert res["n_tensors"] == 1


def test_rtb1_and_rtb2_hardening() -> None:
    # RTB1-P0-3: strict check_sparse_plannable + SGLang guard.
    assert not check_sparse_plannable(None, is_moe=True)[0]
    assert not check_sparse_plannable("", is_moe=True)[0]
    assert not check_sparse_plannable("DEFAULT", is_moe=True)[0]
    assert check_sparse_plannable("TRITON", is_moe=True)[0]
    assert not check_sparse_plannable("CUSTOM_MARLIN_V2", is_moe=False)[0]
    assert not check_sparse_plannable("FLASHINFER_X", is_moe=False)[0]

    # RTB1-P0-1: non-contiguous target rejected.
    nc = torch.zeros(4, 4, dtype=torch.bfloat16).t()
    assert not nc.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        apply_xor_delta_inplace(
            nc,
            SparseTensorDelta(
                "w", torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.uint16), 0
            ),
        )

    # RTB1-P0-2: multi-version coalesce (OVERWRITE LWW & XOR fold & mixed rejected w/o base).
    w_base = torch.zeros(8, dtype=torch.bfloat16)
    p1 = SparseTensorDelta("w", torch.tensor([0, 1], dtype=torch.int32), torch.tensor([0x3F80, 0x4000], dtype=torch.uint16), DELTA_MODE_OVERWRITE_U16)  # fmt: skip
    p2 = SparseTensorDelta("w", torch.tensor([1, 2], dtype=torch.int32), torch.tensor([0x4080, 0x4100], dtype=torch.uint16), DELTA_MODE_OVERWRITE_U16)  # fmt: skip
    ov_pay = build_vllm_sparse_patch_payload([p1, p2])
    w_ov = w_base.clone()
    apply_vllm_sparse_patch({"w": w_ov}, ov_pay)
    assert torch.equal(w_ov.view(torch.uint16)[:3], torch.tensor([0x3F80, 0x4080, 0x4100], dtype=torch.uint16))  # fmt: skip

    x1 = SparseTensorDelta("w", torch.tensor([0], dtype=torch.int32), torch.tensor([0x00FF], dtype=torch.uint16), DELTA_MODE_XOR_U16)  # fmt: skip
    x2 = SparseTensorDelta("w", torch.tensor([0], dtype=torch.int32), torch.tensor([0x00F0], dtype=torch.uint16), DELTA_MODE_XOR_U16)  # fmt: skip
    xr_pay = build_vllm_sparse_patch_payload([x1, x2], base_weights={"w": w_base})
    w_xr = w_base.clone()
    apply_vllm_sparse_patch({"w": w_xr}, xr_pay)
    assert int(w_xr.view(torch.uint16)[0].item()) == 0x000F

    with pytest.raises(ValueError, match="Mixed"):
        build_vllm_sparse_patch_payload([p1, x1])

    # RTB1-P0-4: VersionedDeltaRing.push clones buffers.
    ring = VersionedDeltaRing(2)
    idx_mut = torch.tensor([0], dtype=torch.int32)
    val_mut = torch.tensor([123], dtype=torch.uint16)
    rec = ring.push([SparseTensorDelta("w", idx_mut, val_mut, DELTA_MODE_OVERWRITE_U16)])
    val_mut.fill_(999)
    assert int(rec.patches[0].values_u16[0].item()) == 123

    # RTB1-P0-5 & P1-7: > INT32_MAX cap and capturable on CPU rejected.
    with pytest.raises(ValueError, match="max_entries"):
        allocate_delta_buffers((1 << 31), "cpu")
    with pytest.raises(RuntimeError, match="capturable"):
        launch_zipsr_delta_epilogue_step(
            torch.zeros(128, dtype=torch.bfloat16),
            torch.zeros(128, dtype=torch.bfloat16),
            _alloc_cpu_state(128),
            allocate_delta_buffers(128, "cpu"),
            lr=1e-3,
            capturable=True,
            use_triton=False,
        )

    # RTB1-P0-6 & P1-9: SGLang loader enforces layout guard and pre-validates atomically.
    lin = nn.Sequential(nn.Linear(4, 2, bias=False), nn.Linear(4, 2, bias=False)).to(torch.bfloat16)
    w0_orig = lin[0].weight.detach().clone()
    with pytest.raises(AnchorFullSyncRequired):
        sglang_zipsr_sparse_weight_loader(lin, [], is_moe=True, moe_backend="DEFAULT")
    with pytest.raises(ValueError, match="shape"):
        sglang_zipsr_sparse_weight_loader(
            lin,
            [
                ("0.weight", torch.ones(2, 4, dtype=torch.bfloat16)),
                ("1.weight", torch.ones(1, 1, dtype=torch.bfloat16)),
            ],
        )
    assert torch.equal(lin[0].weight, w0_orig)

    # RTB1-P1-10: bounded zstd decompression rejects tiny max_output_bytes.
    blob = compress_delta_zstd1(b"A" * 4096)
    assert decompress_delta_zstd1(blob, max_output_bytes=8192) == b"A" * 4096
    with pytest.raises(ValueError, match="max_output_bytes"):
        decompress_delta_zstd1(blob, max_output_bytes=128)

    # RTB2-P1-1 & P1-2: explicit-name supports() exception isolated + .cpu() caught by conformance.
    class _BrokenSup:
        name = "rtb2_broken"
        priority = 50

        def supports(self, **kw: object) -> bool:
            raise RuntimeError("boom")

        def step_single(self, **kw: object) -> None:
            pass

    register_kernel_backend(_BrokenSup())
    try:
        assert resolve_kernel_backend(device="cpu", requested="rtb2_broken", strict=False) is None
        with pytest.raises(LookupError, match="rtb2_broken"):
            resolve_kernel_backend(device="cpu", requested="rtb2_broken", strict=True)
    finally:
        unregister_kernel_backend("rtb2_broken")

    class _SyncCpu:
        name = "rtb2_sync_cpu"
        priority = 1

        def supports(self, **kw: object) -> bool:
            return True

        def step_single(self, *, param: torch.Tensor, **kw: object) -> None:
            _ = param.cpu()

    rep = verify_backend_conformance(
        _SyncCpu(), device="cpu", n_elements=128, n_steps=1, n_trials=2
    )
    assert rep.checks["zero_host_sync"] is False
