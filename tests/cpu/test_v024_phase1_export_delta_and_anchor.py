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
"""CPU verification for v0.2.4 Phase 1: `delta/` codecs, `export-delta` CLI, `HostAnchorW0`, `WiSE-FT`, `sft_low_forget`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import PRESET_CONFIGS, HostAnchorW0, build_zipsr_preset, wise_ft_blend
from zipsr_adamw.cli.export_delta import main as export_delta_main
from zipsr_adamw.delta import (
    VLLM_MAX_LORA_RANKS,
    apply_delta,
    decode_bitdelta,
    decode_lora_sparse,
    encode_bitdelta,
    encode_lora_sparse,
    export_delta,
    merge_delta,
    pack_ulp_diff_bytes,
    unpack_ulp_diff_bytes,
    validate_vllm_rank,
)


def _bit_pattern_bf16(bits_u16: list[int]) -> torch.Tensor:
    return torch.tensor(bits_u16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def test_v024_exports_and_sft_low_forget_preset() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    assert set(zipsr_adamw._PUBLIC_EXPORTS).isdisjoint(zipsr_adamw._COMPAT_EXPORTS)
    assert "HostAnchorW0" in zipsr_adamw.__all__
    assert "wise_ft_blend" in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, "wise_ft_blend")
    cfg = PRESET_CONFIGS["sft_low_forget"]
    assert cfg["mode"] == "bf16_int8_kahan"
    assert cfg["use_cautious"] is False
    assert cfg["emb_state_mode"] == "row_v_int8_m"
    assert cfg["weight_decay"] == 0.0
    assert cfg["lr"] == pytest.approx(1e-5)
    assert cfg["anchor_config"]["anchor_decay"] == pytest.approx(0.01)

    model = nn.Sequential(nn.Linear(128, 128, bias=False).to(torch.bfloat16))
    bundle = build_zipsr_preset(model, "low_forget", enable_anchor=True, use_triton=False)
    assert bundle.anchor is not None
    assert bundle.anchor.gpu_persistent_bytes() == 0
    assert bundle.optimizer.param_groups[0]["weight_decay"] == 0.0
    assert bundle.optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)
    model[0].weight.grad = torch.randn_like(model[0].weight) * 0.01
    bundle.optimizer.step()
    res_k = bundle.anchor.apply_pull(bundle.optimizer, force=True)
    assert res_k["pulled"] is True and res_k["nonfinite_skipped"] == 0
    assert torch.isfinite(model[0].weight).all()
    bundle.anchor.detach()


def test_ulp_diff_bit_exact_and_sparse_compression() -> None:
    # Include +0.0, -0.0, BF16 subnormals, negatives, normals, inf, and NaN patterns.
    edge_base = _bit_pattern_bf16(
        [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC1]
    )
    edge_ft = _bit_pattern_bf16(
        [0x8000, 0x0000, 0x0002, 0x8000, 0x0080, 0x3F81, 0xBF7F, 0x7F7F, 0xFF7F, 0x7FC2]
    )
    # Sparse 0-2 ULP updates on a larger BF16 matrix.
    gen = torch.Generator(device="cpu").manual_seed(42)
    w0 = torch.randn((256, 256), generator=gen).to(torch.bfloat16)
    u16_0 = w0.view(torch.int16).to(torch.int32) & 0xFFFF
    step = torch.randint(0, 3, w0.shape, generator=gen, dtype=torch.int32)
    w_ft = ((u16_0 + step) & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    # Also cover FP32 and int8 raw_xor paths.
    f32_0 = torch.randn((64, 64), generator=gen, dtype=torch.float32)
    f32_ft = f32_0 + 1e-6 * torch.sign(f32_0)
    i8_0 = torch.randint(-10, 10, (32,), generator=gen, dtype=torch.int8)
    i8_ft = i8_0.clone()
    i8_ft[3] = 42

    base_sd = {"edge": edge_base, "lin.weight": w0, "f32.weight": f32_0, "i8": i8_0}
    ft_sd = {"edge": edge_ft, "lin.weight": w_ft, "f32.weight": f32_ft, "i8": i8_ft}

    blob, stats = pack_ulp_diff_bytes(base_sd, ft_sd, compression="auto")
    assert stats["codec"] in ("zstd", "zlib")
    assert stats["compression_ratio"] < 0.5, stats

    recon = unpack_ulp_diff_bytes(base_sd, blob, verify=True)
    for k in ft_sd:
        b_exp = ft_sd[k].view(torch.uint8)
        b_got = recon[k].view(torch.uint8)
        assert torch.equal(b_exp, b_got), f"Bit-exact mismatch on {k}"


def test_peft_diffusers_comfyui_lora_and_vllm_rank_guard(tmp_path: Path) -> None:
    assert validate_vllm_rank(64) == 64
    assert 17 not in VLLM_MAX_LORA_RANKS
    with pytest.raises(ValueError, match="MaxLoRARanks"):
        validate_vllm_rank(17)
    assert validate_vllm_rank(17, snap_vllm_rank=True) == 32
    assert validate_vllm_rank(17, allow_non_vllm_rank=True) == 17

    gen = torch.Generator(device="cpu").manual_seed(7)
    w0 = torch.randn((128, 64), generator=gen, dtype=torch.float32) * 0.02
    u = torch.randn((128, 8), generator=gen, dtype=torch.float32)
    v = torch.randn((8, 64), generator=gen, dtype=torch.float32)
    delta_true = 0.05 * (u @ v)
    w_ft = (w0 + delta_true).to(torch.bfloat16)
    w0_bf = w0.to(torch.bfloat16)
    base_sd = {"model.layers.0.self_attn.q_proj.weight": w0_bf}
    ft_sd = {"model.layers.0.self_attn.q_proj.weight": w_ft}

    # Invalid rank rejected without override.
    with pytest.raises(ValueError, match="MaxLoRARanks"):
        export_delta(base_sd, ft_sd, tmp_path / "bad_peft", fmt="peft-lora", rank=17)

    # Override succeeds.
    ok_ov = export_delta(
        base_sd,
        ft_sd,
        tmp_path / "ov_peft",
        fmt="peft-lora",
        rank=17,
        allow_non_vllm_rank=True,
    )
    assert ok_ov["rank"] == 17

    # Standard PEFT export (alpha/r == 1.0) + exact reconstruction.
    peft_dir = tmp_path / "peft_r8"
    rep = export_delta(
        base_sd,
        ft_sd,
        peft_dir,
        fmt="peft-lora",
        rank=8,
        dtype="fp32",
        base_model_name_or_path="org/demo",
    )
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA"
    assert cfg["r"] == 8
    assert cfg["lora_alpha"] == 8
    assert cfg["lora_alpha"] / cfg["r"] == pytest.approx(1.0)
    assert cfg["base_model_name_or_path"] == "org/demo"
    assert "q_proj" in cfg["target_modules"]
    assert rep["mean_rel_fro_error"] < 0.05

    from safetensors.torch import load_file

    ad = load_file(str(peft_dir / "adapter_model.safetensors"))
    ka = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kb = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    assert ad[ka].shape == (8, 64)
    assert ad[kb].shape == (128, 8)
    merged = apply_delta(base_sd, peft_dir, alpha=1.0)
    err = (
        merged["model.layers.0.self_attn.q_proj.weight"].float() - w_ft.float()
    ).norm() / delta_true.norm()
    assert float(err.item()) < 0.05

    # Diffusers LoRA.
    diff_path = tmp_path / "diff_lora.safetensors"
    export_delta(base_sd, ft_sd, diff_path, fmt="diffusers-lora", rank=8, dtype="fp32")
    dt = load_file(str(diff_path))
    assert "transformer.model.layers.0.self_attn.q_proj.lora_A.weight" in dt
    assert "transformer.model.layers.0.self_attn.q_proj.lora_B.weight" in dt
    diff_m = merge_delta(base_sd, diff_path, alpha=1.0)
    assert (
        diff_m["model.layers.0.self_attn.q_proj.weight"].float() - w_ft.float()
    ).norm() / delta_true.norm() < 0.05

    # ComfyUI LoRA (flux + wan prefixes).
    comfy_flux = tmp_path / "comfy_flux.safetensors"
    export_delta(
        base_sd, ft_sd, comfy_flux, fmt="comfyui-lora", arch_prefix="flux", rank=8, dtype="fp32"
    )
    cf = load_file(str(comfy_flux))
    p_flux = "lora_unet_model_layers_0_self_attn_q_proj"
    assert f"{p_flux}.lora_down.weight" in cf
    assert f"{p_flux}.lora_up.weight" in cf
    assert float(cf[f"{p_flux}.alpha"].item()) == pytest.approx(8.0)
    cm = apply_delta(base_sd, comfy_flux, alpha=1.0)
    assert (
        cm["model.layers.0.self_attn.q_proj.weight"].float() - w_ft.float()
    ).norm() / delta_true.norm() < 0.05

    comfy_wan = tmp_path / "comfy_wan.safetensors"
    export_delta(
        base_sd, ft_sd, comfy_wan, fmt="comfyui-lora", arch_prefix="wan", rank=8, dtype="fp32"
    )
    cw = load_file(str(comfy_wan))
    assert "diffusion_model.model.layers.0.self_attn.q_proj.lora_down.weight" in cw


def test_bitdelta_lora_sparse_and_cli_roundtrip(tmp_path: Path) -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)
    delta = torch.randn((128, 64), generator=gen, dtype=torch.float32) * 0.01
    bd = encode_bitdelta(delta, per_row=True)
    # 128*64 bits = 1024 bytes packed (0.125 B/p).
    assert int(bd["packed"].numel()) == (128 * 64) // 8
    recon_bd = decode_bitdelta(bd["packed"], bd["alpha"], delta.shape, out_dtype=torch.float32)
    cos = torch.nn.functional.cosine_similarity(delta.reshape(1, -1), recon_bd.reshape(1, -1))
    assert float(cos.item()) > 0.75

    # Inject 20 medium sparse outliers on top of rank-2 matrix and verify lora-sparse beats LoRA alone.
    lr_d = torch.randn((128, 2), generator=gen) @ torch.randn((2, 64), generator=gen) * 0.01
    outlier_d = lr_d.clone()
    out_rows = torch.randint(0, 128, (20,), generator=gen)
    out_cols = torch.randint(0, 64, (20,), generator=gen)
    outlier_d[out_rows, out_cols] += 0.25
    outlier_d[5, 10] = 0.5
    outlier_d[77, 33] = -0.5
    ls_only, ls_only_stats = encode_lora_sparse(
        outlier_d, rank=2, sparse_ratio=0.0, seed=0, out_dtype=torch.float32
    )
    ls, ls_stats = encode_lora_sparse(
        outlier_d, rank=2, sparse_ratio=0.01, seed=0, out_dtype=torch.float32
    )
    assert ls_only_stats["sparse_nnz"] == 0
    assert ls_stats["sparse_nnz"] == int(round(128 * 64 * 0.01))
    assert ls_stats["rel_fro_error"] < ls_only_stats["rel_fro_error"] * 0.5
    recon_ls = decode_lora_sparse(
        ls["lora_A"],
        ls["lora_B"],
        ls["sparse_idx"],
        ls["sparse_val"],
        out_dtype=torch.float32,
    )
    assert abs(float(recon_ls[5, 10].item() - outlier_d[5, 10].item())) < 1e-4
    assert abs(float(recon_ls[77, 33].item() - outlier_d[77, 33].item())) < 1e-4
    assert float((outlier_d - recon_ls).norm().item()) < float(
        (outlier_d - (ls_only["lora_B"] @ ls_only["lora_A"])).norm().item()
    )

    # CLI end-to-end round-trip (ulp-diff + peft-lora + --apply).
    w0 = torch.randn((64, 64), generator=gen).to(torch.bfloat16)
    u16_0 = w0.view(torch.int16).to(torch.int32) & 0xFFFF
    w_ft = ((u16_0 + 1) & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    base_pt = tmp_path / "base.pt"
    ft_pt = tmp_path / "ft.pt"
    torch.save({"proj.weight": w0}, base_pt)
    torch.save({"proj.weight": w_ft}, ft_pt)

    zdelta = tmp_path / "diff.zdelta"
    merged_pt = tmp_path / "merged.pt"
    assert (
        export_delta_main(
            [
                "--base",
                str(base_pt),
                "--ft",
                str(ft_pt),
                "--out",
                str(zdelta),
                "--format",
                "ulp-diff",
            ]
        )
        == 0
    )
    assert (
        export_delta_main(
            [
                "--apply",
                "--base",
                str(base_pt),
                "--delta",
                str(zdelta),
                "--out",
                str(merged_pt),
                "--verify",
            ]
        )
        == 0
    )
    got_sd = torch.load(merged_pt, map_location="cpu", weights_only=True)
    assert torch.equal(got_sd["proj.weight"].view(torch.uint8), w_ft.view(torch.uint8))

    peft_out = tmp_path / "cli_peft"
    assert (
        export_delta_main(
            [
                "--base",
                str(base_pt),
                "--ft",
                str(ft_pt),
                "--out",
                str(peft_out),
                "--format",
                "peft-lora",
                "--rank",
                "8",
            ]
        )
        == 0
    )
    assert (peft_out / "adapter_model.safetensors").is_file()
    assert (peft_out / "adapter_config.json").is_file()

    # Check CLI --help runs cleanly in isolated subprocess without eager safetensors/peft imports.
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    help_probe = (
        "import sys; sys.path[:0] = [sys.argv[1]]; "
        "from zipsr_adamw.cli.export_delta import main; main(['--help'])"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", help_probe, src_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ulp-diff" in proc.stdout


def test_host_anchor_pull_convergence_and_wise_ft() -> None:
    torch.manual_seed(123)
    m_bf16 = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    w0_orig = m_bf16[0].weight.detach().clone()
    assert m_bf16[0].weight.dtype == torch.bfloat16

    # Check BF16 and nf4_block128 byte accounting.
    a_bf16 = HostAnchorW0(m_bf16, storage_dtype="bf16", anchor_decay=0.5, pull_every=16)
    a_nf4 = HostAnchorW0(m_bf16, storage_dtype="nf4_block128", anchor_decay=0.5, pull_every=16)
    assert a_bf16.gpu_persistent_bytes() == 0
    assert a_nf4.gpu_persistent_bytes() == 0
    assert a_bf16.bytes_per_param() == pytest.approx(2.0)
    assert a_nf4.bytes_per_param() == pytest.approx(0.53125)

    # Verify every-16-step proximal pull moves drifted weights strictly toward W_0 (not 0!).
    opt = torch.optim.SGD(m_bf16.parameters(), lr=0.05)
    a_bf16.attach(opt)
    m_bf16[0].weight.data.add_(1.0)
    dist_before = float((m_bf16[0].weight.float() - w0_orig.float()).norm().item())
    zero_norm_before = float(m_bf16[0].weight.float().norm().item())
    for step_i in range(1, 17):
        m_bf16[0].weight.grad = torch.zeros_like(m_bf16[0].weight)
        opt.step()
        if step_i < 16:
            # Must NOT pull before step 16.
            d_mid = float((m_bf16[0].weight.float() - w0_orig.float()).norm().item())
            assert d_mid == pytest.approx(dist_before, abs=1e-5)
    dist_after = float((m_bf16[0].weight.float() - w0_orig.float()).norm().item())
    assert torch.isfinite(m_bf16[0].weight).all()
    assert dist_after < dist_before * 0.7
    # Moving toward w0 (centered near 0) vs shifted +1.0: verify exact proximal target!
    expected = w0_orig.float() + 1.0 * (1.0 - min(1.0, 0.05 * 0.5 * 16.0))
    err_prox = float((m_bf16[0].weight.float() - expected).norm().item())
    err_zero = float((m_bf16[0].weight.float() - 0.6 * (w0_orig.float() + 1.0)).norm().item())
    assert err_prox < err_zero
    assert zero_norm_before > 0.0
    a_bf16.detach()

    # Verify NF4 pull runs cleanly with 0 nonfinite.
    m_nf4 = nn.Sequential(nn.Linear(128, 64, bias=False))
    m_nf4[0].weight.data.copy_(w0_orig + 0.5)
    opt_n = torch.optim.SGD(m_nf4.parameters(), lr=0.05)
    a_nf4.detach()
    a_nf4_m = HostAnchorW0(m_nf4, storage_dtype="nf4_block128", anchor_decay=0.5, pull_every=1)
    m_nf4[0].weight.data.add_(1.0)
    res_n = a_nf4_m.apply_pull(opt_n, force=True)
    assert res_n["pulled"] is True and res_n["nonfinite_skipped"] == 0

    # Verify WiSE-FT linear + SLERP + collinear fallback.
    w_a = torch.randn((32, 32), dtype=torch.float32)
    w_b = w_a.clone()
    w_b[0] = torch.roll(w_a[0], shifts=1)  # genuinely non-collinear row (RT1-09)
    w_b[1] = w_a[1] * 1.0001  # collinear fallback row (cos ~ 1.0)
    m_lin = nn.Linear(32, 32, bias=False)
    m_lin.weight.data.copy_(w_b)
    wise_ft_blend(m_lin, {"weight": w_a}, alpha=0.5, mode="linear")
    assert torch.allclose(m_lin.weight, 0.5 * (w_a + w_b), atol=1e-6)

    m_sl = nn.Linear(32, 32, bias=False)
    m_sl.weight.data.copy_(w_b)
    sl_rep = wise_ft_blend(m_sl, {"weight": w_a}, alpha=0.5, mode="slerp")
    assert sl_rep["n_slerp_rows"] >= 1
    assert sl_rep["n_linear_fallback_rows"] >= 1
    assert torch.isfinite(m_sl.weight).all()
    assert torch.allclose(m_sl.weight[1], 0.5 * (w_a[1] + w_b[1]), atol=1e-6)
