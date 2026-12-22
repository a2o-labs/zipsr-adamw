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
"""Regression suite covering all 3-Red-Team P0 and core P1/P2 fixes for `v0.2.4`."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.anchor import HostAnchorW0, wise_ft_blend
from zipsr_adamw.cli.convert import _dequantize_zipsr_state_entry, _load_obj
from zipsr_adamw.delta.apply import (
    _load_pt_safe,
    apply_delta,
    export_delta,
    load_state_dict_source,
)
from zipsr_adamw.delta.formats import (
    ZDELTA_MAGIC,
    encode_bitdelta,
    format_lora_keys,
    pack_ulp_diff_bytes,
    unpack_ulp_diff_bytes,
)
from zipsr_adamw.delta.svd import randomized_svd_lowrank
from zipsr_adamw.distributed.layer_pager import LayerPagedZipSR
from zipsr_adamw.ema import edm2_std_to_exp
from zipsr_adamw.fast_full_ft import activation_offload_context, enable_fast_full_ft
from zipsr_adamw.grouping import split_zipsr_param_groups


class _UntrustedEvilPickle:
    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (eval, ("1+1",))


class _TinyVLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = nn.Linear(128, 128, bias=False)  # type: ignore[attr-defined]
        self.model.embed_tokens = nn.Embedding(32, 128)  # type: ignore[attr-defined]
        self.lm_head = nn.Linear(128, 32, bias=False)
        self.layers = nn.ModuleList([nn.Linear(128, 128, bias=False)])


def test_p0_1_weights_only_refuses_untrusted_pickle(tmp_path: Path) -> None:
    evil_pt = tmp_path / "evil.pt"
    torch.save(_UntrustedEvilPickle(), str(evil_pt))
    with pytest.raises(RuntimeError, match="weights_only=True"):
        _load_pt_safe(evil_pt)
    with pytest.raises(RuntimeError, match="weights_only=True"):
        _load_obj(evil_pt, fmt="pt")
    with pytest.warns(UserWarning, match="weights_only=False"):
        assert _load_pt_safe(evil_pt, allow_unsafe_pickle=True) == 2


def test_p0_2_zdelta_hardening_bomb_header_offset_empty_and_verify_default(tmp_path: Path) -> None:
    base = {"w": torch.randn(16, 16, dtype=torch.bfloat16)}
    ft = {"w": base["w"] + 0.05}
    blob, _ = pack_ulp_diff_bytes(base, ft, compression="zlib")
    pos = len(ZDELTA_MAGIC)
    (hdr_len,) = struct.unpack("<Q", blob[pos : pos + 8])
    hdr = json.loads(blob[pos + 8 : pos + 8 + hdr_len].decode("utf-8"))
    payload = blob[pos + 8 + hdr_len :]

    def _rebuild(h: dict[str, Any], p: bytes) -> bytes:
        hb = json.dumps(h, sort_keys=True).encode("utf-8")
        return ZDELTA_MAGIC + struct.pack("<Q", len(hb)) + hb + p

    # Trailing garbage rejected (zlib and raw).
    h_trail = dict(hdr, compressed_bytes=len(payload) + 4)
    with pytest.raises(ValueError, match="Trailing|unconsumed"):
        unpack_ulp_diff_bytes(base, _rebuild(h_trail, payload + b"JUNK"))

    raw_blob, _ = pack_ulp_diff_bytes(base, ft, compression="raw")
    p_raw = raw_blob[pos + 8 + struct.unpack("<Q", raw_blob[pos : pos + 8])[0] :]
    (hl_raw,) = struct.unpack("<Q", raw_blob[pos : pos + 8])
    h_raw = json.loads(raw_blob[pos + 8 : pos + 8 + hl_raw].decode("utf-8"))
    h_raw_bad = dict(h_raw, compressed_bytes=len(p_raw) + 2)
    with pytest.raises(ValueError, match="raw payload size mismatch"):
        unpack_ulp_diff_bytes(base, _rebuild(h_raw_bad, p_raw + b"XY"))

    # Forged header format/version rejected.
    with pytest.raises(ValueError, match="format"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, format="evil"), payload))
    with pytest.raises(ValueError, match="version"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, version=99), payload))

    # Negative offset & length=0 on non-empty tensor rejected.
    bad_ent_neg = dict(hdr["entries"][0], offset=-4)
    with pytest.raises(ValueError, match="Non-contiguous|negative"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, entries=[bad_ent_neg]), payload))
    bad_ent_len0 = dict(hdr["entries"][0], length=0)
    with pytest.raises(ValueError, match="Invalid plane length"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, entries=[bad_ent_len0]), payload))

    # Decompression bomb rejected (zlib expands past declared uncompressed_plane_bytes).
    bomb = zlib.compress(b"\x00" * (hdr["uncompressed_plane_bytes"] + 4096))
    h_bomb = dict(hdr, compressed_bytes=len(bomb))
    with pytest.raises(ValueError, match="bomb|exceeds|Truncated"):
        unpack_ulp_diff_bytes(base, _rebuild(h_bomb, bomb))

    # verify=True is default on apply_delta: tampered sha256 fails.
    bad_ent_sha = dict(hdr["entries"][0], sha256="0" * 64)
    bad_path = tmp_path / "tampered.zdelta"
    bad_path.write_bytes(_rebuild(dict(hdr, entries=[bad_ent_sha]), payload))
    with pytest.raises(RuntimeError, match="SHA-256"):
        apply_delta(base, bad_path)


def test_p0_3_weight_map_path_traversal_and_symlink_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "sharded"
    ckpt.mkdir()
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"nope")

    # Traversal with ..
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../secret.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_state_dict_source(ckpt)

    # Absolute path
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": str(outside)}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_state_dict_source(ckpt)

    # Non-.safetensors suffix
    (ckpt / "evil.pt").write_bytes(b"nope")
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "evil.pt"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Non-.safetensors"):
        load_state_dict_source(ckpt)

    # Symlinked shard
    link = ckpt / "link.safetensors"
    link.symlink_to(outside)
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "link.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="symlink"):
        load_state_dict_source(ckpt)


def test_p0_4_and_rt2_06_dead_combos_fail_closed_and_detach_cleans_controller() -> None:
    m = _TinyVLM()
    # Wave 2 R2+R3: step_in_backward + anchor now composes cleanly via ZipSRPlugin.
    sib_bundle = enable_fast_full_ft(m, use_liger=False, step_in_backward=True, anchor_decay=0.01)
    assert sib_bundle.controller is not None
    assert sib_bundle.anchor is not None
    sib_bundle.detach()
    assert sib_bundle.anchor.host_bytes() == 0
    with pytest.raises(ValueError, match="consumer_vram_gb"):
        enable_fast_full_ft(
            m, use_liger=False, consumer_vram_gb=16.0, check_host_ram=False, step_in_backward=True
        )

    # RT2-06: detach calls controller.remove_hooks() and release_transient_grads(clear_native_grads=True).
    bundle = enable_fast_full_ft(m, use_liger=False, anchor_decay=0.01, use_ema=True)
    calls: list[str] = []

    class _FakeCtl:
        def remove_hooks(self) -> None:
            calls.append("remove_hooks")

        def release_transient_grads(self, *, clear_native_grads: bool = False) -> None:
            calls.append(f"release:{clear_native_grads}")

    bundle.controller = _FakeCtl()
    bundle.detach()
    assert calls == ["remove_hooks", "release:True"]
    # RT1-18: anchor.close() released buffers.
    assert bundle.anchor.host_bytes() == 0


def test_p0_5_rt1_05_rt1_09_rt1_18_anchor_nan_seed_slerp_and_state() -> None:
    model = nn.Sequential(nn.Linear(128, 128, bias=False), nn.Linear(128, 128, bias=False))
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    opt.param_groups[0]["lr"] = float("nan")
    anc = HostAnchorW0(model, anchor_decay=0.1, pull_every=1, storage_dtype="bf16", sr_seed=7)
    before = [p.detach().clone() for p in model.parameters()]
    res = anc.apply_pull(opt, force=True)
    assert res["pulled"] is True
    for p0, p1 in zip(before, model.parameters(), strict=True):
        assert torch.equal(p0, p1), "NaN LR must never wipe weights"

    # Per-param Philox uniqueness via state_dict round-trip.
    sd = anc.state_dict()
    anc2 = HostAnchorW0(model, anchor_decay=0.1, pull_every=1, storage_dtype="bf16", sr_seed=99)
    anc2.load_state_dict(sd)
    assert anc2.sr_seed == 7
    assert anc2.tracked_names() == anc.tracked_names()
    anc2.close()
    assert anc2.host_bytes() == 0

    # Antipodal SLERP guard (RT1-09): cos(theta) = -1.0 must fall back to linear without NaN.
    w0 = {"0.weight": torch.ones(4, 4, dtype=torch.float32)}
    m_anti = nn.Sequential(nn.Linear(4, 4, bias=False))
    m_anti[0].weight.data.fill_(-1.0)
    stats = wise_ft_blend(m_anti, w0, alpha=0.5, mode="slerp")
    assert stats["n_linear_fallback_rows"] == 4
    assert torch.isfinite(m_anti[0].weight).all()
    assert torch.allclose(m_anti[0].weight, torch.zeros(4, 4))


def test_p0_6_pt_delta_roundtrip_all_4_single_file_formats(tmp_path: Path) -> None:
    torch.manual_seed(42)
    base = {"blocks.0.attn.proj.weight": torch.randn(16, 16, dtype=torch.float32)}
    ft = {
        "blocks.0.attn.proj.weight": base["blocks.0.attn.proj.weight"] + 0.1 * torch.randn(16, 16)
    }
    for fmt in ("diffusers-lora", "comfyui-lora", "bitdelta", "lora-sparse"):
        out_p = tmp_path / f"{fmt}.pt"
        export_delta(base, ft, out_p, fmt=fmt, rank=4, dtype="fp32")
        merged = apply_delta(base, out_p, alpha=1.0)
        assert "blocks.0.attn.proj.weight" in merged
        assert torch.isfinite(merged["blocks.0.attn.proj.weight"]).all()


def test_p0_7_activation_offload_skips_sparse_meta_and_expanded_views() -> None:
    with activation_offload_context(enabled=True, min_bytes=0):
        x = torch.randn(1, 32, requires_grad=True)
        y = x.expand(16, 32)  # stride-0 expanded view
        loss = (y * 2.0).sum()
        loss.backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.full_like(x, 32.0))


def test_rt1_08_svd_extreme_scales_and_nonfinite_guard() -> None:
    for scale in (1e-23, 1e20):
        x = torch.eye(16, dtype=torch.float32) * scale
        a, b, st = randomized_svd_lowrank(x, rank=4, energy_threshold=0.99, out_dtype=torch.float32)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert 0.0 < st["energy_captured"] <= 1.0 + 1e-6
    x_nan = torch.eye(8, dtype=torch.float32)
    x_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        randomized_svd_lowrank(x_nan, rank=2)


def test_rt1_04_rt2_18_rt2_19_lr_rules_peft_exclude_and_lora_prefixes(tmp_path: Path) -> None:
    m = _TinyVLM()
    q_grps, f_grps, _e, _n = split_zipsr_param_groups(
        m,
        lr=1e-3,
        lr_rules={"vision_tower": {"lr_scale": 0.1}},
        promote_dtypes=False,
    )
    vt_lrs = [
        g["lr"]
        for g in q_grps + f_grps
        if any("vision_tower" in nm for nm in g.get("param_names", ()))
    ]
    assert vt_lrs and all(abs(lr - 1e-4) < 1e-12 for lr in vt_lrs)

    # RT2-19: no double prefixing for diffusers-lora / comfyui-lora.
    ka_d, _, _ = format_lora_keys("diffusion_model.blocks.0.attn.weight", "diffusers-lora")
    assert ka_d == "transformer.blocks.0.attn.lora_A.weight"
    ka_c, _, _ = format_lora_keys(
        "transformer.blocks.0.attn.weight", "comfyui-lora", arch_prefix="wan"
    )
    assert ka_c == "diffusion_model.blocks.0.attn.lora_down.weight"

    # RT2-18: peft-lora excludes embed_tokens and lm_head by default.
    base = {
        "model.embed_tokens.weight": torch.randn(16, 16),
        "model.layers.0.q_proj.weight": torch.randn(16, 16),
        "lm_head.weight": torch.randn(16, 16),
    }
    ft = {k: v + 0.05 for k, v in base.items()}
    peft_dir = tmp_path / "peft_out"
    export_delta(base, ft, peft_dir, fmt="peft-lora", rank=8)
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["target_modules"] == ["q_proj"]


def test_rt1_15_rt1_19_rt2_11_rt2_23_misc_guards(tmp_path: Path) -> None:
    # RT1-15: bitdelta empty + NaN guard.
    enc_e = encode_bitdelta(torch.empty((0, 4)))
    assert enc_e["packed"].numel() == 0
    with pytest.raises(ValueError, match="non-finite"):
        encode_bitdelta(torch.tensor([[float("nan"), 1.0]]))

    # RT1-19: edm2_std_to_exp overflow guard.
    with pytest.raises(ValueError, match="too small|overflow"):
        edm2_std_to_exp(1e-200)

    # RT2-11: missing kB unit fails closed under check_host_ram=True.
    bad_mem = tmp_path / "meminfo_bad"
    bad_mem.write_text("MemAvailable: 999999999\n", encoding="utf-8")
    with pytest.raises(MemoryError, match="Unable to parse"):
        LayerPagedZipSR.for_consumer_gpu(
            _TinyVLM(), vram_gb=16.0, check_host_ram=True, meminfo_path=str(bad_mem)
        )


def test_rt3_08_and_rt3_10_convert_cli_zero_torch_and_row_v_int8_m() -> None:
    repo_src = Path(__file__).resolve().parents[2] / "src"
    for mod in ("zipsr_adamw.cli.convert", "zipsr_adamw.cli.export_delta", "zipsr_adamw.cli.calc"):
        code = (
            "import sys;"
            f"sys.path[:0] = [{str(repo_src)!r}];"
            "sys.modules['torch'] = None;"
            f"import {mod} as m;"
            "rc = m.main(['--help']) if hasattr(m, 'main') else 0;"
            "print('HELP_OK', rc)"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{mod} --help failed without torch: {proc.stderr}"

    # RT3-10: row_v_int8_m entry dequantization.
    st = {
        "step": 3,
        "v_row": torch.tensor([0.25, 0.5], dtype=torch.float32),
        "m_q_i8": torch.full((2, 128), 127, dtype=torch.int8),
        "m_scale_i8": torch.full((2, 1), 0.1, dtype=torch.float32),
    }
    m_f32, v_f32, step, kh = _dequantize_zipsr_state_entry(st, block_size=128)
    assert step == 3 and kh is None
    assert torch.allclose(m_f32, torch.full((2, 128), 0.1), atol=1e-5)
    assert torch.allclose(v_f32[0], torch.full((128,), 0.25))
    assert torch.allclose(v_f32[1], torch.full((128,), 0.5))
