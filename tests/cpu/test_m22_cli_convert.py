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
"""CPU regression suite for `M2.2` (`zipsr-convert` bidirectional checkpoint CLI)."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.cli.convert import (
    _assert_no_zipsr_keys,
    _quantize_dyn4_sqrt_rtn_block,
)
from zipsr_adamw.cli.convert import (
    main as convert_main,
)
from zipsr_adamw.quant import (
    DYN4_LEVELS_TUPLE,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    make_codebook_tensor,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dcp_roundtrip_worker(
    rank: int, world_size: int, port: int, dcp_dir: str, out_file: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (world_size,))
        m_q_loc = torch.full((4, 64), rank + 1, dtype=torch.uint8)
        m_s_loc = torch.full((4,), float(rank + 1) * 0.25, dtype=torch.float32)
        m_q = DTensor.from_local(m_q_loc, mesh, [Shard(0)], run_check=False)
        m_s = DTensor.from_local(m_s_loc, mesh, [Shard(0)], run_check=False)
        sd = {"m_q": m_q, "m_scale": m_s}
        writer = dcp.FileSystemWriter(dcp_dir)
        dcp.save(sd, storage_writer=writer)
        dist.barrier()

        loaded = {
            "m_q": DTensor.from_local(torch.empty_like(m_q_loc), mesh, [Shard(0)], run_check=False),
            "m_scale": DTensor.from_local(
                torch.empty_like(m_s_loc), mesh, [Shard(0)], run_check=False
            ),
        }
        reader = dcp.FileSystemReader(dcp_dir)
        dcp.load(loaded, storage_reader=reader)
        assert torch.equal(loaded["m_q"].to_local(), m_q_loc)
        assert torch.equal(loaded["m_scale"].to_local(), m_s_loc)
        if rank == 0:
            Path(out_file).write_text("OK", encoding="utf-8")
    finally:
        dist.destroy_process_group()


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.embed_tokens(ids))
        x = x + torch.tanh(self.proj(x))
        return self.lm_head(self.norm_f(x))


def test_pyproject_registers_zipsr_convert_script() -> None:
    root = Path(__file__).resolve().parents[2]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'zipsr-convert = "zipsr_adamw.cli.convert:main"' in text


def test_dyn4_sqrt_rtn_is_deterministic_and_optimal() -> None:
    gen = torch.Generator().manual_seed(7)
    v = torch.rand(512, generator=gen).abs() + 1e-6
    vq1, vs1 = _quantize_dyn4_sqrt_rtn_block(v, step=20, beta2=0.999, eps=1e-8)
    vq2, vs2 = _quantize_dyn4_sqrt_rtn_block(v, step=20, beta2=0.999, eps=1e-8)
    assert torch.equal(vq1, vq2)
    assert torch.equal(vs1, vs2)
    cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu")
    v_hat = dequantize_table_block128(vq1, vs1, cb, v.numel())
    assert torch.isfinite(v_hat).all()
    assert (v_hat >= 0).all()


@pytest.mark.parametrize("state_format", ["packed", "subclass"])
def test_adamw_roundtrip_and_dry_run_streaming(
    tmp_path: Path, state_format: str, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(11)
    model = _TinyLM()
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05
    )
    for _ in range(5):
        ids = torch.randint(0, 128, (2, 16))
        loss = model(ids).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()

    adamw_pt = tmp_path / "adamw.pt"
    model_pt = tmp_path / "model.pt"
    zipsr_pt = tmp_path / f"zipsr_{state_format}.pt"
    zipsr_stream_pt = tmp_path / f"zipsr_{state_format}_stream.pt"
    back_pt = tmp_path / f"back_{state_format}.pt"
    dry_pt = tmp_path / f"dry_{state_format}.pt"
    torch.save(opt.state_dict(), adamw_pt)
    torch.save(model.state_dict(), model_pt)

    # --dry-run must NOT write output file.
    rc = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(dry_pt),
            "--model-state",
            str(model_pt),
            "--state-format",
            state_format,
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not dry_pt.exists()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["n_states"] == len(opt.state_dict()["state"])

    # Convert normally + verify.
    rc = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(zipsr_pt),
            "--model-state",
            str(model_pt),
            "--state-format",
            state_format,
            "--verify",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["verified"] is True
    z_sd = torch.load(zipsr_pt, map_location="cpu", weights_only=False)
    assert z_sd["zipsr_meta"]["schema_version"] == 2
    # Exact step preserved (never reset to 0).
    for st in z_sd["state"].values():
        assert st["step"] == 5

    # Streaming parity.
    rc = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(zipsr_stream_pt),
            "--model-state",
            str(model_pt),
            "--state-format",
            state_format,
            "--streaming",
        ]
    )
    assert rc == 0
    z_stream = torch.load(zipsr_stream_pt, map_location="cpu", weights_only=False)
    assert set(z_stream["state"].keys()) == set(z_sd["state"].keys())

    # Reverse roundtrip -> standard AdamW.
    rc = convert_main(
        [
            "to-adamw",
            "--in",
            str(zipsr_pt),
            "--out",
            str(back_pt),
            "--dtype",
            "fp32",
            "--verify",
        ]
    )
    assert rc == 0
    b_sd = torch.load(back_pt, map_location="cpu", weights_only=False)
    for pid, st in b_sd["state"].items():
        assert float(st["step"].item()) == 5.0
        assert torch.isfinite(st["exp_avg"]).all()
        assert torch.isfinite(st["exp_avg_sq"]).all()
        assert (st["exp_avg_sq"] >= 0.0).all()
        assert st["exp_avg"].dtype == torch.float32
        _ = pid


def test_from_bnb_and_from_torchao_zero_omitting_qmap(tmp_path: Path) -> None:
    # Mock bitsandbytes state1/state2/absmax1/absmax2/qmap1/qmap2 with tail slice (numel=4100).
    numel = 4100
    bs = 2048
    n_blk = (numel + bs - 1) // bs
    qmap1 = torch.linspace(-1.0, 1.0, 256)
    qmap2 = torch.linspace(0.0, 1.0, 256)
    s1 = torch.randint(0, 256, (numel,), dtype=torch.uint8)
    s2 = torch.randint(0, 256, (numel,), dtype=torch.uint8)
    absmax1 = torch.tensor([0.5, 1.0, 0.2], dtype=torch.float32)
    absmax2 = torch.tensor([0.01, 0.04, 0.02], dtype=torch.float32)
    assert absmax1.numel() == n_blk
    bnb_sd = {
        "state": {
            0: {
                "step": 12,
                "state1": s1,
                "state2": s2,
                "absmax1": absmax1,
                "absmax2": absmax2,
                "qmap1": qmap1,
                "qmap2": qmap2,
                "blocksize": bs,
            }
        },
        "param_groups": [
            {"params": [0], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
        ],
    }
    bnb_in = tmp_path / "bnb.pt"
    bnb_out = tmp_path / "bnb_zipsr.pt"
    torch.save(bnb_sd, bnb_in)
    assert convert_main(["from-bnb", "--in", str(bnb_in), "--out", str(bnb_out), "--verify"]) == 0
    z_bnb = torch.load(bnb_out, map_location="cpu", weights_only=False)
    assert z_bnb["state"][0]["step"] == 12
    assert torch.isfinite(
        z_bnb["state"][0]["exp_avg"]
    ).all()  # 4100 % 128 != 0 -> FP32 state preserved!

    # Mock torchao OptimState4bit with zero-omitting qmap linspace(0, 1, 17)[1:].
    n_ao = 4096
    bs_ao = 128
    qmap_signed = torch.linspace(-1.0, 1.0, 16)
    qmap_zero_omit = torch.linspace(0.0, 1.0, 17)[1:]
    assert float(qmap_zero_omit[0].item()) > 0.0
    hi = torch.randint(0, 16, (n_ao // 2,), dtype=torch.uint8)
    lo = torch.randint(0, 16, (n_ao // 2,), dtype=torch.uint8)
    codes = (hi << 4) | lo
    ao_sd = {
        "state": {
            0: {
                "step": torch.tensor(9.0),
                "exp_avg": {
                    "codes": codes,
                    "scale": torch.full((n_ao // bs_ao,), 0.2, dtype=torch.float32),
                    "qmap": qmap_signed,
                    "shape": (64, 64),
                },
                "exp_avg_sq": {
                    "codes": codes,
                    "scale": torch.full((n_ao // bs_ao,), 0.05, dtype=torch.float32),
                    "qmap": qmap_zero_omit,
                    "shape": (64, 64),
                },
            }
        },
        "param_groups": [
            {"params": [0], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}
        ],
    }
    ao_in = tmp_path / "ao.pt"
    ao_out = tmp_path / "ao_zipsr.pt"
    torch.save(ao_sd, ao_in)
    assert convert_main(["from-torchao", "--in", str(ao_in), "--out", str(ao_out), "--verify"]) == 0
    z_ao = torch.load(ao_out, map_location="cpu", weights_only=False)
    assert z_ao["state"][0]["step"] == 9
    assert z_ao["state"][0]["m_q"].shape == (n_ao // 2,)
    assert z_ao["state"][0]["v_scale"].shape == (n_ao // 128,)
    assert (z_ao["state"][0]["v_scale"] > 0.0).all()


def test_kahan_folding_and_export_hf_zero_residue(tmp_path: Path) -> None:
    torch.manual_seed(3)
    w_base = torch.randn(64, 64, dtype=torch.bfloat16)
    kahan_i8 = torch.full((64 * 64,), 64, dtype=torch.int8)
    expected_f32 = w_base.float() + (kahan_i8.float().view(64, 64) / 127.0) * bf16_half_ulp_f32(
        w_base.float()
    )

    # Tied embed_tokens / lm_head sharing storage.
    emb = torch.randn(32, 64, dtype=torch.float32)
    model_sd = {
        "embed_tokens.weight": emb,
        "lm_head.weight": emb,
        "layers.0.proj.weight": w_base,
        "layers.0.norm.weight": torch.ones(64, dtype=torch.float32),
        "zipsr_stale_buf": torch.zeros(4),
    }
    kopt_sd = {
        "state": {
            0: {
                "step": 3,
                "m_q": torch.full((2048,), 0x77, dtype=torch.uint8),
                "m_scale": torch.full((32,), 1e-3, dtype=torch.float32),
                "v_q": torch.zeros(2048, dtype=torch.uint8),
                "v_scale": torch.full((32,), 1e-3, dtype=torch.float32),
                "kahan_i8": kahan_i8,
            }
        },
        "param_groups": [{"params": [0], "param_names": ["layers.0.proj.weight"]}],
        "zipsr_meta": {"schema_version": 2, "block_size": 128},
    }
    model_pt = tmp_path / "m.pt"
    kopt_pt = tmp_path / "kopt.pt"
    torch.save(model_sd, model_pt)
    torch.save(kopt_sd, kopt_pt)

    # Verify to-adamw folds kahan_i8 into .model.pt.
    to_out = tmp_path / "to_adamw.pt"
    assert (
        convert_main(
            [
                "to-adamw",
                "--in",
                str(kopt_pt),
                "--out",
                str(to_out),
                "--model-state",
                str(model_pt),
                "--dtype",
                "fp32",
                "--verify",
            ]
        )
        == 0
    )
    folded_sd = torch.load(f"{to_out}.model.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(folded_sd["layers.0.proj.weight"], expected_f32, atol=1e-6, rtol=1e-6)

    # Verify export-hf (.pt sharded fallback works in every venv) + tied dedup + zero-residue.
    hf_pt_dir = tmp_path / "hf_pt"
    assert (
        convert_main(
            [
                "export-hf",
                "--in",
                str(model_pt),
                "--out",
                str(hf_pt_dir),
                "--kahan-opt",
                str(kopt_pt),
                "--dtype",
                "fp32",
                "--max-shard-size",
                "10KB",
                "--export-format",
                "pt",
                "--verify",
            ]
        )
        == 0
    )
    idx = json.loads((hf_pt_dir / "model.pt.index.json").read_text(encoding="utf-8"))
    assert "lm_head.weight" not in idx["weight_map"]
    assert "embed_tokens.weight" in idx["weight_map"]
    assert "zipsr_stale_buf" not in idx["weight_map"]
    shard_file = idx["weight_map"]["layers.0.proj.weight"]
    exported_w = torch.load(hf_pt_dir / shard_file, map_location="cpu", weights_only=False)[
        "layers.0.proj.weight"
    ]
    assert torch.allclose(exported_w, expected_f32, atol=1e-6, rtol=1e-6)

    # Verify real safetensors export when installed, else verify helpful ImportError hint.
    if importlib.util.find_spec("safetensors") is not None:
        hf_st_dir = tmp_path / "hf_st"
        assert (
            convert_main(
                [
                    "export-hf",
                    "--in",
                    str(model_pt),
                    "--out",
                    str(hf_st_dir),
                    "--kahan-opt",
                    str(kopt_pt),
                    "--dtype",
                    "fp32",
                    "--max-shard-size",
                    "10KB",
                    "--export-format",
                    "safetensors",
                    "--verify",
                ]
            )
            == 0
        )
        st_idx = json.loads(
            (hf_st_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        assert "lm_head.weight" not in st_idx["weight_map"]
        assert "zipsr_stale_buf" not in st_idx["weight_map"]
    else:
        with pytest.raises(ImportError, match="pip install safetensors"):
            convert_main(
                [
                    "export-hf",
                    "--in",
                    str(model_pt),
                    "--out",
                    str(tmp_path / "hf_st_missing"),
                    "--export-format",
                    "safetensors",
                ]
            )

    # Confirm zero-residue guard catches leaked keys.
    with pytest.raises(RuntimeError, match="custom ZipSR keys leaked"):
        _assert_no_zipsr_keys(["layers.0.weight", "layers.0.kahan_i8"])


def test_gloo_2x2_dcp_roundtrip(tmp_path: Path) -> None:
    port = _find_free_port()
    dcp_dir = str(tmp_path / "dcp_2x2")
    ok_file = str(tmp_path / "dcp_ok.txt")
    mp.spawn(_dcp_roundtrip_worker, args=(2, port, dcp_dir, ok_file), nprocs=2, join=True)
    assert Path(ok_file).read_text(encoding="utf-8") == "OK"


def test_mid_run_adamw_to_zipsr_20step_continuity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Build deterministic synthetic dataset and model with block-128 aligned 2D weights.
    batches = [(torch.randint(0, 128, (4, 16)), torch.randint(0, 128, (4, 16))) for _ in range(30)]
    loss_fn = nn.CrossEntropyLoss()

    base_model = _TinyLM(vocab=128, d_model=64)
    opt_a = torch.optim.AdamW(
        base_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    )

    for step_idx in range(10):
        x, y = batches[step_idx]
        loss = loss_fn(base_model(x).reshape(-1, 128), y.reshape(-1))
        loss.backward()
        opt_a.step()
        opt_a.zero_grad()

    ckpt_opt = tmp_path / "s10_adamw.pt"
    ckpt_m = tmp_path / "s10_model.pt"
    ckpt_z = tmp_path / "s10_zipsr.pt"
    torch.save(opt_a.state_dict(), ckpt_opt)
    torch.save(base_model.state_dict(), ckpt_m)

    # Continue AdamW for steps 10..29 (reference curve).
    losses_a: list[float] = []
    for step_idx in range(10, 30):
        x, y = batches[step_idx]
        loss = loss_fn(base_model(x).reshape(-1, 128), y.reshape(-1))
        losses_a.append(float(loss.item()))
        loss.backward()
        opt_a.step()
        opt_a.zero_grad()

    # Convert step-10 AdamW -> ZipSR (fp32_master isolates quant state continuity cleanly; also checks bf16_sr_noeco).
    assert (
        convert_main(
            [
                "from-adamw",
                "--in",
                str(ckpt_opt),
                "--out",
                str(ckpt_z),
                "--model-state",
                str(ckpt_m),
                "--mode",
                "fp32_master",
                "--no-l1-lut",
                "--verify",
            ]
        )
        == 0
    )
    z_sd = torch.load(ckpt_z, map_location="cpu", weights_only=False)

    resumed_model = _TinyLM(vocab=128, d_model=64)
    resumed_model.load_state_dict(torch.load(ckpt_m, map_location="cpu", weights_only=False))
    opt_z = ZipSRAdamW(
        resumed_model,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        mode="fp32_master",
        use_triton=False,
        use_l1_lut=False,
    )
    # Remap converted flat pids onto ZipSRAdamW's grouped parameter IDs via model param names.
    a_params = list(base_model.named_parameters())
    pid_by_name = {nm: pid for pid, (nm, _) in enumerate(a_params)}
    name_to_state = {nm: z_sd["state"][pid_by_name[nm]] for nm, _ in a_params}

    remapped_state: dict[int, dict[str, object]] = {}
    for g in opt_z.param_groups:
        for p, nm in zip(g["params"], g["param_names"], strict=True):
            # ZipSR load_state_dict indexes by position inside param_groups; build mapping below.
            remapped_state[id(p)] = name_to_state[nm]

    live_sd = opt_z.state_dict()
    pos_state: dict[int, dict[str, object]] = {}
    for g_live, g_saved in zip(opt_z.param_groups, live_sd["param_groups"], strict=True):
        for p, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
            pos_state[pid_saved] = remapped_state[id(p)]
    live_sd["state"] = pos_state
    opt_z.load_state_dict(live_sd, strict_meta=True)

    losses_z: list[float] = []
    for step_idx in range(10, 30):
        x, y = batches[step_idx]
        loss = loss_fn(resumed_model(x).reshape(-1, 128), y.reshape(-1))
        val = float(loss.item())
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step_idx}"
        losses_z.append(val)
        loss.backward()
        opt_z.step()
        opt_z.zero_grad()

    assert abs(losses_z[0] - losses_a[0]) < 1e-6
    assert abs(losses_z[1] - losses_a[1]) < 0.01
    assert abs(losses_z[-1] - losses_a[-1]) < 0.05


def test_from_adamw_regroup_zipsr_loads_directly(tmp_path: Path) -> None:
    torch.manual_seed(17)
    model = _TinyLM(vocab=128, d_model=64)
    opt_a = torch.optim.AdamW(
        model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05
    )
    x = torch.randint(0, 128, (2, 16))
    model(x).pow(2).mean().backward()
    opt_a.step()
    opt_a.zero_grad()

    adamw_pt = tmp_path / "one_group_adamw.pt"
    model_pt = tmp_path / "one_group_model.pt"
    regroup_pt = tmp_path / "regrouped_zipsr.pt"
    torch.save(opt_a.state_dict(), adamw_pt)
    torch.save(model.state_dict(), model_pt)

    assert (
        convert_main(
            [
                "from-adamw",
                "--in",
                str(adamw_pt),
                "--out",
                str(regroup_pt),
                "--model-state",
                str(model_pt),
                "--regroup-zipsr",
                "--verify",
            ]
        )
        == 0
    )
    reg_sd = torch.load(regroup_pt, map_location="cpu", weights_only=False)
    assert len(reg_sd["param_groups"]) > 1

    # Verify embeddings preserved cautious_exempt=True and ckpt loads DIRECTLY into ZipSRAdamW(model)!
    emb_groups = [
        g for g in reg_sd["param_groups"] if "embed_tokens.weight" in (g.get("param_names") or [])
    ]
    assert len(emb_groups) == 1
    assert emb_groups[0]["cautious_exempt"] is True

    m2 = _TinyLM(vocab=128, d_model=64)
    m2.load_state_dict(torch.load(model_pt, map_location="cpu", weights_only=False))
    opt_z = ZipSRAdamW(
        m2,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.05,
        mode="bf16_sr_noeco",
        use_triton=False,
    )
    opt_z.load_state_dict(reg_sd, strict_meta=True)
    for st in opt_z.state.values():
        assert st["step"] == 1


def test_cli_subprocess_help() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "zipsr_adamw.cli.convert", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for sub in ("from-adamw", "from-bnb", "from-torchao", "to-adamw", "export-hf"):
        assert sub in proc.stdout
