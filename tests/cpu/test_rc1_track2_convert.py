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
"""CPU regression tests for `v0.2.0` Track 2 blockers (`RT20-06`..`RT20-09`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

from zipsr_adamw import HostPolyakEMA, ZipSRAdamW
from zipsr_adamw.cli.convert import main as convert_main


class _TiedBufferLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.linspace(0.1, 1.0, 16))
        self.embed_tokens = nn.Embedding(32, 32)
        self.lin = nn.Linear(32, 32, bias=False)
        self.lm_head = nn.Linear(32, 32, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # tied weight!

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.lin(self.embed_tokens(idx)))


def test_rt20_06_08_roundtrip_adamw_step_and_regroup_tied_buffer(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _TiedBufferLM()
    opt_a = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    for _ in range(2):
        loss = model(torch.randint(0, 32, (2, 4))).pow(2).mean()
        loss.backward()
        opt_a.step()
        opt_a.zero_grad(set_to_none=True)

    adamw_pt = tmp_path / "adamw.pt"
    model_pt = tmp_path / "model.pt"
    zipsr_pt = tmp_path / "zipsr.pt"
    back_pt = tmp_path / "back.pt"
    reg_pt = tmp_path / "reg.pt"
    torch.save(opt_a.state_dict(), adamw_pt)
    torch.save(model.state_dict(), model_pt)

    # RT20-06: default packed from-adamw persists param_shape -> to-adamw -> AdamW.step() passes!
    rc1 = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(zipsr_pt),
            "--model-state",
            str(model_pt),
            "--verify",
        ]
    )
    assert rc1 == 0
    z_sd = torch.load(zipsr_pt, weights_only=False)
    # Must NOT stamp first_pid flags onto heterogeneous 1-group checkpoint when --regroup-zipsr is off!
    assert len(z_sd["param_groups"]) == 1
    assert "zipsr_emb" not in z_sd["param_groups"][0]

    rc2 = convert_main(["to-adamw", "--in", str(zipsr_pt), "--out", str(back_pt), "--verify"])
    assert rc2 == 0
    m_back = _TiedBufferLM()
    opt_back = torch.optim.AdamW(m_back.parameters(), lr=1e-3)
    opt_back.load_state_dict(torch.load(back_pt, weights_only=False))
    m_back(torch.randint(0, 32, (2, 4))).pow(2).mean().backward()
    opt_back.step()

    # RT20-08: --regroup-zipsr with buffer + tied lm_head loads directly into ZipSRAdamW!
    rc3 = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(reg_pt),
            "--model-state",
            str(model_pt),
            "--regroup-zipsr",
            "--verify",
        ]
    )
    assert rc3 == 0
    reg_sd = torch.load(reg_pt, weights_only=False)
    assert len(reg_sd["param_groups"]) > 1
    z_opt = ZipSRAdamW(m_back, use_triton=False)
    z_opt.load_state_dict(reg_sd, strict_meta=True)

    # RT20-08: preserve multi-group LRs/WDs and unstepped params.
    m_multi = _TiedBufferLM()
    opt_m = torch.optim.AdamW(
        [
            {"params": [m_multi.embed_tokens.weight], "lr": 1e-4, "weight_decay": 0.0},
            {"params": [m_multi.lin.weight], "lr": 5e-4, "weight_decay": 0.2},
        ]
    )
    m_multi.lin.weight.grad = torch.randn_like(m_multi.lin.weight)
    opt_m.step()  # embed_tokens left unstepped!
    m_pt = tmp_path / "m_multi.pt"
    am_pt = tmp_path / "am_multi.pt"
    rm_pt = tmp_path / "rm_multi.pt"
    torch.save(m_multi.state_dict(), m_pt)
    torch.save(opt_m.state_dict(), am_pt)
    assert (
        convert_main(
            [
                "from-adamw",
                "--in",
                str(am_pt),
                "--out",
                str(rm_pt),
                "--model-state",
                str(m_pt),
                "--regroup-zipsr",
                "--verify",
            ]
        )
        == 0
    )
    rm_sd = torch.load(rm_pt, weights_only=False)
    lrs = sorted(round(float(g["lr"]), 6) for g in rm_sd["param_groups"])
    assert lrs == [0.0001, 0.0005]
    assert sum(len(g["params"]) for g in rm_sd["param_groups"]) == 2


def test_rt20_07_dcp_sidecar_roundtrip_and_dotted_fqn(tmp_path: Path) -> None:
    m = nn.Linear(16, 16, bias=False)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(5):
        m(torch.randn(2, 16)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    am_pt = tmp_path / "am.pt"
    dcp_dir = tmp_path / "z_dcp"
    back_dcp = tmp_path / "back_dcp"
    torch.save(opt.state_dict(), am_pt)

    assert (
        convert_main(
            ["from-adamw", "--in", str(am_pt), "--out", str(dcp_dir), "--format", "dcp", "--verify"]
        )
        == 0
    )
    assert (
        convert_main(
            [
                "to-adamw",
                "--in",
                str(dcp_dir),
                "--out",
                str(back_dcp),
                "--format",
                "dcp",
                "--verify",
            ]
        )
        == 0
    )
    from zipsr_adamw.cli.convert import _load_obj

    loaded = _load_obj(back_dcp, fmt="dcp")
    assert len(loaded["param_groups"]) == 1
    assert int(loaded["state"][0]["step"].item()) == 5

    # Real dotted-FQN DCP directory must NOT crash KeyError('exp_avg').
    fqn_dir = tmp_path / "fqn_dcp"
    fqn_dir.mkdir()
    dcp.save(
        {
            "state.layers.0.proj.weight.step": torch.tensor(3.0),
            "state.layers.0.proj.weight.exp_avg": torch.randn(16, 16),
            "state.layers.0.proj.weight.exp_avg_sq": torch.rand(16, 16),
        },
        storage_writer=dcp.FileSystemWriter(str(fqn_dir)),
        no_dist=True,
    )
    out_fqn = tmp_path / "fqn_out.pt"
    assert (
        convert_main(["from-adamw", "--in", str(fqn_dir), "--out", str(out_fqn), "--verify"]) == 0
    )
    fqn_sd = torch.load(out_fqn, weights_only=False)
    assert "layers.0.proj.weight" in fqn_sd["state"]


def test_rt20_09_bnb_torchao_tail_moe_kahan_ema_tied_and_nonfinite(tmp_path: Path) -> None:
    from zipsr_adamw.cli.convert import _dequantize_bnb_state_pair, _dequantize_torchao_tensor

    # bnb missing blocksize tail block (numel=4100, blocksize=2048, n_blk=3).
    qmap1 = torch.ones(256, dtype=torch.float32)
    qmap2 = torch.ones(256, dtype=torch.float32)
    s1 = torch.zeros(4100, dtype=torch.uint8)
    s2 = torch.zeros(4100, dtype=torch.uint8)
    absmax1 = torch.tensor([1.0, 100.0, 50.0], dtype=torch.float32)
    absmax2 = torch.tensor([1.0, 100.0, 50.0], dtype=torch.float32)
    m_bnb, _v_bnb, _st = _dequantize_bnb_state_pair(
        {
            "step": 1,
            "state1": s1,
            "state2": s2,
            "qmap1": qmap1,
            "qmap2": qmap2,
            "absmax1": absmax1,
            "absmax2": absmax2,
        }
    )
    assert float(m_bnb[1500].item()) == 1.0  # block 0, NOT block 1 (100.0)!
    assert float(m_bnb[2048].item()) == 100.0

    # torchao tail block (numel=130, blocksize=128, n_sc=2).
    ao_out = _dequantize_torchao_tensor(
        {
            "codes": torch.zeros(65, dtype=torch.uint8),
            "scale": torch.tensor([2.0, 50.0], dtype=torch.float32),
            "qmap": torch.ones(16, dtype=torch.float32),
            "shape": (130,),
        }
    )
    assert float(ao_out[100].item()) == 2.0
    assert float(ao_out[129].item()) == 50.0

    # MoE3D bf16_int8_kahan produces 2D (num_e, expert_numel) kahan_i8 accepted by ZipSRAdamW.
    class _MoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.randn(4, 32, 16, dtype=torch.bfloat16))

    moe = _MoE()
    opt_am = torch.optim.AdamW(moe.parameters(), lr=1e-3)
    moe.experts.gate_up_proj.grad = torch.randn_like(moe.experts.gate_up_proj)
    opt_am.step()
    am_moe = tmp_path / "am_moe.pt"
    m_moe = tmp_path / "m_moe.pt"
    z_moe = tmp_path / "z_moe.pt"
    torch.save(opt_am.state_dict(), am_moe)
    torch.save(moe.state_dict(), m_moe)
    assert (
        convert_main(
            [
                "from-adamw",
                "--in",
                str(am_moe),
                "--out",
                str(z_moe),
                "--model-state",
                str(m_moe),
                "--mode",
                "bf16_int8_kahan",
                "--expert-chunked-3d",
                "--regroup-zipsr",
                "--verify",
            ]
        )
        == 0
    )
    z_moe_sd = torch.load(z_moe, weights_only=False)
    assert z_moe_sd["state"][0]["kahan_i8"].shape == (4, 512)
    z_opt_moe = ZipSRAdamW(moe, mode="bf16_int8_kahan", expert_chunked_3d=True, use_triton=False)
    z_opt_moe.load_state_dict(z_moe_sd, strict_meta=True)

    # export-hf --ema folds real HostPolyakEMA.state_dict() ("shadows") and errors on 0 matches.
    lm = _TiedBufferLM()
    ema = HostPolyakEMA(lm, decay=0.9, mode="ema", update_every=1)
    with torch.no_grad():
        lm.embed_tokens.weight.fill_(5.0)
    ema.update(step=1)
    with torch.no_grad():
        lm.embed_tokens.weight.fill_(0.0)
    lm_pt = tmp_path / "lm.pt"
    ema_pt = tmp_path / "ema.pt"
    hf_out = tmp_path / "hf_out"
    torch.save(lm.state_dict(), lm_pt)
    torch.save(ema.state_dict(), ema_pt)
    assert (
        convert_main(
            [
                "export-hf",
                "--in",
                str(lm_pt),
                "--out",
                str(hf_out),
                "--ema",
                str(ema_pt),
                "--export-format",
                "pt",
                "--verify",
            ]
        )
        == 0
    )
    exported = torch.load(hf_out / "model.pt", weights_only=False)
    assert "lm_head.weight" not in exported
    assert float(exported["embed_tokens.weight"].float().mean().item()) > 0.4

    bad_ema_pt = tmp_path / "bad_ema.pt"
    torch.save({"shadows": {"nonexistent.weight": torch.zeros(2)}}, bad_ema_pt)
    with pytest.raises(ValueError, match="matched 0 tensors"):
        convert_main(
            [
                "export-hf",
                "--in",
                str(lm_pt),
                "--out",
                str(tmp_path / "hf_bad"),
                "--ema",
                str(bad_ema_pt),
                "--export-format",
                "pt",
            ]
        )

    # export-hf --kahan-opt dedups tied lm_head BEFORE folding so lm_head is absent.
    lm_k = _TiedBufferLM()
    with torch.no_grad():
        lm_k.embed_tokens.weight.data = lm_k.embed_tokens.weight.data.to(torch.bfloat16)
        lm_k.lm_head.weight = lm_k.embed_tokens.weight
        lm_k.lin.weight.data = lm_k.lin.weight.data.to(torch.bfloat16)
    k_opt = ZipSRAdamW(lm_k, mode="bf16_int8_kahan", use_triton=False)
    for _ in range(1):
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            lm_k(torch.randint(0, 32, (2, 4))).pow(2).mean().backward()
        k_opt.step()
    lm_k_pt = tmp_path / "lm_k.pt"
    k_pt = tmp_path / "kopt.pt"
    hf_k = tmp_path / "hf_k"
    torch.save(lm_k.state_dict(), lm_k_pt)
    torch.save(k_opt.state_dict(), k_pt)
    assert (
        convert_main(
            [
                "export-hf",
                "--in",
                str(lm_k_pt),
                "--out",
                str(hf_k),
                "--kahan-opt",
                str(k_pt),
                "--export-format",
                "pt",
                "--verify",
            ]
        )
        == 0
    )
    exp_k = torch.load(hf_k / "model.pt", weights_only=False)
    assert "lm_head.weight" not in exp_k

    # Non-finite +Inf / NaN inputs rejected upfront before clamp.
    for bad_val in (float("inf"), float("nan")):
        bad_pt = tmp_path / "bad_am.pt"
        torch.save(
            {
                "state": {
                    0: {
                        "step": torch.tensor(1.0),
                        "exp_avg": torch.full((128,), bad_val),
                        "exp_avg_sq": torch.ones(128),
                    }
                },
                "param_groups": [
                    {
                        "params": [0],
                        "lr": 1e-3,
                        "weight_decay": 0.0,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                    }
                ],
            },
            bad_pt,
        )
        with pytest.raises(ValueError, match="Non-finite input state"):
            convert_main(["from-adamw", "--in", str(bad_pt), "--out", str(tmp_path / "nope.pt")])
