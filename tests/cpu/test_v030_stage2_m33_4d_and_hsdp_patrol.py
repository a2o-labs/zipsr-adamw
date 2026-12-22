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
"""CPU regression suite for `v0.3.0.dev2` Stage 2 (`M3.3` 4D MoE + HSDP Replica Patrol)."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.distributed.expert_pager import ExpertPagedZipSR
from zipsr_adamw.distributed.mesh4d import (
    build_zipsr_mp_policy_kwargs,
    clip_grad_norm_4d_mesh,
    deduplicated_mesh_axes,
    make_zipsr_fsdp2_mp_policy,
)
from zipsr_adamw.distributed.moe_weight_hooks import _offsets_to_topk_index_weights
from zipsr_adamw.distributed.replica_patrol import compute_tensor_fnv64_xor_ref
from zipsr_adamw.grouping import is_moe_grouped_tensor
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.rlvr_sync import default_moe_weight_mapper
from zipsr_adamw.integrations.torchtitan import ZipSRTitanConfig, ZipSRTitanOptimizer
from zipsr_adamw.kernels.triton_moe3d import (
    init_moe3d_expert_state,
    step_moe3d_cpu_ref,
    view_moe_experts_2d,
)
from zipsr_adamw.optim import ZipSRAdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_gloo_script(code: str, tmp_path: Path) -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_find_free_port())
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    script = tmp_path / "gloo_worker.py"
    script.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-B", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, (
        f"gloo script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc.stdout


def test_4d_moe_full_pipeline_eloc1_and_rt20_04() -> None:
    # 1. grouping.py: 4D w13/gate_up & 3D w2/down match incl. E_loc==1; vision conv/patch_embed rejected.
    p_w13_1 = nn.Parameter(torch.randn(1, 2, 16, 16, dtype=torch.bfloat16))
    p_w2_1 = nn.Parameter(torch.randn(1, 16, 16, dtype=torch.bfloat16))
    assert is_moe_grouped_tensor("layers.0.w13.weight", p_w13_1, block_size=128) is True
    assert is_moe_grouped_tensor("layers.0.experts.w13.weight", p_w13_1, block_size=128) is True
    assert is_moe_grouped_tensor("layers.0.experts.gate_up_proj", p_w13_1, block_size=128) is True
    assert is_moe_grouped_tensor("layers.0.w2.weight", p_w2_1, block_size=128) is True
    assert is_moe_grouped_tensor("layers.0.experts.down_proj", p_w2_1, block_size=128) is True

    p_patch = nn.Parameter(torch.randn(16, 3, 16, 16, dtype=torch.bfloat16))
    conv_mod = nn.Conv2d(3, 16, kernel_size=16)
    assert is_moe_grouped_tensor("vision.patch_embed.proj.weight", p_patch, block_size=128) is False
    assert is_moe_grouped_tensor("vision.conv.weight", p_patch, conv_mod, block_size=128) is False
    assert is_moe_grouped_tensor("layers.0.w13.weight", p_patch, conv_mod, block_size=128) is False

    # 2. triton_moe3d.py: zero-copy view for E_loc==1 + non-contiguous fail-loud + gate/up scale isolation.
    v_2d, num_e, e_numel = view_moe_experts_2d(p_w13_1)
    assert (num_e, e_numel) == (1, 512)
    assert tuple(v_2d.shape) == (1, 512)
    assert v_2d.data_ptr() == p_w13_1.data_ptr()

    bad_t = torch.randn(2, 2, 16, 16, dtype=torch.bfloat16).transpose(2, 3)
    assert not bad_t.is_contiguous()
    with pytest.raises(ValueError, match="not viewable|contiguous"):
        view_moe_experts_2d(bad_t)

    p_iso = torch.randn(2, 2, 16, 16, dtype=torch.bfloat16)  # F*D = 256 (exact multiple of 128)
    p_iso_b = p_iso.clone()
    st_a = init_moe3d_expert_state(p_iso, device=torch.device("cpu"))
    st_b = init_moe3d_expert_state(p_iso_b, device=torch.device("cpu"))
    g_a = torch.randn_like(p_iso)
    g_b = g_a.clone()
    g_b[:, 1].mul_(17.0).add_(3.0)  # mutate ONLY up half
    step_moe3d_cpu_ref(p_iso, g_a, st_a, lr=1e-2, base_seed=55)
    step_moe3d_cpu_ref(p_iso_b, g_b, st_b, lr=1e-2, base_seed=55)
    # Gate blocks [0, 1] are isolated from Up blocks [2, 3] when F*D % 128 == 0.
    assert torch.equal(st_a["m_scale"][:, :2], st_b["m_scale"][:, :2])
    assert torch.equal(st_a["v_scale"][:, :2], st_b["v_scale"][:, :2])
    assert torch.equal(p_iso[:, 0], p_iso_b[:, 0])
    assert not torch.equal(p_iso[:, 1], p_iso_b[:, 1])

    # 3. moe_weight_hooks.py: RT20-04 offsets monotonicity + dropped tail tokens zeroed + E_loc==1 dual page.
    with pytest.raises(ValueError, match="monotonically"):
        _offsets_to_topk_index_weights(6, torch.tensor([3, 2], dtype=torch.int64))
    with pytest.raises(ValueError, match="monotonically"):
        _offsets_to_topk_index_weights(6, torch.tensor([-1, 2], dtype=torch.int64))
    with pytest.raises(ValueError, match="1D"):
        _offsets_to_topk_index_weights(6, torch.tensor([[1, 2]], dtype=torch.int64))

    tk_idx, tk_w = _offsets_to_topk_index_weights(6, torch.tensor([2, 4], dtype=torch.int64))
    assert tk_idx.reshape(-1).tolist() == [0, 0, 1, 1, -1, -1]
    assert tk_w.reshape(-1).tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]

    class _MiniGrouped4D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13 = nn.Module()
            self.w13.weight = nn.Parameter(torch.randn(1, 2, 16, 16, dtype=torch.bfloat16))
            self.w2 = nn.Module()
            self.w2.weight = nn.Parameter(torch.randn(1, 16, 16, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            raise AssertionError("should be replaced by dual-paged hook")

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = _MiniGrouped4D()

        def forward(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            return self.experts(x, offsets)

    m4 = _Wrapper()
    opt4 = ZipSRAdamW(m4, lr=1e-3, min_numel=128, expert_chunked_3d=True, use_triton=False)
    pager = ExpertPagedZipSR(opt4, model=m4, page_mode="weights_and_states", pin_memory=False)
    assert pager.host_weights[m4.experts.w13.weight].shape == (1, 2, 16, 16)
    x_tok = torch.randn(5, 16, dtype=torch.bfloat16)
    # Only first 3 tokens assigned to expert 0; tail tokens 3,4 are dropped (>= offsets[-1]).
    y_tok = m4(x_tok, torch.tensor([3], dtype=torch.int64))
    assert torch.equal(y_tok[3:], torch.zeros_like(y_tok[3:]))
    y_tok.float().sum().backward()
    pager.step()
    pager.detach_moe_hooks()

    # 4. rlvr_sync.py: 4D w13 flattens to [E, 2*F, D] fused + splits to gate/up per_expert; 4D w2 fails loud.
    w13 = torch.randn(2, 2, 8, 16, dtype=torch.bfloat16)
    fused = default_moe_weight_mapper("model.layers.0.w13.weight", w13, target_layout="fused")
    assert len(fused) == 1 and fused[0][0] == "model.layers.0.experts.w13_weight"
    assert tuple(fused[0][1].shape) == (2, 16, 16)
    assert torch.equal(fused[0][1], w13.reshape(2, 16, 16))

    pe = default_moe_weight_mapper(
        "model.layers.0.experts.w13.weight", w13, target_layout="per_expert"
    )
    assert len(pe) == 4
    assert pe[0][0] == "model.layers.0.experts.0.gate_proj.weight"
    assert pe[1][0] == "model.layers.0.experts.0.up_proj.weight"
    assert torch.equal(pe[0][1], w13[0, 0]) and torch.equal(pe[1][1], w13[0, 1])

    w2 = torch.randn(2, 16, 8, dtype=torch.bfloat16)
    assert (
        default_moe_weight_mapper("model.layers.0.w2.weight", w2, target_layout="fused")[0][0]
        == "model.layers.0.experts.w2_weight"
    )
    with pytest.raises(ValueError, match="dim 1 == 2"):
        default_moe_weight_mapper(
            "model.layers.0.w13.weight", torch.randn(2, 3, 8, 16), target_layout="fused"
        )
    with pytest.raises(ValueError, match="3D down_proj/w2"):
        default_moe_weight_mapper("model.layers.0.w2.weight", w13, target_layout="fused")


def test_mp_policy_kwargs_and_clip_grad_norm_single_proc_edges() -> None:
    class _MockModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 16)
            self.norm = nn.LayerNorm(16)
            self.router = nn.Linear(16, 4, bias=False)
            self.conv1d = nn.Conv1d(16, 16, kernel_size=3)
            self.A_log = nn.Parameter(torch.zeros(4))
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.w13 = nn.Parameter(torch.randn(2, 2, 16, 16, dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16))

    m = _MockModel()
    kw = build_zipsr_mp_policy_kwargs(m)
    assert kw["param_dtype"] is torch.bfloat16
    assert kw["reduce_dtype"] is torch.float32
    assert kw["output_dtype"] is None
    fn = kw["param_dtype_override_fn"]
    assert fn("embed_tokens.weight", m.embed_tokens.weight) is torch.float32
    assert fn("norm.weight", m.norm.weight) is torch.float32
    assert fn("router.weight", m.router.weight) is torch.float32
    assert fn("conv1d.weight", m.conv1d.weight) is torch.float32
    assert fn("A_log", m.A_log) is torch.float32
    assert fn("q_proj.weight", m.q_proj.weight) is None
    assert fn("layers.0.experts.w13.weight", m.w13) is None
    assert fn("layers.0.experts.w2.weight", m.w2) is None

    # Pairing with ZipsrEmb32StepController(grad_accum=2, use_transient_fp32_grad=True).
    opt = ZipSRAdamW(m, lr=1e-3, use_triton=False, min_numel=128, expert_chunked_3d=True)
    ctl = ZipsrEmb32StepController(m, opt, grad_accum=2, use_transient_fp32_grad=True)
    assert ctl.use_transient_fp32_grad is True

    pol, ov_fn = make_zipsr_fsdp2_mp_policy(m)
    assert pol.param_dtype is torch.bfloat16 and pol.reduce_dtype is torch.float32
    assert ov_fn("q_proj.weight", m.q_proj.weight) is None

    # Deduplicated axis helper.
    class _Shard:
        pass

    class _Replicate:
        pass

    _Shard.__name__ = "Shard"
    _Replicate.__name__ = "Replicate"
    assert deduplicated_mesh_axes([_Replicate(), _Shard(), _Replicate(), _Shard()]) == [1, 3]

    # Empty grad list.
    assert float(clip_grad_norm_4d_mesh([], max_norm=1.0).item()) == 0.0

    # Inf norm.
    p1 = nn.Parameter(torch.zeros(4))
    p2 = nn.Parameter(torch.zeros(4))
    p1.grad = torch.tensor([1.0, -5.0, 2.0, 0.0])
    p2.grad = torch.tensor([0.5, 3.0, -1.0, 0.0])
    inf_n = clip_grad_norm_4d_mesh([p1, p2], max_norm=2.5, norm_type=float("inf"))
    assert float(inf_n.item()) == pytest.approx(5.0)
    assert float(p1.grad.abs().max().item()) == pytest.approx(2.5, abs=1e-5)

    # NaN propagation (error_if_nonfinite=False) vs RuntimeError (True).
    p1.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0])
    nan_n = clip_grad_norm_4d_mesh([p1], max_norm=1.0, error_if_nonfinite=False)
    assert torch.isnan(nan_n)
    assert torch.isnan(p1.grad).all()
    p1.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0])
    with pytest.raises(RuntimeError, match="non-finite"):
        clip_grad_norm_4d_mesh([p1], max_norm=1.0, error_if_nonfinite=True)

    # TorchTitan optimizer hook works without importing torchtitan.
    t_cfg = ZipSRTitanConfig(lr=1e-3, use_triton=False, expert_chunked_3d=True)
    t_opt = t_cfg.build(params=[p2])
    p2.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    tn = t_opt.clip_grad_norm_4d(max_norm=1.0)
    assert float(tn.item()) == pytest.approx(5.0, abs=1e-5)
    assert isinstance(t_opt, ZipSRTitanOptimizer)


def test_fnv64_xor_ref_properties() -> None:
    assert int(compute_tensor_fnv64_xor_ref(torch.empty(0, dtype=torch.bfloat16)).item()) == 0
    for dt in (torch.bfloat16, torch.float32, torch.uint8, torch.int64):
        t = (
            torch.arange(129, dtype=torch.float32).to(dt)
            if dt.is_floating_point
            else torch.arange(129, dtype=dt)
        )
        h1 = compute_tensor_fnv64_xor_ref(t, param_salt=7)
        h2 = compute_tensor_fnv64_xor_ref(t.clone(), param_salt=7)
        assert torch.equal(h1, h2)
        t_nc = t.reshape(3, 43).t()
        assert torch.equal(
            compute_tensor_fnv64_xor_ref(t_nc.contiguous(), param_salt=7),
            compute_tensor_fnv64_xor_ref(t_nc, param_salt=7),
        )

    # 1-ULP BF16 bit flip detection.
    tb = torch.linspace(0.5, 2.0, 129, dtype=torch.bfloat16)
    tb_flip = tb.clone()
    raw = tb_flip.view(torch.int16)
    raw[64] = raw[64] ^ 1
    assert not torch.equal(compute_tensor_fnv64_xor_ref(tb), compute_tensor_fnv64_xor_ref(tb_flip))

    # Element swap detection (position-mixed!).
    tb_swap = tb.clone()
    tb_swap[0], tb_swap[1] = tb[1].clone(), tb[0].clone()
    assert not torch.equal(compute_tensor_fnv64_xor_ref(tb), compute_tensor_fnv64_xor_ref(tb_swap))


def test_gloo_2rank_clip_grad_norm_4d_and_hsdp_replica_patrol(tmp_path: Path) -> None:
    code = r"""
import json, os, warnings
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from zipsr_adamw import (
    HSDPReplicaHashPatrol,
    ZipSRAdamW,
    ZipSRMonitor,
    clip_grad_norm_4d_mesh,
)

def _worker(rank, world_size, out_path):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh_rep = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp_replicate",))
        torch.manual_seed(0)
        # Replicated param (same grad on both ranks -> must NOT be double-counted!).
        g_rep_full = torch.tensor([3.0, 4.0], dtype=torch.float32)  # norm = 5.0
        # Sharded param (rank 0 holds [0, 0], rank 1 holds [0, 12] -> global norm = 12.0).
        g_sh_full = torch.tensor([0.0, 0.0, 0.0, 12.0], dtype=torch.float32)
        g_sh_loc = g_sh_full[rank * 2 : (rank + 1) * 2].clone()

        p_rep = torch.nn.Parameter(DTensor.from_local(torch.zeros(2, dtype=torch.float32), mesh_rep, [Replicate()]))
        p_sh = torch.nn.Parameter(DTensor.from_local(torch.zeros(2, dtype=torch.float32), mesh_rep, [Shard(0)]))
        p_rep.grad = DTensor.from_local(g_rep_full.clone(), mesh_rep, [Replicate()])
        p_sh.grad = DTensor.from_local(g_sh_loc, mesh_rep, [Shard(0)])
        total = clip_grad_norm_4d_mesh([p_rep, p_sh], max_norm=6.5)
        expected = 13.0  # sqrt(5^2 + 12^2) == 13.0 (NOT sqrt(2*5^2 + 12^2)!)
        assert abs(float(total.item()) - expected) < 1e-5, (total.item(), expected)
        assert abs(float(p_rep.grad.to_local()[0].item()) - 1.5) < 1e-5

        # PP mesh combination check: rank0=3.0, rank1=4.0 -> combined 5.0.
        p_pp = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
        p_pp.grad = torch.tensor([3.0 if rank == 0 else 4.0, 0.0])
        pp_tot = clip_grad_norm_4d_mesh([p_pp], max_norm=2.5, pp_mesh=mesh_rep)
        assert abs(float(pp_tot.item()) - 5.0) < 1e-5, pp_tot.item()

        # HSDPReplicaHashPatrol: clean -> warn -> raise -> broadcast_src0 (with opt state) -> async clean.
        torch.manual_seed(123)
        w = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
        opt = ZipSRAdamW([w], lr=1e-3, min_numel=128, use_triton=False, warn_untagged_params=False)
        w.grad = torch.ones_like(w) * 0.25
        opt.step()
        pg = mesh_rep.get_group(0)
        mon = ZipSRMonitor(device="cpu", flush_every=50)

        patrol_warn = HSDPReplicaHashPatrol(
            patrol_interval=10, dp_replicate_pg=pg, dp_rep_src0=0, on_drift="warn",
            include_opt_states=True, sync_check=True, monitor=mon, use_triton=False,
        )
        mon.begin_step(10)
        r_clean = patrol_warn.step_patrol(10, [w], optimizer=opt)
        assert r_clean["drift_detected"] is False

        # Inject 1-ULP BF16 weight drift + quantized state drift on rank 1.
        if rank == 1:
            raw_w = w.data.view(torch.int16)
            raw_w[0, 0] = raw_w[0, 0] ^ 1
            opt.state[w]["m_scale"][0] = opt.state[w]["m_scale"][0] + 1.0

        mon.begin_step(20)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r_warn = patrol_warn.step_patrol(20, [w], optimizer=opt)
        assert r_warn["drift_detected"] is True and r_warn["drifted_ranks"] == [1]
        assert any("replica weight drift" in str(x.message) for x in caught)
        assert patrol_warn.drift_count == 1

        patrol_raise = HSDPReplicaHashPatrol(
            patrol_interval=10, dp_replicate_pg=pg, dp_rep_src0=0, on_drift="raise",
            include_opt_states=True, sync_check=True, use_triton=False,
        )
        raised = False
        try:
            patrol_raise.step_patrol(30, [w], optimizer=opt)
        except RuntimeError as exc:
            raised = "drifted" in str(exc) or "drift" in str(exc)
        assert raised

        patrol_sync = HSDPReplicaHashPatrol(
            patrol_interval=10, dp_replicate_pg=pg, dp_rep_src0=0, on_drift="broadcast_src0",
            include_opt_states=True, sync_check=True, monitor=mon, use_triton=False,
        )
        mon.begin_step(40)
        r_fix = patrol_sync.step_patrol(40, [w], optimizer=opt)
        assert r_fix["drift_detected"] is True and r_fix["resynced"] is True

        # Verify bit-exact 0.0 restoration of weight AND optimizer state across both ranks.
        w_other = torch.empty_like(w.data)
        ms_other = torch.empty_like(opt.state[w]["m_scale"])
        dist.broadcast(w_other.copy_(w.data) if rank == 0 else w_other, src=0, group=pg)
        dist.broadcast(ms_other.copy_(opt.state[w]["m_scale"]) if rank == 0 else ms_other, src=0, group=pg)
        assert torch.equal(w.data, w_other)
        assert torch.equal(opt.state[w]["m_scale"], ms_other)

        # Next clean patrol (async mode + flush_pending) reports 0.0 drift.
        patrol_async = HSDPReplicaHashPatrol(
            patrol_interval=10, dp_replicate_pg=pg, dp_rep_src0=0, on_drift="broadcast_src0",
            include_opt_states=True, sync_check=False, monitor=mon, use_triton=False,
        )
        mon.begin_step(50)
        r_launch = patrol_async.step_patrol(50, [w], optimizer=opt)
        assert r_launch["launched"] is True
        r_done = patrol_async.flush_pending([w], optimizer=opt)
        assert r_done["checked"] is True and r_done["drift_detected"] is False

        rows = mon.drain()
        flags = {int(r["step"]): r["zipsr/hsdp_hash_drift_flag"] for r in rows}
        assert flags[10] == 0.0 and flags[20] == 1.0 and flags[40] == 1.0 and flags[50] == 0.0

        if rank == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({
                    "clip_total_norm": float(total.item()),
                    "pp_total_norm": float(pp_tot.item()),
                    "flags": flags,
                    "resynced": r_fix["resynced"],
                    "clean_after": r_done["drift_detected"],
                }, f)
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    with open(os.path.join(os.path.dirname(__file__), "res.json"), "w", encoding="utf-8") as _f:
        _f.write("{}")
    mp.spawn(_worker, args=(2, os.path.join(os.path.dirname(__file__), "res.json")), nprocs=2, join=True)
"""
    _run_gloo_script(code, tmp_path)
    res = json.loads((tmp_path / "res.json").read_text(encoding="utf-8"))
    assert abs(res["clip_total_norm"] - 13.0) < 1e-5
    assert abs(res["pp_total_norm"] - 5.0) < 1e-5
    assert res["resynced"] is True
    assert res["clean_after"] is False
    assert res["flags"] == {"10": 0.0, "20": 1.0, "40": 1.0, "50": 0.0}


def test_stage2_invariants_and_lazy_imports() -> None:
    assert zipsr_adamw.__version__ == "0.2.5"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    optim_lines = sum(1 for _ in (SRC_ROOT / "optim.py").open(encoding="utf-8"))
    triton_lines = sum(1 for _ in (SRC_ROOT / "kernels" / "triton_v3.py").open(encoding="utf-8"))
    # Adjusted for v0.2.2 mechanical `ruff format` (841->1017 and 732->1163, 0 logic growth).
    assert optim_lines < 1050, optim_lines
    assert triton_lines < 1200, triton_lines

    dup_hits = [
        f"{p.name}:{lineno}"
        for p in sorted(SRC_ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"def (_unwrap_local|_is_dtensor|_unwrap_plain_tensor)\b", line)
    ]
    assert not dup_hits, dup_hits

    probe = r"""
import sys, importlib.abc
BLOCKED = {
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes",
    "trl", "verl", "torchao", "infinity", "megatrain",
    "wandb", "opentelemetry", "prometheus_client", "transformer_engine", "torchtitan",
}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked: {fullname}")
        return None
sys.meta_path[:0] = [Blocker()]
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw
assert zipsr_adamw.__version__ == "0.2.5"
bare = [m for m in sys.modules if m == "zipsr_adamw" or m.startswith("zipsr_adamw.")]
assert len(bare) == 1, bare
for attr in ("HSDPReplicaHashPatrol", "clip_grad_norm_4d_mesh"):
    assert attr in zipsr_adamw.__all__
for attr in ("build_zipsr_mp_policy_kwargs", "compute_tensor_fnv64_xor_ref"):
    assert attr in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, attr)
_ = (
    zipsr_adamw.HSDPReplicaHashPatrol,
    zipsr_adamw.clip_grad_norm_4d_mesh,
    zipsr_adamw.build_zipsr_mp_policy_kwargs,
    zipsr_adamw.compute_tensor_fnv64_xor_ref,
)
blocked_loaded = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
assert blocked_loaded == [], blocked_loaded
print("DEV2_LAZY_OK", len(bare), len(zipsr_adamw.__all__))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert f"DEV2_LAZY_OK 1 {len(zipsr_adamw.__all__)}" in proc.stdout

    m_lin = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    with pytest.raises(ValueError):
        MuonWithZipSRAux(
            m_lin,
            muon_lr=1e-3,
            aux_lr=1e-3,
            muon_momentum_mode="4bit",  # type: ignore[arg-type]
            use_triton=False,
        )
    banned = ("polar" + "_express", "cautious" + "_muon", "muon" + "_4bit")
    hits = [
        f"{p.name}:{tok}"
        for p in SRC_ROOT.rglob("*.py")
        if "__pycache__" not in p.parts
        for tok in banned
        if tok in p.read_text(encoding="utf-8").lower()
    ]
    assert not hits, hits
