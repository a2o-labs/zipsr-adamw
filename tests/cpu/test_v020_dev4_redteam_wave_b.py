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
"""Wave B regression tests (FIND-01..06, FIND-08..11, FIND-14, FIND-15, FIND-18, FIND-19, FIND-21)."""

from __future__ import annotations

import gc
import os
import re
import socket
import subprocess
import sys
import tempfile
import textwrap
import weakref
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import (
    ExpertPagedZipSR,
    FSDP2StepInBackwardController,
    HostPolyakEMA,
    ZeroSyncInBackwardClipper,
    ZipSRAdamW,
    ZipsrEmb32StepController,
    validate_or_rescale_ema_norm_for_world_size,
)
from zipsr_adamw.grouping import split_zipsr_named_params, split_zipsr_param_groups
from zipsr_adamw.integrations.axolotl import ZipSRAxolotlPlugin
from zipsr_adamw.integrations.hf_trainer import make_zipsr_factory
from zipsr_adamw.integrations.torchtitan import ZipSRTitanConfig
from zipsr_adamw.kernels.triton_moe3d import detect_active_expert_mask

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_gloo_script(code: str, *, world_size: int, extra_args: list[str] | None = None) -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_free_port())
    env["PYTHONPATH"] = _SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(textwrap.dedent(code))
        script_path = tf.name
    cmd = [sys.executable, "-B", script_path, str(world_size)]
    if extra_args:
        cmd.extend(extra_args)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90, check=False)
    finally:
        Path(script_path).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"gloo subprocess (ws={world_size}) failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def test_find01_04_ema_gc_dcp_window_swap_guard_trainable_and_1based_step() -> None:
    model = nn.Sequential(nn.Linear(16, 8, bias=False), nn.Linear(8, 4, bias=False))
    model[1].weight.requires_grad = False
    model_ref = weakref.ref(model)

    ema = HostPolyakEMA(
        model,
        mode="polyak_window",
        window_size=2,
        update_every=2,
        async_cpu_thread=True,
    )
    ema_ref = weakref.ref(ema)
    # trainable_only=True skips frozen layer 1
    assert "0.weight" in ema._shadows and "1.weight" not in ema._shadows

    # 1-based step parity: step=1 -> False, step=2 -> True, step=0 -> ValueError
    with pytest.raises(ValueError, match="1-based"):
        ema.update(step=0)
    assert ema.update(step=1) is False
    model[0].weight.data.fill_(2.0)
    assert ema.update(step=2) is True
    model[0].weight.data.fill_(6.0)
    assert ema.update(step=4) is True
    assert torch.allclose(ema.get_shadow("0.weight"), torch.full((8, 16), 4.0))

    # as_dcp_stateful roundtrip preserves window_bufs + config + subsequent update()
    dcp_stateful = ema.as_dcp_stateful()
    dcp_sd = dcp_stateful.state_dict()
    assert "window_bufs" in dcp_sd and len(dcp_sd["window_bufs"]["0.weight"]) == 2
    model2 = nn.Sequential(nn.Linear(16, 8, bias=False), nn.Linear(8, 4, bias=False))
    model2[1].weight.requires_grad = False
    ema2 = HostPolyakEMA(model2, mode="ema", window_size=5, update_every=7, async_cpu_thread=False)
    try:
        ema2.as_dcp_stateful().load_state_dict(dcp_sd)
        assert ema2.mode == "polyak_window" and ema2.window_size == 2 and ema2.update_every == 2
        assert torch.allclose(ema2.get_shadow("0.weight"), torch.full((8, 16), 4.0))
        model2[0].weight.data.fill_(10.0)
        assert ema2.update() is False  # call 5
        assert ema2.update() is True  # call 6 -> avg(6.0, 10.0) = 8.0
        assert torch.allclose(ema2.get_shadow("0.weight"), torch.full((8, 16), 8.0))
    finally:
        ema2.close()

    # _swapped_depth guard blocks update() and copy_to_model() inside swap_for_eval()
    with ema.swap_for_eval():
        with pytest.raises(RuntimeError, match="swap_for_eval"):
            ema.update()
        with pytest.raises(RuntimeError, match="swap_for_eval"):
            ema.copy_to_model()

    # Pending futures drained cleanly and close() drops strong refs (model & ema GC'd)
    ema.close()
    assert ema._pending_futures == []
    del dcp_stateful, ema, model
    gc.collect()
    assert model_ref() is None and ema_ref() is None


def test_find05_06_moe3d_transposed_error_nan_mask_lr_scale_and_capturable() -> None:
    # FIND-05: non-viewable transposed 3D Parameter fails closed with ValueError
    t = torch.randn(4, 32, 32, dtype=torch.bfloat16).transpose(1, 2)
    assert not t.is_contiguous()
    p_bad = nn.Parameter(t)
    opt_bad = ZipSRAdamW(
        [p_bad], lr=1e-2, use_triton=False, expert_chunked_3d=True, warn_untagged_params=False
    )
    p_bad.grad = torch.randn_like(p_bad)
    with pytest.raises(ValueError, match="not viewable|contiguous"):
        opt_bad.step()

    # FIND-06: detect_active_expert_mask detects NaN and Inf
    g_nf = torch.zeros(4, 32, 32, dtype=torch.bfloat16)
    g_nf[1, 0, 0] = float("nan")
    g_nf[3, 0, 0] = float("inf")
    assert detect_active_expert_mask(g_nf).tolist() == [0, 1, 0, 1]

    # step_single_param(..., lr_scale=tensor(0.0)) with Inf/NaN leaves weights & expert_steps untouched
    p_ok = nn.Parameter(torch.randn(4, 32, 32, dtype=torch.bfloat16))
    p_init = p_ok.detach().clone()
    opt_ok = ZipSRAdamW(
        [p_ok],
        lr=1e-2,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        warn_untagged_params=False,
    )
    opt_ok.step_single_param(p_ok, grad_override=g_nf, lr_scale=torch.tensor(0.0))
    assert torch.equal(p_ok, p_init)
    assert opt_ok.state[p_ok]["expert_steps"].tolist() == [0, 0, 0, 0]

    # v0.3.0 Stage 1 (M3.4): capturable=True on MoE3D now runs cleanly with Tensor step (zero .item()).
    p_cap = nn.Parameter(torch.randn(4, 32, 32, dtype=torch.bfloat16))
    p_cap_init = p_cap.detach().clone()
    opt_cap = ZipSRAdamW(
        [p_cap],
        lr=1e-2,
        capturable=True,
        use_triton=False,
        expert_chunked_3d=True,
        warn_untagged_params=False,
    )
    p_cap.grad = torch.randn_like(p_cap)
    opt_cap.step()
    assert isinstance(opt_cap.state[p_cap]["step"], torch.Tensor)
    assert int(opt_cap.state[p_cap]["step"].item()) == 1
    assert not torch.equal(p_cap, p_cap_init)


def test_find18_fsdp2_moe3d_dcp_save_load_2to2_and_2to1() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_22 = _run_gloo_script(
            """
            import os, sys, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
            from torch.distributed.fsdp import fully_shard
            from zipsr_adamw import ZipSRAdamW

            class _MoE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.experts = nn.Parameter(torch.randn(4, 32, 32, dtype=torch.bfloat16))

            def worker(rank, ws, port, ckpt_dir):
                os.environ["MASTER_ADDR"] = "127.0.0.1"
                os.environ["MASTER_PORT"] = str(port)
                dist.init_process_group("gloo", rank=rank, world_size=ws)
                try:
                    torch.manual_seed(7)
                    m = _MoE()
                    fully_shard(m)
                    opt = ZipSRAdamW(
                        [{"params": [m.experts], "is_moe_grouped": True}],
                        lr=1e-2,
                        use_triton=False,
                        expert_chunked_3d=True,
                        lazy_expert_step=True,
                        state_format="auto",
                    )
                    # Rank 0 activates local expert 0 (global 0); rank 1 activates local expert 1 (global 3).
                    g_loc = torch.zeros_like(m.experts.to_local())
                    g_loc[0 if rank == 0 else 1].fill_(0.5)
                    from torch.distributed.tensor import DTensor
                    m.experts.grad = DTensor.from_local(
                        g_loc, device_mesh=m.experts.device_mesh, placements=m.experts.placements, run_check=False
                    )
                    opt.step()
                    st_before = opt.state[m.experts]
                    assert hasattr(st_before["m_q"], "placements"), "m_q must be DTensor"
                    es_before = st_before["expert_steps"].to_local().clone()
                    mq_before = st_before["m_q"].to_local().clone()
                    expected = [1, 0] if rank == 0 else [0, 1]
                    assert es_before.tolist() == expected, f"rank={rank} got {es_before.tolist()}"

                    osd = get_optimizer_state_dict(m, opt)
                    dcp.save({"optim": osd}, checkpoint_id=ckpt_dir)

                    # Reload into fresh 2-rank model (2->2)
                    m2 = _MoE()
                    fully_shard(m2)
                    opt2 = ZipSRAdamW(
                        [{"params": [m2.experts], "is_moe_grouped": True}],
                        lr=1e-2,
                        use_triton=False,
                        expert_chunked_3d=True,
                        lazy_expert_step=True,
                        state_format="auto",
                    )
                    opt2.state[m2.experts] = opt2._init_param_state(
                        m2.experts, opt2.param_groups[0], use_fp32_state=False, capturable=False
                    )
                    load_osd = get_optimizer_state_dict(m2, opt2)
                    dcp.load({"optim": load_osd}, checkpoint_id=ckpt_dir)
                    set_optimizer_state_dict(m2, opt2, optim_state_dict=load_osd)
                    es_after = opt2.state[m2.experts]["expert_steps"].to_local()
                    mq_after = opt2.state[m2.experts]["m_q"].to_local()
                    assert es_after.tolist() == expected, f"2->2 rank={rank} got {es_after.tolist()}"
                    assert torch.equal(mq_after, mq_before), f"2->2 m_q mismatch rank={rank}"
                finally:
                    dist.destroy_process_group()

            if __name__ == "__main__":
                ws = int(sys.argv[1])
                ckpt_dir = sys.argv[2]
                mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"]), ckpt_dir), nprocs=ws, join=True)
                print("FIND18_2TO2_OK")
            """,
            world_size=2,
            extra_args=[tmpdir],
        )
        assert "FIND18_2TO2_OK" in out_22

        # 2->1 resharding load verifies all 4 global experts ([1, 0, 0, 1])!
        out_21 = _run_gloo_script(
            """
            import os, sys, torch, torch.nn as nn, torch.distributed as dist
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
            from zipsr_adamw import ZipSRAdamW

            class _MoE(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.experts = nn.Parameter(torch.randn(4, 32, 32, dtype=torch.bfloat16))

            dist.init_process_group("gloo", rank=0, world_size=1)
            try:
                ckpt_dir = sys.argv[2]
                m1 = _MoE()
                opt1 = ZipSRAdamW(
                    [{"params": [m1.experts], "is_moe_grouped": True}],
                    lr=1e-2,
                    use_triton=False,
                    expert_chunked_3d=True,
                    lazy_expert_step=True,
                    state_format="packed",
                )
                opt1.state[m1.experts] = opt1._init_param_state(
                    m1.experts, opt1.param_groups[0], use_fp32_state=False, capturable=False
                )
                load_osd = get_optimizer_state_dict(m1, opt1)
                dcp.load({"optim": load_osd}, checkpoint_id=ckpt_dir)
                set_optimizer_state_dict(m1, opt1, optim_state_dict=load_osd)
                es1 = opt1.state[m1.experts]["expert_steps"]
                assert es1.tolist() == [1, 0, 0, 1], f"2->1 got {es1.tolist()}"
            finally:
                dist.destroy_process_group()
            print("FIND18_2TO1_OK")
            """,
            world_size=1,
            extra_args=[tmpdir],
        )
        assert "FIND18_2TO1_OK" in out_21


def test_find08_11_expert_pager_step_single_param_2x_bytes_and_cold_step() -> None:
    torch.manual_seed(0)

    class _MiniMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.experts[0]).sum() + (x @ self.experts[2]).sum() * 0.0

    m = _MiniMoE()
    base = ZipSRAdamW(
        [{"params": [m.experts], "is_moe_grouped": True, "param_names": ["experts"]}],
        lr=1e-2,
        weight_decay=0.1,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
    )
    pager = ExpertPagedZipSR(
        base, page_mode="states_only", pin_memory=False, lazy_skip_cold_experts=True
    )

    # All-cold step (n_active == 0) still increments host_st["step"]
    m.experts.grad = torch.zeros_like(m.experts)
    pager.step()
    assert int(pager.state[m.experts]["step"]) == 1

    # 2x round-trip telemetry check
    g = torch.zeros_like(m.experts)
    g[0].fill_(0.25)
    m.experts.grad = g
    pager.step()
    stats = pager.report_expert_paging_stats()
    # 1 active expert of 64*64=4096 elems -> 32 blocks: m_q (2048) + v_q (2048) + m_s (128) + v_s (128) + e_step (8) = 4360 B one-way -> 8720 B round-trip
    # Step 1 skipped 4 cold experts; step 2 transferred 1 and skipped 3 (total skipped = 7).
    assert stats["bytes_transferred_estimate"] == 2 * (2048 + 2048 + 128 + 128 + 8)
    assert stats["bytes_skipped_estimate"] == 2 * 7 * (2048 + 2048 + 128 + 128 + 8)

    # step_in_backward via ZipsrEmb32StepController routes through ExpertPagedZipSR.step_single_param()
    m2 = _MiniMoE()
    base2 = ZipSRAdamW(
        [{"params": [m2.experts], "is_moe_grouped": True, "param_names": ["experts"]}],
        lr=1e-2,
        use_triton=False,
        expert_chunked_3d=True,
        lazy_expert_step=True,
    )
    pager2 = ExpertPagedZipSR(
        base2, page_mode="states_only", pin_memory=False, lazy_skip_cold_experts=True
    )
    ctl = ZipsrEmb32StepController(m2, pager2, step_in_backward=True)
    with ctl.microstep_context(0):
        m2(torch.randn(2, 64, dtype=torch.bfloat16)).backward()
    assert m2.experts.grad is None
    ctl.step()
    assert pager2.report_expert_paging_stats()["experts_total_seen"] == 4


def test_find14_15_19_21_conv_moe_flag_factories_ema_ws_and_axolotl_yaml() -> None:
    # FIND-14: conv.conv.weight gets fp32_state=True, cautious_exempt=True, is_moe_grouped=False on BOTH paths
    class _HybridMini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Module()
            self.conv.conv = nn.Conv1d(128, 128, kernel_size=3, groups=128, bias=False)
            self.a_log = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
            self.dt_bias = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
            self.experts = nn.Parameter(torch.zeros(4, 32, 32, dtype=torch.bfloat16))

    hm = _HybridMini()
    q1, f1, _, _ = split_zipsr_param_groups(hm, lr=1e-3, weight_decay=0.01, promote_dtypes=True)
    gmap1 = {nm: g for g in q1 + f1 for nm in g["param_names"]}
    assert gmap1["conv.conv.weight"]["fp32_state"] is True
    assert gmap1["conv.conv.weight"]["cautious_exempt"] is True
    assert gmap1["conv.conv.weight"]["is_moe_grouped"] is False
    assert hm.a_log.dtype is torch.float32 and hm.dt_bias.dtype is torch.float32
    assert gmap1["a_log"]["fp32_state"] is True

    q2, f2, _, _ = split_zipsr_named_params(list(hm.named_parameters()), lr=1e-3, weight_decay=0.01)
    gmap2 = {nm: g for g in q2 + f2 for nm in g["param_names"]}
    assert gmap2["conv.conv.weight"]["fp32_state"] is True
    assert gmap2["conv.conv.weight"]["cautious_exempt"] is True
    assert gmap2["conv.conv.weight"]["is_moe_grouped"] is False

    # FIND-15: expert_chunked_3d=False overrides is_moe_grouped=True; meta rejects mismatch; factories accept kwargs
    opt_off = ZipSRAdamW(
        [{"params": [hm.experts], "is_moe_grouped": True, "param_names": ["experts"]}],
        lr=1e-3,
        use_triton=False,
        expert_chunked_3d=False,
    )
    assert opt_off._should_use_moe3d(hm.experts, opt_off.param_groups[0]) is False
    opt_on = ZipSRAdamW(
        [{"params": [hm.experts], "is_moe_grouped": True, "param_names": ["experts"]}],
        lr=1e-3,
        use_triton=False,
        expert_chunked_3d=True,
    )
    assert opt_on.state_dict()["zipsr_meta"]["expert_chunked_3d"] is True
    with pytest.raises(ValueError, match="expert_chunked_3d"):
        opt_off.load_state_dict(opt_on.state_dict())

    opt_hf = make_zipsr_factory(hm, use_triton=False, expert_chunked_3d=True, lazy_expert_step=True)
    assert isinstance(opt_hf, ZipSRAdamW) and opt_hf.expert_chunked_3d is True
    cfg_tt = ZipSRTitanConfig(expert_chunked_3d=True, lazy_expert_step=True)
    assert cfg_tt.expert_chunked_3d is True and cfg_tt.lazy_expert_step is True

    # FIND-19: real ema_norm checkpoint writes ema_world_size; missing raises when mode="raise"; NaN doesn't burn warmup
    clipper = ZeroSyncInBackwardClipper(clip_mode="ema_norm", ema_warmup_steps=2)
    p = nn.Parameter(torch.randn(64, 64))
    opt_e = ZipSRAdamW([p], lr=1e-3, use_triton=False, warn_untagged_params=False)
    st_e = opt_e.state.setdefault(p, {})
    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
    ):
        g_nan = torch.full_like(p, float("nan"))
        clipper.clip(p, g_nan, opt_state=st_e)
        assert int(st_e["ema_norm_step"].item()) == 0  # NaN did not burn warmup
        clipper.clip(p, torch.ones_like(p), opt_state=st_e)
        assert int(st_e["ema_norm_step"].item()) == 1
        assert st_e["ema_world_size"] == 2
        sd_real = opt_e.state_dict()
        assert sd_real["zipsr_meta"]["ema_world_size"] == 2
    with pytest.raises(ValueError, match="world_size mismatch"):
        validate_or_rescale_ema_norm_for_world_size(sd_real, target_world_size=1, mode="raise")
    # Even if BOTH zipsr_meta and per-param ema_world_size are stripped, mode="raise" fails closed
    sd_bare = {
        "state": {0: {"ema_grad_norm": torch.tensor(2.0), "ema_norm_step": torch.tensor(1)}},
        "param_groups": sd_real["param_groups"],
    }
    with pytest.raises(ValueError, match="lacks ema_world_size"):
        validate_or_rescale_ema_norm_for_world_size(sd_bare, target_world_size=1, mode="raise")

    # FIND-21: fsdp2_controller error message names real classes; axolotl_pr.md YAML builds ZipSRAdamW
    class _FakeDDPWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            ddp = nn.parallel.DistributedDataParallel.__new__(nn.parallel.DistributedDataParallel)
            nn.Module.__init__(ddp)
            self.inner = ddp

    with pytest.raises(ValueError, match="DDPTransientFP32GradController"):
        FSDP2StepInBackwardController(_FakeDDPWrap(), opt_e)

    ax_md = (_REPO_ROOT / "docs" / "upstream_prs" / "axolotl_pr.md").read_text(encoding="utf-8")
    yaml_blocks = re.findall(r"```yaml\n(.*?)```", ax_md, flags=re.DOTALL)
    assert yaml_blocks
    m_yaml_body = yaml_blocks[-1]
    yaml_cfg: dict[str, object] = {}
    in_kw = False
    kw_dict: dict[str, object] = {}
    for line in m_yaml_body.splitlines():
        s = line.split("#", 1)[0].rstrip()
        if not s or s.strip().startswith("-"):
            continue
        if s.startswith("optimizer_kwargs:"):
            in_kw = True
            continue
        if in_kw and s.startswith("  "):
            k, v = [x.strip() for x in s.strip().split(":", 1)]
            kw_dict[k] = {"true": True, "false": False}.get(v, v)
        else:
            in_kw = False
            k, v = [x.strip() for x in s.split(":", 1)]
            yaml_cfg[k] = {"true": True, "false": False}.get(v, v)
    yaml_cfg["optimizer_kwargs"] = kw_dict
    yaml_cfg["learning_rate"] = 1e-4
    yaml_cfg["weight_decay"] = 0.01
    plugin = ZipSRAxolotlPlugin()
    trainer = type("_T", (), {"model": nn.Linear(64, 64), "args": None, "optimizer": None})()
    built = plugin.create_optimizer(yaml_cfg, trainer)
    assert isinstance(built, ZipSRAdamW)
    verl_md = (_REPO_ROOT / "docs" / "upstream_prs" / "verl_v1_pr.md").read_text(encoding="utf-8")
    assert "RLVRKLISMonitor" not in verl_md
    for fname in ("axolotl_pr.md", "hf_trl_issue_and_pr.md", "pytorch_ao_rfc.md", "verl_v1_pr.md"):
        doc_txt = (_REPO_ROOT / "docs" / "upstream_prs" / fname).read_text(encoding="utf-8")
        assert "v0.2.5" in doc_txt
        assert "arXiv:2612.32866" in doc_txt
