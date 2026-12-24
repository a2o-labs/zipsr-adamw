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
"""Targeted regression tests for v0.2.0.dev5 polish (EMA CPU DTensor, conv projections, pager default)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ExpertPagedZipSR, HostPolyakEMA, ZipSRAdamW
from zipsr_adamw.ema import _materialize_dtensor, _unwrap_local
from zipsr_adamw.grouping import split_zipsr_named_params, split_zipsr_param_groups

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_ema_materialize_dtensor_never_uses_non_cpu_mesh() -> None:
    class _FakeCudaMesh:
        device_type = "cuda"
        shape = (2,)

    class _FakeCudaDTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> _FakeCudaDTensor:
            return torch.Tensor._make_subclass(cls, data, require_grad=True)

    raw = torch.randn(4, 8, dtype=torch.bfloat16)
    fake_p = _FakeCudaDTensor(raw)
    fake_p.device_mesh = _FakeCudaMesh()  # type: ignore[attr-defined]
    fake_p.placements = ("Shard(0)",)  # type: ignore[attr-defined]

    m = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    m._parameters["weight"] = nn.Parameter(raw.clone())
    ema = HostPolyakEMA(m, async_cpu_thread=False)
    try:
        ema._params_by_name["weight"] = fake_p
        seen_mesh_types: list[str] = []
        orig_from_local = torch.distributed.tensor.DTensor.from_local

        def _check_cpu_mirror(local_t, device_mesh=None, **kw):
            seen_mesh_types.append(str(getattr(device_mesh, "device_type", "")))
            assert str(getattr(device_mesh, "device_type", "")) == "cpu"
            return local_t

        with (
            patch(
                "zipsr_adamw.runtime.ema.dcp.cpu_mirror_mesh",
                return_value=type("_CM", (), {"device_type": "cpu"})(),
            ),
            patch.object(
                torch.distributed.tensor.DTensor, "from_local", side_effect=_check_cpu_mirror
            ),
        ):
            _ = orig_from_local
            out_t = _materialize_dtensor(fake_p, ema._shadows["weight"])
            assert out_t.device.type == "cpu" and out_t.dtype is torch.float32
            assert seen_mesh_types == ["cpu"]
            dcp_sd = ema.as_dcp_stateful().state_dict()
            assert all(_unwrap_local(v).device.type == "cpu" for v in dcp_sd["shadows"].values())
            assert "shadow_meta" not in dcp_sd
            # Load roundtrip accepts plain CPU shadow cleanly.
            dcp_sd["shadows"]["weight"].fill_(3.0)
            ema.as_dcp_stateful().load_state_dict(dcp_sd)
            assert torch.allclose(ema.get_shadow("weight"), torch.full((4, 8), 3.0))
    finally:
        ema.close()


def test_ema_dcp_roundtrip_2rank_gloo_cpu_dtensor() -> None:
    code = textwrap.dedent(
        """
        import os, sys, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        from torch.distributed.fsdp import fully_shard
        from zipsr_adamw import HostPolyakEMA
        from zipsr_adamw.ema import _unwrap_local

        def worker(rank, ws, port):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                m = nn.Linear(16, 8, bias=False, dtype=torch.float32)
                fully_shard(m)
                ema = HostPolyakEMA(m, decay=0.5, async_cpu_thread=False)
                try:
                    dcp_sd = ema.as_dcp_stateful().state_dict()
                    assert all(_unwrap_local(v).device.type == "cpu" for v in dcp_sd["shadows"].values())
                    assert hasattr(dcp_sd["shadows"]["weight"], "device_mesh")
                    dcp_sd["shadows"]["weight"].to_local().fill_(2.5)
                    ema.as_dcp_stateful().load_state_dict(dcp_sd)
                    assert torch.allclose(ema.get_shadow("weight"), torch.full_like(ema.get_shadow("weight"), 2.5))
                finally:
                    ema.close()
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"])), nprocs=ws, join=True)
            print("EMA_GLOO_OK")
        """
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_free_port())
    env["PYTHONPATH"] = _SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        script_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-B", script_path, "2"],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    finally:
        Path(script_path).unlink(missing_ok=True)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "EMA_GLOO_OK" in proc.stdout


def test_lfm25_conv_projections_not_overmatched() -> None:
    class _LFM25ConvBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Module()
            self.conv.conv = nn.Conv1d(2048, 2048, kernel_size=3, groups=2048, bias=False)
            self.conv.in_proj = nn.Linear(64, 192, bias=False)
            self.conv.out_proj = nn.Linear(64, 64, bias=False)
            self.short_conv = nn.Module()
            self.short_conv.conv = nn.Conv1d(64, 64, kernel_size=3, groups=64, bias=False)
            self.short_conv.in_proj = nn.Linear(64, 128, bias=False)
            self.short_conv.out_proj = nn.Linear(64, 64, bias=False)

    m = _LFM25ConvBlock()
    for label, (qg, fg, _ei, _ni) in (
        ("model", split_zipsr_param_groups(m, lr=1e-3, weight_decay=0.01, promote_dtypes=False)),
        ("named", split_zipsr_named_params(list(m.named_parameters()), lr=1e-3, weight_decay=0.01)),
    ):
        gmap = {nm: grp for grp in qg + fg for nm in grp["param_names"]}
        for k_name in ("conv.conv.weight", "short_conv.conv.weight"):
            assert gmap[k_name]["fp32_state"] is True, f"{label}: {k_name}"
            assert gmap[k_name]["cautious_exempt"] is True, f"{label}: {k_name}"
            assert gmap[k_name]["is_moe_grouped"] is False, f"{label}: {k_name}"
        for p_name in (
            "conv.in_proj.weight",
            "conv.out_proj.weight",
            "short_conv.in_proj.weight",
            "short_conv.out_proj.weight",
        ):
            assert gmap[p_name]["fp32_state"] is False, f"{label}: {p_name}"
            assert gmap[p_name]["cautious_exempt"] is False, f"{label}: {p_name}"
            assert gmap[p_name]["is_moe_grouped"] is False, f"{label}: {p_name}"


def test_expert_pager_defaults_expert_chunked_3d_true_and_warns_when_false() -> None:
    torch.manual_seed(0)

    class _MiniMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))

    moe_model = _MiniMoE()
    pager = ExpertPagedZipSR(moe_model, lr=1e-3, pin_memory=False, use_triton=False)
    assert pager.base_optimizer.expert_chunked_3d is True
    g = torch.zeros_like(moe_model.experts)
    g[1].fill_(0.25)
    moe_model.experts.grad = g
    pager.step()
    stats = pager.report_expert_paging_stats()
    assert stats["experts_total_seen"] == 4
    assert stats["experts_active_transferred"] == 1
    assert stats["experts_cold_skipped"] == 3

    # Pre-built optimizer with expert_chunked_3d=False emits clear warning.
    moe2 = _MiniMoE()
    base_off = ZipSRAdamW(moe2, lr=1e-3, use_triton=False, expert_chunked_3d=False)
    with pytest.warns(UserWarning, match="expert_chunked_3d=False"):
        ExpertPagedZipSR(base_off, pin_memory=False)
