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
"""CPU regression suite for `M2.3` (`rlvr_sync.py` vLLM V1 / SGLang zero-copy weight sync)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations import (
    ZipSRWeightSync,
    default_moe_weight_mapper,
    sr_cast_fp32_to_bf16,
)


class _MockVLLM:
    def __init__(self, *, colocate: bool = True) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.loaded: list[tuple[str, torch.Tensor]] = []
        self.slept: list[int] = []
        self.woken: list[list[str] | None] = []
        if colocate:
            self.model_runner = type(
                "_Runner",
                (),
                {"model": type("_Mod", (), {"load_weights": self._load})()},
            )()

    def _load(self, named: list[tuple[str, torch.Tensor]]) -> None:
        self.loaded.extend(named)

    def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
        self.calls.append((method, args))

    def sleep(self, level: int = 1) -> None:
        self.slept.append(level)

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.woken.append(tags)


class _MockSGLang:
    def __init__(self, *, colocate: bool = True) -> None:
        self.ipc_tensors: list[tuple[str, torch.Tensor]] = []
        self.dist_calls: list[dict[str, Any]] = []
        self.group_init: dict[str, Any] | None = None
        self.released = 0
        self.resumed = 0
        if colocate:
            self.update_weights_from_tensor = self._ipc  # type: ignore[method-assign]

    def _ipc(self, named: list[tuple[str, torch.Tensor]]) -> None:
        self.ipc_tensors.extend(named)

    def init_weights_update_group(self, **kwargs: Any) -> None:
        self.group_init = kwargs

    def update_weights_from_distributed(self, **kwargs: Any) -> None:
        self.dist_calls.append(kwargs)

    def release_memory_occupation(self, tags: list[str] | None = None) -> None:
        _ = tags
        self.released += 1

    def resume_memory_occupation(self, tags: list[str] | None = None) -> None:
        _ = tags
        self.resumed += 1


class _MockFSDPLayer(nn.Module):
    def __init__(self, dim: int, tracker: dict[str, Any]) -> None:
        super().__init__()
        self.tracker = tracker
        self.weight = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16))

    def unshard(self) -> None:
        self.tracker["active"] += 1
        self.tracker["max_active"] = max(self.tracker["max_active"], self.tracker["active"])
        self.tracker["unshards"] += 1

    def reshard(self) -> None:
        self.tracker["active"] -= 1
        self.tracker["reshards"] += 1


def test_zero_eager_vllm_sglang_import() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys; "
        "import zipsr_adamw, zipsr_adamw.integrations; "
        "assert 'vllm' not in sys.modules and 'sglang' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip() == "OK"


def test_sr_cast_fp32_to_bf16_unbiased_vs_rtn() -> None:
    # 1.0 + 0.0005 is strictly below 0.5 * ULP_bf16(1.0) = 0.00390625 -> RTN gets stuck at 1.0!
    x = torch.full((262144,), 1.0005, dtype=torch.float32)
    y_rtn = x.to(dtype=torch.bfloat16)
    y_sr = sr_cast_fp32_to_bf16(x, seed=99, step=1)
    assert float(y_rtn.float().mean().item()) == 1.0
    sr_mean = float(y_sr.float().mean().item())
    assert abs(sr_mean - 1.0005) < 6e-5, f"SR mean biased: {sr_mean}"

    # Deterministic replay with identical (seed, step, shard_index).
    y_sr2 = sr_cast_fp32_to_bf16(x, seed=99, step=1, shard_index=0, use_fused_triton=False)
    assert torch.equal(y_sr, y_sr2)

    # Distinct shard_index produces distinct uncorrelated SR draw.
    y_shard1 = sr_cast_fp32_to_bf16(x, seed=99, step=1, shard_index=1, use_fused_triton=False)
    assert not torch.equal(y_sr, y_shard1)
    assert abs(float(y_shard1.float().mean().item()) - 1.0005) < 6e-5


def test_colocate_ipc_missing_entrypoint_and_direct_model_load_weights() -> None:
    model = nn.ModuleDict({"w": nn.Linear(8, 8, bias=False).to(torch.bfloat16)})

    # Missing entrypoint emits RuntimeWarning (default) or raises RuntimeError (strict_engine=True).
    class _EmptyEngine:
        pass

    sync_warn = ZipSRWeightSync(model, _EmptyEngine(), backend="vllm_v1", transport="colocate_ipc")
    with pytest.warns(RuntimeWarning, match="weights were NOT delivered"):
        sync_warn.push_weights()

    sync_strict = ZipSRWeightSync(
        model, _EmptyEngine(), backend="vllm_v1", transport="colocate_ipc", strict_engine=True
    )
    with pytest.raises(RuntimeError, match="weights were NOT delivered"):
        sync_strict.push_weights()

    sync_sg_warn = ZipSRWeightSync(
        model, _EmptyEngine(), backend="sglang", transport="colocate_ipc"
    )
    with pytest.warns(RuntimeWarning, match="weights were NOT delivered"):
        sync_sg_warn.push_weights()

    # Direct engine.model.load_weights duck-typing works cleanly for simpler wrappers.
    received: list[tuple[str, torch.Tensor]] = []

    class _SimpleEngine:
        def __init__(self) -> None:
            self.model = type(
                "_M", (), {"load_weights": lambda _self, items: received.extend(items)}
            )()

    sync_simple = ZipSRWeightSync(
        model,
        _SimpleEngine(),
        backend="vllm_v1",
        transport="colocate_ipc",
        shard_index=3,
        use_fused_triton=True,
    )
    stats = sync_simple.push_weights()
    assert len(received) == 1
    assert stats["zero_copy_bf16_pct"] == 100.0


def test_large_vocab_fp32_emb_telemetry_and_tied_dedup() -> None:
    # Construct stub mirroring Qwen2.5-1.5B/7B ratio: ~14.7% FP32 Emb32, ~85.3% BF16 trunk.
    # emb: 152064 * 8 = 1,216,512 params; trunk: 7,059,456 params -> emb share = 14.70%.
    emb_w = nn.Parameter(torch.randn(152064, 8, dtype=torch.float32))
    trunk = nn.Parameter(torch.randn(2656, 2658, dtype=torch.bfloat16))  # 7,059,648 elems

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Module()
            self.embed_tokens.weight = emb_w
            self.trunk = nn.Module()
            self.trunk.weight = trunk
            self.lm_head = nn.Module()
            self.lm_head.weight = emb_w  # Tied! Must be deduplicated and pushed ONCE.

    m = _Stub()
    eng = _MockVLLM(colocate=True)
    sync = ZipSRWeightSync(
        m, eng, backend="vllm_v1", transport="colocate_ipc", fp32_cast_mode="sr", verify_finite=True
    )
    stats = sync.push_weights(wake_tags=["weights"])

    assert eng.woken == [["weights"]]
    assert [n for n, _ in eng.loaded] == ["embed_tokens.weight", "trunk.weight"]
    assert 14.0 <= stats["cast_fp32_pct"] <= 15.5
    assert 84.5 <= stats["zero_copy_bf16_pct"] <= 86.0
    assert stats["fp32_cast_mode"] == "sr"
    assert stats["nonfinite_count"] == 0
    assert stats["n_buckets"] == 1
    assert stats["bytes_pushed"] == (emb_w.numel() + trunk.numel()) * 2

    sync.sleep_rollout(level=1)
    assert eng.slept == [1]


def test_bucketed_nccl_mock_vllm_and_sglang() -> None:
    # 1 MiB bucket -> 512K BF16 elems per bucket; push 3 tensors of 300K BF16 each -> 3 buckets!
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w1 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))

    m = _M()
    vllm_eng = _MockVLLM(colocate=False)
    sync_v = ZipSRWeightSync(m, vllm_eng, backend="vllm_v1", transport="nccl_bucketed", bucket_mb=1)
    sync_v.init_group(master_addr="127.0.0.1", master_port=29551)
    assert vllm_eng.calls[0][0] == "init_weight_update_group"
    stats_v = sync_v.push_weights()
    assert stats_v["n_buckets"] == 3
    bucket_calls = [c for c in vllm_eng.calls if c[0] == "update_weights_bucket"]
    assert len(bucket_calls) == 3

    sg_eng = _MockSGLang(colocate=False)
    sync_s = ZipSRWeightSync(m, sg_eng, backend="sglang", transport="nccl_bucketed", bucket_mb=1)
    sync_s.init_group(master_addr="127.0.0.1", master_port=29552)
    assert sg_eng.group_init is not None and sg_eng.group_init["backend"] == "nccl"
    with pytest.raises(RuntimeError, match="deadlock"):
        sync_s.push_weights()
    sync_s._group = type("_MockPG", (), {"broadcast": lambda _s, _t, src=0: None})()
    stats_s = sync_s.push_weights()
    assert stats_s["n_buckets"] == 3
    assert len(sg_eng.dist_calls) == 3
    sync_s.sleep_rollout()
    sync_s.wake_rollout()
    assert sg_eng.released == 1 and sg_eng.resumed == 1

    sg_ipc = _MockSGLang(colocate=True)
    sync_ipc = ZipSRWeightSync(m, sg_ipc, backend="sglang", transport="auto")
    assert sync_ipc.transport == "colocate_ipc"
    sync_ipc.push_weights()
    assert len(sg_ipc.ipc_tensors) == 3


def test_default_moe_weight_mapper_fused_and_per_expert() -> None:
    gu = torch.randn(4, 16, 8, dtype=torch.bfloat16)
    dn = torch.randn(4, 8, 8, dtype=torch.bfloat16)

    fused_gu = default_moe_weight_mapper(
        "model.layers.0.mlp.experts.gate_up_proj", gu, target_layout="fused"
    )
    assert len(fused_gu) == 1 and fused_gu[0][0] == "model.layers.0.mlp.experts.w13_weight"
    assert fused_gu[0][1].data_ptr() == gu.data_ptr()  # zero-copy view!

    fused_dn = default_moe_weight_mapper(
        "model.layers.0.mlp.experts.down_proj", dn, target_layout="fused"
    )
    assert len(fused_dn) == 1 and fused_dn[0][0] == "model.layers.0.mlp.experts.w2_weight"

    per_gu = default_moe_weight_mapper(
        "model.layers.0.mlp.experts.gate_up_proj", gu, target_layout="per_expert"
    )
    assert len(per_gu) == 8
    assert per_gu[0][0] == "model.layers.0.mlp.experts.0.gate_proj.weight"
    assert per_gu[1][0] == "model.layers.0.mlp.experts.0.up_proj.weight"
    assert torch.equal(per_gu[0][1], gu[0, :8])
    assert torch.equal(per_gu[1][1], gu[0, 8:])

    per_dn = default_moe_weight_mapper(
        "model.layers.0.mlp.experts.down_proj", dn, target_layout="per_expert"
    )
    assert len(per_dn) == 4
    assert per_dn[3][0] == "model.layers.0.mlp.experts.3.down_proj.weight"

    plain = torch.randn(8, 8)
    assert default_moe_weight_mapper("model.layers.0.self_attn.q_proj.weight", plain) == [
        ("model.layers.0.self_attn.q_proj.weight", plain)
    ]

    with pytest.raises(ValueError, match="even fused gate_up dim 1"):
        default_moe_weight_mapper(
            "layers.0.experts.gate_up_proj", torch.randn(2, 5, 4), target_layout="per_expert"
        )


def test_fsdp2_layerwise_unshard_reshard() -> None:
    tracker = {"active": 0, "max_active": 0, "unshards": 0, "reshards": 0}
    model = nn.ModuleDict(
        {
            "layer0": _MockFSDPLayer(16, tracker),
            "layer1": _MockFSDPLayer(16, tracker),
            "layer2": _MockFSDPLayer(16, tracker),
        }
    )
    eng = _MockVLLM(colocate=True)
    sync = ZipSRWeightSync(model, eng, backend="vllm_v1", fsdp2_layerwise_unshard=True)
    sync.push_weights()
    assert tracker["unshards"] == 3
    assert tracker["reshards"] == 3
    assert tracker["active"] == 0
    assert tracker["max_active"] == 1


def test_example_and_benchmark_scripts_run_cpu() -> None:
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    p_ex = subprocess.run(
        [sys.executable, str(root / "examples" / "rlvr_single_node_grpo.py"), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    d_ex = json.loads(p_ex.stdout)
    assert d_ex["dry_run"] is True and d_ex["received_tensors"] == 2

    p_bm = subprocess.run(
        [sys.executable, str(root / "benchmarks" / "rlvr_sync_latency.py"), "--preset", "7b"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    d_bm = json.loads(p_bm.stdout)
    assert d_bm["interconnect_estimates"]["colocate_1gpu_hbm_d2d"]["meets_100ms_gate"] is True
    assert d_bm["interconnect_estimates"]["nvlink_2gpu_200gbps"]["meets_100ms_gate"] is True
    assert d_bm["interconnect_estimates"]["pcie_gen4x16_2gpu_23gbps"]["meets_100ms_gate"] is False
