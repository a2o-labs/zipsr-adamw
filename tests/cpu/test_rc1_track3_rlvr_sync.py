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
"""CPU regression tests for `v0.2.0` Track 3 blockers (`RT20-11`, `RT20-12`)."""

from __future__ import annotations

import os
import socket
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw.integrations.rlvr_sync import ZipSRWeightSync, default_moe_weight_mapper


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _fsdp2_rlvr_worker(rank: int, world_size: int, port: int, out_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.fsdp import fully_shard

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(32, 32, bias=False).to(torch.bfloat16)

        class _Root(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 32).to(torch.bfloat16)
                self.l0 = _Block()
                self.l1 = _Block()

        m = _Root()
        fully_shard(m.l0)
        fully_shard(m.l1)
        fully_shard(m)

        loaded: list[tuple[str, tuple[int, ...]]] = []

        class _CapEngine:
            def __init__(self) -> None:
                self.model_runner = type(
                    "_R",
                    (),
                    {
                        "model": type(
                            "_M",
                            (),
                            {
                                "load_weights": lambda _s, items: loaded.extend(
                                    (n, tuple(t.shape)) for n, t in items
                                )
                            },
                        )()
                    },
                )()

        sync = ZipSRWeightSync(m, _CapEngine(), backend="vllm_v1", fsdp2_layerwise_unshard=True)
        sync.push_weights()
        if rank == 0:
            out_q.put(loaded)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_rt20_11_fsdp2_single_push_full_global_shapes_and_dual_paged() -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_fsdp2_rlvr_worker, args=(2, port, q), nprocs=2, join=True)
    loaded = q.get(timeout=10)
    names = [n for n, _ in loaded]
    assert len(names) == len(set(names)), f"Duplicate FSDP2 push detected: {loaded}"
    shape_map = dict(loaded)
    assert shape_map["l0.lin.weight"] == (32, 32)
    assert shape_map["l1.lin.weight"] == (32, 32)
    assert shape_map["embed_tokens.weight"] == (64, 32)

    # Dual-paged M2.1 0-element sentinel resolution via model._zipsr_expert_pager.host_weights.
    class _DualMock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e0 = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16))
            self.e1 = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16))

    dm = _DualMock()
    hw0 = torch.full((2, 8, 8), 1.0, dtype=torch.bfloat16)
    hw1 = torch.full((2, 8, 8), 2.0, dtype=torch.bfloat16)
    dm._zipsr_expert_pager = type("_P", (), {"host_weights": {dm.e0: hw0, dm.e1: hw1}})()  # type: ignore[attr-defined]
    got: list[tuple[str, torch.Tensor]] = []
    eng = type(
        "_E", (), {"model": type("_M", (), {"load_weights": lambda _s, items: got.extend(items)})()}
    )()
    ZipSRWeightSync(dm, eng, backend="vllm_v1", transport="colocate_ipc").push_weights()
    assert len(got) == 2
    assert got[0][1].shape == (2, 8, 8) and float(got[0][1].float().mean().item()) == 1.0
    assert got[1][1].shape == (2, 8, 8) and float(got[1][1].float().mean().item()) == 2.0


def test_rt20_12_vllm_llm_engine_unwrap_sglang_kwargs_and_4d_mapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) vllm.LLM.llm_engine unwrap across collective_rpc, sleep, wake_up.
    events: list[tuple[str, Any]] = []

    class _InnerEngine:
        def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
            _ = kwargs
            events.append((method, len(args[0]) if args else 0))

        def sleep(self, level: int = 1) -> None:
            events.append(("sleep", level))

        def wake_up(self, tags: list[str] | None = None) -> None:
            events.append(("wake_up", tags))

    wrapper = type("_LLM", (), {"llm_engine": _InnerEngine()})()
    m = nn.ModuleDict({"w": nn.Linear(8, 8, bias=False).to(torch.bfloat16)})
    sync_v = ZipSRWeightSync(m, wrapper, backend="vllm_v1", transport="colocate_ipc")
    sync_v.wake_rollout(tags=["weights"])
    sync_v.push_weights()
    sync_v.sleep_rollout(level=2)
    assert events == [("wake_up", ["weights"]), ("update_weights", 1), ("sleep", 2)]

    # 2) SGLangKwargsEngine(self, named_tensors, **kwargs) stays zero-copy without TypeError!
    sg_got: list[tuple[str, torch.Tensor]] = []

    class _SGLangKwargsEngine:
        def update_weights_from_tensor(self, named_tensors: Any, **kwargs: Any) -> None:
            _ = kwargs
            sg_got.extend(named_tensors)

    sync_sg = ZipSRWeightSync(m, _SGLangKwargsEngine(), backend="sglang", transport="colocate_ipc")
    st_sg = sync_sg.push_weights()
    assert len(sg_got) == 1
    assert st_sg["n_flattened_buckets"] == 0
    assert st_sg["zero_copy_bf16_pct"] == 100.0
    assert sg_got[0][1].data_ptr() == m["w"].weight.data_ptr()  # true zero-copy!

    # 3) Serialized FlattenedTensorBucket passes {"flattened_tensor", "metadata"} dict (SGLang v1.0.x).
    ser_seen: list[Any] = []

    class _FakeBucket:
        supports_multi_dtypes = True

        def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
            self.named_tensors = named_tensors

        def get_flattened_tensor(self) -> torch.Tensor:
            return torch.zeros(4, dtype=torch.uint8)

        def get_metadata(self) -> list[Any]:
            return []

    class _FakeSer:
        @staticmethod
        def serialize(obj: Any, output_str: bool = True) -> str:
            _ = output_str
            ser_seen.append(obj)
            return "PAYLOAD"

    for nm, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.weight_sync", types.ModuleType("sglang.srt.weight_sync")),
        (
            "sglang.srt.weight_sync.tensor_bucket",
            types.ModuleType("sglang.srt.weight_sync.tensor_bucket"),
        ),
        ("sglang.srt.utils", types.ModuleType("sglang.srt.utils")),
    ):
        monkeypatch.setitem(sys.modules, nm, mod)
    sys.modules["sglang.srt.weight_sync.tensor_bucket"].FlattenedTensorBucket = _FakeBucket  # type: ignore[attr-defined]
    sys.modules["sglang.srt.utils"].MultiprocessingSerializer = _FakeSer  # type: ignore[attr-defined]

    class _SGSer:
        def update_weights_from_tensor(
            self, *, serialized_named_tensors: list[Any], load_format: str = ""
        ) -> None:
            assert load_format == "flattened_bucket"
            assert serialized_named_tensors == ["PAYLOAD"]

    st_ser = ZipSRWeightSync(m, _SGSer(), backend="sglang", transport="colocate_ipc").push_weights()
    assert (
        len(ser_seen) == 1
        and isinstance(ser_seen[0], dict)
        and set(ser_seen[0].keys()) == {"flattened_tensor", "metadata"}
    )
    assert st_ser["n_flattened_buckets"] == 1
    assert st_ser["zero_copy_bf16_pct"] == 0.0

    # 4) .w13.weight/.w2.weight and 4D [E, 2, F, D] MoE mapper.
    w13_3d = torch.randn(4, 16, 8)
    w2_3d = torch.randn(4, 8, 8)
    w13_4d = torch.randn(4, 2, 8, 8)
    assert (
        len(
            default_moe_weight_mapper(
                "layers.0.moe.experts.w13.weight", w13_3d, target_layout="per_expert"
            )
        )
        == 8
    )
    assert (
        len(
            default_moe_weight_mapper(
                "layers.0.moe.experts.w2.weight", w2_3d, target_layout="per_expert"
            )
        )
        == 4
    )
    m4 = default_moe_weight_mapper(
        "layers.0.moe.experts.w13.weight", w13_4d, target_layout="per_expert"
    )
    assert len(m4) == 8
    assert torch.equal(m4[0][1], w13_4d[0, 0])
    assert torch.equal(m4[1][1], w13_4d[0, 1])

    # 5) Quickstart example uses TrainerCallback.on_step_end calling sync.push_weights().
    ex_txt = (
        Path(__file__).resolve().parents[2] / "examples" / "rlvr_single_node_grpo.py"
    ).read_text(encoding="utf-8")
    assert (
        "TrainerCallback" in ex_txt and "on_step_end" in ex_txt and "sync.push_weights()" in ex_txt
    )
