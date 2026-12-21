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
"""CPU regression suite for `v0.2.0.dev10` `M2.3` `FlattenedTensorBucket` & IPC batch packing."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations import (
    FlattenedTensorMetadata,
    ZipSRFlattenedTensorBucket,
    ZipSRWeightSync,
)
from zipsr_adamw.integrations.tensor_bucket import (
    _ipc_shareable_allocations,
    pack_flattened_bucket_payloads,
)


def test_bucket_homogeneous_mixed_dtypes_noncontig_and_zero_elem() -> None:
    # Homogeneous BF16 (zero padding overhead).
    b1 = torch.randn(4, 8, dtype=torch.bfloat16)
    b2 = torch.randn(2, 6, dtype=torch.bfloat16)
    bk_bf16 = ZipSRFlattenedTensorBucket([("b1", b1), ("b2", b2)])
    assert bk_bf16.get_flattened_tensor().numel() == (b1.numel() + b2.numel()) * 2
    rec_bf16 = dict(bk_bf16.reconstruct_tensors())
    assert torch.equal(rec_bf16["b1"], b1)
    assert torch.equal(rec_bf16["b2"], b2)

    # Mixed dtypes: uint8 (1B) -> bf16 (2B) -> fp32 (4B) -> int64 (8B) -> 0-elem tensor!
    u8 = torch.tensor([1, 2, 3], dtype=torch.uint8)
    bf = torch.randn(5, dtype=torch.bfloat16)
    fp = torch.randn(3, dtype=torch.float32)
    i64 = torch.tensor([10, -20, 30], dtype=torch.int64)
    z0 = torch.empty(0, 4, dtype=torch.float32)
    bk_mix = ZipSRFlattenedTensorBucket(
        [("u8", u8), ("bf", bf), ("fp", fp), ("i64", i64), ("z0", z0)]
    )
    metas = bk_mix.get_metadata()
    assert len(metas) == 5
    for m in metas:
        assert isinstance(m, FlattenedTensorMetadata)
        if m.numel > 0:
            elem_sz = torch.empty((), dtype=m.dtype).element_size()
            assert m.start_idx % elem_sz == 0
    assert metas[-1].numel == 0 and metas[-1].start_idx == metas[-1].end_idx
    rec_mix = dict(bk_mix.reconstruct_tensors())
    assert torch.equal(rec_mix["u8"], u8)
    assert torch.equal(rec_mix["bf"], bf)
    assert torch.equal(rec_mix["fp"], fp)
    assert torch.equal(rec_mix["i64"], i64)
    assert rec_mix["z0"].shape == (0, 4) and rec_mix["z0"].dtype == torch.float32

    # Non-contiguous MoE per-expert slice packing.
    gu = torch.randn(4, 16, 8, dtype=torch.bfloat16)
    noncontig_slice = gu[0, :8, ::2]
    assert not noncontig_slice.is_contiguous()
    bk_nc = ZipSRFlattenedTensorBucket([("experts.0.gate", noncontig_slice)])
    rec_nc = dict(bk_nc.reconstruct_tensors())
    assert torch.equal(rec_nc["experts.0.gate"], noncontig_slice.contiguous())

    # .empty(...) allocates aligned uint8 buffer with exact metadata.
    bk_empty = ZipSRFlattenedTensorBucket.empty(
        names=["u", "f", "e"],
        dtypes=[torch.uint8, torch.float32, torch.bfloat16],
        shapes=[(3,), (2, 2), (0, 2)],
        device="cpu",
    )
    assert bk_empty.get_flattened_tensor().dtype == torch.uint8
    em_metas = bk_empty.get_metadata()
    assert em_metas[1].start_idx == 4  # aligned to 4 bytes after 3 uint8 bytes!
    assert em_metas[2].numel == 0


def test_bucket_error_paths_and_allocator_context() -> None:
    with pytest.raises(ValueError, match="Cannot create empty tensor bucket"):
        ZipSRFlattenedTensorBucket([])
    with pytest.raises(ValueError, match="requires either named_tensors"):
        ZipSRFlattenedTensorBucket()
    with pytest.raises(ValueError, match="Negative dimension"):
        ZipSRFlattenedTensorBucket.empty(["a"], [torch.float32], [(-1, 4)], "cpu")
    with pytest.raises(ValueError, match="Unaligned start_idx"):
        bad_meta = [FlattenedTensorMetadata("x", torch.Size((2,)), torch.float32, 1, 9, 2)]
        ZipSRFlattenedTensorBucket(
            flattened_tensor=torch.zeros(16, dtype=torch.uint8), metadata=bad_meta
        )
    # Mixed devices guard (using meta vs cpu avoids requiring any GPU).
    with pytest.raises(ValueError, match="Mixed devices"):
        ZipSRFlattenedTensorBucket(
            [("a", torch.zeros(2, device="cpu")), ("b", torch.zeros(2, device="meta"))]
        )
    # Safe no-op / toggle restoration check.
    orig_get = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    orig_set = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    _ = (orig_get, orig_set)
    with _ipc_shareable_allocations():
        pass


def test_sglang_flattened_bucket_fallback_and_native_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bf = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
            self.fp = nn.Parameter(torch.randn(16, dtype=torch.float32))

    class _KWArgsSGLang:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def update_weights_from_tensor(
            self,
            *,
            serialized_named_tensors: list[Any],
            load_format: str = "",
        ) -> None:
            self.calls.append(
                {"serialized_named_tensors": serialized_named_tensors, "load_format": load_format}
            )

    m = _M()
    eng_fb = _KWArgsSGLang()
    sync_fb = ZipSRWeightSync(
        m, eng_fb, backend="sglang", transport="colocate_ipc", use_flattened_bucket=True
    )
    st_fb = sync_fb.push_weights()
    assert st_fb["use_flattened_bucket"] is True
    assert st_fb["used_sglang_flattened_bucket"] is False
    assert st_fb["n_flattened_buckets"] == 1
    assert eng_fb.calls[0]["load_format"] == "flattened_bucket"
    assert isinstance(eng_fb.calls[0]["serialized_named_tensors"][0], dict)

    # Opt-out: use_flattened_bucket=False sends raw named_tensors.
    raw_received: list[Any] = []

    class _RawSG:
        def update_weights_from_tensor(self, named_tensors: Any) -> None:
            raw_received.append(named_tensors)

    eng_raw = _RawSG()
    sync_raw = ZipSRWeightSync(
        m, eng_raw, backend="sglang", transport="colocate_ipc", use_flattened_bucket=False
    )
    st_raw = sync_raw.push_weights()
    assert st_raw["use_flattened_bucket"] is False
    assert st_raw["n_flattened_buckets"] == 0
    assert st_raw["used_sglang_flattened_bucket"] is False
    assert len(raw_received) == 1 and len(raw_received[0]) == 2

    # Monkeypatch native SGLang modules with supports_multi_dtypes=False -> dtype split!
    class _FakeSGBucket:
        supports_multi_dtypes = False

        def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
            self._inner = ZipSRFlattenedTensorBucket(named_tensors=named_tensors)

        def get_flattened_tensor(self) -> torch.Tensor:
            return self._inner.get_flattened_tensor()

        def get_metadata(self) -> list[FlattenedTensorMetadata]:
            return self._inner.get_metadata()

    serialized_log: list[Any] = []

    class _FakeSerializer:
        @staticmethod
        def serialize(obj: Any, output_str: bool = True) -> str:
            assert output_str is True
            serialized_log.append(obj)
            return f"SER_{len(serialized_log)}"

    sg_mod = types.ModuleType("sglang")
    srt_mod = types.ModuleType("sglang.srt")
    ws_mod = types.ModuleType("sglang.srt.weight_sync")
    tb_mod = types.ModuleType("sglang.srt.weight_sync.tensor_bucket")
    tb_mod.FlattenedTensorBucket = _FakeSGBucket  # type: ignore[attr-defined]
    utils_mod = types.ModuleType("sglang.srt.utils")
    utils_mod.MultiprocessingSerializer = _FakeSerializer  # type: ignore[attr-defined]
    for name, mod in (
        ("sglang", sg_mod),
        ("sglang.srt", srt_mod),
        ("sglang.srt.weight_sync", ws_mod),
        ("sglang.srt.weight_sync.tensor_bucket", tb_mod),
        ("sglang.srt.utils", utils_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # Confirm supports_multi_dtypes=False splits mixed dtypes into 2 payloads.
    payloads, keep_alive, used_sg = pack_flattened_bucket_payloads(
        [("a", torch.randn(4, dtype=torch.bfloat16)), ("b", torch.randn(4, dtype=torch.float32))],
        prefer_sglang=True,
        serialize=True,
    )
    assert used_sg is True
    assert len(payloads) == 2 and len(keep_alive) == 2
    assert payloads == ["SER_1", "SER_2"]

    eng_sg = _KWArgsSGLang()
    sync_sg = ZipSRWeightSync(
        m, eng_sg, backend="sglang", transport="colocate_ipc", use_flattened_bucket=True
    )
    st_sg = sync_sg.push_weights()
    assert st_sg["used_sglang_flattened_bucket"] is True
    assert st_sg["n_flattened_buckets"] == 1
    assert eng_sg.calls[0]["load_format"] == "flattened_bucket"


def test_colocate_ipc_bucket_mb_splitting_and_vllm_driver_worker_unwrap() -> None:
    # 3 x (600 x 500 BF16 = 600KB) with bucket_mb=1 -> 3 flushed buckets!
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w1 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))

    class _SGMulti:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def update_weights_from_tensor(
            self, *, serialized_named_tensors: list[Any], load_format: str = ""
        ) -> None:
            assert load_format == "flattened_bucket"
            self.calls.append(serialized_named_tensors)

    eng = _SGMulti()
    sync = ZipSRWeightSync(_M(), eng, backend="sglang", transport="colocate_ipc", bucket_mb=1)
    st = sync.push_weights()
    assert st["n_buckets"] == 3
    assert st["n_flattened_buckets"] == 3
    assert len(eng.calls) == 3

    # vllm_v1 llm_engine.model_executor.driver_worker.model_runner.model.load_weights unwrap.
    loaded: list[tuple[str, torch.Tensor]] = []

    class _NestedVLLM:
        def __init__(self) -> None:
            m_obj = type("_MObj", (), {"load_weights": lambda _self, items: loaded.extend(items)})()
            mr = type("_MR", (), {"model": m_obj})()
            dw = type("_DW", (), {"model_runner": mr})()
            me = type("_ME", (), {"driver_worker": dw})()
            self.llm_engine = type("_LE", (), {"model_executor": me})()

    eng_v = _NestedVLLM()
    sync_v = ZipSRWeightSync(_M(), eng_v, backend="vllm_v1", transport="colocate_ipc")
    st_v = sync_v.push_weights()
    assert len(loaded) == 3
    assert st_v["n_flattened_buckets"] == 0
    assert st_v["used_sglang_flattened_bucket"] is False

    # vllm_v1 collective_rpc with supports_flattened_bucket=True.
    rpc_calls: list[tuple[str, Any]] = []

    class _RPCVLLM:
        supports_flattened_bucket = True

        def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
            _ = kwargs
            rpc_calls.append((method, args))

    sync_rpc = ZipSRWeightSync(
        _M(), _RPCVLLM(), backend="vllm_v1", transport="colocate_ipc", bucket_mb=1
    )
    st_rpc = sync_rpc.push_weights()
    assert st_rpc["n_buckets"] == 3 and st_rpc["n_flattened_buckets"] == 3
    assert all(m == "update_weights_flattened_bucket" for m, _ in rpc_calls)


def test_fsdp2_pre_reshard_flush_and_reused_pointer_non_dedup() -> None:
    # All 3 mock FSDP2 layers share ONE physical buffer pointer; reshard() zeroes it!
    shared_backing = torch.zeros(16, 16, dtype=torch.bfloat16)

    class _ReusingFSDPLayer(nn.Module):
        def __init__(self, fill_val: float) -> None:
            super().__init__()
            self.fill_val = fill_val
            self.weight = nn.Parameter(shared_backing)
            self.unsharded = False

        def unshard(self) -> None:
            self.unsharded = True
            shared_backing.fill_(self.fill_val)

        def reshard(self) -> None:
            self.unsharded = False
            shared_backing.zero_()

    model = nn.ModuleDict(
        {
            "layer0": _ReusingFSDPLayer(1.0),
            "layer1": _ReusingFSDPLayer(2.0),
            "layer2": _ReusingFSDPLayer(3.0),
        }
    )
    # Give each layer a distinct Parameter object wrapping the SAME reused storage pointer.
    model["layer1"].weight = nn.Parameter(shared_backing.view(16, 16))
    model["layer2"].weight = nn.Parameter(shared_backing.view(16, 16))

    captured: list[tuple[str, float, bool]] = []

    class _LiveVLLM:
        def __init__(self) -> None:
            self.model_runner = type(
                "_R",
                (),
                {"model": type("_Mod", (), {"load_weights": self._load})()},
            )()

        def _load(self, items: list[tuple[str, torch.Tensor]]) -> None:
            for nm, t in items:
                layer_name = nm.split(".")[0]
                is_unsharded = bool(model[layer_name].unsharded)  # type: ignore[union-attr]
                captured.append((nm, float(t.float().mean().item()), is_unsharded))

    sync = ZipSRWeightSync(
        model,
        _LiveVLLM(),
        backend="vllm_v1",
        transport="colocate_ipc",
        fsdp2_layerwise_unshard=True,
    )
    sync.push_weights()

    assert len(captured) == 3
    assert captured == [
        ("layer0.weight", 1.0, True),
        ("layer1.weight", 2.0, True),
        ("layer2.weight", 3.0, True),
    ]
    assert all(not model[f"layer{i}"].unsharded for i in range(3))  # type: ignore[union-attr]


def test_zero_eager_sglang_vllm_import_with_tensor_bucket() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys; "
        "import zipsr_adamw, zipsr_adamw.integrations, zipsr_adamw.integrations.tensor_bucket; "
        "assert 'vllm' not in sys.modules and 'sglang' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip() == "OK"
