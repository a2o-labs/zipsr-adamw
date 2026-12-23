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
"""CPU regression tests for v0.2.8.post1 vLLM v0.35.0 & SGLang v1.0.1 compatibility fixes."""

from __future__ import annotations

import sys
import threading
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.runtime.delta_sync import (
    CHECKPOINT_LAYOUT,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    SGLANG_SPARSE_IDX_SUFFIX,
    SGLANG_SPARSE_VAL_OW_SUFFIX,
    SGLANG_SPARSE_VAL_XOR_SUFFIX,
    AnchorFullSyncRequired,
    SparseTensorDelta,
    VersionedDeltaRing,
    ZipSRSparseWeightPatch,
    apply_vllm_sparse_patch,
    build_vllm_sparse_patch_payload,
    build_vllm_sparse_weight_patches,
    check_sparse_plannable,
    encode_sglang_sparse_named_tensors,
    sglang_zipsr_sparse_weight_loader,
)
from zipsr_adamw.runtime.rlvr_sync import ZipSRWeightSync
from zipsr_adamw.runtime.tensor_bucket import (
    FlattenedTensorMetadata,
    ZipSRFlattenedTensorBucket,
    pack_flattened_bucket_payloads,
)


def _install_fake_sglang_bucket(
    monkeypatch: pytest.MonkeyPatch,
    ser_log: list[Any],
    *,
    multi_dtypes: bool = True,
) -> None:
    class _FakeBucket:
        supports_multi_dtypes = multi_dtypes

        def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
            self._inner = ZipSRFlattenedTensorBucket(named_tensors=named_tensors)

        def get_flattened_tensor(self) -> torch.Tensor:
            return self._inner.get_flattened_tensor()

        def get_metadata(self) -> list[FlattenedTensorMetadata]:
            return self._inner.get_metadata()

    class _FakeSerializer:
        @staticmethod
        def serialize(obj: Any, output_str: bool = True) -> str:
            assert output_str is True
            ser_log.append(obj)
            return f"SER_{len(ser_log)}"

    for nm in (
        "sglang",
        "sglang.srt",
        "sglang.srt.weight_sync",
        "sglang.srt.weight_sync.tensor_bucket",
        "sglang.srt.utils",
    ):
        monkeypatch.setitem(sys.modules, nm, types.ModuleType(nm))
    sys.modules["sglang.srt.weight_sync.tensor_bucket"].FlattenedTensorBucket = _FakeBucket  # type: ignore[attr-defined]
    sys.modules["sglang.srt.utils"].MultiprocessingSerializer = _FakeSerializer  # type: ignore[attr-defined]


def test_version_and_python314_classifier() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert len(zipsr_adamw.__all__) == 14
    pyproj = Path(__file__).resolve().parents[2] / "pyproject.toml"
    txt = pyproj.read_text(encoding="utf-8")
    assert 'version = "0.2.8.post1"' in txt
    assert '"Programming Language :: Python :: 3.14"' in txt


def test_breaking1_bucket_serializes_data_dict_and_per_rank_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ser_log: list[Any] = []
    _install_fake_sglang_bucket(monkeypatch, ser_log)

    t0 = torch.arange(8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="num_ranks"):
        pack_flattened_bucket_payloads([("w", t0)], num_ranks=0)

    payloads_1, _ka1, used_sg1 = pack_flattened_bucket_payloads(
        [("w", t0)], prefer_sglang=True, serialize=True
    )
    assert used_sg1 is True
    assert payloads_1 == ["SER_1"]
    assert isinstance(ser_log[0], dict)
    assert isinstance(ser_log[0]["flattened_tensor"], torch.Tensor)
    assert isinstance(ser_log[0]["metadata"], list)

    ser_log.clear()
    payloads_4, _ka4, used_sg4 = pack_flattened_bucket_payloads(
        [("w", t0)], prefer_sglang=True, serialize=True, num_ranks=4, per_rank_list=True
    )
    assert used_sg4 is True
    assert payloads_4 == [["SER_1", "SER_2", "SER_3", "SER_4"]]
    assert len(ser_log) == 4
    assert all(isinstance(item, dict) and "flattened_tensor" in item for item in ser_log)

    raw_4, _ka_raw, used_sg_raw = pack_flattened_bucket_payloads(
        [("w", t0)], prefer_sglang=False, serialize=False, num_ranks=3
    )
    assert used_sg_raw is False
    assert len(raw_4) == 1 and len(raw_4[0]) == 3
    assert all(isinstance(x, dict) and "metadata" in x for x in raw_4[0])


def test_drift3_sglang_byte_numel_metadata_and_reconstruct() -> None:
    t_bf16 = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    t_f32 = torch.linspace(0.0, 1.0, 4, dtype=torch.float32)
    t_empty = torch.empty((0, 4), dtype=torch.bfloat16)

    bk_elem = ZipSRFlattenedTensorBucket(
        [("a", t_bf16), ("b", t_f32), ("e", t_empty)], sglang_byte_numel=False
    )
    m_elem = bk_elem.get_metadata()
    assert [m.numel for m in m_elem] == [6, 4, 0]
    m_sg_conv = bk_elem.to_sglang_metadata()
    assert [m.numel for m in m_sg_conv] == [12, 16, 0]
    assert [m.end_idx - m.start_idx for m in m_sg_conv] == [12, 16, 0]

    bk_sg = ZipSRFlattenedTensorBucket(
        [("a", t_bf16), ("b", t_f32), ("e", t_empty)], sglang_byte_numel=True
    )
    assert [m.numel for m in bk_sg.get_metadata()] == [12, 16, 0]
    rec = dict(bk_sg.reconstruct_tensors())
    assert torch.equal(rec["a"], t_bf16)
    assert torch.equal(rec["b"], t_f32)
    assert rec["e"].shape == (0, 4)

    bk_emp = ZipSRFlattenedTensorBucket.empty(
        ["a", "b"], [torch.bfloat16, torch.float32], [(2, 3), (4,)], "cpu", sglang_byte_numel=True
    )
    assert [m.numel for m in bk_emp.get_metadata()] == [12, 16]

    # Mismatched byte numel must fail closed when sglang_byte_numel=True.
    with pytest.raises(ValueError, match="sglang byte numel"):
        ZipSRFlattenedTensorBucket(
            flattened_tensor=bk_elem.get_flattened_tensor(),
            metadata=m_elem,
            sglang_byte_numel=True,
        )


def test_breaking2_sglang_pure_tensor_sparse_pairs_and_fail_closed_loader() -> None:
    lin = nn.Linear(8, 4, bias=False).to(torch.bfloat16)
    orig = lin.weight.detach().clone()
    orig_i16 = orig.view(-1).view(torch.int16)

    idx = torch.tensor([0, 5, 17], dtype=torch.int32)
    new_vals_bf16 = torch.tensor([1.5, -2.25, 0.75], dtype=torch.bfloat16)
    xor_u16 = (
        orig_i16.index_select(0, idx.to(torch.int64)) ^ new_vals_bf16.view(torch.int16)
    ).view(torch.uint16)
    delta_xor = SparseTensorDelta("weight", idx, xor_u16, DELTA_MODE_XOR_U16)

    encoded = encode_sglang_sparse_named_tensors([delta_xor])
    assert [n for n, _ in encoded] == [
        f"weight{SGLANG_SPARSE_IDX_SUFFIX}",
        f"weight{SGLANG_SPARSE_VAL_XOR_SUFFIX}",
    ]
    assert all(isinstance(t, torch.Tensor) for _, t in encoded)

    # Simulate SGLang weight_updater.py:499-507,715-718 _unwrap_tensor calling .to(device) first!
    unwrapped = [(name, tensor.to(device="cpu")) for name, tensor in encoded]
    assert sglang_zipsr_sparse_weight_loader(lin, unwrapped) == 1
    expected = orig.clone()
    expected.view(-1)[idx.to(torch.int64)] = new_vals_bf16
    assert torch.equal(lin.weight, expected)

    # Overwrite pair with bfloat16 value tensor works cleanly.
    ow_vals = torch.tensor([3.0, -4.0, 5.0], dtype=torch.bfloat16)
    n_ow = sglang_zipsr_sparse_weight_loader(
        lin,
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],
    )
    assert n_ow == 1
    expected.view(-1)[idx.to(torch.int64)] = ow_vals
    assert torch.equal(lin.weight, expected)

    # Legacy direct SparseTensorDelta and 2-tuple compatibility remain intact.
    lin.weight.data.copy_(orig)
    assert sglang_zipsr_sparse_weight_loader(lin, [("weight", delta_xor)]) == 1
    lin.weight.data.copy_(orig)
    assert sglang_zipsr_sparse_weight_loader(lin, [("weight", (idx, ow_vals))]) == 1

    # Fail-closed validation MUST NOT mutate weights.
    snap = lin.weight.detach().clone()
    bad_cases: list[list[tuple[str, Any]]] = [
        [(f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx)],  # orphan idx
        [(f"weight{SGLANG_SPARSE_VAL_XOR_SUFFIX}", xor_u16)],  # orphan val
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # duplicate idx
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_XOR_SUFFIX}", xor_u16),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # xor/ow conflict
        [
            (f"missing{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"missing{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # missing param
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals.float()),
        ],  # invalid dtype
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx[:2]),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # len mismatch
        [
            ("weight", torch.zeros_like(lin.weight)),
            (f"missing{SGLANG_SPARSE_IDX_SUFFIX}", idx),
        ],  # valid dense item + bad suffix item must leave weight untouched
    ]
    for case in bad_cases:
        with pytest.raises((ValueError, KeyError, TypeError)):
            sglang_zipsr_sparse_weight_loader(lin, case)
        assert torch.equal(lin.weight, snap)


def test_breaking3_rlvr_sync_sglang_named_tensors_begin_end_and_finally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ser_log: list[Any] = []
    _install_fake_sglang_bucket(monkeypatch, ser_log)
    m = nn.ModuleDict({"w": nn.Linear(8, 8, bias=False).to(torch.bfloat16)})

    events: list[Any] = []

    class _SGv10Engine:
        def __init__(self, fail_update: bool = False) -> None:
            self.server_args = types.SimpleNamespace(tp_size=2, pp_size=2)
            self._fail = fail_update

        def begin_weight_update(self) -> None:
            events.append("begin")

        def end_weight_update(self) -> None:
            events.append("end")

        def update_weights_from_tensor(
            self,
            named_tensors: Any,
            load_format: str | None = None,
            flush_cache: bool = True,
        ) -> None:
            _ = flush_cache
            events.append(("update", named_tensors, load_format))
            if self._fail:
                raise RuntimeError("injected update error")

    sync = ZipSRWeightSync(m, _SGv10Engine(), backend="sglang", transport="colocate_ipc")
    st = sync.push_weights()
    assert st["used_sglang_flattened_bucket"] is True
    assert events[0] == "begin"
    assert events[1][0] == "update"
    assert events[1][1] == ["SER_1", "SER_2", "SER_3", "SER_4"]
    assert events[1][2] == "flattened_bucket"
    assert events[2] == "end"
    assert len(ser_log) == 4 and all(isinstance(x, dict) for x in ser_log)

    # Exception still runs end_weight_update() via finally.
    events.clear()
    sync_fail = ZipSRWeightSync(
        m, _SGv10Engine(fail_update=True), backend="sglang", transport="colocate_ipc"
    )
    with pytest.raises(RuntimeError, match="injected update error"):
        sync_fail.push_weights()
    assert events[0] == "begin" and events[-1] == "end"

    # Legacy serialized_named_tensors with tp_size=2 gets 2 per-rank payloads.
    ser_log.clear()
    leg_calls: list[Any] = []

    class _SGLegacyTP2:
        def __init__(self) -> None:
            self.server_args = types.SimpleNamespace(tp_size=2, pp_size=1)

        def update_weights_from_tensor(
            self, *, serialized_named_tensors: list[Any], load_format: str = ""
        ) -> None:
            leg_calls.append((serialized_named_tensors, load_format))

    ZipSRWeightSync(m, _SGLegacyTP2(), backend="sglang", transport="colocate_ipc").push_weights()
    assert leg_calls == [(["SER_1", "SER_2"], "flattened_bucket")]


def test_breaking3_stateless_pg_no_broadcast_vllm_wt_and_sglang_nccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = nn.ModuleDict({"w": nn.Linear(8, 8, bias=False).to(torch.bfloat16)})

    # Metadata-only StatelessProcessGroup (no .broadcast method!).
    class _MetaOnlyPG:
        @staticmethod
        def create(host: str, port: int, rank: int, world_size: int) -> _MetaOnlyPG:
            _ = (host, port, rank, world_size)
            return _MetaOnlyPG()

    for nm in (
        "sglang",
        "sglang.srt",
        "sglang.srt.distributed",
        "sglang.srt.distributed.utils",
        "vllm",
        "vllm.distributed",
        "vllm.distributed.utils",
    ):
        monkeypatch.setitem(sys.modules, nm, types.ModuleType(nm))
    sys.modules["sglang.srt.distributed.utils"].StatelessProcessGroup = _MetaOnlyPG  # type: ignore[attr-defined]
    sys.modules["vllm.distributed.utils"].StatelessProcessGroup = _MetaOnlyPG  # type: ignore[attr-defined]

    # 1) SGLang nccl_bucketed without PyNcclCommunicator must fail closed with RuntimeError (NOT AttributeError).
    class _SGDistEng:
        def init_weights_update_group(self, **kwargs: Any) -> None:
            _ = kwargs

        def update_weights_from_distributed(self, **kwargs: Any) -> None:
            _ = kwargs

    sync_sg = ZipSRWeightSync(m, _SGDistEng(), backend="sglang", transport="nccl_bucketed")
    sync_sg.init_group()
    assert not hasattr(sync_sg._group, "broadcast")
    with pytest.raises(RuntimeError, match="broadcast-capable communicator"):
        sync_sg.push_weights()

    # 2) With PyNcclCommunicator available, SGLang overlaps broadcast + dist call without deadlock.
    sg_dev_comm = types.ModuleType("sglang.srt.distributed.device_communicators")
    sg_pynccl = types.ModuleType("sglang.srt.distributed.device_communicators.pynccl")
    barrier = threading.Barrier(2, timeout=2.0)

    class _FakePyNccl:
        def __init__(self, group: Any, device: Any) -> None:
            self.group = group
            self.device = device
            self.calls = 0

        def broadcast(self, tensor: torch.Tensor, src: int = 0) -> None:
            _ = (tensor, src)
            self.calls += 1
            barrier.wait()

    sg_pynccl.PyNcclCommunicator = _FakePyNccl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.device_communicators", sg_dev_comm)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.distributed.device_communicators.pynccl", sg_pynccl
    )

    class _SGDistBarrierEng:
        def init_weights_update_group(self, **kwargs: Any) -> None:
            _ = kwargs

        def update_weights_from_distributed(self, **kwargs: Any) -> None:
            _ = kwargs
            barrier.wait()

    sync_sg_ok = ZipSRWeightSync(
        m, _SGDistBarrierEng(), backend="sglang", transport="nccl_bucketed"
    )
    sync_sg_ok.init_group()
    assert isinstance(sync_sg_ok._group, _FakePyNccl)
    sync_sg_ok.push_weights()
    assert sync_sg_ok._group.calls == 1

    # 3) vLLM v0.35.0 WeightTransferEngine duck protocol takes precedence.
    wt_events: list[str] = []

    class _FakeWTEngine:
        def start_weight_update(self) -> None:
            wt_events.append("start")

        def update_weights(self, meta: list[dict[str, Any]], payload: torch.Tensor) -> None:
            _ = payload
            wt_events.append(f"update:{len(meta)}")

        def finish_weight_update(self) -> None:
            wt_events.append("finish")

    class _VLLMv035Eng:
        def init_weight_transfer_engine(self, cfg: dict[str, Any]) -> _FakeWTEngine:
            wt_events.append(f"init:{cfg['backend']}")
            return _FakeWTEngine()

    sync_v35 = ZipSRWeightSync(m, _VLLMv035Eng(), backend="vllm_v1", transport="nccl_bucketed")
    sync_v35.init_group()
    sync_v35.push_weights()
    assert wt_events == ["init:nccl", "start", "update:1", "finish"]

    # 4) Legacy vLLM collective_rpc mock with metadata-only StatelessProcessGroup does not raise AttributeError.
    rpc_calls: list[str] = []

    class _VLLMLegacyEng:
        def collective_rpc(self, name: str, args: tuple[Any, ...] = ()) -> None:
            _ = args
            rpc_calls.append(name)

    sync_vleg = ZipSRWeightSync(m, _VLLMLegacyEng(), backend="vllm_v1", transport="nccl_bucketed")
    sync_vleg.init_group()
    sync_vleg.push_weights()
    assert rpc_calls == ["init_weight_update_group", "update_weights_bucket"]


def test_drift1_and_drift2_sparse_plannable_and_weight_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DRIFT #1: new blocked tokens, use_load_plan=False MoE guard, model duck attrs.
    for bk in ("ROCM_AITER_MOE", "CUSTOM_EPLB", "ONLINE_QUANT_FP8"):
        ok, reason = check_sparse_plannable(bk, is_moe=False)
        assert not ok and "repacked_moe_backend" in reason

    ok_ulp, reason_ulp = check_sparse_plannable("TRITON", is_moe=True, use_load_plan=False)
    assert not ok_ulp and reason_ulp == "use_load_plan_required_for_moe"
    assert check_sparse_plannable("TRITON", is_moe=True, use_load_plan=True)[0] is True

    ring = VersionedDeltaRing(capacity=4)
    idx = torch.tensor([0, 3], dtype=torch.int32)
    val = torch.tensor([0x3F80, 0x4000], dtype=torch.int16).view(torch.uint16)
    p = SparseTensorDelta("w", idx, val, DELTA_MODE_OVERWRITE_U16)
    ring.push([p])
    assert ring.plan_sync(0, moe_backend="TRITON", is_moe=True, use_load_plan=False)[0] == (
        "anchor_full_sync"
    )
    assert ring.plan_sync(0, moe_backend="TRITON", is_moe=True, use_load_plan=True)[0] == (
        "sparse_deltas"
    )

    with pytest.raises(AnchorFullSyncRequired, match="use_load_plan_required_for_moe"):
        build_vllm_sparse_patch_payload([p], moe_backend="TRITON", is_moe=True, use_load_plan=False)
    with pytest.raises(AnchorFullSyncRequired, match="use_load_plan_required_for_moe"):
        apply_vllm_sparse_patch({}, {}, moe_backend="TRITON", is_moe=True, use_load_plan=False)

    assert not check_sparse_plannable(
        "TRITON", is_moe=True, model=types.SimpleNamespace(enable_eplb=True)
    )[0]
    assert not check_sparse_plannable(
        "TRITON", is_moe=True, model=types.SimpleNamespace(quantizes_on_load=True)
    )[0]

    # Delegate to mocked vllm.model_executor.model_loader.reload.plan.check_sparse_plannable.
    for nm in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.plan",
        "vllm.distributed",
        "vllm.distributed.weight_transfer",
        "vllm.distributed.weight_transfer.sparse_nccl_engine",
    ):
        monkeypatch.setitem(sys.modules, nm, types.ModuleType(nm))

    sys.modules["vllm.model_executor.model_loader.reload.plan"].check_sparse_plannable = (  # type: ignore[attr-defined]
        lambda _m: (False, "layout_mutated")
    )
    ok_v, reason_v = check_sparse_plannable("TRITON", is_moe=True, model=object())
    assert not ok_v and "layout_mutated" in reason_v

    sys.modules["vllm.model_executor.model_loader.reload.plan"].check_sparse_plannable = (  # type: ignore[attr-defined]
        lambda _m: True
    )
    assert check_sparse_plannable("TRITON", is_moe=True, model=object())[0] is True

    # DRIFT #2: build_vllm_sparse_weight_patches validates full_shape/bounds & uses native class.
    with pytest.raises(KeyError, match="full_shape"):
        build_vllm_sparse_weight_patches([p], {}, layout=CHECKPOINT_LAYOUT)
    with pytest.raises(ValueError, match="Negative dimension"):
        build_vllm_sparse_weight_patches([p], {"w": (-1, 4)})
    with pytest.raises(ValueError, match="out of bounds"):
        build_vllm_sparse_weight_patches([p], {"w": (1, 3)})
    with pytest.raises(ValueError, match="zero-element"):
        build_vllm_sparse_weight_patches([p], {"w": (0, 4)})

    @dataclass(frozen=True)
    class _NativePatch:
        name: str
        indices: torch.Tensor
        values: torch.Tensor
        full_shape: tuple[int, ...]

    sys.modules[
        "vllm.distributed.weight_transfer.sparse_nccl_engine"
    ].SparseWeightPatch = _NativePatch  # type: ignore[attr-defined]
    native_out = build_vllm_sparse_weight_patches([p], {"w": (2, 4)})
    assert len(native_out) == 1 and isinstance(native_out[0], _NativePatch)
    assert native_out[0].full_shape == (2, 4)

    # Remove mock to confirm pure-ZipSR fallback dataclass.
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.weight_transfer.sparse_nccl_engine",
        types.ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine"),
    )
    fb_out = build_vllm_sparse_weight_patches([p], {"w": (2, 4)})
    assert len(fb_out) == 1 and isinstance(fb_out[0], ZipSRSparseWeightPatch)
    assert fb_out[0].values.dtype == torch.bfloat16
