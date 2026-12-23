"""CPU tests for Task B1 VersionedDeltaRing, vLLM/SGLang bridges, and delta_epilogue ref."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_FP32_MASTER
from zipsr_adamw.kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    allocate_delta_buffers,
    launch_zipsr_delta_epilogue_step,
)
from zipsr_adamw.runtime.delta_sync import (
    CHECKPOINT_LAYOUT,
    REPACKED_MOE_LAYOUT,
    AnchorFullSyncRequired,
    SparseTensorDelta,
    VersionedDeltaRing,
    apply_vllm_sparse_patch,
    apply_xor_delta_inplace,
    build_vllm_sparse_patch_payload,
    check_sparse_plannable,
    compress_delta_zstd1,
    decompress_delta_zstd1,
    sglang_zipsr_sparse_weight_loader,
)


def _init_cpu_state(n_el: int) -> dict[str, Any]:
    return {
        "step": 0,
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32),
    }


def test_delta_ring_contiguity_eviction_overflow_and_layout_guard() -> None:
    ring = VersionedDeltaRing(capacity=2)
    p0 = SparseTensorDelta(
        "w", torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.uint16)
    )
    ring.push([p0])  # 0 -> 1
    ring.push([p0])  # 1 -> 2
    assert ring.plan_sync(2) == ("noop", ())
    kind, seq = ring.plan_sync(0)
    assert kind == "sparse_deltas" and [r.to_ver for r in seq] == [1, 2]

    # Push 2 -> 3 evicts 0 -> 1; worker at 0 must fall back to AnchorFullSync.
    ring.push([p0])
    assert ring.plan_sync(0) == ("anchor_full_sync", ())
    kind_ok, seq_ok = ring.plan_sync(1)
    assert kind_ok == "sparse_deltas" and [r.to_ver for r in seq_ok] == [2, 3]

    # Overflow record triggers AnchorFullSync even when version is contiguous.
    ring.push([p0], overflow=True)
    assert ring.plan_sync(3) == ("anchor_full_sync", ())

    # Repacked MoE backends fail closed (NVIDIA-NeMo/RL#5846 guard).
    ring.push([p0])  # 4 -> 5 (clean, non-overflow)
    for bk in ("FLASHINFER_CUTEDSL", "FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "MARLIN"):
        ok, _ = check_sparse_plannable(bk, is_moe=True)
        assert not ok
        assert ring.plan_sync(4, moe_backend=bk, is_moe=True) == ("anchor_full_sync", ())
    assert not check_sparse_plannable(layout=REPACKED_MOE_LAYOUT)[0]
    assert check_sparse_plannable("TRITON", is_moe=True, layout=CHECKPOINT_LAYOUT)[0]


def test_overwrite_and_xor_reconstruction_plus_vllm_sglang_bridges() -> None:
    torch.manual_seed(0)
    w0 = (torch.randn(512) * 0.05).to(torch.bfloat16)
    g0 = (torch.randn(512) * 0.02).to(torch.bfloat16)

    # OVERWRITE_U16 round-trip
    w_ov = w0.clone()
    buf_ov = allocate_delta_buffers(512, "cpu")
    st_ov = _init_cpu_state(512)
    backend = launch_zipsr_delta_epilogue_step(
        w_ov,
        g0,
        st_ov,
        buf_ov,
        lr=1e-2,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        delta_mode=DELTA_MODE_OVERWRITE_U16,
        use_triton=False,
    )
    assert backend == "cpu_ref"
    cnt_ov, ovf_ov = buf_ov.read_count_and_overflow()
    assert not ovf_ov and cnt_ov > 0
    patch_ov = SparseTensorDelta(
        "w", buf_ov.idx_i32[:cnt_ov], buf_ov.val_u16[:cnt_ov], DELTA_MODE_OVERWRITE_U16
    )
    payload = build_vllm_sparse_patch_payload([patch_ov])
    w_worker = w0.clone()
    assert apply_vllm_sparse_patch({"w": w_worker}, payload) == cnt_ov
    assert torch.equal(w_worker, w_ov)

    # Repacked MoE raises AnchorFullSyncRequired on build and apply.
    with pytest.raises(AnchorFullSyncRequired):
        build_vllm_sparse_patch_payload([patch_ov], moe_backend="FLASHINFER_CUTEDSL", is_moe=True)
    with pytest.raises(AnchorFullSyncRequired):
        apply_vllm_sparse_patch(
            {"w": w_worker}, payload, moe_backend="FLASHINFER_TRTLLM", is_moe=True
        )

    # XOR_U16 round-trip + vLLM overwrite materialization + SGLang custom loader
    w_xr = w0.clone()
    buf_xr = allocate_delta_buffers(512, "cpu")
    launch_zipsr_delta_epilogue_step(
        w_xr,
        g0,
        _init_cpu_state(512),
        buf_xr,
        lr=1e-2,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        delta_mode=DELTA_MODE_XOR_U16,
        use_triton=False,
    )
    cnt_xr, ovf_xr = buf_xr.read_count_and_overflow()
    assert not ovf_xr and cnt_xr == cnt_ov
    patch_xr = SparseTensorDelta(
        "w", buf_xr.idx_i32[:cnt_xr], buf_xr.val_u16[:cnt_xr], DELTA_MODE_XOR_U16
    )
    w_xr_worker = w0.clone()
    assert apply_xor_delta_inplace(w_xr_worker, patch_xr) == cnt_xr
    assert torch.equal(w_xr_worker, w_xr)
    payload_from_xor = build_vllm_sparse_patch_payload([patch_xr], base_weights={"w": w0})
    w_mat = w0.clone()
    apply_vllm_sparse_patch({"w": w_mat}, payload_from_xor)
    assert torch.equal(w_mat, w_xr)

    # SGLang import path & custom-weight-loader contract (dense + sparse tuple)
    mod_name, fn_name = "zipsr_adamw.runtime.delta_sync:sglang_zipsr_sparse_weight_loader".split(
        ":"
    )
    loader = getattr(importlib.import_module(mod_name), fn_name)
    assert loader is sglang_zipsr_sparse_weight_loader
    m = nn.Linear(16, 32, bias=False).to(torch.bfloat16)
    m.weight.data.copy_(w0.view(32, 16))
    assert (
        loader(m, [("weight", (patch_xr.indices_i32, patch_xr.values_u16, DELTA_MODE_XOR_U16))])
        == 1
    )
    assert torch.equal(m.weight.data.view(-1), w_xr)
    assert loader(m, [("weight", w0.view(32, 16))]) == 1
    assert torch.equal(m.weight.data.view(-1), w0)

    # Fail closed on FP32 master weight mode and overflow.
    with pytest.raises(NotImplementedError, match="BF16 weight modes"):
        launch_zipsr_delta_epilogue_step(
            w0.clone(),
            g0,
            _init_cpu_state(512),
            allocate_delta_buffers(512, "cpu"),
            lr=1e-2,
            weight_mode=WEIGHT_MODE_FP32_MASTER,
            use_triton=False,
        )
    buf_tiny = allocate_delta_buffers(4, "cpu")
    launch_zipsr_delta_epilogue_step(
        w0.clone(), g0, _init_cpu_state(512), buf_tiny, lr=1e-2, use_triton=False
    )
    assert buf_tiny.read_count_and_overflow()[1] is True

    # zstd-1 round-trip helper
    raw = patch_xr.values_u16.numpy().tobytes()
    assert decompress_delta_zstd1(compress_delta_zstd1(raw)) == raw
