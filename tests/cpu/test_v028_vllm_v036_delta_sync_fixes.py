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
"""CPU regression tests for vLLM v0.36.0 / main (#73265) delta_sync guards."""

from __future__ import annotations

import sys
import types

import pytest

from zipsr_adamw.runtime.delta_sync import (
    check_sparse_plannable,
    compute_layout_signature,
    validate_sparse_delta_layout,
)

_V036_BLOCKED_BACKENDS = (
    "FlashInfer CuTeDSL",
    "ROCm AITER",
    "FlashInfer TRTLLM",
    "HUMMING",
    "FLYDSL",
    "MOONEP",
    "AITER_FLYDSL_MXFP4_BF16",
    "FLASHINFER_MOE_EP_CUTEDSL",
    "DEEP_GEMM",
    "DEEPGEMM",
    "MARLIN",
    "VLLM_CUTLASS",
    "HPC",
    "MONE",
    "CPU",
    "XPU",
    "OOT",
)


def test_v036_repacked_and_spaced_backends_rejected_everywhere() -> None:
    sig_ok = compute_layout_signature(["w13"], moe_backend="TRITON")
    for backend in _V036_BLOCKED_BACKENDS:
        with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
            validate_sparse_delta_layout(sig_ok, target_moe_backend=backend)
        sig_bad = compute_layout_signature(["w13"], moe_backend=backend)
        with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
            validate_sparse_delta_layout(sig_bad, target_moe_backend="TRITON")

        ok_no_moe, reason_no_moe = check_sparse_plannable(backend, is_moe=False)
        assert ok_no_moe is False and reason_no_moe.startswith("repacked_moe_backend:"), backend
        ok_moe, reason_moe = check_sparse_plannable(backend, is_moe=True)
        assert ok_moe is False and reason_moe.startswith("repacked_moe_backend:"), backend


def test_batched_triton_allowed_for_moe_with_load_plan() -> None:
    for backend in ("BATCHED_TRITON", "batched triton", "batched-triton"):
        assert check_sparse_plannable(backend, is_moe=True, use_load_plan=True) == (True, "ok")
        sig = compute_layout_signature(["w13"], moe_backend=backend)
        assert sig["moe_backend"] == "BATCHED_TRITON"
        assert validate_sparse_delta_layout(sig, target_moe_backend="BATCHED_TRITON") is True


def test_vllm_main_73265_check_sparse_plannable_none_and_router_gemm_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for nm in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.plan",
    ):
        monkeypatch.setitem(sys.modules, nm, types.ModuleType(nm))
    plan_mod = sys.modules["vllm.model_executor.model_loader.reload.plan"]

    # Upstream vLLM main (#73265) returns None on success and raises RuntimeError on failure.
    plan_mod.check_sparse_plannable = lambda _m: None  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (True, "ok")

    plan_mod.check_sparse_plannable = lambda _m: False  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (
        False,
        "vllm_check_sparse_plannable:false",
    )

    def _raise(_m: object) -> None:
        raise RuntimeError("boom")

    plan_mod.check_sparse_plannable = _raise  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (
        False,
        "vllm_check_sparse_plannable_error:RuntimeError",
    )

    plan_mod.check_sparse_plannable = lambda _m: (False, "bad")  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (
        False,
        "vllm_check_sparse_plannable:bad",
    )

    plan_mod.check_sparse_plannable = lambda _m: None  # type: ignore[attr-defined]
    assert check_sparse_plannable(
        "TRITON",
        is_moe=True,
        model=types.SimpleNamespace(allow_rocm_bf16x3_router_gemm=True),
    ) == (False, "model_allow_rocm_bf16x3_router_gemm")
