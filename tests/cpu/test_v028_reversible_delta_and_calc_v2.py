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
"""CPU unit tests for reversible VersionedDeltaRing (Z/65536Z) and zipsr-calc rl-fleet v2."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from zipsr_adamw.cli import calc
from zipsr_adamw.cli.calc_spec import (
    RL_SYNC_FRAMEWORKS,
    RLFleetInput,
    rl_fleet_input_from_preset,
    size_rl_fleet,
)
from zipsr_adamw.runtime.delta_sync import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_SIGNED_ULP_MOD16,
    DELTA_MODE_XOR_U16,
    AnchorFullSyncRequired,
    SparseTensorDelta,
    VersionedDeltaRing,
    apply_signed_ulp_delta_inplace,
    bf16_to_mono_u16,
    build_vllm_sparse_patch_payload,
    coalesce_signed_delta_patches,
    compute_signed_ulp_delta,
    encode_sglang_sparse_named_tensors,
    invert_signed_delta_mod16,
    invert_sparse_delta,
    mono_u16_to_bf16_u16,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CALC_PATH = REPO_ROOT / "src" / "zipsr_adamw" / "cli" / "calc.py"


def _run_calc(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(CALC_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_invert_signed_delta_mod16_scalar_and_tensor() -> None:
    for val, exp in ((0, 0), (1, 0xFFFF), (0xFFFF, 1), (16, 0xFFF0), (0x8000, 0x8000)):
        assert invert_signed_delta_mod16(val) == exp
        assert ((val + invert_signed_delta_mod16(val)) & 0xFFFF) == 0

    t = torch.tensor([0, 1, 2, 16, 32768, 65535], dtype=torch.int32).to(torch.uint16)
    inv_t = invert_signed_delta_mod16(t)
    assert inv_t.dtype == torch.uint16
    assert bool((((t.to(torch.int64) + inv_t.to(torch.int64)) & 0xFFFF) == 0).all().item())

    # Full 65,536 BF16 bijection sanity.
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    assert torch.equal(mono_u16_to_bf16_u16(bf16_to_mono_u16(all_u16)), all_u16)


def test_versioned_delta_ring_rollback_and_coalesce_signed_deltas() -> None:
    g = torch.Generator().manual_seed(12345)
    n = 2048
    u0 = torch.randint(0, 65536, (n,), generator=g, dtype=torch.int32)
    # Deterministic edge patterns including +0/-0, subnormal carry, cross-exp, Inf, NaN.
    edges = [
        (0x0000, 0x8000),
        (0x8000, 0x0000),
        (0x007F, 0x0080),
        (0x3F7F, 0x3F80),
        (0x3F80, 0x3F7F),
        (0x7F7F, 0x7F80),
        (0x7F80, 0xFF80),
        (0x7F80, 0x7FC1),
        (0x4000, 0xC000),
    ]

    m0 = bf16_to_mono_u16(u0.to(torch.uint16)).to(torch.int64)
    r1 = torch.rand((n,), generator=g)
    m1 = torch.where(r1 < 0.05, (m0 + 1) & 0xFFFF, m0)
    m1 = torch.where((r1 >= 0.05) & (r1 < 0.10), (m1 - 1) & 0xFFFF, m1)
    m1 = torch.where((r1 >= 0.10) & (r1 < 0.12), (m1 + 77) & 0xFFFF, m1)
    u1 = mono_u16_to_bf16_u16(m1.to(torch.int32)).to(torch.int32)

    m2 = torch.where(r1 < 0.05, (m1 - 1) & 0xFFFF, m1)  # exact +1/-1 cancel!
    m2 = torch.where((r1 >= 0.05) & (r1 < 0.07), (m2 + 1) & 0xFFFF, m2)
    m2 = torch.where((r1 >= 0.10) & (r1 < 0.12), (m2 - 77) & 0xFFFF, m2)  # escape cancel!
    u2 = mono_u16_to_bf16_u16(m2.to(torch.int32)).to(torch.int32)

    m3 = (m2 + torch.where(r1 > 0.98, 3, 0)) & 0xFFFF
    u3 = mono_u16_to_bf16_u16(m3.to(torch.int32)).to(torch.int32)

    for i, (a, b) in enumerate(edges):
        u0[i] = a
        u1[i] = b
        u2[i] = a  # deliberate revert in step 2
        u3[i] = a

    w0, w1, w2, w3 = [u.to(torch.uint16).view(torch.bfloat16) for u in (u0, u1, u2, u3)]
    ring = VersionedDeltaRing(capacity=4)
    p1 = compute_signed_ulp_delta("w", w0, w1)
    p2 = compute_signed_ulp_delta("w", w1, w2)
    p3 = compute_signed_ulp_delta("w", w2, w3)
    ring.push([p1])
    ring.push([p2])
    ring.push([p3])

    # Partial rollback 3 -> 1 in-place must recover exact W1 bits.
    live = w3.clone()
    inv_3_to_1 = ring.rollback_to(1, target_params={"w": live})
    assert len(inv_3_to_1) == 2
    assert torch.equal(live.view(torch.uint16), w1.view(torch.uint16))

    # Full rollback 3 -> 0 in-place must recover exact W0 bits (max|dW| == 0.0).
    live_full = w3.clone()
    inv_3_to_0 = ring.rollback_to(0, target_params={"w": live_full})
    assert len(inv_3_to_0) == 3
    assert torch.equal(live_full.view(torch.uint16), w0.view(torch.uint16))
    fin = torch.isfinite(live_full) & torch.isfinite(w0)
    assert float((live_full[fin].float() - w0[fin].float()).abs().max().item()) == 0.0

    # No-op rollback.
    assert ring.rollback_to(3) == ()

    # Coalesce [0, 3] without W_old: exact +1/-1 and escape cancellation + 0-ULP parity.
    merged = ring.coalesce_signed_deltas(0, 3)
    assert merged.from_ver == 0 and merged.to_ver == 3
    assert merged.cancelled_count >= len(edges)
    assert merged.surviving_count + merged.cancelled_count == merged.unique_entries
    assert 0.0 < merged.cancellation_rate < 1.0
    w_merged = w0.clone()
    for p in merged.patches:
        apply_signed_ulp_delta_inplace(w_merged, p)
    assert torch.equal(w_merged.view(torch.uint16), w3.view(torch.uint16))

    # Materialize signed delta with base_weights through vLLM payload helper.
    vllm_pl = build_vllm_sparse_patch_payload([p1], base_weights={"w": w0})
    w_mat = w0.clone()
    idx_v, val_v = vllm_pl["w"]
    w_mat.view(-1).index_copy_(0, idx_v.to(torch.int64), val_v)
    assert torch.equal(w_mat.view(torch.uint16), w1.view(torch.uint16))

    # SGLang suffix encoding rejects non-legacy signed mode fail-closed.
    with pytest.raises(ValueError, match="Unsupported delta_mode"):
        encode_sglang_sparse_named_tensors([p1])

    # Boundary & fail-closed checks on VersionedDeltaRing.
    with pytest.raises(ValueError):
        ring.rollback_to(-1)
    with pytest.raises(ValueError):
        ring.rollback_to(4)
    with pytest.raises(ValueError):
        ring.rollback_to(1, current_version=0)
    with pytest.raises(ValueError):
        ring.coalesce_signed_deltas(-1, 2)
    with pytest.raises(ValueError):
        ring.coalesce_signed_deltas(2, 1)
    with pytest.raises(ValueError):
        ring.coalesce_signed_deltas(0, 4)

    # Evicted and overflowed spans raise AnchorFullSyncRequired.
    tiny = VersionedDeltaRing(capacity=1)
    tiny.push([p1])
    tiny.push([p2])
    with pytest.raises(AnchorFullSyncRequired):
        tiny.rollback_to(0)
    with pytest.raises(AnchorFullSyncRequired):
        tiny.coalesce_signed_deltas(0, 2)

    ovf_ring = VersionedDeltaRing(capacity=3)
    ovf_ring.push([p1])
    ovf_ring.push([p2], overflow=True)
    with pytest.raises(AnchorFullSyncRequired):
        ovf_ring.rollback_to(0)
    with pytest.raises(AnchorFullSyncRequired):
        ovf_ring.coalesce_signed_deltas(0, 2)

    # Non-reversible OVERWRITE_U16 fails closed on invert/rollback/coalesce.
    ow = SparseTensorDelta(
        "w",
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0x3F80], dtype=torch.uint16),
        DELTA_MODE_OVERWRITE_U16,
    )
    with pytest.raises(ValueError, match="Cannot invert"):
        invert_sparse_delta(ow)
    ow_ring = VersionedDeltaRing(capacity=2)
    ow_ring.push([ow])
    with pytest.raises(ValueError, match="Cannot invert"):
        ow_ring.rollback_to(0)
    with pytest.raises(ValueError):
        coalesce_signed_delta_patches([ow])

    # XOR_U16 self-inverse check.
    xr = SparseTensorDelta(
        "w",
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0x00FF], dtype=torch.uint16),
        DELTA_MODE_XOR_U16,
    )
    inv_xr = invert_sparse_delta(xr)
    assert inv_xr.delta_mode == DELTA_MODE_XOR_U16
    assert torch.equal(inv_xr.values_u16, xr.values_u16)
    assert p1.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16


def test_rl_fleet_v2_expcond_wire_and_framework_w_old_accounting() -> None:
    # 1.72B -> 14.41575 MB (~14.4 MB), 7.0B -> 58.66875 MB (~58.7 MB), 750B -> 6.285938 GB (~6.3 GB).
    r_1p7 = size_rl_fleet(
        rl_fleet_input_from_preset(
            "qwen3-1.7b",
            optimizer_mode="zipsr_kahan",
            sync_mode="zdr1_ulp1_expcond",
            sync_framework="zipsr",
            inter_island_bw_gbps=10.0,
        )
    )
    assert math.isclose(r_1p7.delta_sync_mb, 14.42, abs_tol=0.05)
    assert r_1p7.framework_w_old_host_gb == 0.0
    assert r_1p7.framework_hbm_diff_scan_gb == 0.0
    assert math.isclose(r_1p7.saved_w_old_host_gb_vs_verl, 3.44, abs_tol=0.01)

    r_7b = size_rl_fleet(
        rl_fleet_input_from_preset(
            "qwen2.5-7b",
            optimizer_mode="zipsr_kahan",
            sync_mode="zdr1_ulp1_expcond",
            sync_framework="verl",
            inter_island_bw_gbps=10.0,
        )
    )
    assert math.isclose(r_7b.delta_sync_mb, 58.67, abs_tol=0.05)
    assert math.isclose(r_7b.framework_w_old_host_gb, 14.0, abs_tol=0.01)
    assert math.isclose(r_7b.framework_hbm_diff_scan_gb, 14.0, abs_tol=0.01)
    assert r_7b.saved_w_old_host_gb_vs_verl == 0.0

    r_750b = size_rl_fleet(
        rl_fleet_input_from_preset(
            "glm53-750b",
            optimizer_mode="zipsr_kahan",
            sync_mode="zdr1_ulp1_expcond",
            sync_framework="prime-rl",
        )
    )
    assert math.isclose(r_750b.delta_sync_gb, 6.285938, abs_tol=1e-4)
    assert math.isclose(r_750b.framework_w_old_host_gb, 1500.0, abs_tol=0.01)
    assert math.isclose(r_750b.framework_hbm_diff_scan_gb, 3000.0, abs_tol=0.01)

    # All 6 frameworks are represented and validated.
    expected_fws = {"zipsr", "verl", "slime", "prime-rl", "vllm", "sglang"}
    assert set(RL_SYNC_FRAMEWORKS.keys()) == expected_fws
    assert set(r_750b.framework_comparison.keys()) == expected_fws
    assert r_750b.framework_comparison["slime"]["w_old_host_gb"] == 1500.0
    assert r_750b.framework_comparison["vllm"]["w_old_host_gb"] == 0.0
    assert r_750b.framework_comparison["sglang"]["w_old_host_gb"] == 0.0

    with pytest.raises(ValueError, match="Unknown sync_framework"):
        size_rl_fleet(RLFleetInput(sync_framework="invalid_fw"))

    # CLI JSON & table output + zero-torch import check + HTML sync.
    proc_json = _run_calc(
        "rl-fleet",
        "--preset",
        "qwen3-1.7b",
        "--sync-mode",
        "zdr1_ulp1_expcond",
        "--sync-framework",
        "verl",
        "--format",
        "json",
    )
    assert proc_json.returncode == 0, proc_json.stderr
    payload = json.loads(proc_json.stdout)
    assert payload["sync_mode"] == "zdr1_ulp1_expcond"
    assert payload["sync_framework"] == "verl"
    assert math.isclose(payload["delta_sync_mb"], 14.42, abs_tol=0.05)

    proc_tbl = _run_calc(
        "rl-fleet",
        "--preset",
        "qwen2.5-7b",
        "--sync-mode",
        "zdr1_ulp1_expcond",
        "--sync-framework",
        "slime",
        "--format",
        "table",
    )
    assert proc_tbl.returncode == 0, proc_tbl.stderr
    assert "W_old Shadow" in proc_tbl.stdout
    assert "58.67 MB" in proc_tbl.stdout

    spec = calc.export_rl_fleet_spec()
    assert spec["schema_version"] == "zipsr_calc.rl_fleet.v2"
    ok, msg = calc.check_html_sync()
    assert ok, msg
