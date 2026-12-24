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
"""CPU regression tests for O(N) incremental polyak_window and span-merged weighted SWA."""

from __future__ import annotations

import math
import time
import warnings
from collections import deque

import pytest
import torch
import torch.nn as nn

import zipsr_adamw.runtime.ema.aggregators as ema_mod
from zipsr_adamw.ema import HostEDM2MultiEMA, HostPolyakEMA


def test_polyak_window_incremental_parity_drift_reset_chunked_nan_and_legacy_ckpt() -> None:
    torch.manual_seed(42)
    win = 4
    model = nn.Sequential(nn.Linear(8, 16, bias=False), nn.Linear(16, 4, bias=True))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.0)
    ema = HostPolyakEMA(
        model,
        mode="polyak_window",
        window_size=win,
        update_every=1,
        async_cpu_thread=False,
    )
    ref_dq: dict[str, deque[torch.Tensor]] = {
        n: deque(maxlen=win) for n, _ in model.named_parameters()
    }

    total_updates = win * 4 + 2
    for u in range(1, total_updates + 1):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if u == 7 and n == "0.weight":
                    p.fill_(float("nan"))
                else:
                    p.copy_(torch.randn_like(p) + float(u) * 0.25)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ran = ema.update(step=u)
        assert ran is True
        if u == 7:
            assert any("non-finite" in str(w.message) for w in caught)
            for n, p in model.named_parameters():
                if n != "0.weight":
                    ref_dq[n].append(p.detach().clone())
        else:
            for n, p in model.named_parameters():
                ref_dq[n].append(p.detach().clone())
        for n in ref_dq:
            ref_mean = torch.stack([t.float() for t in ref_dq[n]], dim=0).mean(dim=0)
            assert torch.allclose(ema.get_shadow(n), ref_mean, atol=1e-5, rtol=1e-5)

    snap_bytes = sum(t.numel() * t.element_size() for dq in ema._window_bufs.values() for t in dq)
    wsum_bytes = sum(t.numel() * t.element_size() for t in ema._window_sums.values())
    assert wsum_bytes > 0
    mem = ema.report_memory_bytes()
    assert mem["host_window_bytes"] == snap_bytes + wsum_bytes
    assert mem["gpu_persistent_bytes"] == 0

    sd = ema.state_dict()
    assert "_window_sums" not in sd
    sd_nc = dict(sd)
    sd_nc["window_bufs"] = {
        k: [t.t().contiguous().t() if t.ndim == 2 else t for t in v]
        for k, v in sd["window_bufs"].items()
    }
    if sd_nc["window_bufs"]["0.weight"]:
        assert not sd_nc["window_bufs"]["0.weight"][0].is_contiguous()
    ema2 = HostPolyakEMA(
        model, mode="polyak_window", window_size=win, update_every=1, async_cpu_thread=False
    )
    ema2.load_state_dict(sd_nc)
    assert set(ema2._window_sums.keys()) == set(ema._window_bufs.keys())
    assert all(v == 0 for v in ema2._window_inc_steps.values())
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(torch.randn_like(p) + 99.0)
            ref_dq[n].append(p.detach().clone())
    assert ema2.update(step=total_updates + 1) is True
    for n in ref_dq:
        ref_mean = torch.stack([t.float() for t in ref_dq[n]], dim=0).mean(dim=0)
        assert torch.allclose(ema2.get_shadow(n), ref_mean, atol=1e-5, rtol=1e-5)

    dcp_sd = ema2.as_dcp_stateful().state_dict()
    ema3 = HostPolyakEMA(
        model, mode="polyak_window", window_size=win, update_every=1, async_cpu_thread=False
    )
    ema3.as_dcp_stateful().load_state_dict(dcp_sd)
    for n in ref_dq:
        assert torch.equal(ema3.get_shadow(n), ema2.get_shadow(n))

    orig_max = ema_mod._MAX_SCRATCH_F32_ELEMS
    try:
        ema_mod._MAX_SCRATCH_F32_ELEMS = 17
        chunk_m = nn.Linear(8, 8, bias=False)
        ema_c = HostPolyakEMA(
            chunk_m, mode="polyak_window", window_size=3, update_every=1, async_cpu_thread=False
        )
        c_dq: deque[torch.Tensor] = deque(maxlen=3)
        for u in range(1, 10):
            t_full = torch.randn(8, 8, dtype=torch.bfloat16) + float(u)
            flat = t_full.view(-1)
            ema_c._apply_chunk_to_shadow(
                "weight",
                0,
                flat[:29],
                update_idx=u,
                is_final_chunk=False,
                full_shape=(8, 8),
                full_numel=64,
            )
            ema_c._apply_chunk_to_shadow(
                "weight",
                29,
                flat[29:],
                update_idx=u,
                is_final_chunk=True,
                full_shape=(8, 8),
                full_numel=64,
            )
            c_dq.append(t_full.float())
            ref = torch.stack(list(c_dq), dim=0).mean(dim=0)
            assert torch.allclose(ema_c.get_shadow("weight"), ref, atol=1e-5, rtol=1e-5)
        ema_c.close()
    finally:
        ema_mod._MAX_SCRATCH_F32_ELEMS = orig_max
    ema.close()
    ema2.close()
    ema3.close()


def test_polyak_window_size1_and_sub_before_add_overflow_recovery() -> None:
    m1 = nn.Linear(4, 4, bias=False)
    ema1 = HostPolyakEMA(
        m1, mode="polyak_window", window_size=1, update_every=1, async_cpu_thread=False
    )
    for val in (1e8, 1.0, 2e38, -2e38, 3.25):
        with torch.no_grad():
            m1.weight.fill_(val)
        assert ema1.update() is True
        assert torch.equal(ema1.get_shadow("weight"), torch.full((4, 4), val, dtype=torch.float32))
        assert len(ema1._window_sums) == 0
    ema1.close()

    m2 = nn.Linear(4, 4, bias=False)
    ema2 = HostPolyakEMA(
        m2, mode="polyak_window", window_size=2, update_every=1, async_cpu_thread=False
    )
    for val in (2.0e38, 1.0e38, 2.0e38):
        with torch.no_grad():
            m2.weight.fill_(val)
        assert ema2.update() is True
        assert bool(torch.isfinite(ema2.get_shadow("weight")).all())
    assert torch.allclose(ema2.get_shadow("weight"), torch.full((4, 4), 1.5e38), rtol=1e-5)

    ema2._window_sums["weight"].fill_(float("inf"))
    with torch.no_grad():
        m2.weight.fill_(4.0)
    assert ema2.update() is True
    assert ema2._window_inc_steps["weight"] == 0
    assert bool(torch.isfinite(ema2.get_shadow("weight")).all())
    assert torch.allclose(ema2.get_shadow("weight"), torch.full((4, 4), 1.0e38 + 2.0), rtol=1e-5)
    ema2.close()


@pytest.mark.parametrize("swa_weight_mode", ["uniform", "linear", "quadratic"])
def test_swa_weighted_modes_analytical_parity_and_1x_ram(swa_weight_mode: str) -> None:
    model = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    ema = HostPolyakEMA(
        model,
        mode="swa",
        swa_weight_mode=swa_weight_mode,  # type: ignore[arg-type]
        update_every=1,
        async_cpu_thread=False,
    )
    num_acc = torch.zeros_like(model.weight, dtype=torch.float32)
    den = 0.0
    for u in range(1, 10):
        val = torch.full_like(model.weight, float(u) * 0.5 + 1.0)
        with torch.no_grad():
            model.weight.copy_(val)
        assert ema.update(step=u) is True
        w = (
            1.0
            if swa_weight_mode == "uniform"
            else (float(u) if swa_weight_mode == "linear" else float(u * u))
        )
        num_acc.add_(val * w)
        den += w
        assert torch.allclose(ema.get_shadow("weight"), num_acc / den, atol=1e-5, rtol=1e-5)
    assert len(ema._window_bufs) == 0
    mem = ema.report_memory_bytes()
    assert mem["host_window_bytes"] == 0
    assert mem["gpu_persistent_bytes"] == 0

    sd = ema.state_dict()
    assert sd["swa_weight_mode"] == swa_weight_mode
    assert math.isclose(sd["swa_weight_sums"]["weight"], den, rel_tol=1e-12)
    assert sd["swa_weight_spans"]["weight"] == [[64, den]]
    ema2 = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    ema2.load_state_dict(sd)
    assert ema2.swa_weight_mode == swa_weight_mode

    dcp_sd = ema2.as_dcp_stateful().state_dict()
    ema3 = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    ema3.as_dcp_stateful().load_state_dict(dcp_sd)
    assert ema3.swa_weight_mode == swa_weight_mode
    assert ema3._swa_weight_spans["weight"] == [(64, den)]
    with torch.no_grad():
        val10 = torch.full_like(model.weight, -3.5)
        model.weight.copy_(val10)
    assert ema3.update(step=10) is True
    w10 = 1.0 if swa_weight_mode == "uniform" else (10.0 if swa_weight_mode == "linear" else 100.0)
    assert torch.allclose(
        ema3.get_shadow("weight"), (num_acc + val10 * w10) / (den + w10), atol=1e-5, rtol=1e-5
    )
    ema.close()
    ema2.close()
    ema3.close()


def test_swa_unaligned_multi_slab_spans_overflow_legacy_and_edm2_fanout() -> None:
    model = nn.Linear(8, 8, bias=False)
    with pytest.raises(ValueError, match="swa_weight_mode"):
        HostPolyakEMA(model, mode="swa", swa_weight_mode="cubic", async_cpu_thread=False)  # type: ignore[arg-type]

    for bad_mode in ("ema", "polyak_window"):
        e_nm = HostPolyakEMA(model, mode=bad_mode, update_every=1, async_cpu_thread=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mode='swa'"):
            e_nm.update(step=1, weight=2.0)
        assert e_nm.call_count == 0 and e_nm._last_step == 0 and e_nm.num_updates == 0
        e_nm.close()

    ema = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    with pytest.raises(TypeError, match="bool"):
        ema.update(step=1, weight=True)
    for bad_w in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight"):
            ema.update(step=5, weight=bad_w)
    assert ema.call_count == 0 and ema._last_step == 0 and ema.num_updates == 0

    # Overflow pre-check in update(): zero counter skew (num_updates == 1, call_count == 1).
    with torch.no_grad():
        model.weight.fill_(2.0)
    assert ema.update(step=1, weight=1e308) is True
    assert ema._swa_weight_sums["weight"] == 1e308
    # Deduplicated identical step returns False without spurious overflow.
    assert ema.update(step=1, weight=1e308) is False
    with torch.no_grad():
        model.weight.fill_(9.0)
    with pytest.raises(OverflowError, match="overflowed"):
        ema.update(step=2, weight=1e308)
    assert ema.num_updates == 1 and ema.call_count == 1 and ema._last_step == 1
    assert ema._swa_weight_sums["weight"] == 1e308
    assert ema._swa_weight_spans["weight"] == [(64, 1e308)]
    assert torch.allclose(ema.get_shadow("weight"), torch.full((8, 8), 2.0))
    ema.close()

    # Corrupt swa_weight_sums / swa_weight_spans fail closed in load_state_dict.
    ema_v = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    base_sd = ema_v.state_dict()
    for bad_ws in (123, {"weight": True}, {"weight": -1.0}, {"weight": float("inf")}):
        with pytest.raises((TypeError, ValueError)):
            ema_v.load_state_dict(dict(base_sd, swa_weight_sums=bad_ws))
    for bad_sp in (
        "bad",
        {"weight": []},
        {"weight": [[64]]},
        {"weight": [[True, 1.0]]},
        {"weight": [[32, 1.0], [32, 2.0]]},
        {"weight": [[32, 1.0]]},
        {"weight": [[64, True]]},
        {"weight": [[64, -1.0]]},
        {"weight": [[64, float("nan")]]},
    ):
        with pytest.raises((TypeError, ValueError)):
            ema_v.load_state_dict(dict(base_sd, swa_weight_spans=bad_sp))
    ema_v.close()

    # Legacy SWA checkpoint missing BOTH swa_weight_sums and swa_weight_spans with num_updates > 0.
    ema_leg = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    ema_leg.load_state_dict(
        {
            "mode": "swa",
            "decay": 0.999,
            "update_every": 1,
            "warmup_steps": 0,
            "window_size": 16,
            "num_updates": 4,
            "call_count": 4,
            "last_step": 4,
            "shadows": {"weight": torch.full((8, 8), 3.0, dtype=torch.float32)},
            "window_bufs": {},
        }
    )
    with torch.no_grad():
        model.weight.fill_(8.0)
    assert ema_leg.update(step=5) is True
    assert ema_leg._swa_weight_sums["weight"] == 5.0
    assert ema_leg._swa_weight_spans["weight"] == [(64, 5.0)]
    assert torch.allclose(ema_leg.get_shadow("weight"), torch.full((8, 8), 4.0), atol=1e-5)
    ema_leg.close()

    # Unaligned multi-slab SWA (0:20+20:64 and 0:29+29:64 with step_elems=32, initial shadow=100.0).
    orig_max = ema_mod._MAX_SCRATCH_F32_ELEMS
    try:
        ema_mod._MAX_SCRATCH_F32_ELEMS = 32
        for split in (20, 29):
            m_u = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                m_u.weight.fill_(100.0)
            ema_u = HostPolyakEMA(m_u, mode="swa", update_every=1, async_cpu_thread=False)
            for u, val in ((1, 1.0), (2, 5.0)):
                t = torch.full((64,), val)
                ema_u._apply_chunk_to_shadow(
                    "weight",
                    0,
                    t[:split],
                    update_idx=u,
                    is_final_chunk=False,
                    full_shape=(8, 8),
                    full_numel=64,
                )
                ema_u._apply_chunk_to_shadow(
                    "weight",
                    split,
                    t[split:],
                    update_idx=u,
                    is_final_chunk=True,
                    full_shape=(8, 8),
                    full_numel=64,
                )
            assert ema_u._swa_weight_sums["weight"] == 2.0
            assert ema_u._swa_weight_spans["weight"] == [(64, 2.0)]
            assert torch.allclose(ema_u.get_shadow("weight"), torch.full((8, 8), 3.0), atol=1e-6)
            ema_u.close()

        # Mixed finite + NaN across unaligned slabs (0:20 finite, 20:64 contains NaN at 25).
        m_m = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            m_m.weight.fill_(100.0)
        ema_m = HostPolyakEMA(m_m, mode="swa", update_every=1, async_cpu_thread=False)
        t1 = torch.full((64,), 1.0)
        t2 = torch.full((64,), 5.0)
        t2[25] = float("nan")
        t3 = torch.full((64,), 9.0)
        for u, t, w in ((1, t1, 2.0), (2, t2, 6.0), (3, t3, 2.0)):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                ema_m._apply_chunk_to_shadow(
                    "weight",
                    0,
                    t[:20],
                    update_idx=u,
                    is_final_chunk=False,
                    full_shape=(8, 8),
                    full_numel=64,
                    sample_weight=w,
                )
                ema_m._apply_chunk_to_shadow(
                    "weight",
                    20,
                    t[20:],
                    update_idx=u,
                    is_final_chunk=True,
                    full_shape=(8, 8),
                    full_numel=64,
                    sample_weight=w,
                )
        sh = ema_m.get_shadow("weight").view(-1)
        assert ema_m._swa_weight_sums["weight"] == 10.0
        assert ema_m._swa_weight_spans["weight"] == [(20, 10.0), (52, 4.0), (64, 10.0)]
        assert torch.allclose(
            sh[:20], torch.full((20,), (1.0 * 2.0 + 5.0 * 6.0 + 9.0 * 2.0) / 10.0), atol=1e-5
        )
        assert torch.allclose(
            sh[20:52], torch.full((32,), (1.0 * 2.0 + 9.0 * 2.0) / 4.0), atol=1e-5
        )
        assert torch.allclose(
            sh[52:], torch.full((12,), (1.0 * 2.0 + 5.0 * 6.0 + 9.0 * 2.0) / 10.0), atol=1e-5
        )
        sd_m = ema_m.state_dict()
        ema_m2 = HostPolyakEMA(m_m, mode="swa", update_every=1, async_cpu_thread=False)
        ema_m2.load_state_dict(sd_m)
        assert ema_m2._swa_weight_spans["weight"] == [(20, 10.0), (52, 4.0), (64, 10.0)]
        ema_m.close()
        ema_m2.close()
    finally:
        ema_mod._MAX_SCRATCH_F32_ELEMS = orig_max

    # HostEDM2MultiEMA round-trip covering _fanout_process_slab.
    m_e = nn.Linear(8, 8, bias=False)
    multi = HostEDM2MultiEMA(m_e, stds=(0.05, 0.10), update_every=1, async_cpu_thread=False)
    for u in range(1, 5):
        with torch.no_grad():
            m_e.weight.fill_(float(u))
        assert multi.update(step=u) is True
    sd_multi = multi.state_dict()
    multi2 = HostEDM2MultiEMA(m_e, stds=(0.05, 0.10), update_every=1, async_cpu_thread=False)
    multi2.load_state_dict(sd_multi)
    for s in (0.05, 0.10):
        assert torch.equal(
            multi2.get_ema(s).get_shadow("weight"), multi.get_ema(s).get_shadow("weight")
        )
    multi.close()
    multi2.close()


def test_report_memory_bytes_waits_under_async_thread() -> None:
    m = nn.Linear(64, 64, bias=False)
    ema = HostPolyakEMA(
        m, mode="polyak_window", window_size=4, update_every=1, async_cpu_thread=True
    )
    for u in range(1, 6):
        with torch.no_grad():
            m.weight.copy_(torch.randn_like(m.weight))
        ema.update(step=u)
        mem = ema.report_memory_bytes()
        assert mem["gpu_persistent_bytes"] == 0
        assert mem["host_window_bytes"] >= 64 * 64 * 4 * 2
    ema.close()


def test_polyak_window_incremental_scaling_regression() -> None:
    torch.manual_seed(0)
    m_small = nn.Linear(128, 128, bias=False)
    m_large = nn.Linear(128, 128, bias=False)
    ema_w4 = HostPolyakEMA(
        m_small, mode="polyak_window", window_size=4, update_every=1, async_cpu_thread=False
    )
    ema_w64 = HostPolyakEMA(
        m_large, mode="polyak_window", window_size=64, update_every=1, async_cpu_thread=False
    )

    for u in range(1, 66):
        with torch.no_grad():
            m_small.weight.fill_(float(u))
            m_large.weight.fill_(float(u))
        ema_w4.update(step=u)
        ema_w64.update(step=u)
    ema_w4._window_inc_steps["weight"] = 0
    ema_w64._window_inc_steps["weight"] = 0

    t0 = time.perf_counter()
    for u in range(66, 98):
        with torch.no_grad():
            m_small.weight.fill_(float(u))
        ema_w4.update(step=u)
        if ema_w4._window_inc_steps["weight"] >= 3:
            ema_w4._window_inc_steps["weight"] = 0
    dt_w4 = max(time.perf_counter() - t0, 1e-6)

    t1 = time.perf_counter()
    for u in range(66, 98):
        with torch.no_grad():
            m_large.weight.fill_(float(u))
        ema_w64.update(step=u)
    dt_w64 = time.perf_counter() - t1

    assert dt_w64 < dt_w4 * 10.0, f"W=64 ({dt_w64:.4f}s) scaled linearly vs W=4 ({dt_w4:.4f}s)"
    ema_w4.close()
    ema_w64.close()
