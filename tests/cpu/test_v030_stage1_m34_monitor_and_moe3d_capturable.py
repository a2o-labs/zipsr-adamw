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
"""CPU regression suite for `v0.3.0.dev1` Stage 1 (`M3.4` monitor + MoE3D capturable)."""

from __future__ import annotations

import contextlib
import importlib.abc
import math
import re
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.distributed.expert_pager import ExpertPagedZipSR
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.kernels.triton_moe3d import (
    _MOE3D_CUSTOM_OP_MODE,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
    step_moe3d_cpu_ref,
)
from zipsr_adamw.monitor import (
    MONITOR_METRIC_KEYS,
    MONITOR_NUM_METRICS,
    CallbackSink,
    PrometheusOTelSink,
    WandBSink,
    ZipSRMonitor,
)
from zipsr_adamw.optim import ZipSRAdamW

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"


@contextlib.contextmanager
def _forbid_tensor_item() -> Iterator[None]:
    orig_item = torch.Tensor.item

    def _boom(self: torch.Tensor) -> Any:
        raise AssertionError(
            f"Forbidden Tensor.item() host sync on tensor shape={tuple(self.shape)}"
        )

    torch.Tensor.item = _boom  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]


@contextlib.contextmanager
def _poison_modules(names: set[str]) -> Iterator[None]:
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in names}

    class _Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname.split(".")[0] in names:
                raise ImportError(f"poisoned optional dep: {fullname}")
            return None

    blocker = _Blocker()
    sys.meta_path[:0] = [blocker]
    try:
        yield
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
        for k, v in saved.items():
            sys.modules[k] = v


def test_monitor_ring_geometry_zero_item_and_wrap_around() -> None:
    expected_keys = (
        "zipsr/sub_ulp_update_ratio",
        "zipsr/cautious_active_rate",
        "zipsr/m_scale_log_mean",
        "zipsr/v_scale_log_mean",
        "zipsr/lagged_clip_triggered",
        "zipsr/hsdp_hash_drift_flag",
        "zipsr/cold_expert_skip_ratio",
        "zipsr/nonfinite_step_flag",
        "zipsr/step_weight_flip_ratio",
        "zipsr/delta_overflow_block_ratio",
        "zipsr/anchor_staleness_lambda",
        "zipsr/reserved_slot_11",
        "zipsr/reserved_slot_12",
        "zipsr/reserved_slot_13",
        "zipsr/reserved_slot_14",
        "zipsr/reserved_slot_15",
    )
    assert MONITOR_NUM_METRICS == 16
    assert MONITOR_METRIC_KEYS == expected_keys

    sink_rows: list[tuple[int, dict[str, float]]] = []
    mon = ZipSRMonitor(
        device="cpu",
        ring_capacity=256,
        flush_every=50,
        sinks=[CallbackSink(lambda row, step: sink_rows.append((step, row)))],
    )
    assert tuple(mon.ring.shape) == (256, 16)
    assert mon.ring.dtype is torch.float32
    assert mon.ring_nbytes() == 16384
    assert tuple(mon.counts.shape) == (256, 16)
    assert tuple(mon.step_ids.shape) == (256,)
    assert tuple(mon.cursor.shape) == (1,)

    # Zero .item() calls across begin_step, slot_tensors, record_metrics, record_step_stats_from_tensors.
    with _forbid_tensor_item():
        flushed_periodic: list[dict[str, float]] = []
        for s in range(1, 301):
            step_t = torch.tensor(s, dtype=torch.int64)
            mon.begin_step(step_t)
            ring_ref, cnt_ref, slot_t = mon.slot_tensors(step_t)
            assert ring_ref is mon.ring and cnt_ref is mon.counts
            assert slot_t.dtype is torch.int64
            mon.record_metrics(
                sub_ulp_update_ratio=torch.tensor(0.25),
                cautious_active_rate=torch.tensor(0.5),
                hsdp_hash_drift_flag=torch.tensor(0.0),
                step_weight_flip_ratio=torch.tensor(0.03),
            )
            mon.record_step_stats_from_tensors(
                m_scale=torch.tensor([0.1, 10.0]),
                v_scale=torch.tensor([0.01, 1.0]),
                active_mask=torch.tensor([1, 0, 1, 0], dtype=torch.uint8),
                lr_scale=torch.tensor(0.5 if s % 5 == 0 else float("nan") if s == 299 else 1.0),
            )
            rows = mon.maybe_flush(s)
            if s % 50 == 0:
                assert len(rows) == 50, f"step={s} flushed {len(rows)} rows"
                flushed_periodic.extend(rows)
            else:
                assert rows == []

    drained = mon.drain()
    assert drained == []
    assert len(flushed_periodic) == 300
    assert len(sink_rows) == 300
    steps_seen = [int(r["step"]) for r in flushed_periodic]
    assert steps_seen == list(range(1, 301))

    row5 = flushed_periodic[4]
    assert math.isclose(row5["zipsr/sub_ulp_update_ratio"], 0.25, rel_tol=1e-6)
    assert math.isclose(row5["zipsr/cautious_active_rate"], 0.5, rel_tol=1e-6)
    assert math.isclose(row5["zipsr/m_scale_log_mean"], 0.0, abs_tol=1e-5)
    assert math.isclose(row5["zipsr/v_scale_log_mean"], -1.0, abs_tol=1e-5)
    assert math.isclose(row5["zipsr/cold_expert_skip_ratio"], 0.5, rel_tol=1e-6)
    assert math.isclose(row5["zipsr/lagged_clip_triggered"], 1.0, rel_tol=1e-6)
    assert math.isclose(row5["zipsr/nonfinite_step_flag"], 0.0, rel_tol=1e-6)
    assert math.isclose(row5["zipsr/step_weight_flip_ratio"], 0.03, rel_tol=1e-6)
    assert math.isclose(flushed_periodic[298]["zipsr/nonfinite_step_flag"], 1.0, rel_tol=1e-6)

    # Backward-compat load_state_dict from legacy 8-column checkpoint.
    legacy_state = mon.state_dict()
    legacy_state["ring"] = legacy_state["ring"][:, :8].clone()
    legacy_state["counts"] = legacy_state["counts"][:, :8].clone()
    mon_loaded = ZipSRMonitor(device="cpu", ring_capacity=256, flush_every=50)
    mon_loaded.load_state_dict(legacy_state)
    assert tuple(mon_loaded.ring.shape) == (256, 16)
    assert float(mon_loaded.ring[:, 8:].abs().sum().item()) == 0.0
    assert torch.equal(mon_loaded.ring[:, :8], legacy_state["ring"])

    # Ring wrap-around without intermediate flushing keeps latest 256 rows in chronological order.
    mon.reset()
    sink_rows.clear()
    with _forbid_tensor_item():
        for s in range(1, 291):
            mon.begin_step(s)
            mon.record_metrics(sub_ulp_update_ratio=float(s))
    wrapped = mon.drain()
    assert len(wrapped) == 256
    assert [int(r["step"]) for r in wrapped] == list(range(35, 291))
    assert math.isclose(wrapped[-1]["zipsr/sub_ulp_update_ratio"], 290.0, rel_tol=1e-5)


def test_monitor_lazy_sinks_poisoned_and_fake_backends() -> None:
    sample_row = {
        "step": 7.0,
        "zipsr/sub_ulp_update_ratio": 0.125,
        "zipsr/cautious_active_rate": 0.75,
    }
    with _poison_modules({"wandb", "prometheus_client", "opentelemetry"}):
        wb = WandBSink(project="unit-test", prefix="train/", strict=False)
        wb.emit(sample_row, step=7)
        assert wb.dropped_rows == 1 and wb.emitted_rows == 0

        wb_strict = WandBSink(project="unit-test", strict=True)
        with pytest.raises(ImportError):
            wb_strict.emit(sample_row, step=7)

        po = PrometheusOTelSink(namespace="zipsr", mode="auto", strict=False)
        po.emit(sample_row, step=7)
        assert po.dropped_rows == 1 and po.last_values["zipsr/sub_ulp_update_ratio"] == 0.125

        po_strict = PrometheusOTelSink(namespace="zipsr", mode="prometheus", strict=True)
        with pytest.raises(ImportError):
            po_strict.emit(sample_row, step=7)

        # Verify Monitor.maybe_flush/drain never raises on non-strict missing sink packages.
        mon = ZipSRMonitor(device="cpu", flush_every=1, sinks=[wb, po])
        mon.begin_step(1)
        mon.record_metrics(sub_ulp_update_ratio=0.5)
        out = mon.drain()
        assert len(out) == 1

    # Verify fake wandb / prometheus_client / opentelemetry integrations via monkeypatched sys.modules.
    wb_calls: list[tuple[dict[str, float], int]] = []
    fake_wandb = types.SimpleNamespace(
        run=object(),
        init=lambda **kw: None,
        log=lambda payload, step: wb_calls.append((payload, step)),
    )
    prom_vals: dict[str, float] = {}

    class _FakeGauge:
        def __init__(self, name: str, _doc: str) -> None:
            self.name = name

        def set(self, val: float) -> None:
            prom_vals[self.name] = val

    fake_prom = types.SimpleNamespace(Gauge=_FakeGauge)
    otel_vals: dict[str, float] = {}

    class _FakeOtelGauge:
        def __init__(self, name: str) -> None:
            self.name = name

        def set(self, val: float) -> None:
            otel_vals[self.name] = val

    fake_otel_metrics = types.SimpleNamespace(
        get_meter=lambda _name: types.SimpleNamespace(create_gauge=lambda n: _FakeOtelGauge(n))
    )
    fake_otel = types.SimpleNamespace(metrics=fake_otel_metrics)

    saved_mods = {
        k: sys.modules.get(k)
        for k in ("wandb", "prometheus_client", "opentelemetry", "opentelemetry.metrics")
    }
    sys.modules["wandb"] = fake_wandb  # type: ignore[assignment]
    sys.modules["prometheus_client"] = fake_prom  # type: ignore[assignment]
    sys.modules["opentelemetry"] = fake_otel  # type: ignore[assignment]
    sys.modules["opentelemetry.metrics"] = fake_otel_metrics  # type: ignore[assignment]
    try:
        wb_ok = WandBSink(project="p", prefix="opt/", strict=True)
        wb_ok.emit(sample_row, step=7)
        assert wb_calls == [
            ({"opt/zipsr/sub_ulp_update_ratio": 0.125, "opt/zipsr/cautious_active_rate": 0.75}, 7)
        ]

        po_p = PrometheusOTelSink(namespace="zipsr", mode="prometheus", strict=True)
        po_p.emit(sample_row, step=7)
        assert po_p.active_backend == "prometheus"
        assert prom_vals["zipsr_sub_ulp_update_ratio"] == 0.125

        po_o = PrometheusOTelSink(namespace="zipsr", mode="otel", strict=True)
        po_o.emit(sample_row, step=7)
        assert po_o.active_backend == "otel"
        assert otel_vals["zipsr_cautious_active_rate"] == 0.75
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_moe3d_capturable_lr_scale_cold_mask_and_25_step_parity() -> None:
    torch.manual_seed(42)
    p = torch.randn((4, 16, 16), dtype=torch.bfloat16)
    state = init_moe3d_expert_state(p, device=torch.device("cpu"))
    state["step"] = torch.zeros((), dtype=torch.float32)
    lr_t = torch.tensor(5e-3, dtype=torch.float32)

    expected_steps = torch.zeros(4, dtype=torch.int64)
    # 25 steps mixing lr_scale in {1.0, 0.5, 0.0, NaN} and varying active expert masks.
    scale_seq = [1.0, 0.5, 0.0, float("nan"), 1.0] * 5
    with _forbid_tensor_item():
        for step_idx, sc in enumerate(scale_seq):
            mask = torch.tensor(
                [(step_idx + e) % 2 for e in range(4)],
                dtype=torch.uint8,
            )
            g = torch.randn_like(p)
            g[mask == 0] = 0
            p_prev = p.clone()
            mq_prev = state["m_q"].clone()
            vq_prev = state["v_q"].clone()
            ms_prev = state["m_scale"].clone()
            vs_prev = state["v_scale"].clone()
            es_prev = state["expert_steps"].clone()

            lr_scale_t = torch.tensor(sc, dtype=torch.float32)
            step_moe3d_cpu_ref(
                p,
                g,
                state,
                lr=lr_t,
                weight_decay=0.01,
                base_seed=999,
                active_expert_mask=mask,
                lr_scale=lr_scale_t,
                capturable=True,
            )

            sc_ok = math.isfinite(sc) and sc > 0.0
            for e in range(4):
                should_step = bool(mask[e] > 0) and sc_ok
                if not should_step:
                    assert torch.equal(p[e], p_prev[e])
                    assert torch.equal(state["m_q"][e], mq_prev[e])
                    assert torch.equal(state["v_q"][e], vq_prev[e])
                    assert torch.equal(state["m_scale"][e], ms_prev[e])
                    assert torch.equal(state["v_scale"][e], vs_prev[e])
                    assert torch.equal(state["expert_steps"][e], es_prev[e])
                else:
                    expected_steps[e] += 1

    assert torch.equal(state["expert_steps"], expected_steps)
    assert int(state["step"].item()) == 25
    assert all(int(x) > 0 for x in expected_steps.tolist())

    # Verify parity between non-capturable and capturable MoE3D paths at lr_scale=1.0 and 0.5.
    p_a = torch.randn((3, 16, 16), dtype=torch.bfloat16)
    p_b = p_a.clone()
    st_a = init_moe3d_expert_state(p_a, device=torch.device("cpu"))
    st_b = init_moe3d_expert_state(p_b, device=torch.device("cpu"))
    st_b["step"] = torch.zeros((), dtype=torch.float32)
    mask_p = torch.tensor([1, 0, 1], dtype=torch.uint8)
    for sc in (1.0, 0.5, 1.0):
        g_p = torch.randn_like(p_a)
        g_p[mask_p == 0] = 0
        step_moe3d_cpu_ref(
            p_a, g_p, st_a, lr=1e-2, base_seed=77, active_expert_mask=mask_p, lr_scale=sc
        )
        step_moe3d_cpu_ref(
            p_b,
            g_p,
            st_b,
            lr=torch.tensor(1e-2, dtype=torch.float32),
            base_seed=77,
            active_expert_mask=mask_p,
            lr_scale=torch.tensor(sc, dtype=torch.float32),
            capturable=True,
        )
    # Cold expert stays bit-exact; active experts match states identically and weights within <= 1 BF16 ULP
    # (non-capturable uses FP64 Python `beta ** t_e`, capturable uses FP32 Tensor `beta ** t_e` matching Triton).
    assert torch.equal(p_a[1], p_b[1])
    assert int((p_a != p_b).sum().item()) <= 1
    assert float((p_a.float() - p_b.float()).abs().max().item()) <= 0.0078125
    assert torch.equal(st_a["m_q"], st_b["m_q"])
    assert torch.equal(st_a["v_q"], st_b["v_q"])
    assert torch.equal(st_a["expert_steps"], st_b["expert_steps"])


def test_moe3d_capturable_fail_closed_guards_and_custom_op() -> None:
    p = torch.randn((4, 16, 16), dtype=torch.bfloat16)
    g = torch.randn_like(p)
    st = init_moe3d_expert_state(p, device=torch.device("cpu"))
    st["step"] = torch.zeros((), dtype=torch.float32)

    with pytest.raises(ValueError, match="sparse_pg_indexing"):
        launch_zipsr_moe3d_step(
            p,
            g,
            st,
            lr=torch.tensor(1e-3),
            sparse_pg_indexing=True,
            capturable=True,
            use_triton=False,
        )
    with pytest.raises(ValueError, match="expert_id_map"):
        launch_zipsr_moe3d_step(
            p,
            g,
            st,
            lr=torch.tensor(1e-3),
            expert_id_map=torch.arange(4, dtype=torch.int64),
            capturable=True,
            use_triton=False,
        )

    param = nn.Parameter(p.clone())
    with pytest.raises(ValueError, match="capturable=True"):
        ExpertPagedZipSR(
            [param],
            page_mode="states_only",
            pin_memory=False,
            capturable=True,
            use_triton=False,
            warn_untagged_params=False,
        )
    opt_cap = ZipSRAdamW(
        [param],
        lr=1e-3,
        capturable=True,
        expert_chunked_3d=True,
        use_triton=False,
        warn_untagged_params=False,
    )
    with pytest.raises(ValueError, match="capturable=True"):
        ExpertPagedZipSR(opt_cap, page_mode="states_only", pin_memory=False)

    # Confirm triton_op/custom_op registration returning None under FakeTensorMode.
    if hasattr(torch.library, "custom_op"):
        assert _MOE3D_CUSTOM_OP_MODE in ("triton_op", "custom_op")
        op = getattr(torch.ops.zipsr_adamw, "step_moe3d_captured", None)
        assert op is not None
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            fp = torch.empty((4, 256), dtype=torch.bfloat16)
            fg = torch.empty((4, 256), dtype=torch.bfloat16)
            fmq = torch.empty((4, 2, 64), dtype=torch.uint8)
            fms = torch.empty((4, 2), dtype=torch.float32)
            fvq = torch.empty((4, 2, 64), dtype=torch.uint8)
            fvs = torch.empty((4, 2), dtype=torch.float32)
            fk = torch.empty((1,), dtype=torch.int8)
            fmask = torch.empty((4,), dtype=torch.uint8)
            fsteps = torch.empty((4,), dtype=torch.int64)
            fmap = torch.empty((1,), dtype=torch.int64)
            fsc = torch.empty((), dtype=torch.float32)
            flr = torch.empty((), dtype=torch.float32)
            ftbl = torch.empty((32,), dtype=torch.float32)
            fsq = torch.empty((16,), dtype=torch.uint64)
            fmr = torch.empty((8,), dtype=torch.float32)
            fmc = torch.empty((8,), dtype=torch.float32)
            ret = op(
                fp,
                fg,
                fmq,
                fms,
                fvq,
                fvs,
                fk,
                fmask,
                fsteps,
                fmap,
                fsc,
                flr,
                ftbl,
                fsq,
                fmr,
                fmc,
                256,
                2,
                0.9,
                0.999,
                1e-8,
                0.0,
                0.0,
                0.15,
                0,
                4,
                1,
                True,
                False,
                True,
                True,
                True,
                False,
                7,
                ".ca",
                4,
                1,
                -1,
                -1,
            )
            assert ret is None


def test_optimizer_and_controller_monitor_wiring_zero_item() -> None:
    model = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    p_moe = nn.Parameter(torch.randn((4, 16, 16), dtype=torch.bfloat16))
    p_moe4d = nn.Parameter(torch.randn((4, 2, 8, 16), dtype=torch.bfloat16))
    mon = ZipSRMonitor(device="cpu", flush_every=50)
    opt = ZipSRAdamW(
        [
            {"params": [model.weight], "is_moe_grouped": False},
            {"params": [p_moe, p_moe4d], "is_moe_grouped": True},
        ],
        lr=torch.tensor(1e-3, dtype=torch.float32),
        min_numel=256,
        capturable=True,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        monitor=mon,
    )
    with _forbid_tensor_item():
        for _ in range(3):
            model.weight.grad = torch.randn_like(model.weight)
            g_moe = torch.randn_like(p_moe)
            g_moe[1] = 0
            p_moe.grad = g_moe
            g_moe4d = torch.randn_like(p_moe4d)
            g_moe4d[2] = 0
            p_moe4d.grad = g_moe4d
            opt.step()
    rows = mon.drain()
    assert len(rows) == 3
    assert all(math.isfinite(r["zipsr/m_scale_log_mean"]) for r in rows)
    assert opt.state[p_moe]["expert_steps"].tolist() == [3, 0, 3, 3]
    assert opt.state[p_moe4d]["expert_steps"].tolist() == [3, 3, 0, 3]

    # Controller monitor wiring for lagged_clip_triggered and nonfinite_step_flag.
    mon_c = ZipSRMonitor(device="cpu", flush_every=50)
    m_c = nn.Linear(32, 32, bias=False).to(torch.bfloat16)
    opt_c = ZipSRAdamW([m_c.weight], lr=1e-3, use_triton=False, warn_untagged_params=False)
    ctl = ZipsrEmb32StepController(
        m_c,
        opt_c,
        grad_accum=1,
        max_grad_norm=0.1,
        step_in_backward=True,
        lagged_global_clip=True,
        monitor=mon_c,
    )
    mon_c.begin_step(1)
    with ctl.microstep_context(0):
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        (m_c(x).float().sum() * 10.0).backward()
    ctl.step()
    c_rows = mon_c.drain()
    assert len(c_rows) == 1
    assert c_rows[0]["zipsr/lagged_clip_triggered"] == 1.0
    assert c_rows[0]["zipsr/nonfinite_step_flag"] == 0.0


def test_stage0_invariants_preserved_in_dev1() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    optim_lines = sum(1 for _ in (SRC_ROOT / "optim.py").open(encoding="utf-8"))
    triton_lines = sum(1 for _ in (SRC_ROOT / "kernels" / "triton_v3.py").open(encoding="utf-8"))
    # Adjusted for v0.2.2 mechanical `ruff format` (841->1017 and 732->1163, 0 logic growth).
    assert optim_lines < 1050, optim_lines
    assert triton_lines < 1200, triton_lines

    dup_hits: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"def (_unwrap_local|_is_dtensor|_unwrap_plain_tensor)\b", line):
                dup_hits.append(f"{path.name}:{lineno}")
    assert not dup_hits, dup_hits

    probe = r"""
import sys, importlib.abc
BLOCKED = {
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes",
    "trl", "verl", "torchao", "infinity", "megatrain",
    "wandb", "opentelemetry", "prometheus_client", "transformer_engine",
}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked: {fullname}")
        return None
sys.meta_path[:0] = [Blocker()]
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw
assert zipsr_adamw.__version__ == "0.2.8.post1"
bare = [m for m in sys.modules if m == "zipsr_adamw" or m.startswith("zipsr_adamw.")]
assert len(bare) == 1, bare
assert "ZipSRMonitor" in zipsr_adamw.__all__
for attr in ("MONITOR_METRIC_KEYS", "WandBSink", "PrometheusOTelSink", "CallbackSink"):
    assert attr in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, attr)
_ = zipsr_adamw.ZipSRMonitor
blocked_loaded = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
assert blocked_loaded == [], blocked_loaded
print("DEV1_LAZY_OK", len(bare), len(zipsr_adamw.__all__))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "DEV1_LAZY_OK 1" in proc.stdout

    # NEG-MM-01 and GINV-01.
    m_lin = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    with pytest.raises(ValueError):
        MuonWithZipSRAux(
            m_lin,
            muon_lr=1e-3,
            aux_lr=1e-3,
            muon_momentum_mode="4bit",  # type: ignore[arg-type]
            use_triton=False,
        )
    banned = ("polar" + "_express", "cautious" + "_muon", "muon" + "_4bit")
    hits = [
        f"{p.name}:{tok}"
        for p in SRC_ROOT.rglob("*.py")
        if "__pycache__" not in p.parts
        for tok in banned
        if tok in p.read_text(encoding="utf-8").lower()
    ]
    assert not hits, hits
