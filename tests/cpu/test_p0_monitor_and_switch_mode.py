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
"""CPU dispatch & API tests for dense EPILOGUE_MONITOR wiring and ZipSRAdamW.switch_mode()."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.kernels.step_device import EPILOGUE_MONITOR, EPILOGUE_NONE
from zipsr_adamw.core.step_dispatch import (
    _active_monitor_buffers,
    flush_mt_buckets,
    run_moe3d_step,
    try_launch_triton_single,
)
from zipsr_adamw.kernels import triton_moe3d, triton_v3
from zipsr_adamw.monitor import ZipSRMonitor
from zipsr_adamw.optim import ZipSRAdamW


def _make_dense_opt(params: list[torch.nn.Parameter], **kw: Any) -> ZipSRAdamW:
    return ZipSRAdamW(
        params,
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        warn_untagged_params=False,
        **kw,
    )


def test_active_monitor_buffers_hardened_and_moe3d_wiring() -> None:
    cpu = torch.device("cpu")
    opt = SimpleNamespace(monitor=None)
    assert _active_monitor_buffers(opt, cpu, is_cap=False) == (EPILOGUE_NONE, None, None)

    # Monitor lacking .ring, .ring lacking .device, monitor lacking .device.
    opt.monitor = SimpleNamespace(enabled=True, _active_slot_int=0)
    assert _active_monitor_buffers(opt, cpu, is_cap=False) == (EPILOGUE_NONE, None, None)
    opt.monitor = SimpleNamespace(enabled=True, _active_slot_int=0, ring=[], counts=[])
    assert _active_monitor_buffers(opt, cpu, is_cap=False) == (EPILOGUE_NONE, None, None)
    r_cpu = torch.zeros(4, 16)
    c_cpu = torch.zeros(4, 16)
    opt.monitor = SimpleNamespace(enabled=True, _active_slot_int=1, ring=r_cpu, counts=c_cpu)
    ep, mr, mc = _active_monitor_buffers(opt, cpu, is_cap=False)
    assert ep == EPILOGUE_MONITOR and mr is not None and mc is not None
    assert mr.data_ptr() == r_cpu[1].data_ptr() and mc.data_ptr() == c_cpu[1].data_ptr()

    # Cross-device counts rejected.
    fake_counts = SimpleNamespace(device=torch.device("meta"))
    opt.monitor = SimpleNamespace(enabled=True, _active_slot_int=1, ring=r_cpu, counts=fake_counts)
    assert _active_monitor_buffers(opt, cpu, is_cap=False) == (EPILOGUE_NONE, None, None)

    # Active CUDA Graph capture returns EPILOGUE_NONE.
    opt.monitor = SimpleNamespace(enabled=True, _active_slot_int=1, ring=r_cpu, counts=c_cpu)
    with patch("zipsr_adamw.core.step_dispatch._is_cuda_capturing", return_value=True):
        assert _active_monitor_buffers(opt, cpu, is_cap=False) == (EPILOGUE_NONE, None, None)

    # mon.device == torch.device("cuda") vs dev == torch.device("cuda", 0) works via ring.device.
    cuda0 = torch.device("cuda", 0)
    t_r = torch.zeros(2, 16)
    t_c = torch.zeros(2, 16)
    with (
        patch.object(torch.Tensor, "device", new=cuda0),
        patch("zipsr_adamw.core.step_dispatch._is_cuda_capturing", return_value=False),
    ):
        opt.monitor = SimpleNamespace(
            enabled=True, device=torch.device("cuda"), _active_slot_int=0, ring=t_r, counts=t_c
        )
        ep2, mr2, mc2 = _active_monitor_buffers(opt, cuda0, is_cap=False)
        assert ep2 == EPILOGUE_MONITOR and mr2 is not None and mc2 is not None

    # run_moe3d_step forwards monitor_row and monitor_cnt when active.
    p3d = nn.Parameter(torch.randn(2, 8, 16, dtype=torch.bfloat16))
    p3d.grad = torch.randn_like(p3d) * 0.1
    mon = ZipSRMonitor(device="cpu", ring_capacity=4, flush_every=100)
    mon.begin_step(1)
    opt_m = ZipSRAdamW(
        [p3d],
        lr=1e-2,
        min_numel=128,
        expert_chunked_3d=True,
        use_triton=False,
        monitor=mon,
        warn_untagged_params=False,
    )
    st3d = opt_m._init_param_state(
        p3d, opt_m.param_groups[0], use_fp32_state=False, capturable=False
    )
    seen_moe: list[dict[str, Any]] = []
    with patch.object(
        triton_moe3d,
        "launch_zipsr_moe3d_step",
        side_effect=lambda *a, **kw: seen_moe.append(dict(kw)),
    ):
        run_moe3d_step(
            opt_m,
            p3d,
            p3d,
            p3d.grad,
            opt_m.param_groups[0],
            st3d,
            0,
            0,
            lr=1e-2,
            b1=0.9,
            b2=0.999,
            eps=1e-8,
            wd=0.0,
            capturable=False,
            lr_scale=None,
        )
    assert len(seen_moe) == 1
    assert seen_moe[0]["monitor_row"].data_ptr() == mon.ring[1].data_ptr()
    assert seen_moe[0]["monitor_cnt"].data_ptr() == mon.counts[1].data_ptr()


def test_try_launch_triton_single_monitor_dispatch_and_omission() -> None:
    p = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p) * 0.1
    mon = ZipSRMonitor(device="cpu", ring_capacity=8, flush_every=100)
    mon.begin_step(1)
    opt = _make_dense_opt([p], monitor=mon)
    st = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=False, capturable=False)
    opt.state[p] = st

    calls: list[dict[str, Any]] = []

    def _rec_single(*args: Any, **kwargs: Any) -> None:
        del args
        calls.append(dict(kwargs))

    ok = try_launch_triton_single(
        opt,
        p,
        p,
        p.grad,
        st,
        lr=1e-2,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=1,
        capturable=False,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
        triton_available=True,
        is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=lambda _p, _g, strict=False: True,
        launch_single_fn=_rec_single,
    )
    assert ok is True and len(calls) == 1
    assert calls[0]["epilogue"] == EPILOGUE_MONITOR
    assert calls[0]["monitor_row"].data_ptr() == mon.ring[1].data_ptr()
    assert calls[0]["monitor_cnt"].data_ptr() == mon.counts[1].data_ptr()

    calls.clear()
    mon.enabled = False
    ok = try_launch_triton_single(
        opt,
        p,
        p,
        p.grad,
        st,
        lr=1e-2,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=1,
        capturable=False,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
        triton_available=True,
        is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=lambda _p, _g, strict=False: True,
        launch_single_fn=_rec_single,
    )
    assert ok is True and "epilogue" not in calls[0] and "monitor_row" not in calls[0]

    calls.clear()
    mon.enabled = True
    st_cap = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=False, capturable=True)
    ok = try_launch_triton_single(
        opt,
        p,
        p,
        p.grad,
        st_cap,
        lr=torch.tensor(1e-2),
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=1,
        capturable=True,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
        triton_available=True,
        is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=lambda _p, _g, strict=False: True,
        launch_single_fn=_rec_single,
    )
    assert ok is True and "epilogue" not in calls[0] and "monitor_row" not in calls[0]


def test_flush_mt_buckets_single_and_multi_monitor_dispatch() -> None:
    p1 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p3 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    for p in (p1, p2, p3):
        p.grad = torch.randn_like(p) * 0.1
    mon = ZipSRMonitor(device="cpu", ring_capacity=8, flush_every=100)
    mon.begin_step(2)
    opt = _make_dense_opt([p1, p2, p3], monitor=mon)

    def _item(p: nn.Parameter, *, capturable: bool = False) -> dict[str, Any]:
        st = opt._init_param_state(
            p, opt.param_groups[0], use_fp32_state=False, capturable=capturable
        )
        return {
            "p": p,
            "p_local": p,
            "g_local": p.grad,
            "st": st,
            "m_q": st["m_q"],
            "m_scale": st["m_scale"],
            "v_q": st["v_q"],
            "v_scale": st["v_scale"],
            "kahan": None,
            "n_blk": p.numel() // 128,
            "seed_i64": 7,
            "wd": 0.0,
            "lr_f": 1e-2,
            "lr_t": torch.tensor(1e-2) if capturable else None,
            "step_t": st["step"] if capturable else None,
            "capturable": capturable,
            "b1": 0.9,
            "b2": 0.999,
            "eps": 1e-8,
            "is_first": True,
            "eff_mode": 1,
            "use_cautious": True,
            "step_next": 1,
            "group_key": 0,
            "global_idx": 0,
        }

    single_calls: list[dict[str, Any]] = []
    mt_calls: list[dict[str, Any]] = []
    buckets = {("b1",): [_item(p1)], ("b2",): [_item(p2), _item(p3)]}
    flush_mt_buckets(
        opt,
        buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=lambda *a, **kw: single_calls.append(dict(kw)),
        launch_mt_fn=lambda *a, **kw: mt_calls.append(dict(kw)),
    )
    assert len(single_calls) == 1 and len(mt_calls) == 1
    for c in (single_calls[0], mt_calls[0]):
        assert c["epilogue"] == EPILOGUE_MONITOR
        assert c["monitor_row"].data_ptr() == mon.ring[2].data_ptr()
        assert c["monitor_cnt"].data_ptr() == mon.counts[2].data_ptr()

    single_calls.clear()
    mt_calls.clear()
    mon.enabled = False
    flush_mt_buckets(
        opt,
        buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=lambda *a, **kw: single_calls.append(dict(kw)),
        launch_mt_fn=lambda *a, **kw: mt_calls.append(dict(kw)),
    )
    assert "epilogue" not in single_calls[0] and "epilogue" not in mt_calls[0]

    single_calls.clear()
    mt_calls.clear()
    mon.enabled = True
    cap_buckets = {
        ("c1",): [_item(p1, capturable=True)],
        ("c2",): [_item(p2, capturable=True), _item(p3, capturable=True)],
    }
    flush_mt_buckets(
        opt,
        cap_buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=lambda *a, **kw: single_calls.append(dict(kw)),
        launch_mt_fn=lambda *a, **kw: mt_calls.append(dict(kw)),
    )
    assert "epilogue" not in single_calls[0] and "epilogue" not in mt_calls[0]


def test_launch_zipsr_single_step_monitor_validation_and_compile_path() -> None:
    p = torch.randn(16, 16, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    mq = torch.full((128,), 0x77, dtype=torch.uint8)
    ms = torch.full((2,), 1e-6, dtype=torch.float32)
    vq = torch.zeros((128,), dtype=torch.uint8)
    vs = torch.full((2,), 1e-6, dtype=torch.float32)
    with patch.object(triton_v3, "TRITON_ZIPSR_AVAILABLE", True):
        with pytest.raises(ValueError, match="monitor_row and monitor_cnt"):
            triton_v3.launch_zipsr_single_step(
                p,
                g,
                mq,
                ms,
                vq,
                vs,
                None,
                lr=1e-3,
                beta1=0.9,
                beta2=0.999,
                inv_bc1=1.0,
                bc1=1.0,
                inv_sqrt_bc2=1.0,
                eps=1e-8,
                weight_decay=0.0,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
                base_seed=1,
                epilogue=EPILOGUE_MONITOR,
            )
        with pytest.raises(ValueError, match="capturable"):
            triton_v3.launch_zipsr_single_step(
                p,
                g,
                mq,
                ms,
                vq,
                vs,
                None,
                lr=torch.tensor(1e-3),
                beta1=0.9,
                beta2=0.999,
                inv_bc1=1.0,
                bc1=1.0,
                inv_sqrt_bc2=1.0,
                eps=1e-8,
                weight_decay=0.0,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
                base_seed=1,
                step_t=torch.tensor(1.0),
                epilogue=EPILOGUE_MONITOR,
                monitor_row=torch.zeros(16),
                monitor_cnt=torch.zeros(16),
            )
        for bad_row, bad_cnt in (
            (torch.zeros(16, dtype=torch.int32), torch.zeros(16)),
            (torch.zeros(32)[::2], torch.zeros(16)),
            (torch.zeros(8), torch.zeros(16)),
            (torch.zeros(16, device="meta"), torch.zeros(16)),
        ):
            with pytest.raises(ValueError, match="contiguous float32"):
                triton_v3.launch_zipsr_single_step(
                    p,
                    g,
                    mq,
                    ms,
                    vq,
                    vs,
                    None,
                    lr=1e-3,
                    beta1=0.9,
                    beta2=0.999,
                    inv_bc1=1.0,
                    bc1=1.0,
                    inv_sqrt_bc2=1.0,
                    eps=1e-8,
                    weight_decay=0.0,
                    eco_ef_gain=0.0,
                    eco_ef_cap=0.15,
                    base_seed=1,
                    epilogue=EPILOGUE_MONITOR,
                    monitor_row=bad_row,
                    monitor_cnt=bad_cnt,
                )

    # _is_compiling()=True in launch_zipsr_single_step strips EPILOGUE_MONITOR cleanly.
    seen_single_ep: list[int] = []
    with (
        patch.object(triton_v3, "TRITON_ZIPSR_AVAILABLE", True),
        patch.object(triton_v3, "_is_compiling", return_value=True),
        patch.object(
            triton_v3,
            "prepare_triton_launch_env",
            return_value=(
                None,
                8,
                True,
                ".ca",
                torch.zeros(1),
                torch.zeros(1, dtype=torch.int64),
                {"num_warps": 4, "num_stages": 1},
                0,
            ),
        ),
        patch.object(triton_v3, "_TRITON_OP_MODE", "eager"),
        patch.object(
            triton_v3,
            "_step_single_impl",
            side_effect=lambda *a, **kw: seen_single_ep.append(EPILOGUE_NONE),
        ),
        patch.object(
            triton_v3,
            "zipsr_adamw_4bit_single_v3_kernel",
            side_effect=AssertionError("raw kernel called during compile"),
        ),
    ):
        triton_v3.launch_zipsr_single_step(
            p,
            g,
            mq,
            ms,
            vq,
            vs,
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=1e-8,
            weight_decay=0.0,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            base_seed=1,
            epilogue=EPILOGUE_MONITOR,
        )
    assert seen_single_ep == [EPILOGUE_NONE]

    # _is_compiling() branch in launch_zipsr_multitensor_step strips monitor to EPILOGUE_NONE.
    seen_ep: list[int] = []
    bucket = {
        "entries": [
            {
                "p": p,
                "g": g,
                "m_q": mq,
                "m_scale": ms,
                "v_q": vq,
                "v_scale": vs,
                "wd": 0.0,
                "seed": 1,
            }
        ]
    }
    with (
        patch.object(triton_v3, "_is_compiling", return_value=True),
        patch.object(
            triton_v3,
            "launch_zipsr_single_step",
            side_effect=lambda *a, **kw: seen_ep.append(kw["epilogue"]),
        ),
    ):
        triton_v3.launch_zipsr_multitensor_step(
            bucket,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=1e-8,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            epilogue=EPILOGUE_MONITOR,
            monitor_row=torch.zeros(16),
            monitor_cnt=torch.zeros(16),
        )
    assert seen_ep == [EPILOGUE_NONE]


def test_switch_mode_roundtrip_fp32_bf16_state_and_guards() -> None:
    torch.manual_seed(7)
    w_q = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    b_1d = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    w_odd = nn.Parameter(torch.randn(15, 17, dtype=torch.bfloat16))
    emb = nn.Parameter(torch.randn(32, 16, dtype=torch.bfloat16))
    w_fp32 = nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    w_ovr = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW(
        [
            {"params": [w_q, b_1d, w_odd, w_fp32], "mode": "bf16_sr_noeco"},
            {"params": [emb], "zipsr_emb": True},
            {"params": [w_ovr], "mode": "bf16_rtn_eco050"},
        ],
        lr=1e-2,
        min_numel=128,
        mode="bf16_sr_noeco",
        emb_state_fp32=True,
        use_triton=False,
        warn_untagged_params=False,
        warn_non_multiple="silent",
    )
    for p in (w_q, b_1d, w_odd, emb, w_fp32, w_ovr):
        p.grad = torch.randn_like(p) * 0.1
    opt.step()
    opt._mt_cache[("dummy",)] = {}
    opt._plugin_mt_handles[("dummy",)] = None
    opt._fp32_state_decision_cache[id(w_q)] = False

    st_q = opt.state[w_q]
    mq_snap, ms_snap = st_q["m_q"].clone(), st_q["m_scale"].clone()
    vq_snap, vs_snap = st_q["v_q"].clone(), st_q["v_scale"].clone()
    step_snap = st_q["step"]
    for p in (w_q, b_1d, w_odd, emb, w_fp32, w_ovr):
        assert "kahan_i8" not in opt.state[p]

    with pytest.raises(ValueError, match="switch_mode"):
        opt.switch_mode("fp32_master")
    with pytest.raises(ValueError, match="switch_mode"):
        opt.switch_mode("bf16_rtn_eco050")
    with patch("zipsr_adamw.optim._is_cuda_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="CUDA Graph capture"):
            opt.switch_mode("bf16_int8_kahan")

    # Switching from unsupported modes or nonzero eco_ef_gain raises ValueError.
    for bad_from in ("bf16_rtn_eco050", "fp32_master"):
        p_t = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
        o_bad = ZipSRAdamW([p_t], mode=bad_from, use_triton=False, warn_untagged_params=False)
        with pytest.raises(ValueError, match="switch_mode"):
            o_bad.switch_mode("bf16_sr_noeco")

    # BF16 FP32-state params (1D, odd-dim, emb_state_fp32=True) DO get kahan_i8 and free cleanly.
    res_on = opt.switch_mode("bf16_int8_kahan")
    assert res_on == {
        "from_mode": "bf16_sr_noeco",
        "to_mode": "bf16_int8_kahan",
        "kahan_allocated": 4,  # w_q, b_1d, w_odd, emb
        "kahan_freed": 0,
        "skipped_fp32": 1,  # w_fp32
        "skipped_override": 1,  # w_ovr
    }
    assert opt.mode == "bf16_int8_kahan" and opt.param_groups[0]["mode"] == "bf16_int8_kahan"
    assert opt.param_groups[2]["mode"] == "bf16_rtn_eco050"
    assert (
        len(opt._mt_cache) == 0
        and len(opt._plugin_mt_handles) == 0
        and len(opt._fp32_state_decision_cache) == 0
    )
    for pk in (w_q, b_1d, w_odd, emb):
        assert opt.state[pk]["kahan_i8"].dtype == torch.int8
        assert tuple(opt.state[pk]["kahan_i8"].shape) == (pk.numel(),)
    assert "kahan_i8" not in opt.state[w_fp32] and "kahan_i8" not in opt.state[w_ovr]
    assert torch.equal(st_q["m_q"], mq_snap) and torch.equal(st_q["m_scale"], ms_snap)
    assert torch.equal(st_q["v_q"], vq_snap) and torch.equal(st_q["v_scale"], vs_snap)
    assert st_q["step"] == step_snap

    for _ in range(3):
        for p in (w_q, b_1d, w_odd, emb, w_fp32, w_ovr):
            p.grad = torch.randn_like(p) * 1e-3
        opt.step()
    assert int(st_q["kahan_i8"].abs().sum().item()) > 0
    assert int(opt.state[emb]["kahan_i8"].abs().sum().item()) > 0

    mq_snap2, ms_snap2 = st_q["m_q"].clone(), st_q["m_scale"].clone()
    vq_snap2, vs_snap2 = st_q["v_q"].clone(), st_q["v_scale"].clone()
    step_snap2 = st_q["step"]
    res_off = opt.switch_mode("bf16_sr_noeco")
    assert res_off == {
        "from_mode": "bf16_int8_kahan",
        "to_mode": "bf16_sr_noeco",
        "kahan_allocated": 0,
        "kahan_freed": 4,
        "skipped_fp32": 1,
        "skipped_override": 1,
    }
    for pk in (w_q, b_1d, w_odd, emb, w_fp32, w_ovr):
        assert "kahan_i8" not in opt.state[pk]
    assert torch.equal(st_q["m_q"], mq_snap2) and torch.equal(st_q["m_scale"], ms_snap2)
    assert torch.equal(st_q["v_q"], vq_snap2) and torch.equal(st_q["v_scale"], vs_snap2)
    assert st_q["step"] == step_snap2

    # 3D BF16 param forced fp32_state=True with expert_chunked_3d=True uses flat (numel,) kahan_i8.
    p3d_fp32 = nn.Parameter(torch.randn(2, 8, 16, dtype=torch.bfloat16))
    o3d = ZipSRAdamW(
        [{"params": [p3d_fp32], "fp32_state": True}],
        lr=1e-2,
        mode="bf16_sr_noeco",
        expert_chunked_3d=True,
        use_triton=False,
        warn_untagged_params=False,
    )
    p3d_fp32.grad = torch.randn_like(p3d_fp32) * 0.1
    o3d.step()
    assert "expert_steps" not in o3d.state[p3d_fp32]
    r3d = o3d.switch_mode("bf16_int8_kahan")
    assert r3d["kahan_allocated"] == 1
    assert tuple(o3d.state[p3d_fp32]["kahan_i8"].shape) == (p3d_fp32.numel(),)
    assert o3d.switch_mode("bf16_sr_noeco")["kahan_freed"] == 1
    assert "kahan_i8" not in o3d.state[p3d_fp32]
