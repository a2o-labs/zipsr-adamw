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
"""GPU bitwise parity gate (`torch.equal` on raw bits) against pre-refactor Wave 3 goldens."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.kernels import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    launch_zipsr_moe3d_step,
    launch_zipsr_multitensor_step,
    launch_zipsr_single_step,
)
from zipsr_adamw.kernels.triton_moe3d import init_moe3d_expert_state
from zipsr_adamw.quant import ADAMW4BIT_BLOCK_SIZE, GUARDED_ABSMAX_EPS
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import (
    SUPPORTED_FP8_EPILOGUE_MODES,
    launch_zipsr_fp8_epilogue_step,
)
from zipsr_adamw.runtime.kernels.triton_target_ema_epilogue import (
    SUPPORTED_TARGET_EMA_MODES,
    launch_zipsr_target_ema_step,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "kernel_parity"

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def _to_bits(t: torch.Tensor) -> torch.Tensor:
    tc = t.detach().cpu().contiguous()
    if tc.dtype == torch.bfloat16:
        return tc.view(torch.int16)
    if tc.dtype == torch.float32:
        return tc.view(torch.int32)
    if tc.dtype == getattr(torch, "float8_e4m3fn", None):
        return tc.view(torch.uint8)
    return tc.clone()


def _init_flat_state(
    n: int, device: torch.device, weight_mode: int, dtype: torch.dtype
) -> dict[str, Any]:
    nb = n // ADAMW4BIT_BLOCK_SIZE
    st: dict[str, Any] = {
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8, device=device),
        "m_scale": torch.full((nb,), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=device),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8, device=device),
        "v_scale": torch.full((nb,), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=device),
        "step": 0,
    }
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and dtype == torch.bfloat16:
        st["kahan_i8"] = torch.zeros((n,), dtype=torch.int8, device=device)
    return st


def _make_inputs(
    shape: tuple[int, ...], dtype: torch.dtype, seed: int, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    p = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=dtype
    )
    grads = [
        (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(
            device=device, dtype=dtype
        )
        for _ in range(3)
    ]
    return p, grads


def _snapshot_state(p: torch.Tensor, st: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "p": _to_bits(p),
        "m_q": _to_bits(st["m_q"]),
        "m_scale": _to_bits(st["m_scale"]),
        "v_q": _to_bits(st["v_q"]),
        "v_scale": _to_bits(st["v_scale"]),
    }
    if "kahan_i8" in st:
        out["kahan_i8"] = _to_bits(st["kahan_i8"])
    if "expert_steps" in st:
        out["expert_steps"] = _to_bits(st["expert_steps"])
    return out


def _bc(beta1: float, beta2: float, step: int) -> tuple[float, float, float]:
    bc1 = 1.0 - (beta1**step)
    bc2 = 1.0 - (beta2**step)
    return 1.0 / max(bc1, 1e-30), bc1, 1.0 / math.sqrt(max(bc2, 1e-30))


def collect_triton_v3_single(device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    b1, b2, eps = 0.9, 0.95, 1e-8
    n = 512
    configs = [
        ("sr_caut_l1", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16, True, False, True, 1e-3, 0.1),
        ("sr_nocaut_l1", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16, False, False, True, 1e-3, 0.1),
        ("sr_ms_reg", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16, True, True, False, 1e-3, 0.1),
        ("sr_ms_l1", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16, False, True, True, 1e-3, 0.1),
        (
            "kahan_caut_l1",
            WEIGHT_MODE_BF16_INT8_KAHAN,
            torch.bfloat16,
            True,
            False,
            True,
            1e-3,
            0.1,
        ),
        (
            "kahan_zero_wd0",
            WEIGHT_MODE_BF16_INT8_KAHAN,
            torch.bfloat16,
            True,
            False,
            True,
            0.0,
            0.0,
        ),
        (
            "kahan_zero_wdp1",
            WEIGHT_MODE_BF16_INT8_KAHAN,
            torch.bfloat16,
            False,
            False,
            True,
            0.0,
            0.1,
        ),
        (
            "kahan_ms_reg",
            WEIGHT_MODE_BF16_INT8_KAHAN,
            torch.bfloat16,
            False,
            True,
            False,
            1e-3,
            0.1,
        ),
        ("fp32_caut_l1", WEIGHT_MODE_FP32_MASTER, torch.float32, True, False, True, 1e-3, 0.1),
        ("fp32_zero_lr", WEIGHT_MODE_FP32_MASTER, torch.float32, False, False, False, 0.0, 0.1),
        ("eco_caut_l1", WEIGHT_MODE_BF16_RTN_ECO050, torch.bfloat16, True, False, True, 1e-3, 0.1),
        (
            "eco_nocaut_reg",
            WEIGHT_MODE_BF16_RTN_ECO050,
            torch.bfloat16,
            False,
            True,
            False,
            1e-3,
            0.1,
        ),
    ]
    for idx, (tag, wmode, dtype, caut, mstoc, use_lut, lr, wd) in enumerate(configs):
        p, grads = _make_inputs((n,), dtype, 1000 + idx, device)
        st = _init_flat_state(n, device, wmode, dtype)
        kahan = st.get("kahan_i8")
        for s_idx, g in enumerate(grads, start=1):
            inv_bc1, bc1, inv_sbc2 = _bc(b1, b2, s_idx)
            launch_zipsr_single_step(
                p,
                g,
                st["m_q"],
                st["m_scale"],
                st["v_q"],
                st["v_scale"],
                kahan,
                lr=lr,
                beta1=b1,
                beta2=b2,
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sbc2,
                eps=eps,
                weight_decay=wd,
                eco_ef_gain=0.5,
                eco_ef_cap=0.15,
                base_seed=12345 + idx,
                step_counter=s_idx,
                is_first_step=(s_idx == 1),
                weight_mode=wmode,
                use_cautious=caut,
                m_stochastic=mstoc,
                use_l1_lut=use_lut,
            )
        torch.cuda.synchronize(device)
        out[tag] = _snapshot_state(p, st)

    # Capturable single path with 0-D device tensors (lr_t, step_t, lr_scale_t).
    for c_idx, (tag, wmode, dtype) in enumerate(
        (
            ("cap_sr", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16),
            ("cap_kahan", WEIGHT_MODE_BF16_INT8_KAHAN, torch.bfloat16),
            ("cap_fp32", WEIGHT_MODE_FP32_MASTER, torch.float32),
        )
    ):
        p, grads = _make_inputs((n,), dtype, 1500 + c_idx, device)
        st = _init_flat_state(n, device, wmode, dtype)
        step_t = torch.zeros((), dtype=torch.float32, device=device)
        lr_t = torch.tensor(1e-3, dtype=torch.float32, device=device)
        scales = [0.5, 1.0, 0.25]
        for sc, g in zip(scales, grads, strict=True):
            step_t.add_(1.0)
            ls_t = torch.tensor(sc, dtype=torch.float32, device=device)
            launch_zipsr_single_step(
                p,
                g,
                st["m_q"],
                st["m_scale"],
                st["v_q"],
                st["v_scale"],
                st.get("kahan_i8"),
                lr=lr_t,
                beta1=b1,
                beta2=b2,
                inv_bc1=1.0,
                bc1=1.0,
                inv_sqrt_bc2=1.0,
                eps=eps,
                weight_decay=0.1,
                eco_ef_gain=0.5,
                eco_ef_cap=0.15,
                base_seed=22345 + c_idx,
                step_t=step_t,
                weight_mode=wmode,
                use_cautious=True,
                m_stochastic=False,
                use_l1_lut=True,
                lr_scale=ls_t,
            )
        torch.cuda.synchronize(device)
        out[tag] = _snapshot_state(p, st)
    return out


def collect_triton_v3_multitensor(device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    b1, b2, eps = 0.9, 0.95, 1e-8
    sizes = (256, 512, 384)
    bpp = 2
    configs = [
        ("mt_sr_caut_l1", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16, True, False, True, 1e-3),
        ("mt_sr_nocaut_reg", WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16, False, True, False, 1e-3),
        ("mt_kahan_caut_l1", WEIGHT_MODE_BF16_INT8_KAHAN, torch.bfloat16, True, False, True, 1e-3),
        ("mt_kahan_zero", WEIGHT_MODE_BF16_INT8_KAHAN, torch.bfloat16, True, False, True, 0.0),
        ("mt_fp32_caut_l1", WEIGHT_MODE_FP32_MASTER, torch.float32, True, False, True, 1e-3),
        ("mt_eco_caut_l1", WEIGHT_MODE_BF16_RTN_ECO050, torch.bfloat16, True, False, True, 1e-3),
    ]
    for c_idx, (tag, wmode, dtype, caut, mstoc, use_lut, lr) in enumerate(configs):
        ps: list[torch.Tensor] = []
        g_lists: list[list[torch.Tensor]] = []
        sts: list[dict[str, Any]] = []
        cta_starts: list[int] = []
        n_blks: list[int] = []
        cur = 0
        for t_i, sz in enumerate(sizes):
            p, grads = _make_inputs((sz,), dtype, 2000 + c_idx * 10 + t_i, device)
            st = _init_flat_state(sz, device, wmode, dtype)
            ps.append(p)
            g_lists.append(grads)
            sts.append(st)
            cta_starts.append(cur)
            nb = sz // ADAMW4BIT_BLOCK_SIZE
            n_blks.append(nb)
            cur += (nb + bpp - 1) // bpp

        wds = [0.1, 0.0, 0.05] if tag != "mt_kahan_zero" else [0.0, 0.0, 0.0]
        seeds = [30000 + c_idx * 10 + t_i for t_i in range(len(sizes))]
        for s_idx in range(1, 4):
            gs = [g_lists[t_i][s_idx - 1] for t_i in range(len(sizes))]
            bucket: dict[str, Any] = {
                "device": device,
                "blocks_per_program": bpp,
                "n_tensors": len(sizes),
                "total_ctas": cur,
                "p_is_bf16": dtype == torch.bfloat16,
                "g_is_bf16": dtype == torch.bfloat16,
                "entries": [
                    {
                        "p": ps[t_i],
                        "g": gs[t_i],
                        "m_q": sts[t_i]["m_q"],
                        "m_scale": sts[t_i]["m_scale"],
                        "v_q": sts[t_i]["v_q"],
                        "v_scale": sts[t_i]["v_scale"],
                        "kahan": sts[t_i].get("kahan_i8"),
                        "wd": wds[t_i],
                        "seed": seeds[t_i],
                    }
                    for t_i in range(len(sizes))
                ],
                "p_ptrs": torch.tensor(
                    [p.data_ptr() for p in ps], dtype=torch.int64, device=device
                ),
                "g_ptrs": torch.tensor(
                    [g.data_ptr() for g in gs], dtype=torch.int64, device=device
                ),
                "mq_ptrs": torch.tensor(
                    [st["m_q"].data_ptr() for st in sts], dtype=torch.int64, device=device
                ),
                "ms_ptrs": torch.tensor(
                    [st["m_scale"].data_ptr() for st in sts], dtype=torch.int64, device=device
                ),
                "vq_ptrs": torch.tensor(
                    [st["v_q"].data_ptr() for st in sts], dtype=torch.int64, device=device
                ),
                "vs_ptrs": torch.tensor(
                    [st["v_scale"].data_ptr() for st in sts], dtype=torch.int64, device=device
                ),
                "kahan_ptrs": torch.tensor(
                    [st["kahan_i8"].data_ptr() if "kahan_i8" in st else 0 for st in sts],
                    dtype=torch.int64,
                    device=device,
                ),
                "cta_starts": torch.tensor(cta_starts, dtype=torch.int32, device=device),
                "n_blks": torch.tensor(n_blks, dtype=torch.int64, device=device),
                "seeds": torch.tensor(seeds, dtype=torch.int64, device=device),
                "wds": torch.tensor(wds, dtype=torch.float32, device=device),
            }
            inv_bc1, bc1, inv_sbc2 = _bc(b1, b2, s_idx)
            launch_zipsr_multitensor_step(
                bucket,
                lr=lr,
                beta1=b1,
                beta2=b2,
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sbc2,
                eps=eps,
                eco_ef_gain=0.5,
                eco_ef_cap=0.15,
                step_counter=s_idx,
                blocks_per_program=bpp,
                is_first_step=(s_idx == 1),
                weight_mode=wmode,
                use_cautious=caut,
                m_stochastic=mstoc,
                use_l1_lut=use_lut,
            )
        torch.cuda.synchronize(device)
        snap: dict[str, torch.Tensor] = {}
        for t_i in range(len(sizes)):
            for k, v in _snapshot_state(ps[t_i], sts[t_i]).items():
                snap[f"t{t_i}_{k}"] = v
        out[tag] = snap
    return out


def collect_triton_moe3d(device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    b1, b2, eps = 0.9, 0.95, 1e-8
    masks = [
        torch.tensor([1, 0, 1, 0], dtype=torch.uint8, device=device),
        torch.tensor([0, 1, 1, 0], dtype=torch.uint8, device=device),
        torch.tensor([1, 1, 0, 1], dtype=torch.uint8, device=device),
    ]
    configs = [
        (
            "eoi_aligned_sr",
            (4, 16, 16),
            torch.bfloat16,
            WEIGHT_MODE_BF16_SR_NOECO,
            True,
            False,
            True,
            False,
            False,
        ),
        (
            "eoi_tail_sr",
            (4, 13, 15),
            torch.bfloat16,
            WEIGHT_MODE_BF16_SR_NOECO,
            True,
            False,
            True,
            False,
            False,
        ),
        (
            "eoi_tail_kahan",
            (4, 13, 15),
            torch.bfloat16,
            WEIGHT_MODE_BF16_INT8_KAHAN,
            False,
            True,
            False,
            False,
            False,
        ),
        (
            "eoi_tail_eco",
            (4, 13, 15),
            torch.bfloat16,
            WEIGHT_MODE_BF16_RTN_ECO050,
            True,
            False,
            True,
            False,
            False,
        ),
        (
            "eoi_tail_fp32",
            (4, 13, 15),
            torch.float32,
            WEIGHT_MODE_FP32_MASTER,
            True,
            False,
            True,
            False,
            False,
        ),
        (
            "e2fh_tail_sr_cap_mon",
            (4, 2, 11, 13),
            torch.bfloat16,
            WEIGHT_MODE_BF16_SR_NOECO,
            True,
            False,
            True,
            True,
            True,
        ),
        (
            "e2fh_tail_kahan_cap_mon",
            (4, 2, 11, 13),
            torch.bfloat16,
            WEIGHT_MODE_BF16_INT8_KAHAN,
            False,
            True,
            True,
            True,
            True,
        ),
        (
            "e2fh_single_expert_mon",
            (4, 2, 11, 13),
            torch.bfloat16,
            WEIGHT_MODE_BF16_SR_NOECO,
            True,
            False,
            True,
            True,
            True,
        ),
    ]
    single_masks = [
        torch.tensor([1, 0, 0, 0], dtype=torch.uint8, device=device),
        torch.tensor([1, 0, 0, 0], dtype=torch.uint8, device=device),
        torch.tensor([1, 0, 0, 0], dtype=torch.uint8, device=device),
    ]
    for idx, (tag, shape, dtype, wmode, caut, mstoc, use_lut, cap, use_mon) in enumerate(configs):
        p, grads = _make_inputs(shape, dtype, 3000 + idx, device)
        st = init_moe3d_expert_state(p, weight_mode=wmode, device=device)
        from zipsr_adamw.monitor import MONITOR_NUM_METRICS

        mon_row = (
            torch.zeros(MONITOR_NUM_METRICS, dtype=torch.float32, device=device)
            if use_mon
            else None
        )
        mon_cnt = (
            torch.zeros(MONITOR_NUM_METRICS, dtype=torch.float32, device=device)
            if use_mon
            else None
        )
        lr_arg: float | torch.Tensor = (
            torch.tensor(1e-3, dtype=torch.float32, device=device) if cap else 1e-3
        )
        eff_masks = single_masks if tag == "e2fh_single_expert_mon" else masks
        for m, g in zip(eff_masks, grads, strict=True):
            launch_zipsr_moe3d_step(
                p,
                g,
                st,
                lr=lr_arg,
                beta1=b1,
                beta2=b2,
                eps=eps,
                weight_decay=0.1,
                eco_ef_gain=0.5,
                eco_ef_cap=0.15,
                base_seed=40000 + idx,
                weight_mode=wmode,
                use_cautious=caut,
                m_stochastic=mstoc,
                use_l1_lut=use_lut,
                active_expert_mask=m,
                capturable=cap,
                monitor_row=mon_row,
                monitor_cnt=mon_cnt,
            )
        torch.cuda.synchronize(device)
        snap = _snapshot_state(p, st)
        if mon_row is not None and mon_cnt is not None:
            snap["monitor_row"] = _to_bits(mon_row)
            snap["monitor_cnt"] = _to_bits(mon_cnt)
        out[tag] = snap
    return out


def collect_triton_fp8_epilogue(device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return out
    shape = (32, 128)
    n = 32 * 128
    for idx, mode in enumerate(SUPPORTED_FP8_EPILOGUE_MODES):
        p, grads = _make_inputs(shape, torch.bfloat16, 5000 + idx, device)
        st = _init_flat_state(n, device, WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16)
        row_data = torch.empty(shape, dtype=fp8_dt, device=device)
        if mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
            row_scale = torch.empty((32, 128 // 32), dtype=torch.uint8, device=device)
            col_data = (
                torch.empty((128, 32), dtype=fp8_dt, device=device)
                if mode == "mxfp8_ue8m0_dual"
                else None
            )
            col_scale = (
                torch.empty((128, 32 // 32), dtype=torch.uint8, device=device)
                if mode == "mxfp8_ue8m0_dual"
                else None
            )
            amax_buf = None
        elif mode == "fp8_rowwise":
            row_scale = torch.full((32,), 4.0, dtype=torch.float32, device=device)
            col_data = None
            col_scale = None
            amax_buf = torch.zeros((32,), dtype=torch.float32, device=device)
        else:
            row_scale = torch.full((1,), 4.0, dtype=torch.float32, device=device)
            col_data = None
            col_scale = None
            amax_buf = torch.zeros((1,), dtype=torch.float32, device=device)
        for g in grads:
            launch_zipsr_fp8_epilogue_step(
                p,
                g,
                st,
                mode=mode,
                row_data=row_data,
                row_scale=row_scale,
                col_data=col_data,
                col_scale=col_scale,
                amax_buf=amax_buf,
                lr=1e-3,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.1,
                base_seed=50000 + idx,
                use_cautious=True,
                weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
            )
        torch.cuda.synchronize(device)
        snap = _snapshot_state(p, st)
        snap["row_data"] = _to_bits(row_data)
        snap["row_scale"] = _to_bits(row_scale)
        if col_data is not None:
            snap["col_data"] = _to_bits(col_data)
        if col_scale is not None:
            snap["col_scale"] = _to_bits(col_scale)
        if amax_buf is not None:
            snap["amax_buf"] = _to_bits(amax_buf)
        out[mode] = snap
    return out


def collect_triton_target_ema(device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    n = 512
    configs = [
        ("tma_sr_w1_caut_l1", "bf16_sr", WEIGHT_MODE_BF16_SR_NOECO, True, False, True, False),
        (
            "tma_sr_w2_nocaut_ms_reg",
            "bf16_sr",
            WEIGHT_MODE_BF16_INT8_KAHAN,
            False,
            True,
            False,
            False,
        ),
        (
            "tma_kahan_w1_caut_l1",
            "bf16_kahan_sr",
            WEIGHT_MODE_BF16_SR_NOECO,
            True,
            False,
            True,
            False,
        ),
        (
            "tma_kahan_w2_ms_l1_cap",
            "bf16_kahan_sr",
            WEIGHT_MODE_BF16_INT8_KAHAN,
            False,
            True,
            True,
            True,
        ),
        (
            "tma_kahan_w3_caut_cap",
            "bf16_kahan_sr",
            WEIGHT_MODE_BF16_RTN_ECO050,
            True,
            False,
            True,
            True,
        ),
    ]
    assert set(SUPPORTED_TARGET_EMA_MODES) == {"bf16_sr", "bf16_kahan_sr"}
    for idx, (tag, tmode, wmode, caut, mstoc, use_lut, cap) in enumerate(configs):
        p, grads = _make_inputs((n,), torch.bfloat16, 6000 + idx, device)
        tgt, _ = _make_inputs((n,), torch.bfloat16, 6500 + idx, device)
        st = _init_flat_state(n, device, wmode, torch.bfloat16)
        tgt_kahan = (
            torch.zeros((n,), dtype=torch.int8, device=device) if tmode == "bf16_kahan_sr" else None
        )
        lr_arg: float | torch.Tensor = (
            torch.tensor(1e-3, dtype=torch.float32, device=device) if cap else 1e-3
        )
        tau_arg: float | torch.Tensor = (
            torch.tensor(0.95, dtype=torch.float32, device=device) if cap else 0.95
        )
        for s_idx, g in enumerate(grads, start=1):
            ls_arg = (
                torch.tensor(0.5 if s_idx == 2 else 1.0, dtype=torch.float32, device=device)
                if cap
                else None
            )
            _backend, tgt_kahan = launch_zipsr_target_ema_step(
                p,
                g,
                tgt,
                st,
                tau=tau_arg,
                target_mode=tmode,
                tgt_kahan=tgt_kahan,
                lr=lr_arg,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                weight_decay=0.1,
                base_seed=60000 + idx,
                capturable=cap,
                use_cautious=caut,
                weight_mode=wmode,
                philox_rounds=7,
                m_nf4_sr=mstoc,
                use_l1_lut=use_lut,
                eco_ef_gain=0.5,
                eco_ef_cap=0.15,
                lr_scale=ls_arg,
            )
        torch.cuda.synchronize(device)
        snap = _snapshot_state(p, st)
        snap["tgt"] = _to_bits(tgt)
        if tgt_kahan is not None:
            snap["tgt_kahan"] = _to_bits(tgt_kahan)
        out[tag] = snap
    return out


COLLECTORS = {
    "triton_v3_single": collect_triton_v3_single,
    "triton_v3_multitensor": collect_triton_v3_multitensor,
    "triton_moe3d": collect_triton_moe3d,
    "triton_fp8_epilogue": collect_triton_fp8_epilogue,
    "triton_target_ema": collect_triton_target_ema,
}


def _assert_nested_bitwise_equal(
    got: dict[str, dict[str, torch.Tensor]],
    ref: dict[str, dict[str, torch.Tensor]],
    suite_name: str,
) -> None:
    assert set(got.keys()) == set(ref.keys()), f"{suite_name}: case key mismatch"
    for case_name in sorted(ref.keys()):
        g_case, r_case = got[case_name], ref[case_name]
        assert set(g_case.keys()) == set(r_case.keys()), f"{suite_name}/{case_name}: tensor keys"
        for tname in sorted(r_case.keys()):
            gt, rt = g_case[tname], r_case[tname]
            assert gt.dtype == rt.dtype, (
                f"{suite_name}/{case_name}/{tname}: dtype mismatch {gt.dtype} vs {rt.dtype}"
            )
            # v0.2.7 widened ZipSRMonitor ring rows from 8 (legacy 4-slot fixture) to 16 slots
            # and added slot 8 = zipsr/step_weight_flip_ratio; keep slots 0..rt.numel() bitwise identical.
            if tname in ("monitor_row", "monitor_cnt") and gt.shape[0] > rt.shape[0]:
                gt_head = gt[: rt.shape[0]]
                if tname == "monitor_row":
                    flip_val = float(gt[8].view(torch.float32).item())
                    assert 0.0 <= flip_val, f"{suite_name}/{case_name}: bad slot8 flip={flip_val}"
                else:
                    cnt8 = float(gt[8].view(torch.float32).item())
                    assert cnt8 > 0.0, (
                        f"{suite_name}/{case_name}: slot8 monitor_cnt not incremented"
                    )
            else:
                assert gt.shape == rt.shape, (
                    f"{suite_name}/{case_name}/{tname}: meta mismatch "
                    f"{gt.dtype}/{tuple(gt.shape)} vs {rt.dtype}/{tuple(rt.shape)}"
                )
                gt_head = gt
            # Multi-expert FP32 atomic_add on monitor_row has non-deterministic reduction order
            # (<= 1-2 FP32 ULPs); single-expert monitor_row and all other tensors stay torch.equal.
            if tname == "monitor_row" and "single_expert" not in case_name:
                diff = (gt_head.view(torch.float32) - rt.view(torch.float32)).abs().max().item()
                assert diff <= 1e-6, f"{suite_name}/{case_name}/{tname}: atomic monitor diff={diff}"
            else:
                assert torch.equal(gt_head, rt), (
                    f"{suite_name}/{case_name}/{tname}: BITWISE MISMATCH "
                    f"({int((gt_head != rt).sum().item())}/{gt_head.numel()} elements differ)"
                )


@pytest.mark.parametrize("suite_name", tuple(COLLECTORS.keys()))
def test_wave3_kernel_bitwise_parity_gpu(gpu_device: torch.device, suite_name: str) -> None:
    fixture_path = FIXTURE_DIR / f"{suite_name}.pt"
    assert fixture_path.is_file(), f"Missing frozen golden fixture: {fixture_path}"
    ref = torch.load(fixture_path, map_location="cpu", weights_only=True)
    got = COLLECTORS[suite_name](gpu_device)
    _assert_nested_bitwise_equal(got, ref, suite_name)
