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
"""Statistical conformance suite for `ZipSRKernelBackend` plugins (`v0.2.8 Task B3`).

Checks statistical unbiasedness and variance parity (NOT bit-identical PRNG) so alternative
PTX/CUBIN SR implementations (e.g., `cvt.rs.bf16x2.f32` + `lowbias32`) pass alongside Philox-4x32.
"""

from __future__ import annotations

import contextlib
import inspect
import math
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

import torch

from ..core.kernels.step_device import EPILOGUE_DIRTY_XOR_DELTA, EPILOGUE_NONE
from ..core.step_cpu import step_quant_cpu_or_eager
from ..kernels.backend import WEIGHT_MODE_BF16_SR_NOECO
from ..kernels.plugin_api import (
    STATE_LAYOUT_CONTRACT,
    ZipSRKernelBackend,
    ZipSRMultiTensorKernelBackend,
    make_step_scalars_0d,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from ..runtime.delta_sync import SparseTensorDelta, apply_xor_delta_inplace
from ..runtime.kernels.triton_delta_epilogue import allocate_delta_buffers


@dataclass
class ConformanceReport:
    """Result summary emitted by `verify_backend_conformance`."""

    backend_name: str
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def _filter_opt_kwargs(fn: Any, kw: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    ps = inspect.signature(fn).parameters
    has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())
    dropped = {k for k in ("use_cautious", "m_nf4_sr") if not has_vk and k not in ps}
    return {k: v for k, v in kw.items() if k not in dropped}, dropped


def _alloc_state(n_el: int, device: torch.device) -> dict[str, Any]:
    return {
        "step": 0,
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8, device=device),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device=device),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device=device),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device=device),
    }


def _run_ref_trials(
    w0: torch.Tensor,
    g_seq: list[torch.Tensor],
    *,
    lr: float,
    wd: float,
    beta1: float,
    beta2: float,
    eps: float,
    n_trials: int,
    seed: int,
    use_cautious: bool = True,
    m_nf4_sr: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    deltas = []
    for trial in range(n_trials):
        p = w0.detach().cpu().clone()
        st = _alloc_state(p.numel(), torch.device("cpu"))
        for g in g_seq:
            step_quant_cpu_or_eager(
                p,
                g.detach().cpu().clone(),
                st,
                lr=lr,
                b1=beta1,
                b2=beta2,
                eps=eps,
                wd=wd,
                base_seed=seed + trial * 131,
                capturable=False,
                use_cautious=use_cautious,
                eff_mode=WEIGHT_MODE_BF16_SR_NOECO,
                state_format="packed",
                block_size=ADAMW4BIT_BLOCK_SIZE,
                philox_rounds=DEFAULT_PHILOX_ROUNDS,
                m_nf4_sr=m_nf4_sr,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
            )
        deltas.append(p.float() - w0.detach().cpu().float())
    stk = torch.stack(deltas, dim=0)
    return stk.mean(dim=0), stk.var(dim=0, unbiased=False)


def verify_backend_conformance(
    backend: ZipSRKernelBackend,
    *,
    device: torch.device | str = "cpu",
    seed: int = 2026,
    n_elements: int = 4096,
    n_steps: int = 4,
    n_trials: int = 16,
    lr: float = 5e-4,
    wd: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    bias_z_limit: float = 5.0,
    var_ratio_bounds: tuple[float, float] = (0.2, 5.0),
    check_zero_sync: bool = True,
    use_cautious: bool = True,
    m_nf4_sr: bool = False,
) -> ConformanceReport:
    """Verify protocol, statistical SR parity, IEEE-754 edge cases, tail & zero-sync safety."""
    dev = torch.device(device)
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    failures: list[str] = []

    proto_ok = isinstance(backend, ZipSRKernelBackend)
    checks["protocol"] = proto_ok
    if not proto_ok:
        return ConformanceReport(
            backend_name=str(getattr(backend, "name", type(backend).__name__)),
            passed=False,
            checks=checks,
            metrics=metrics,
            failures=["Backend does not conform to ZipSRKernelBackend Protocol."],
        )

    bname = str(backend.name)
    cc = None
    if dev.type == "cuda" and torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(dev)
        cc = (int(cap[0]), int(cap[1]))

    sup_kw = dict(
        device=dev,
        cc=cc,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        epilogue=EPILOGUE_NONE,
        param_dtype=torch.bfloat16,
        grad_dtype=torch.bfloat16,
        m_codebook="nf4",
        use_cautious=use_cautious,
        m_nf4_sr=m_nf4_sr,
    )
    sup_call_kw, sup_drop = _filter_opt_kwargs(backend.supports, sup_kw)
    if ("use_cautious" in sup_drop and not use_cautious) or ("m_nf4_sr" in sup_drop and m_nf4_sr):
        sup = False
    else:
        sup = bool(backend.supports(**sup_call_kw))
    checks["supports"] = sup
    if not sup:
        failures.append(f"Backend {bname!r} returned supports()=False for device={dev}.")
        return ConformanceReport(bname, False, checks, metrics, failures)

    torch.manual_seed(seed)
    w0 = (torch.randn(n_elements) * 0.1).to(device=dev, dtype=torch.bfloat16)
    g_seq = [
        (torch.randn(n_elements) * 0.02).to(device=dev, dtype=torch.bfloat16)
        for _ in range(n_steps)
    ]

    ref_mean, ref_var = _run_ref_trials(
        w0,
        g_seq,
        lr=lr,
        wd=wd,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        n_trials=n_trials,
        seed=seed,
        use_cautious=use_cautious,
        m_nf4_sr=m_nf4_sr,
    )

    deltas = []
    zero_sync_ok = True
    for trial in range(n_trials):
        p = w0.clone()
        st = _alloc_state(n_elements, dev)
        for si, g in enumerate(g_seq, start=1):
            lr_t, ibc1_t, ibc2_t, step_t = make_step_scalars_0d(
                dev, lr=lr, step=si, beta1=beta1, beta2=beta2
            )
            call_kw: dict[str, Any] = {
                "param": p,
                "grad": g.clone(),
                "m_q": st["m_q"],
                "v_q": st["v_q"],
                "m_scale": st["m_scale"],
                "v_scale": st["v_scale"],
                "kahan_i8": None,
                "lr_t": lr_t,
                "inv_bc1_t": ibc1_t,
                "inv_bc2_t": ibc2_t,
                "wd": wd,
                "beta1": beta1,
                "beta2": beta2,
                "eps": eps,
                "seed_u64": seed + trial * 997,
                "step_t": step_t,
                "param_id": trial,
                "weight_mode": WEIGHT_MODE_BF16_SR_NOECO,
                "epilogue": EPILOGUE_NONE,
                "epilogue_buffers": None,
                "stream": None,
                "use_cautious": use_cautious,
                "m_nf4_sr": m_nf4_sr,
            }
            step_kw, step_drop = _filter_opt_kwargs(backend.step_single, call_kw)
            if ("use_cautious" in step_drop and not use_cautious) or (
                "m_nf4_sr" in step_drop and m_nf4_sr
            ):
                failures.append(
                    f"Backend {bname!r}.step_single() lacks {sorted(step_drop)} for requested flags."
                )
                return ConformanceReport(bname, False, checks, metrics, failures)
            if check_zero_sync and trial == 0 and si == 1:
                try:
                    with contextlib.ExitStack() as stk_p:
                        for attr in ("item", "cpu", "tolist", "numpy"):
                            stk_p.enter_context(
                                patch.object(
                                    torch.Tensor,
                                    attr,
                                    side_effect=AssertionError(
                                        f"host sync .{attr}() in step_single"
                                    ),
                                )
                            )
                        if dev.type == "cuda":
                            stk_p.enter_context(
                                patch.object(
                                    torch.cuda,
                                    "synchronize",
                                    side_effect=AssertionError(
                                        "torch.cuda.synchronize() in step_single"
                                    ),
                                )
                            )
                        backend.step_single(**step_kw)
                except AssertionError:
                    zero_sync_ok = False
                    backend.step_single(**step_kw)
            else:
                backend.step_single(**step_kw)
        deltas.append((p.float() - w0.float()).cpu())

    stk = torch.stack(deltas, dim=0)
    bk_mean = stk.mean(dim=0)
    bk_var = stk.var(dim=0, unbiased=False)
    diff_mean = bk_mean - ref_mean
    # Global aggregate z-score (immune to single-element variance noise) + mean bias check.
    mean_err = float(diff_mean.abs().mean().item())
    pooled_se = float((ref_var.mean().clamp(min=1e-18).sqrt() / math.sqrt(float(n_trials))).item())
    z_score = mean_err / max(pooled_se, 1e-12)
    # Signed global mean bias relative to SE prevents systematic rounding drift.
    signed_bias_z = abs(float(diff_mean.mean().item())) / max(
        pooled_se / math.sqrt(float(n_elements)), 1e-12
    )
    v_ratio = float(bk_var.mean().item()) / max(float(ref_var.mean().item()), 1e-18)
    metrics["mean_abs_diff"] = round(mean_err, 8)
    metrics["bias_z_score"] = round(z_score, 4)
    metrics["signed_global_bias_z"] = round(signed_bias_z, 4)
    metrics["var_ratio"] = round(v_ratio, 4)

    unbiased_ok = (
        math.isfinite(z_score)
        and z_score <= float(bias_z_limit)
        and math.isfinite(signed_bias_z)
        and signed_bias_z <= float(bias_z_limit) * 2.0
    )
    var_ok = math.isfinite(v_ratio) and var_ratio_bounds[0] <= v_ratio <= var_ratio_bounds[1]
    checks["statistical_unbiasedness"] = unbiased_ok
    checks["variance_parity"] = var_ok
    checks["zero_host_sync"] = zero_sync_ok
    if not unbiased_ok:
        failures.append(
            f"Bias check failed (bias_z={z_score:.3f}, signed_global_z={signed_bias_z:.3f})."
        )
    if not var_ok:
        failures.append(f"Variance ratio {v_ratio:.3f} outside {var_ratio_bounds}.")
    if not zero_sync_ok:
        failures.append("step_single() invoked .item() host sync.")

    # IEEE-754 edge cases: +-0.0, extreme finite BF16, NaN, +-Inf must not crash or corrupt finite blocks.
    n_edge = 512
    p_e = torch.ones(n_edge, dtype=torch.bfloat16, device=dev)
    g_e = torch.full((n_edge,), 0.01, dtype=torch.bfloat16, device=dev)
    g_e[0] = 0.0
    g_e[1] = -0.0
    g_e[2] = float("nan")
    g_e[3] = float("inf")
    g_e[4] = float("-inf")
    g_e[128] = 1e20
    st_e = _alloc_state(n_edge, dev)
    lr_t, ibc1_t, ibc2_t, step_t = make_step_scalars_0d(
        dev, lr=lr, step=1, beta1=beta1, beta2=beta2
    )
    edge_ok = True
    try:
        backend.step_single(
            param=p_e,
            grad=g_e,
            m_q=st_e["m_q"],
            v_q=st_e["v_q"],
            m_scale=st_e["m_scale"],
            v_scale=st_e["v_scale"],
            kahan_i8=None,
            lr_t=lr_t,
            inv_bc1_t=ibc1_t,
            inv_bc2_t=ibc2_t,
            wd=wd,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            seed_u64=seed,
            step_t=step_t,
            param_id=99,
            weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
            epilogue=EPILOGUE_NONE,
            epilogue_buffers=None,
            stream=None,
        )
        # Clean finite blocks (256..512) must remain finite.
        edge_ok = bool(torch.isfinite(p_e[256:]).all().item())
    except Exception as exc:
        edge_ok = False
        failures.append(f"IEEE-754 edge test crashed: {type(exc).__name__}: {exc}")
    checks["ieee754_edges"] = edge_ok
    if not edge_ok and not any("IEEE-754" in f for f in failures):
        failures.append("IEEE-754 non-finite block leaked into clean finite block.")

    # Non-128 tail check: fail closed (ValueError) or preserve tail sentinel cleanly.
    tail_ok = False
    p_tail = torch.ones(135, dtype=torch.bfloat16, device=dev)
    p_tail[128:] = 42.0
    g_tail = torch.full((135,), 0.01, dtype=torch.bfloat16, device=dev)
    st_t = _alloc_state(256, dev)
    lr_t, ibc1_t, ibc2_t, step_t = make_step_scalars_0d(
        dev, lr=lr, step=1, beta1=beta1, beta2=beta2
    )
    try:
        backend.step_single(
            param=p_tail,
            grad=g_tail,
            m_q=st_t["m_q"],
            v_q=st_t["v_q"],
            m_scale=st_t["m_scale"],
            v_scale=st_t["v_scale"],
            kahan_i8=None,
            lr_t=lr_t,
            inv_bc1_t=ibc1_t,
            inv_bc2_t=ibc2_t,
            wd=wd,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            seed_u64=seed,
            step_t=step_t,
            param_id=101,
            weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
            epilogue=EPILOGUE_NONE,
            epilogue_buffers=None,
            stream=None,
        )
        tail_ok = bool(
            torch.equal(p_tail[128:], torch.full((7,), 42.0, dtype=torch.bfloat16, device=dev))
        )
    except ValueError:
        tail_ok = True
    except Exception as exc:
        failures.append(f"Non-128 tail test raised unexpected {type(exc).__name__}: {exc}")
    checks["non128_tail"] = tail_ok
    if not tail_ok:
        failures.append(
            "Non-128 tail test neither failed closed with ValueError nor preserved tail."
        )

    # Optional EPILOGUE_DIRTY_XOR_DELTA = 4 round-trip when supported.
    if backend.supports(
        device=dev,
        cc=cc,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        epilogue=EPILOGUE_DIRTY_XOR_DELTA,
        param_dtype=torch.bfloat16,
        grad_dtype=torch.bfloat16,
        m_codebook="nf4",
    ):
        p_d = w0.clone()
        st_d = _alloc_state(n_elements, dev)
        buf_d = allocate_delta_buffers(n_elements, dev)
        lr_t, ibc1_t, ibc2_t, step_t = make_step_scalars_0d(
            dev, lr=max(lr, 1e-2), step=1, beta1=beta1, beta2=beta2
        )
        backend.step_single(
            param=p_d,
            grad=g_seq[0].clone(),
            m_q=st_d["m_q"],
            v_q=st_d["v_q"],
            m_scale=st_d["m_scale"],
            v_scale=st_d["v_scale"],
            kahan_i8=None,
            lr_t=lr_t,
            inv_bc1_t=ibc1_t,
            inv_bc2_t=ibc2_t,
            wd=wd,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            seed_u64=seed,
            step_t=step_t,
            param_id=202,
            weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
            epilogue=EPILOGUE_DIRTY_XOR_DELTA,
            epilogue_buffers=buf_d,
            stream=None,
        )
        cnt, ovf = buf_d.read_count_and_overflow()
        d_mode = int(getattr(buf_d, "delta_mode", 0))
        w_rec = w0.clone()
        apply_xor_delta_inplace(
            w_rec, SparseTensorDelta("p_d", buf_d.idx_i32[:cnt], buf_d.val_u16[:cnt], d_mode)
        )
        ep_ok = (not ovf) and bool(torch.equal(w_rec, p_d))
        checks["epilogue_delta_roundtrip"] = ep_ok
        if not ep_ok:
            failures.append(f"EPILOGUE_DIRTY_XOR_DELTA round-trip mismatch (ovf={ovf}, cnt={cnt}).")

    # Cautious masking semantics: step 1 sets m > 0; step 2 flips sign with smaller magnitude so m_new * g < 0 on first 50%.
    n_c = max(256, (n_elements // 256) * 256)
    p_c = torch.ones(n_c, dtype=torch.bfloat16, device=dev)
    st_c = _alloc_state(n_c, dev)
    c_lr, c_wd = 2e-2, 0.0
    g_c1 = torch.full((n_c,), 0.5, dtype=torch.bfloat16, device=dev)
    g_c2 = torch.full((n_c,), 0.05, dtype=torch.bfloat16, device=dev)
    g_c2[: n_c // 2] = -0.05
    lr_c, ib1_c, ib2_c, st1_c = make_step_scalars_0d(dev, lr=c_lr, step=1, beta1=beta1, beta2=beta2)
    c1_kw, _ = _filter_opt_kwargs(
        backend.step_single,
        dict(
            param=p_c, grad=g_c1, m_q=st_c["m_q"], v_q=st_c["v_q"],
            m_scale=st_c["m_scale"], v_scale=st_c["v_scale"], kahan_i8=None,
            lr_t=lr_c, inv_bc1_t=ib1_c, inv_bc2_t=ib2_c, wd=c_wd,
            beta1=beta1, beta2=beta2, eps=eps, seed_u64=seed + 7, step_t=st1_c,
            param_id=303, weight_mode=WEIGHT_MODE_BF16_SR_NOECO, epilogue=EPILOGUE_NONE,
            epilogue_buffers=None, stream=None, use_cautious=use_cautious, m_nf4_sr=m_nf4_sr,
        ),
    )  # fmt: skip
    backend.step_single(**c1_kw)
    p_after1 = p_c.float().clone()
    lr_c2, ib1_c2, ib2_c2, st2_c = make_step_scalars_0d(dev, lr=c_lr, step=2, beta1=beta1, beta2=beta2)  # fmt: skip
    c2_kw, _ = _filter_opt_kwargs(
        backend.step_single,
        dict(
            param=p_c, grad=g_c2, m_q=st_c["m_q"], v_q=st_c["v_q"],
            m_scale=st_c["m_scale"], v_scale=st_c["v_scale"], kahan_i8=None,
            lr_t=lr_c2, inv_bc1_t=ib1_c2, inv_bc2_t=ib2_c2, wd=c_wd,
            beta1=beta1, beta2=beta2, eps=eps, seed_u64=seed + 7, step_t=st2_c,
            param_id=303, weight_mode=WEIGHT_MODE_BF16_SR_NOECO, epilogue=EPILOGUE_NONE,
            epilogue_buffers=None, stream=None, use_cautious=use_cautious, m_nf4_sr=m_nf4_sr,
        ),
    )  # fmt: skip
    backend.step_single(**c2_kw)
    delta2 = (p_c.float() - p_after1).cpu()
    masked_abs = float(delta2[: n_c // 2].abs().mean().item())
    active_abs = float(delta2[n_c // 2 :].abs().mean().item())
    metrics["cautious_masked_mean_abs"] = round(masked_abs, 6)
    metrics["cautious_active_mean_abs"] = round(active_abs, 6)
    if use_cautious:
        caut_ok = active_abs > 1e-3 and masked_abs <= active_abs * 0.15
    else:
        caut_ok = active_abs > 1e-3 and masked_abs >= active_abs * 0.5
    checks["cautious_semantics"] = caut_ok
    if not caut_ok:
        failures.append(
            f"cautious_semantics failed for use_cautious={use_cautious} "
            f"(masked_abs={masked_abs:.5f}, active_abs={active_abs:.5f})."
        )

    # State layout contract: even-positive / odd-negative nibble packing + v_scale domain = max(|v|).
    assert STATE_LAYOUT_CONTRACT["nibble_order"] == "lo_even_hi_odd"
    assert STATE_LAYOUT_CONTRACT["v_scale_domain"] == "v"
    n_l = 128
    p_l = torch.ones(n_l, dtype=torch.bfloat16, device=dev)
    g_l = torch.empty(n_l, dtype=torch.bfloat16, device=dev)
    g_l[0::2] = 0.25
    g_l[1::2] = -0.05
    st_l = _alloc_state(n_l, dev)
    lr_l, ib1_l, ib2_l, st1_l = make_step_scalars_0d(dev, lr=lr, step=1, beta1=beta1, beta2=beta2)
    l_kw, _ = _filter_opt_kwargs(
        backend.step_single,
        dict(
            param=p_l, grad=g_l, m_q=st_l["m_q"], v_q=st_l["v_q"],
            m_scale=st_l["m_scale"], v_scale=st_l["v_scale"], kahan_i8=None,
            lr_t=lr_l, inv_bc1_t=ib1_l, inv_bc2_t=ib2_l, wd=0.0,
            beta1=beta1, beta2=beta2, eps=eps, seed_u64=seed + 11, step_t=st1_l,
            param_id=0, weight_mode=WEIGHT_MODE_BF16_SR_NOECO, epilogue=EPILOGUE_NONE,
            epilogue_buffers=None, stream=None, use_cautious=use_cautious, m_nf4_sr=False,
        ),
    )  # fmt: skip
    backend.step_single(**l_kw)
    p_lr = torch.ones(n_l, dtype=torch.bfloat16)
    st_lr = _alloc_state(n_l, torch.device("cpu"))
    step_quant_cpu_or_eager(
        p_lr, g_l.cpu().clone(), st_lr, lr=lr, b1=beta1, b2=beta2, eps=eps, wd=0.0,
        base_seed=seed + 11, capturable=False, use_cautious=use_cautious,
        eff_mode=WEIGHT_MODE_BF16_SR_NOECO, state_format="packed", block_size=128,
        philox_rounds=DEFAULT_PHILOX_ROUNDS, m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.15,
    )  # fmt: skip
    mq_b = st_l["m_q"].cpu()
    lo_n = mq_b & 0x0F
    hi_n = (mq_b >> 4) & 0x0F
    nibble_ok = bool((lo_n >= 8).all().item() and (hi_n <= 6).all().item())
    vs_got = float(st_l["v_scale"].cpu()[0].item())
    vs_ref = float(st_lr["v_scale"][0].item())
    vs_rel = abs(vs_got - vs_ref) / max(vs_ref, 1e-12)
    ms_got = float(st_l["m_scale"].cpu()[0].item())
    ms_ref = float(st_lr["m_scale"][0].item())
    ms_rel = abs(ms_got - ms_ref) / max(ms_ref, 1e-12)
    mq_eq = bool(torch.equal(mq_b, st_lr["m_q"]))
    # v_q uses stochastic rounding: verify nibble order + ±1-bin parity across independent PRNG salts.
    vq_b = st_l["v_q"].cpu()
    vq_r = st_lr["v_q"]
    v_lo_b, v_hi_b = (vq_b & 0x0F).to(torch.int16), ((vq_b >> 4) & 0x0F).to(torch.int16)
    v_lo_r, v_hi_r = (vq_r & 0x0F).to(torch.int16), ((vq_r >> 4) & 0x0F).to(torch.int16)
    vq_ok = bool(
        (v_lo_b > v_hi_b).all().item()
        and ((v_lo_b - v_lo_r).abs() <= 1).all().item()
        and ((v_hi_b - v_hi_r).abs() <= 1).all().item()
    )
    layout_ok = nibble_ok and vs_rel <= 0.05 and ms_rel <= 0.05 and mq_eq and vq_ok
    metrics["state_layout_v_scale_rel_err"] = round(vs_rel, 6)
    checks["state_layout_contract"] = layout_ok
    if not layout_ok:
        failures.append(
            f"state_layout_contract failed (nibble_ok={nibble_ok}, vs_rel={vs_rel:.4f}, "
            f"ms_rel={ms_rel:.4f}, mq_eq={mq_eq}, vq_ok={vq_ok})."
        )

    # Optional ZipSRMultiTensorKernelBackend consistency check (N=1 and N=4).
    if isinstance(backend, ZipSRMultiTensorKernelBackend):
        mt_ok = True
        for n_t in (1, 4):
            ps_m = [torch.ones(256, dtype=torch.bfloat16, device=dev) for _ in range(n_t)]
            gs_m = [torch.full((256,), 0.02, dtype=torch.bfloat16, device=dev) for _ in range(n_t)]
            sts_m = [_alloc_state(256, dev) for _ in range(n_t)]
            lr_m, ib1_m, ib2_m, st_m = make_step_scalars_0d(
                dev, lr=lr, step=1, beta1=beta1, beta2=beta2
            )
            hdl = backend.prepare_multi(ps_m, sts_m, device=dev)
            backend.step_multi(
                hdl, gs_m, lr_t=lr_m, inv_bc1_t=ib1_m, inv_bc2_t=ib2_m, step_t=st_m,
                weight_mode=WEIGHT_MODE_BF16_SR_NOECO, beta1=beta1, beta2=beta2, eps=eps,
                wds=[wd] * n_t, seeds_u64=[seed + 50 + i for i in range(n_t)],
                use_cautious=use_cautious, m_nf4_sr=m_nf4_sr, stream=None,
            )  # fmt: skip
            if not all(bool(torch.isfinite(x).all().item()) for x in ps_m):
                mt_ok = False
                failures.append(f"multitensor N={n_t} produced non-finite weights.")
            for i in range(n_t):
                ps_r = torch.ones(256, dtype=torch.bfloat16, device=dev)
                st_r = _alloc_state(256, dev)
                backend.step_single(
                    param=ps_r, grad=gs_m[i].clone(), m_q=st_r["m_q"], v_q=st_r["v_q"],
                    m_scale=st_r["m_scale"], v_scale=st_r["v_scale"], kahan_i8=None,
                    lr_t=lr_m, inv_bc1_t=ib1_m, inv_bc2_t=ib2_m, wd=wd, beta1=beta1, beta2=beta2,
                    eps=eps, seed_u64=seed + 50 + i, step_t=st_m, param_id=0,
                    weight_mode=WEIGHT_MODE_BF16_SR_NOECO, epilogue=EPILOGUE_NONE,
                    epilogue_buffers=None, stream=None, use_cautious=use_cautious, m_nf4_sr=m_nf4_sr,
                )  # fmt: skip
                if not (
                    torch.equal(sts_m[i]["m_q"], st_r["m_q"])
                    and torch.equal(sts_m[i]["v_q"], st_r["v_q"])
                    and torch.allclose(sts_m[i]["v_scale"], st_r["v_scale"], rtol=1e-4, atol=1e-8)
                ):
                    mt_ok = False
                    failures.append(f"multitensor N={n_t} item {i} state drifted vs step_single.")
        checks["multitensor_n1_n4"] = mt_ok

    passed = all(checks.values()) and not failures
    return ConformanceReport(
        backend_name=bname,
        passed=passed,
        checks=checks,
        metrics=metrics,
        failures=failures,
    )


__all__ = ["ConformanceReport", "verify_backend_conformance"]
