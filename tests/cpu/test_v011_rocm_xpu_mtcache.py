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
"""CPU + mock tests for Direction #1: ROCm profiles, `_mt_cache`, Philox scalar-hi, and XPU."""

from __future__ import annotations

import types
import warnings
from typing import Any

import pytest
import torch

from zipsr_adamw import _device
from zipsr_adamw.distributed.cpu_offload import CPUOffloadZipSR
from zipsr_adamw.distributed.ddp_controller import DDPTransientFP32GradController
from zipsr_adamw.kernels import triton_v3
from zipsr_adamw.losses.chunked_ce import chunked_linear_cross_entropy
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.quant import (
    DYN4_LEVELS_TUPLE,
    dyn4_sr_prob_and_quant_nodiv,
    philox4x32,
)


def _philox4x32_scalar_hi_pyref(
    seed: int,
    c0_vec: torch.Tensor,
    c1_scalar: int,
    c2_scalar: int,
    c3_scalar: int,
    n_rounds: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m0 = 0xD2511F53
    m1 = 0xCD9E8D57
    w0 = 0x9E3779B9
    w1 = 0xBB67AE85
    mask = 0xFFFFFFFF

    k0 = int(seed) & mask
    k1 = (int(seed) >> 32) & mask
    c0_i64 = c0_vec.to(dtype=torch.int64) & mask
    p0 = c0_i64 * m0
    hi0 = (p0 >> 32) & mask
    lo0 = p0 & mask
    p1_s = (int(c2_scalar) & mask) * m1
    hi1_s = (p1_s >> 32) & mask
    lo1_s = p1_s & mask

    ctr0 = torch.full_like(c0_i64, (hi1_s ^ (int(c1_scalar) & mask) ^ k0) & mask)
    ctr1 = torch.full_like(c0_i64, lo1_s)
    ctr2 = (hi0 ^ (int(c3_scalar) & mask) ^ k1) & mask
    ctr3 = lo0

    for _ in range(1, n_rounds):
        k0 = (k0 + w0) & mask
        k1 = (k1 + w1) & mask
        q0 = (ctr0 & mask) * m0
        h0, l0 = (q0 >> 32) & mask, q0 & mask
        q1 = (ctr2 & mask) * m1
        h1, l1 = (q1 >> 32) & mask, q1 & mask
        ctr0 = (h1 ^ ctr1 ^ k0) & mask
        ctr1 = l1
        ctr2 = (h0 ^ ctr3 ^ k1) & mask
        ctr3 = l0
    return ctr0, ctr1, ctr2, ctr3


def test_mt_cache_constant_across_20_steps_with_changing_lr_and_gptr() -> None:
    p1 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p1, p2], lr=1e-3, use_triton=False, mt_cache_max_entries=2)

    def _mk_items(g1: torch.Tensor, g2: torch.Tensor) -> list[dict[str, Any]]:
        out = []
        for idx, (p, g) in enumerate([(p1, g1), (p2, g2)]):
            st = opt._init_param_state(
                p, opt.param_groups[0], use_fp32_state=False, capturable=False
            )
            opt.state.setdefault(p, st)
            st = opt.state[p]
            out.append(
                {
                    "p_local": p,
                    "g_local": g,
                    "m_q": st["m_q"],
                    "m_scale": st["m_scale"],
                    "v_q": st["v_q"],
                    "v_scale": st["v_scale"],
                    "kahan": None,
                    "n_blk": p.numel() // 128,
                    "seed_i64": 100 + idx,
                    "wd": 0.01,
                }
            )
        return out

    topo_key = ("cpu", True, True, 1, True, (id(p1), id(p2)))
    keep_refs: list[torch.Tensor] = []
    first_g_buf = None
    for step in range(20):
        # Change lr and allocate distinct gradient buffers every step.
        opt.param_groups[0]["lr"] = 1e-3 * (0.95**step)
        g1 = torch.randn_like(p1)
        g2 = torch.randn_like(p2)
        keep_refs.extend([g1, g2])
        bucket = opt._build_or_get_mt_bucket(topo_key, _mk_items(g1, g2))
        if first_g_buf is None:
            first_g_buf = bucket["g_ptrs"]
        else:
            assert bucket["g_ptrs"] is first_g_buf
        assert bucket["g_ptrs"].tolist() == [g1.data_ptr(), g2.data_ptr()]

    assert opt._mt_cache_builds == 1
    assert len(opt._mt_cache) == 1

    # Verify LRU eviction honors mt_cache_max_entries=2.
    g_tmp = torch.randn_like(p1)
    g_tmp2 = torch.randn_like(p2)
    items = _mk_items(g_tmp, g_tmp2)
    opt._build_or_get_mt_bucket(("k2",), items)
    opt._build_or_get_mt_bucket(("k3",), items)
    assert len(opt._mt_cache) == 2
    assert topo_key not in opt._mt_cache


def test_backend_profiles_rdna34_cdna3_cuda_and_xpu(monkeypatch: pytest.MonkeyPatch) -> None:
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    triton_v3._WARNED_MAXNREG_DEVICES.clear()

    # 1) RDNA3 (gfx1101)
    monkeypatch.setattr(torch.version, "hip", "6.4.43484", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: types.SimpleNamespace(gcnArchName="gfx1101:sramecc+:xnack-"),
    )
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    prof_rdna = triton_v3.resolve_backend_profile("cuda:0")
    assert prof_rdna.family == "rdna34"
    assert prof_rdna.num_warps == 1
    assert prof_rdna.num_stages == 1
    assert prof_rdna.blocks_per_program == 8
    assert prof_rdna.blocks_per_program_mt == 4
    assert prof_rdna.mt_max_numel == -1
    kw_rdna = triton_v3.triton_launch_kwargs("cuda:0", maxnreg=64)
    assert kw_rdna["num_warps"] == 1
    assert kw_rdna["num_stages"] == 1
    assert "maxnreg" not in kw_rdna

    # 2) CDNA3 (gfx942)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: types.SimpleNamespace(gcnArchName="gfx942"),
    )
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    prof_cdna = triton_v3.resolve_backend_profile("cuda:0")
    assert prof_cdna.family == "cdna3"
    assert prof_cdna.num_warps == 2
    assert prof_cdna.num_stages == 1
    assert prof_cdna.blocks_per_program == 4
    assert prof_cdna.mt_max_numel == -1

    # 3) Non-HIP CUDA (sm_90 vs sm_75)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    prof_sm90 = triton_v3.resolve_backend_profile("cuda:0")
    assert prof_sm90.family == "cuda"
    assert prof_sm90.num_warps == 1
    assert prof_sm90.num_stages == 2
    assert prof_sm90.blocks_per_program == 8
    assert prof_sm90.mt_max_numel == -1

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    prof_sm75 = triton_v3.resolve_backend_profile("cuda:0")
    assert prof_sm75.blocks_per_program == 4

    # 4) Intel XPU (RT-01/RT-02: preserve .ca cache_modifier per triton-xpu #8721)
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    prof_xpu = triton_v3.resolve_backend_profile("xpu:0")
    assert prof_xpu.family == "xpu"
    assert prof_xpu.num_warps == 4
    assert prof_xpu.num_stages == 1
    assert prof_xpu.use_l1_lut is True
    assert prof_xpu.lut_cache_mod == ".ca"
    assert prof_xpu.mt_max_numel == -1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kw_xpu = triton_v3.triton_launch_kwargs("xpu:0", maxnreg=64)
    assert kw_xpu == {"num_warps": 4, "num_stages": 1}
    assert any("maxnreg" in str(w.message) for w in caught)

    # Restore clean cache
    triton_v3._BACKEND_PROFILE_CACHE.clear()


def test_philox_scalar_hi_bit_exact_including_2p31_boundary() -> None:
    seed = 0xDEADBEEF_12345678
    offs_64 = torch.arange(64, dtype=torch.int64)
    for byte_base in (0, 64 * 17, (1 << 32) - 64, 1 << 32, (1 << 33) + 64 * 5):
        offsets = byte_base + offs_64
        for step_val in (0, 1, 42, (1 << 32) + 7):
            ref = philox4x32(seed, offsets, step_counter=step_val, n_rounds=7)
            c0_vec = ((byte_base & 0xFFFFFFFF) + offs_64) & 0xFFFFFFFF
            c1_scalar = (byte_base >> 32) & 0xFFFFFFFF
            c2_scalar = step_val & 0xFFFFFFFF
            c3_scalar = (step_val >> 32) & 0xFFFFFFFF
            got = _philox4x32_scalar_hi_pyref(
                seed, c0_vec, c1_scalar, c2_scalar, c3_scalar, n_rounds=7
            )
            for a, b in zip(ref, got, strict=True):
                assert torch.equal(a, b), f"Mismatch at byte_base={byte_base}, step={step_val}"


def test_rc6_endpoint_guard_parity_across_all_dyn4_levels() -> None:
    v_sc = torch.tensor([[1.0], [1e-4], [1e3]], dtype=torch.float32)
    inv_sbc2 = 1.05
    eps = 1e-8
    levels = torch.tensor(DYN4_LEVELS_TUPLE, dtype=torch.float32)
    for r in range(v_sc.shape[0]):
        sc = float(v_sc[r, 0].item())
        scale_sqrt = torch.full((16, 1), (sc**0.5) * inv_sbc2, dtype=torch.float32)
        inv_scale_sqrt = 1.0 / torch.clamp(scale_sqrt, min=1e-30)
        v_pos = (levels * sc).unsqueeze(1)
        sqrt_v = torch.sqrt(v_pos) * inv_sbc2
        inv_den = 1.0 / (sqrt_v + eps)
        u_rand = torch.full_like(v_pos, 0.5)
        q_ref, p_left_ref = dyn4_sr_prob_and_quant_nodiv(
            v_pos,
            sqrt_v,
            inv_den,
            torch.full_like(scale_sqrt, 1.0 / sc),
            scale_sqrt,
            inv_scale_sqrt,
            eps,
            u_rand,
            v_sc=torch.full_like(scale_sqrt, sc),
        )
        # RT-05: verify exact lo_lvl/hi_lvl guards with 0 mismatches (no ULP relaxation).
        lo = torch.clamp(torch.arange(16), max=14)
        at_lo = (levels.unsqueeze(1) <= levels[lo].unsqueeze(1)) | (
            v_pos <= levels[lo].unsqueeze(1) * sc
        )
        at_hi = (levels.unsqueeze(1) >= levels[lo + 1].unsqueeze(1)) | (
            v_pos >= levels[lo + 1].unsqueeze(1) * sc
        )
        for i in range(16):
            if i == 0:
                assert bool(at_lo[i, 0]) and float(p_left_ref[i, 0]) == 1.0
            elif i == 15:
                assert (
                    bool(at_hi[i, 0]) and float(p_left_ref[i, 0]) == 0.0 and int(q_ref[i, 0]) == 15
                )
            else:
                assert int(q_ref[i, 0]) == i
                assert bool(at_lo[i, 0]) or bool(at_hi[i, 0])
                assert float(p_left_ref[i, 0].item()) in (0.0, 1.0)


def test_xpu_mock_device_helpers_and_chunked_ce_autocast(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _FakeStream:
        def __init__(self, device: Any = None) -> None:
            self.device = device
            calls.append("stream_init")

        def wait_event(self, _ev: Any) -> None:
            calls.append("wait_event")

        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _FakeEvent:
        def record(self, _s: Any) -> None:
            calls.append("ev_record")

        def synchronize(self) -> None:
            calls.append("ev_sync")

    fake_xpu = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: False,
        current_device=lambda: 0,
        _is_in_bad_fork=lambda: False,
        manual_seed_all=lambda _s: None,
        Stream=_FakeStream,
        current_stream=lambda _dev=None: _FakeStream(_dev),
        stream=lambda s: s,
        Event=_FakeEvent,
    )
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)
    assert _device.is_xpu_available() is True
    assert _device.is_xpu_bf16_supported() is False
    assert _device.get_device_module("xpu:0") is fake_xpu
    assert _device.pin_memory_supported("xpu:0") is True

    # Strict BF16 validation rejects XPU when BF16 unsupported.
    fake_p = types.SimpleNamespace(dtype=torch.bfloat16, device=torch.device("xpu:0"))
    fake_g = types.SimpleNamespace(dtype=torch.bfloat16, device=torch.device("xpu:0"))
    with pytest.raises(RuntimeError, match="is_bf16_supported"):
        triton_v3.validate_triton_kernel_dtypes(fake_p, fake_g, strict=True)  # type: ignore[arg-type]

    # CPUOffloadZipSR and DDPTransientFP32GradController accept mocked device module cleanly.
    p = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    off = CPUOffloadZipSR([p], pin_memory=False)
    assert off.report_device_vs_host_bytes()["state_device_bytes"] == 0
    s0, s1 = off._get_copy_streams(torch.device("xpu:0"))
    assert s0 is not s1
    assert calls.count("stream_init") == 2

    m = torch.nn.Linear(8, 8)
    ddp_ctl = DDPTransientFP32GradController(m, register_hooks=False)
    ddp_ctl._pending_events.append((torch.device("xpu:0"), _FakeEvent()))
    ddp_ctl.step_and_release(torch.optim.SGD(m.parameters(), lr=0.01))
    assert "wait_event" in calls

    # Verify chunked_linear_cross_entropy honors CPU BF16 autocast (L195 fix).
    torch.manual_seed(0)
    hidden = torch.randn(4, 16, requires_grad=True)
    head = torch.nn.Linear(16, 32, bias=False)
    labels = torch.randint(0, 32, (4,))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss_chunk = chunked_linear_cross_entropy(hidden, head, labels, chunk_size=2)
        logits_ref = head(hidden.bfloat16()).float()
        loss_ref = torch.nn.functional.cross_entropy(logits_ref, labels)
    assert torch.allclose(loss_chunk, loss_ref, atol=1e-4, rtol=1e-4)
