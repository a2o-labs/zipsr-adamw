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
"""Regression tests for v0.2.8.6 clean-room red-team fixes (RT-1 & RT-2)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.core.step_cpu import step_moe3d_cpu_ref
from zipsr_adamw.distributed.cpu_offload import CPUOffloadZipSR
from zipsr_adamw.distributed.dcp_fdp_writer import (
    ZipSRIOUringFDPStorageReader,
    ZipSRIOUringFDPStorageWriter,
)
from zipsr_adamw.distributed.iouring_fdp import validate_io_alignment
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon.triton_muon_int8 import (
    decode_e8m0_to_f32,
    encode_f32_to_e8m0,
    launch_muon_int8_prepare,
)
from zipsr_adamw.integrations.tail_switch import ZipSRTailSwitchCallback, _unwrap_zipsr_optimizer
from zipsr_adamw.kernels.backend import (
    _BACKEND_PROFILE_CACHE,
    resolve_backend_profile,
    triton_launch_kwargs,
)
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime.delta_sync import (
    DELTA_MODE_SIGNED_ULP_MOD16,
    DELTA_MODE_XOR_U16,
    AnchorFullSyncRequired,
    SliceGuardTable,
    SparseTensorDelta,
    apply_signed_ulp_delta_inplace,
    apply_vllm_sparse_patch,
    apply_xor_delta_inplace,
    build_vllm_sparse_patch_payload,
    coalesce_signed_delta_patches,
    compute_layout_signature,
    sglang_zipsr_sparse_weight_loader,
    validate_sparse_delta_layout,
)
from zipsr_adamw.runtime.grad_guard import attach_nonfinite_grad_guard
from zipsr_adamw.runtime.kernels.triton_delta_epilogue import (
    DELTA_MODE_MONO_TRIT_1ULP,
    DeltaBuffers,
    advance_step_and_validate_lr,
)


def test_rt1_p0_1_grad_guard_distributed_all_reduce() -> None:
    """Rank 0 finite + Rank 1 non-finite must globally skip via dist.all_reduce(MAX)."""
    w = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    opt = ZipSRAdamW([w], lr=1e-2, mode="bf16_sr_noeco")
    guard = attach_nonfinite_grad_guard(opt, max_consecutive_skips=2)
    w.grad = torch.ones_like(w)
    w_before = w.detach().clone()

    def fake_all_reduce(t: torch.Tensor, op: object = None, group: object = None) -> None:
        del op, group
        t.fill_(1)

    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist, "get_backend", return_value="gloo"),
        patch.object(dist, "all_reduce", side_effect=fake_all_reduce) as ar_mock,
    ):
        opt.step()

    assert ar_mock.call_count == 1
    assert guard.skipped_steps == 1
    assert opt._global_step == 0
    assert torch.equal(w.detach(), w_before)


def test_rt1_p1_2_grad_guard_blocks_step_in_backward_both_orders() -> None:
    """Fail closed whether guard attaches before or after step_in_backward controller."""
    m = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
    opt1 = ZipSRAdamW(m.parameters(), lr=1e-3, mode="bf16_sr_noeco")
    attach_nonfinite_grad_guard(opt1)
    with pytest.raises(ValueError, match="NonFiniteGradGuard"):
        ZipsrEmb32StepController(m, opt1, step_in_backward=True)
    assert getattr(opt1, "_step_controller", None) is None

    opt2 = ZipSRAdamW(m.parameters(), lr=1e-3, mode="bf16_sr_noeco")
    ZipsrEmb32StepController(m, opt2, step_in_backward=True)
    with pytest.raises(ValueError, match="step_in_backward"):
        attach_nonfinite_grad_guard(opt2)


def test_rt1_p2_2_grad_guard_mixed_fp32_bf16_bucketing() -> None:
    """Mixed FP32 + BF16 grads must be grouped by (device, dtype) for _foreach_norm."""
    p_fp32 = nn.Parameter(torch.ones(8, dtype=torch.float32))
    p_bf16 = nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p_fp32, p_bf16], lr=1e-3, mode="bf16_sr_noeco")
    attach_nonfinite_grad_guard(opt)
    p_fp32.grad = torch.ones_like(p_fp32)
    p_bf16.grad = torch.ones_like(p_bf16)

    orig_fn = torch._foreach_norm
    bucket_dtypes: list[set[torch.dtype]] = []

    def spy_norm(tensors: list[torch.Tensor], *a: object, **kw: object):
        bucket_dtypes.append({t.dtype for t in tensors})
        return orig_fn(tensors, *a, **kw)

    with patch.object(torch, "_foreach_norm", side_effect=spy_norm):
        opt.step()

    assert len(bucket_dtypes) == 2
    assert all(len(s) == 1 for s in bucket_dtypes)


def test_rt1_p0_2_muon_prepare_validation_and_scale_dtype_conversion() -> None:
    """launch_muon_int8_prepare validates dtypes/shapes; load_state_dict converts m_scale dtype."""
    g = torch.randn(4, 128, dtype=torch.float32)
    m_q = torch.zeros(4, 128, dtype=torch.int8)
    m_scale_u8 = torch.full((4, 1), 127, dtype=torch.uint8)
    m_scale_f32 = torch.ones(4, 1, dtype=torch.float32)
    out = torch.zeros(4, 128, dtype=torch.bfloat16)

    with pytest.raises(TypeError, match="m_scale dtype"):
        launch_muon_int8_prepare(
            g, m_q, m_scale_u8, out, beta=0.95, scale_dtype="fp32", use_triton=False
        )
    with pytest.raises(TypeError, match="m_scale dtype"):
        launch_muon_int8_prepare(
            g, m_q, m_scale_f32, out, beta=0.95, scale_dtype="e8m0", use_triton=False
        )

    # Empty 2D returns cleanly
    e_g = torch.empty(0, 128, dtype=torch.float32)
    e_q = torch.empty(0, 128, dtype=torch.int8)
    e_s = torch.empty(0, 1, dtype=torch.uint8)
    e_o = torch.empty(0, 128, dtype=torch.bfloat16)
    assert launch_muon_int8_prepare(e_g, e_q, e_s, e_o, beta=0.95, scale_dtype="e8m0") is e_o

    # DCP-stripped load converts uint8 -> fp32 and fp32 -> uint8
    m_src = nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    w_src = m_src.weight
    opt_e8 = MuonWithZipSRAux(m_src, muon_momentum_mode="int8_block128", muon_scale_dtype="e8m0")
    w_src.grad = torch.randn_like(w_src)
    opt_e8.step()
    sd_e8 = opt_e8.state_dict()
    stripped_e8 = {"state": sd_e8["state"], "param_groups": sd_e8["param_groups"]}

    m_dst_f32 = nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        m_dst_f32.weight.copy_(w_src.detach())
    w_dst_f32 = m_dst_f32.weight
    opt_f32 = MuonWithZipSRAux(
        m_dst_f32, muon_momentum_mode="int8_block128", muon_scale_dtype="fp32"
    )
    opt_f32.load_state_dict(stripped_e8, strict_meta=False)
    assert opt_f32.muon_state[w_dst_f32]["m_scale"].dtype == torch.float32

    m_dst_e8 = nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        m_dst_e8.weight.copy_(w_src.detach())
    w_dst_e8 = m_dst_e8.weight
    opt_f32.step()
    sd_f32 = opt_f32.state_dict()
    stripped_f32 = {"state": sd_f32["state"], "param_groups": sd_f32["param_groups"]}
    opt_e8_b = MuonWithZipSRAux(
        m_dst_e8, muon_momentum_mode="int8_block128", muon_scale_dtype="e8m0"
    )
    opt_e8_b.load_state_dict(stripped_f32, strict_meta=False)
    assert opt_e8_b.muon_state[w_dst_e8]["m_scale"].dtype == torch.uint8


def test_rt1_p1_1_muon_e8m0_exact_bit_level_rceil() -> None:
    """Exact IEEE-754 bit-level RCEIL satisfies eff >= s across powers of 2 and +1 ULP."""
    vals = []
    for k in range(-125, 127):
        base = math.ldexp(1.0, k)
        vals.extend([base, math.nextafter(base, math.inf)])
    s_t = torch.tensor(vals, dtype=torch.float32)
    e8, eff = encode_f32_to_e8m0(s_t)
    assert e8.dtype == torch.uint8
    assert torch.all(eff >= s_t), f"RCEIL violated at {(eff < s_t).nonzero()[:5]}"
    assert torch.equal(eff, decode_e8m0_to_f32(e8))


def test_rt1_p2_5_muon_mono_trit_rejects_block_gt_128() -> None:
    from zipsr_adamw.integrations.muon.triton_muon_int8 import _validate_muon_epilogue

    p = torch.ones(256, dtype=torch.bfloat16)
    o = torch.zeros_like(p)
    buf = DeltaBuffers(
        idx_i32=torch.zeros(256, dtype=torch.int64),
        val_u16=torch.zeros(256, dtype=torch.uint16),
        cursor_i32=torch.zeros(1, dtype=torch.int32),
        overflow_i32=torch.zeros(1, dtype=torch.int32),
        max_entries=256,
        cnt_b_u8=torch.zeros(16, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="block_size <= 128"):
        _validate_muon_epilogue(4, DELTA_MODE_MONO_TRIT_1ULP, buf, p, o, block_size=256)


def test_rt1_p1_3_epilogue_eager_lr_scale_not_strict() -> None:
    adv = advance_step_and_validate_lr(
        {"step": 0},
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        dev=torch.device("cpu"),
        lr_scale=torch.tensor(0.5),
        capturable=False,
        strict_step_t=False,
    )
    assert adv.ok


def test_rt1_p1_4_and_p1_5_moe3d_kahan_lazy_wd_and_dyn_signed() -> None:
    """Capturable Kahan MoE3D preserves pending lazy_exact WD on lr=0; dyn_signed floor matches."""
    p = torch.full((2, 1, 128), 2.0, dtype=torch.bfloat16)
    g = torch.zeros((2, 1, 128), dtype=torch.float32)
    st = {
        "step": torch.tensor(1.0),
        "m_q": torch.zeros((2, 1, 64), dtype=torch.uint8),
        "v_q": torch.zeros((2, 1, 64), dtype=torch.uint8),
        "m_scale": torch.full((2, 1), 1e-6, dtype=torch.float32),
        "v_scale": torch.full((2, 1), 1e-6, dtype=torch.float32),
        "kahan_i8": torch.zeros((2, 128), dtype=torch.int8),
        "log_decay_acc": torch.tensor(-1.0, dtype=torch.float32),
        "expert_log_decay_acc": torch.zeros(2, dtype=torch.float32),
        "expert_steps": torch.ones(2, dtype=torch.int64),
    }
    step_moe3d_cpu_ref(
        p,
        g,
        st,
        lr=torch.tensor(0.0),
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.1,
        base_seed=42,
        weight_mode=2,
        capturable=True,
        cold_wd_policy="lazy_exact",
        active_expert_mask=torch.tensor([1, 0], dtype=torch.uint8),
    )
    assert float(p[0, 0, 0].item()) < 1.0, (
        f"Pending lazy_exact WD dropped on lr=0: {p[0, 0, 0].item()}"
    )
    assert math.isclose(float(st["expert_log_decay_acc"][0].item()), -1.0, rel_tol=1e-5)

    # dyn_signed zero-v floor guard
    p2 = torch.ones((1, 1, 128), dtype=torch.bfloat16)
    g2 = torch.full((1, 1, 128), 0.01, dtype=torch.float32)
    g2[0, 0, 0] = 1.0
    st2 = {
        "step": 0,
        "m_q": torch.zeros((1, 1, 64), dtype=torch.uint8),
        "v_q": torch.zeros((1, 1, 64), dtype=torch.uint8),
        "m_scale": torch.full((1, 1), 1e-6, dtype=torch.float32),
        "v_scale": torch.full((1, 1), 1e-6, dtype=torch.float32),
        "expert_steps": torch.zeros(1, dtype=torch.int64),
    }
    step_moe3d_cpu_ref(
        p2,
        g2,
        st2,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-2,
        weight_decay=0.0,
        base_seed=42,
        weight_mode=1,
        m_codebook="dyn_signed",
    )
    qm_lo = st2["m_q"] & 0xF
    qm_hi = (st2["m_q"] >> 4) & 0xF
    qv_lo = st2["v_q"] & 0xF
    qv_hi = (st2["v_q"] >> 4) & 0xF
    assert int(((qm_lo != 7) & (qv_lo == 0)).sum().item()) == 0
    assert int(((qm_hi != 7) & (qv_hi == 0)).sum().item()) == 0


def test_rt1_p2_1_backend_env_upper_bounds_and_maxnreg() -> None:
    _BACKEND_PROFILE_CACHE.clear()
    with patch.dict(os.environ, {"ZIPSR_TRITON_NUM_WARPS": "64"}, clear=False):
        with pytest.raises(ValueError, match="<= 32"):
            resolve_backend_profile("cpu")
    with patch.dict(os.environ, {"ZIPSR_TRITON_BPP": "128"}, clear=False):
        with pytest.raises(ValueError, match="<= 64"):
            resolve_backend_profile("cpu")
    kw = triton_launch_kwargs(torch.device("cpu"), maxnreg=0)
    assert "maxnreg" not in kw


def test_rt2_p1_1_slice_guard_table_strict_transitions() -> None:
    tbl = SliceGuardTable()
    tbl.register_slice(
        "e0",
        layer_name="layer0",
        logical_expert_id=0,
        physical_slot_id=0,
        slice_offset=0,
        slice_numel=16,
        epoch_token=1,
        data_ptr=0x1000,
        slice_ver=5,
    )
    with pytest.raises(AnchorFullSyncRequired, match="slice_not_fenced"):
        tbl.release_guard("e0", epoch_token=1, physical_slot_id=9, data_ptr=0x9000, slice_ver=0)
    with pytest.raises(AnchorFullSyncRequired, match="replayed_epoch_token_on_fence"):
        tbl.set_guard("e0", epoch_token=1, physical_slot_id=0, data_ptr=0x1000, fenced=True)
    with pytest.raises(AnchorFullSyncRequired, match="unfence_slot_mutation_forbidden"):
        tbl.set_guard("e0", epoch_token=2, physical_slot_id=7, data_ptr=0x7000, fenced=False)
    with pytest.raises(AnchorFullSyncRequired, match="missing_slice_guard"):
        tbl.compute_layout_signature_v3(slice_keys=["does_not_exist"])
    tbl.set_guard("e0", epoch_token=2, physical_slot_id=7, data_ptr=0x7000, fenced=True)
    with pytest.raises(AnchorFullSyncRequired, match="slot_mutation_on_release_forbidden"):
        tbl.release_guard("e0", epoch_token=2, physical_slot_id=8)
    with pytest.raises(AnchorFullSyncRequired, match="slice_ver_rewind_on_release"):
        tbl.release_guard("e0", epoch_token=2, slice_ver=4)


def test_rt2_p1_2_and_p1_3_duplicate_indices_and_bounds_atomicity() -> None:
    w_a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    w_b = w_a.clone()
    p_dup = SparseTensorDelta(
        "w",
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.uint16),
        DELTA_MODE_SIGNED_ULP_MOD16,
    )
    apply_signed_ulp_delta_inplace(w_a, p_dup)
    coal = coalesce_signed_delta_patches([p_dup])
    apply_signed_ulp_delta_inplace(w_b, coal.patches[0])
    assert int(w_a.view(torch.uint16)[0].item()) == int(w_b.view(torch.uint16)[0].item()) == 0x3F83

    payload = build_vllm_sparse_patch_payload(
        [p_dup], base_weights={"w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16)}
    )
    assert int(payload["w"][1].view(torch.uint16)[0].item()) == 0x3F83

    w_x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    p_x = SparseTensorDelta(
        "w",
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.uint16),
        DELTA_MODE_XOR_U16,
    )
    apply_xor_delta_inplace(w_x, p_x)
    assert int(w_x.view(torch.uint16)[0].item()) == 0x3F83

    # Negative index rejected in coalesce
    with pytest.raises(ValueError, match="out of bounds|Negative"):
        coalesce_signed_delta_patches(
            [
                SparseTensorDelta(
                    "w",
                    torch.tensor([-1], dtype=torch.int32),
                    torch.tensor([1], dtype=torch.uint16),
                    DELTA_MODE_SIGNED_ULP_MOD16,
                )
            ]
        )

    # Atomic zero-mutation on OOB in apply_vllm_sparse_patch
    w1 = torch.ones(4, dtype=torch.bfloat16)
    w2 = torch.ones(4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out of bounds"):
        apply_vllm_sparse_patch(
            {"w1": w1, "w2": w2},
            {
                "w1": (
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([99.0], dtype=torch.bfloat16),
                ),
                "w2": (
                    torch.tensor([5], dtype=torch.int32),
                    torch.tensor([99.0], dtype=torch.bfloat16),
                ),
            },
        )
    assert float(w1[0].item()) == 1.0


def test_rt2_p2_6_layout_validation_hardening() -> None:
    sig_pw = compute_layout_signature(["w"], moe_backend="TRITON", process_weights_applied=True)
    with pytest.raises(ValueError, match="process_weights_applied"):
        validate_sparse_delta_layout(sig_pw)
    with pytest.raises(ValueError, match="Unsafe repacked MoE backend"):
        validate_sparse_delta_layout(None, target_moe_backend="vllm.cpu")
    sig_unk = {"schema_ver": "zdr_layout_v999"}
    with pytest.raises(ValueError, match="Unrecognized"):
        validate_sparse_delta_layout(sig_unk)
    tbl = SliceGuardTable()
    tbl.register_slice(
        "e0",
        layer_name="l0",
        logical_expert_id=0,
        physical_slot_id=0,
        slice_offset=0,
        slice_numel=4,
    )
    sig_v3 = tbl.compute_layout_signature_v3()
    sig_v3["slice_table_hash"] = "0000000000000000"
    with pytest.raises(ValueError, match="slice_table_hash mismatch"):
        validate_sparse_delta_layout(sig_v3)

    m = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    m.allow_rocm_bf16x3_router_gemm = True  # type: ignore[attr-defined]
    with pytest.raises(AnchorFullSyncRequired, match="allow_rocm_bf16x3_router_gemm"):
        sglang_zipsr_sparse_weight_loader(m, [], moe_backend="TRITON")


def test_rt2_p1_5_tail_switch_unwraps_offload_and_switches_kahan() -> None:
    w = nn.Parameter(torch.randn(16, 128, dtype=torch.bfloat16))
    base = ZipSRAdamW([w], lr=1e-3, mode="bf16_sr_noeco")
    off = CPUOffloadZipSR(base, use_pin_memory=False)
    w.grad = torch.randn_like(w)
    off.step()
    assert _unwrap_zipsr_optimizer(off) is off
    cb = ZipSRTailSwitchCallback(target_mode="bf16_int8_kahan", switch_at_fraction=0.2)
    args = MagicMock(max_steps=10)
    state = MagicMock(global_step=2)
    cb.on_step_end(args, state, MagicMock(), optimizer=off)
    assert off.mode == "bf16_int8_kahan"
    assert "kahan_i8" in off.host_state[w]
    assert off.host_state[w]["kahan_i8"].device.type == "cpu"
    rep = off.switch_mode("bf16_sr_noeco")
    assert rep["kahan_freed"] == 1
    assert "kahan_i8" not in off.host_state[w]


def test_rt2_p2_7_fdp_alignment_cap_and_fd_leak_guard(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_io_alignment(1 << 40)
    w = ZipSRIOUringFDPStorageWriter(tmp_path, prefer_iouring=False, prefer_odirect=False)
    w._caps_probed = True
    w.close()
    assert w._caps_probed is False

    # Simulate AlignedBuffer OOM right after open_stream_file() -> fd must be closed
    reader = ZipSRIOUringFDPStorageReader(tmp_path, prefer_iouring=False, prefer_odirect=False)
    f = tmp_path / "dummy.bin"
    f.write_bytes(b"0" * 16)
    closed_fds: list[int] = []
    real_close = os.close

    def track_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    from torch.distributed.checkpoint.planner import LoadItemType, LoadPlan

    from zipsr_adamw.distributed.dcp_fdp_writer import ZSlabLocator

    class _FakeReq:
        type = LoadItemType.TENSOR
        storage_index = "k"

    req = _FakeReq()
    reader._storage_data = {  # type: ignore[assignment]
        "k": ZSlabLocator(
            file="dummy.bin",
            slab_offset=0,
            unpadded_nbytes=16,
            dtype="torch.float32",
            shape=(4,),
            stream_class=0,
            is_bytes=False,
        )
    }
    plan = LoadPlan(items=[req])  # type: ignore[arg-type]
    planner = MagicMock()
    with (
        patch(
            "zipsr_adamw.distributed.dcp_fdp_writer.AlignedBuffer", side_effect=OSError("ENOMEM")
        ),
        patch("zipsr_adamw.distributed.dcp_fdp_writer.os.close", side_effect=track_close),
    ):
        with pytest.raises(OSError, match="ENOMEM"):
            reader.read_data(plan, planner)
    assert len(closed_fds) == 1
