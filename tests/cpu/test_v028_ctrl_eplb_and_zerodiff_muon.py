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
"""CPU tests for CTRL-EPLB SliceGuardTable and ZeroDiff-Muon DELTA_MODE epilogue."""

from __future__ import annotations

import threading

import pytest
import torch

from zipsr_adamw.integrations.muon.triton_muon_int8 import (
    MUON_INT8_BLOCK_SIZE,
    _muon_bf16_sr_writeback_kernel,
    _muon_bf16_sr_writeback_ref,
    launch_muon_bf16_sr_writeback,
)
from zipsr_adamw.kernels.backend import TRITON_ZIPSR_AVAILABLE, scan_kernel_spills
from zipsr_adamw.runtime.delta_sync import (
    DELTA_MODE_SIGNED_ULP_MOD16,
    SCHEMA_VER_ZDR_V3,
    SLICE_GUARD_FENCED,
    SLICE_GUARD_OPEN,
    AnchorFullSyncRequired,
    ExpertSliceGuard,
    SliceGuardTable,
    SparseTensorDelta,
    VersionedDeltaRing,
    apply_signed_ulp_delta_inplace,
    apply_xor_delta_inplace,
    bf16_to_mono_u16,
    coalesce_signed_delta_patches,
    compute_layout_signature,
    invert_sparse_delta,
    mono_u16_to_bf16_u16,
    validate_sparse_delta_layout,
)
from zipsr_adamw.runtime.kernels import triton_delta_epilogue as tde
from zipsr_adamw.runtime.kernels.triton_delta_epilogue import (
    DELTA_MODE_MONO_TRIT_1ULP,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
    allocate_delta_buffers,
)


def _decode_mode2_inplace(
    w_old_u16: torch.Tensor,
    idx_i64: torch.Tensor,
    val_u16: torch.Tensor,
    cnt_b_u8: torch.Tensor,
    *,
    e_base: int = 120,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Exact decoder for DELTA_MODE_MONO_TRIT_1ULP (ZDR1 absolute-on-escape).

    Note: base commit `4fcbe16` `step_device.py` only implements modes 0/1; mode 2
    mirrors the Stage-1 ZDR1 absolute-on-escape encoding (`w_new_u16` when `|du| >= 16`),
    while mode 3 (`DELTA_MODE_SIGNED_ULP_MOD16`) provides Abelian Z/65536Z invertibility.
    """
    n_el = int(w_old_u16.numel())
    out = w_old_u16.clone().to(torch.int32)
    n_blk = (n_el + block_size - 1) // block_size
    blk_bucket_pos: list[list[list[int]]] = []
    for blk_id in range(n_blk):
        buckets: list[list[int]] = [[] for _ in range(8)]
        start = blk_id * block_size
        end = min(start + block_size, n_el)
        for pos in range(start, end):
            eo = (int(out[pos].item()) >> 7) & 0xFF
            bk = min(max(eo - e_base, 0), 7)
            buckets[bk].append(pos)
        for bk in range(8):
            assert int(cnt_b_u8[blk_id * 8 + bk].item()) == len(buckets[bk])
        blk_bucket_pos.append(buckets)

    for j in range(int(idx_i64.numel())):
        code = int(idx_i64[j].item())
        val = int(val_u16[j].item())
        local_rank = code & 0x7F
        esc = (code >> 7) & 0x1
        bk = (code >> 8) & 0x7
        blk_id = code >> 11
        pos = blk_bucket_pos[blk_id][bk][local_rank]
        if esc:
            out[pos] = val
        else:
            ov = int(out[pos].item())
            mo = (ov ^ 0x8000) if (ov & 0x8000) == 0 else (ov ^ 0xFFFF)
            du = val - 16
            mn = (mo + du) & 0xFFFF
            nv = (mn ^ 0x8000) if mn >= 0x8000 else (mn ^ 0xFFFF)
            out[pos] = nv
    return out.to(torch.uint16)


def test_slice_guard_table_eplb_lifecycle_and_fail_closed() -> None:
    table = SliceGuardTable()
    g0 = table.register_slice(
        "layer0.w13.e0",
        layer_name="layer0.w13",
        logical_expert_id=0,
        physical_slot_id=0,
        slice_offset=0,
        slice_numel=128,
        epoch_token=1,
        data_ptr=0x1000,
        slice_ver=0,
    )
    g1 = table.register_slice(
        "layer0.w13.e1",
        layer_name="layer0.w13",
        logical_expert_id=1,
        physical_slot_id=1,
        slice_offset=128,
        slice_numel=128,
        epoch_token=1,
        data_ptr=0x2000,
        slice_ver=0,
    )
    assert isinstance(g0, ExpertSliceGuard) and g0.state == SLICE_GUARD_OPEN
    assert g1.state == SLICE_GUARD_OPEN

    sig_v2 = compute_layout_signature(["layer0.w13"], moe_backend="TRITON")
    assert validate_sparse_delta_layout(sig_v2, target_moe_backend="TRITON") is True

    sig_v3 = table.compute_layout_signature_v3(moe_backend="TRITON")
    assert sig_v3["schema_ver"] == SCHEMA_VER_ZDR_V3
    assert sig_v3["layer_set_hash"] == sig_v2["layer_set_hash"]
    assert len(sig_v3["slice_guards"]) == 2
    assert validate_sparse_delta_layout(sig_v3, target_moe_backend="TRITON") is True

    # EPLB rebalance fences only expert 0; expert 1 stays open and accepts 0-ULP sparse deltas.
    fenced = table.set_guard(
        "layer0.w13.e0",
        epoch_token=2,
        physical_slot_id=2,
        data_ptr=0x3000,
        fenced=True,
    )
    assert fenced.state == SLICE_GUARD_FENCED
    assert fenced.epoch_token == 2

    # Expert 0 rejects mid-rebalance write before mutation.
    with pytest.raises(AnchorFullSyncRequired, match="slice_fenced"):
        table.validate_slice_delta(
            "layer0.w13.e0",
            epoch_token=2,
            physical_slot_id=2,
            data_ptr=0x3000,
            from_ver=0,
            to_ver=1,
        )
    assert table.get_slice_ver("layer0.w13.e0") == 0

    # Unaffected expert 1 keeps applying contiguous deltas normally.
    ok_g1 = table.validate_slice_delta(
        "layer0.w13.e1",
        epoch_token=1,
        physical_slot_id=1,
        data_ptr=0x2000,
        from_ver=0,
        to_ver=1,
    )
    assert ok_g1.physical_slot_id == 1
    assert table.get_slice_ver("layer0.w13.e1") == 1

    # Releasing with wrong epoch fails closed.
    with pytest.raises(AnchorFullSyncRequired, match="epoch_token_mismatch_on_release"):
        table.release_guard("layer0.w13.e0", epoch_token=1, slice_ver=1)

    reopened = table.release_guard("layer0.w13.e0", epoch_token=2, slice_ver=1)
    assert reopened.state == SLICE_GUARD_OPEN
    assert table.get_slice_ver("layer0.w13.e0") == 1

    # Stale epoch, slot drift, data_ptr drift, and gapped from_ver all fail closed.
    bad_cases = [
        ("stale_epoch", 1, 2, 0x3000, 1, 2),
        ("future_epoch", 3, 2, 0x3000, 1, 2),
        ("physical_slot_drift", 2, 0, 0x3000, 1, 2),
        ("data_ptr_drift", 2, 2, 0x1000, 1, 2),
        ("non_contiguous_slice_ver", 2, 2, 0x3000, 0, 2),
    ]
    for match_tok, tok, slot_id, ptr, fv, tv in bad_cases:
        with pytest.raises(AnchorFullSyncRequired, match=match_tok):
            table.validate_slice_delta(
                "layer0.w13.e0",
                epoch_token=tok,
                physical_slot_id=slot_id,
                data_ptr=ptr,
                from_ver=fv,
                to_ver=tv,
            )
    assert table.get_slice_ver("layer0.w13.e0") == 1

    # Stale or replayed set_guard mutation fails closed.
    with pytest.raises(AnchorFullSyncRequired, match="stale_epoch_token"):
        table.set_guard("layer0.w13.e0", epoch_token=1, physical_slot_id=2, data_ptr=0x3000)
    with pytest.raises(AnchorFullSyncRequired, match="replayed_epoch_token_mutation"):
        table.set_guard("layer0.w13.e0", epoch_token=2, physical_slot_id=9, data_ptr=0x3000)

    # Valid next step succeeds.
    table.validate_slice_delta(
        "layer0.w13.e0",
        epoch_token=2,
        physical_slot_id=2,
        data_ptr=0x3000,
        from_ver=1,
        to_ver=2,
    )
    assert table.get_slice_ver("layer0.w13.e0") == 2


def test_slice_guard_table_thread_safety() -> None:
    table = SliceGuardTable()
    n_slices = 8
    for s in range(n_slices):
        table.register_slice(
            f"e{s}",
            layer_name="layer.w13",
            logical_expert_id=s,
            physical_slot_id=s,
            slice_offset=s * 64,
            slice_numel=64,
            epoch_token=0,
            data_ptr=0x10000 + s * 0x1000,
            slice_ver=0,
        )

    errors: list[Exception] = []

    def worker(wid: int) -> None:
        try:
            key = f"e{wid}"
            cur_ver = 0
            cur_ep = 0
            for step in range(40):
                if step % 5 == 0:
                    cur_ep += 1
                    new_slot = 100 + wid * 100 + cur_ep
                    new_ptr = 0x20000 + wid * 0x1000 + cur_ep * 16
                    table.set_guard(
                        key,
                        cur_ep,
                        physical_slot_id=new_slot,
                        data_ptr=new_ptr,
                        fenced=True,
                    )
                    table.release_guard(key, cur_ep, slice_ver=cur_ver)
                else:
                    g = table.get_guard(key)
                    assert g is not None
                    table.validate_slice_delta(
                        key,
                        epoch_token=g.epoch_token,
                        physical_slot_id=g.physical_slot_id,
                        data_ptr=g.data_ptr,
                        from_ver=cur_ver,
                        to_ver=cur_ver + 1,
                    )
                    cur_ver += 1
                _ = table.compute_layout_signature_v3(moe_backend="TRITON")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_slices)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, f"Concurrent SliceGuardTable error(s): {errors}"
    for s in range(n_slices):
        assert table.get_slice_ver(f"e{s}") == 32


def test_muon_writeback_ref_all_delta_modes_exact_parity_and_overflow() -> None:
    torch.manual_seed(12345)
    # Includes partial tail block (300 = 2*128 + 44) to test mask & bucket conservation.
    shape = (10, 30)
    numel = 300
    n_blk = (numel + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    w_init = (torch.randn(shape, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    ortho = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)

    # Baseline EPILOGUE=0 reference.
    w_base = w_init.clone()
    _muon_bf16_sr_writeback_ref(
        w_base,
        ortho,
        lr=0.02,
        eff_lr=0.02,
        weight_decay=0.01,
        base_seed=42,
        step_counter=7,
    )
    old_u16 = w_init.reshape(-1).view(torch.uint16)
    expected_u16 = w_base.reshape(-1).view(torch.uint16)

    for mode in (
        DELTA_MODE_OVERWRITE_U16,
        DELTA_MODE_XOR_U16,
        DELTA_MODE_MONO_TRIT_1ULP,
        DELTA_MODE_SIGNED_ULP_MOD16,
    ):
        w_cur = w_init.clone()
        bufs = allocate_delta_buffers(
            numel,
            "cpu",
            delta_mode=mode,
            num_blocks=n_blk if mode == DELTA_MODE_MONO_TRIT_1ULP else None,
        )
        launch_muon_bf16_sr_writeback(
            w_cur,
            ortho,
            lr=0.02,
            eff_lr=0.02,
            weight_decay=0.01,
            base_seed=42,
            step_counter=7,
            use_triton=False,
            epilogue=4,
            delta_mode=mode,
            delta_buffers=bufs,
        )
        assert torch.equal(w_cur.reshape(-1).view(torch.uint16), expected_u16)
        cnt, ovf = bufs.read_count_and_overflow()
        assert not ovf
        assert cnt == int((old_u16 != expected_u16).sum().item())

        if mode == DELTA_MODE_OVERWRITE_U16:
            recon = w_init.clone().reshape(-1).view(torch.int16)
            recon.index_copy_(
                0,
                bufs.idx_i32[:cnt].to(torch.int64),
                bufs.val_u16[:cnt].view(torch.int16),
            )
            assert torch.equal(recon.view(torch.uint16), expected_u16)
        elif mode == DELTA_MODE_XOR_U16:
            recon_bf16 = w_init.clone().reshape(-1)
            patch = SparseTensorDelta("w", bufs.idx_i32[:cnt], bufs.val_u16[:cnt], mode)
            apply_xor_delta_inplace(recon_bf16, patch)
            assert torch.equal(recon_bf16.view(torch.uint16), expected_u16)
        elif mode == DELTA_MODE_MONO_TRIT_1ULP:
            assert bufs.cnt_b_u8 is not None
            for blk_id in range(n_blk):
                expected_blk_n = min(MUON_INT8_BLOCK_SIZE, numel - blk_id * MUON_INT8_BLOCK_SIZE)
                blk_sum = int(bufs.cnt_b_u8[blk_id * 8 : (blk_id + 1) * 8].sum().item())
                assert blk_sum == expected_blk_n
            recon_u16 = _decode_mode2_inplace(
                old_u16,
                bufs.idx_i32[:cnt],
                bufs.val_u16[:cnt],
                bufs.cnt_b_u8,
                e_base=bufs.e_base,
            )
            assert torch.equal(recon_u16, expected_u16)
        else:
            recon_bf16 = w_init.clone().reshape(-1)
            patch = SparseTensorDelta("w", bufs.idx_i32[:cnt], bufs.val_u16[:cnt], mode)
            apply_signed_ulp_delta_inplace(recon_bf16, patch)
            assert torch.equal(recon_bf16.view(torch.uint16), expected_u16)
            # Reversible rollback via VersionedDeltaRing & invert_sparse_delta.
            ring = VersionedDeltaRing(capacity=4)
            ring.push([patch])
            inv = invert_sparse_delta(patch)
            apply_signed_ulp_delta_inplace(recon_bf16, inv)
            assert torch.equal(recon_bf16.view(torch.uint16), old_u16)
            # Self-cancelling coalesce drops all entries to zero.
            coal = coalesce_signed_delta_patches([patch, inv], from_ver=0, to_ver=2)
            assert coal.surviving_count == 0
            assert coal.patches == ()

    # Mode 2 with eff_lr=0, wd=0 still populates cnt_b_u8 bucket counts cleanly.
    bufs_noop = allocate_delta_buffers(
        numel, "cpu", delta_mode=DELTA_MODE_MONO_TRIT_1ULP, num_blocks=n_blk
    )
    w_noop = w_init.clone()
    launch_muon_bf16_sr_writeback(
        w_noop,
        ortho,
        lr=0.0,
        eff_lr=0.0,
        weight_decay=0.0,
        base_seed=42,
        step_counter=7,
        use_triton=False,
        epilogue=4,
        delta_mode=DELTA_MODE_MONO_TRIT_1ULP,
        delta_buffers=bufs_noop,
    )
    cnt0, ovf0 = bufs_noop.read_count_and_overflow()
    assert cnt0 == 0 and not ovf0
    assert bufs_noop.cnt_b_u8 is not None
    assert int(bufs_noop.cnt_b_u8.sum().item()) == numel

    # Bounded overflow flag triggers cleanly without out-of-bounds write.
    for mode in (DELTA_MODE_MONO_TRIT_1ULP, DELTA_MODE_SIGNED_ULP_MOD16):
        bufs_small = allocate_delta_buffers(
            4,
            "cpu",
            delta_mode=mode,
            num_blocks=n_blk if mode == DELTA_MODE_MONO_TRIT_1ULP else None,
        )
        w_ovf = w_init.clone()
        launch_muon_bf16_sr_writeback(
            w_ovf,
            ortho,
            lr=0.02,
            eff_lr=0.02,
            weight_decay=0.01,
            base_seed=42,
            step_counter=7,
            use_triton=False,
            epilogue=4,
            delta_mode=mode,
            delta_buffers=bufs_small,
        )
        cnt_s, ovf_s = bufs_small.read_count_and_overflow()
        assert ovf_s is True
        assert cnt_s > 4


def test_bf16_mono_roundtrip_helper_parity() -> None:
    all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    rt = mono_u16_to_bf16_u16(bf16_to_mono_u16(all_u16))
    assert torch.equal(rt, all_u16)


def test_r2_slice_guard_hardening_and_atomicity() -> None:
    assert "DELTA_MODE_MONO_TRIT_1ULP" in tde.__all__

    # Negative fields rejected by ExpertSliceGuard.
    for kw in (
        {"physical_slot_id": -1},
        {"data_ptr": -1},
        {"slice_offset": -1},
        {"slice_numel": -1},
        {"epoch_token": -1},
    ):
        base = {
            "slice_key": "s",
            "layer_name": "l",
            "logical_expert_id": 0,
            "physical_slot_id": 0,
            "slice_offset": 0,
            "slice_numel": 64,
            "epoch_token": 0,
            "data_ptr": 0,
        }
        base.update(kw)
        with pytest.raises(ValueError):
            ExpertSliceGuard(**base)  # type: ignore[arg-type]

    table = SliceGuardTable()
    table.register_slice(
        "e0",
        layer_name="l0",
        logical_expert_id=0,
        physical_slot_id=0,
        slice_offset=0,
        slice_numel=64,
        epoch_token=1,
        data_ptr=0x1000,
    )
    # Duplicate register_slice fails closed.
    with pytest.raises(ValueError, match="already registered"):
        table.register_slice(
            "e0",
            layer_name="l0",
            logical_expert_id=0,
            physical_slot_id=5,
            slice_offset=0,
            slice_numel=64,
            epoch_token=0,
            data_ptr=0x5000,
        )
    # Cross-slice physical_slot_id and non-zero data_ptr collisions fail closed.
    with pytest.raises(AnchorFullSyncRequired, match="physical_slot_collision"):
        table.register_slice(
            "e1",
            layer_name="l0",
            logical_expert_id=1,
            physical_slot_id=0,
            slice_offset=64,
            slice_numel=64,
            epoch_token=1,
            data_ptr=0x2000,
        )
    with pytest.raises(AnchorFullSyncRequired, match="data_ptr_collision"):
        table.register_slice(
            "e1",
            layer_name="l0",
            logical_expert_id=1,
            physical_slot_id=1,
            slice_offset=64,
            slice_numel=64,
            epoch_token=1,
            data_ptr=0x1000,
        )
    table.register_slice(
        "e1",
        layer_name="l0",
        logical_expert_id=1,
        physical_slot_id=1,
        slice_offset=64,
        slice_numel=64,
        epoch_token=1,
        data_ptr=0x2000,
    )

    # set_guard(..., fenced=False) rejects same-epoch mutation and cannot re-open a fenced slice.
    with pytest.raises(AnchorFullSyncRequired, match="replayed_epoch_token_mutation"):
        table.set_guard("e0", 1, physical_slot_id=9, data_ptr=0x1000, fenced=False)
    with pytest.raises(AnchorFullSyncRequired, match="replayed_epoch_token_mutation"):
        table.set_guard("e0", 1, physical_slot_id=0, data_ptr=0x9000, fenced=False)
    table.set_guard("e0", 2, physical_slot_id=2, data_ptr=0x3000, fenced=True)
    with pytest.raises(AnchorFullSyncRequired, match="cannot_reopen_fenced_via_set_guard"):
        table.set_guard("e0", 2, physical_slot_id=2, data_ptr=0x3000, fenced=False)
    with pytest.raises(AnchorFullSyncRequired, match="cannot_reopen_fenced_via_set_guard"):
        table.set_guard("e0", 3, physical_slot_id=2, data_ptr=0x3000, fenced=False)

    # validate_sparse_delta_layout rejects zdr_layout_v3 containing fenced slices unless allowed.
    fenced_sig = table.compute_layout_signature_v3(moe_backend="TRITON")
    with pytest.raises(ValueError, match="non-open slice guard"):
        validate_sparse_delta_layout(fenced_sig, target_moe_backend="TRITON")
    assert (
        validate_sparse_delta_layout(
            fenced_sig, target_moe_backend="TRITON", allow_repack_reload=True
        )
        is True
    )
    bad_sig = dict(fenced_sig)
    bad_sig["slice_guards"] = "not-a-list"
    with pytest.raises(ValueError, match="missing or non-list"):
        validate_sparse_delta_layout(bad_sig, target_moe_backend="TRITON")

    table.release_guard("e0", 2, slice_ver=0)
    open_sig = table.compute_layout_signature_v3(moe_backend="TRITON")
    assert validate_sparse_delta_layout(open_sig, target_moe_backend="TRITON") is True

    # slice_table_hash reacts to layer_name / logical_expert_id / slice_offset / slice_numel.
    base_hash = open_sig["slice_table_hash"]
    for mod_kw in (
        {"layer_name": "l_other"},
        {"logical_expert_id": 7},
        {"slice_offset": 128},
        {"slice_numel": 32},
    ):
        alt = SliceGuardTable()
        reg_args = {
            "layer_name": "l0",
            "logical_expert_id": 0,
            "physical_slot_id": 2,
            "slice_offset": 0,
            "slice_numel": 64,
            "epoch_token": 2,
            "data_ptr": 0x3000,
        }
        reg_args.update(mod_kw)
        alt.register_slice("e0", **reg_args)  # type: ignore[arg-type]
        alt.register_slice(
            "e1",
            layer_name="l0",
            logical_expert_id=1,
            physical_slot_id=1,
            slice_offset=64,
            slice_numel=64,
            epoch_token=1,
            data_ptr=0x2000,
        )
        assert (
            alt.compute_layout_signature_v3(moe_backend="TRITON")["slice_table_hash"] != base_hash
        )

    # locked_slice_apply: failure leaves version unchanged; success advances cleanly.
    with pytest.raises(RuntimeError, match="boom"):
        with table.locked_slice_apply(
            "e0", epoch_token=2, physical_slot_id=2, data_ptr=0x3000, from_ver=0, to_ver=1
        ):
            raise RuntimeError("boom")
    assert table.get_slice_ver("e0") == 0
    with table.locked_slice_apply(
        "e0", epoch_token=2, physical_slot_id=2, data_ptr=0x3000, from_ver=0, to_ver=1
    ) as g:
        assert g.epoch_token == 2
    assert table.get_slice_ver("e0") == 1


def test_r2_muon_epilogue_validation_rejects_bad_inputs() -> None:
    p = torch.zeros(128, dtype=torch.bfloat16)
    o = torch.zeros(128, dtype=torch.bfloat16)
    good_m2 = allocate_delta_buffers(128, "cpu", delta_mode=DELTA_MODE_MONO_TRIT_1ULP, num_blocks=1)
    good_m3 = allocate_delta_buffers(128, "cpu", delta_mode=DELTA_MODE_SIGNED_ULP_MOD16)

    # Shape & device mismatch.
    with pytest.raises(ValueError, match="Shape mismatch"):
        launch_muon_bf16_sr_writeback(
            p,
            torch.zeros(64, dtype=torch.bfloat16),
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
        )
    with pytest.raises(ValueError, match="Device mismatch"):
        launch_muon_bf16_sr_writeback(
            p,
            torch.zeros(128, dtype=torch.bfloat16, device="meta"),
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
        )

    # Wrong idx dtype for mode 2 (reject int32).
    with pytest.raises(TypeError, match="int64"):
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_MONO_TRIT_1ULP,
            delta_buffers=good_m3,
        )
    # Missing / undersized cnt_b_u8.
    no_cnt = DeltaBuffers(
        good_m2.idx_i32,
        good_m2.val_u16,
        good_m2.cursor_i32,
        good_m2.overflow_i32,
        128,
        cnt_b_u8=None,
    )
    with pytest.raises(ValueError, match="cnt_b_u8"):
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_MONO_TRIT_1ULP,
            delta_buffers=no_cnt,
        )
    small_cnt = DeltaBuffers(
        good_m2.idx_i32,
        good_m2.val_u16,
        good_m2.cursor_i32,
        good_m2.overflow_i32,
        128,
        cnt_b_u8=torch.zeros(4, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="cnt_b_u8 too small"):
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_MONO_TRIT_1ULP,
            delta_buffers=small_cnt,
        )
    # Undersized val_u16 / non-contiguous idx / wrong val dtype / device mismatch / bad cursor numel.
    with pytest.raises(ValueError, match="too small"):
        bad = DeltaBuffers(
            good_m3.idx_i32,
            torch.empty(16, dtype=torch.uint16),
            good_m3.cursor_i32,
            good_m3.overflow_i32,
            128,
        )
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_SIGNED_ULP_MOD16,
            delta_buffers=bad,
        )
    with pytest.raises(ValueError, match="contiguous"):
        nc_idx = torch.zeros(256, dtype=torch.int32)[::2]
        bad = DeltaBuffers(nc_idx, good_m3.val_u16, good_m3.cursor_i32, good_m3.overflow_i32, 128)
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_SIGNED_ULP_MOD16,
            delta_buffers=bad,
        )
    with pytest.raises(TypeError, match="uint16"):
        bad = DeltaBuffers(
            good_m3.idx_i32,
            torch.empty(128, dtype=torch.int16),
            good_m3.cursor_i32,
            good_m3.overflow_i32,
            128,
        )
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_SIGNED_ULP_MOD16,
            delta_buffers=bad,
        )
    with pytest.raises(ValueError, match="device mismatch"):
        bad = DeltaBuffers(
            torch.empty(128, dtype=torch.int32, device="meta"),
            good_m3.val_u16,
            good_m3.cursor_i32,
            good_m3.overflow_i32,
            128,
        )
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_SIGNED_ULP_MOD16,
            delta_buffers=bad,
        )
    with pytest.raises(ValueError, match="cursor_i32 numel"):
        bad = DeltaBuffers(
            good_m3.idx_i32,
            good_m3.val_u16,
            torch.zeros(2, dtype=torch.int32),
            good_m3.overflow_i32,
            128,
        )
        launch_muon_bf16_sr_writeback(
            p,
            o,
            lr=0.01,
            eff_lr=0.01,
            weight_decay=0.0,
            base_seed=1,
            step_counter=1,
            use_triton=False,
            epilogue=4,
            delta_mode=DELTA_MODE_SIGNED_ULP_MOD16,
            delta_buffers=bad,
        )


def test_offline_compile_muon_zerodiff_epilogue_zero_spills() -> None:
    if not TRITON_ZIPSR_AVAILABLE:
        pytest.skip("triton not installed")
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    compile_targets: list[object] = []
    if "amd" in tb.backends:
        compile_targets.append(GPUTarget("hip", "gfx1101", 32))
    if "nvidia" in tb.backends:
        for cc in (80, 100, 120):
            try:
                tgt = GPUTarget("cuda", cc, 32)
                if tb.backends["nvidia"].compiler.supports_target(tgt):
                    compile_targets.append(tgt)
            except Exception:
                pass
    if not compile_targets:
        pytest.skip("No offline Triton GPU compiler backend available.")

    for target in compile_targets:
        arch = str(getattr(target, "arch", "unknown"))
        configs = [
            (0, 0, "*i32", 256),
            (4, DELTA_MODE_OVERWRITE_U16, "*i32", 256),
            (4, DELTA_MODE_XOR_U16, "*i32", 256),
            (4, DELTA_MODE_MONO_TRIT_1ULP, "*i64", 128),
            (4, DELTA_MODE_SIGNED_ULP_MOD16, "*i32", 256),
        ]
        for ep, dm, idx_sig, blk in configs:
            sig = {
                "p_ptr": "*bf16",
                "o_ptr": "*bf16",
                "numel": "i64",
                "decay": "fp32",
                "eff_lr": "fp32",
                "seed_u64": "i64",
                "step_lo": "u32",
                "step_hi": "u32",
                "delta_idx_ptr": idx_sig,
                "delta_val_ptr": "*u16",
                "delta_cursor_ptr": "*i32",
                "delta_ovf_ptr": "*i32",
                "delta_max_entries": "i64",
                "delta_cnt_b_ptr": "*u8",
                "delta_e_base": "i32",
            }
            src = ASTSource(
                fn=_muon_bf16_sr_writeback_kernel,
                signature=sig,
                constexprs={"N_ROUNDS": 7, "BLOCK": blk, "EPILOGUE": ep, "DELTA_MODE": dm},
            )
            comp = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1})
            assert comp is not None
            spills, issues = scan_kernel_spills(comp)
            assert spills == 0 and not issues, (
                f"target={arch} EPILOGUE={ep} DELTA_MODE={dm}: spills={spills} issues={issues}"
            )
