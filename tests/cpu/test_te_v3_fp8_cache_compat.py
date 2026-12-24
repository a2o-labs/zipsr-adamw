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
"""Pure CPU tests for NVIDIA/TransformerEngine v3.0.0-rc.1 FP8/MXFP8 cache compatibility."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.runtime.fp8_cache import (
    FP8EpilogueTarget,
    _bind_te_workspace,
    _default_te_predicate,
    _iter_te_weight_specs,
    _unswizzle_te_workspace,
    attach_te_fp8_epilogue,
)
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import (
    launch_zipsr_fp8_epilogue_step,
    quantize_mxfp8_ue8m0_dual_ref,
    quantize_mxfp8_ue8m0_rowwise_ref,
)


def _round_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


def _make_te_v3_ws(
    rows: int,
    cols: int,
    *,
    swizzled: bool = False,
    with_2d: bool = False,
    sentinel: int = 0xAA,
) -> SimpleNamespace:
    r_pad = _round_up(rows, 128)
    c_blk_pad = _round_up(rows // 32, 4)
    return SimpleNamespace(
        _rowwise_data=torch.zeros((rows, cols), dtype=torch.uint8),
        _rowwise_scale_inv=torch.full((r_pad, cols // 32), sentinel, dtype=torch.uint8),
        _columnwise_data=torch.zeros((rows, cols), dtype=torch.uint8),
        _columnwise_scale_inv=torch.full((c_blk_pad, cols), sentinel, dtype=torch.uint8),
        _with_gemm_swizzled_scales=swizzled,
        _quantizer=SimpleNamespace(with_2d_quantization=with_2d),
    )


def _require_fp8() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")


class _MockTELinear(nn.Module):
    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        ws: SimpleNamespace | None = None,
        is_fsdp2: bool = False,
        fuse_wgrad_accumulation: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self._fp8_workspaces: dict[str, Any] = {"weight": ws} if ws is not None else {}
        self.is_fsdp2 = is_fsdp2
        self.fuse_wgrad_accumulation = fuse_wgrad_accumulation
        self.seen_flags: list[Any] = []

    def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
        self.seen_flags.append(is_first_microbatch)
        return x @ self.weight.t()


class LayerNormMLP(nn.Module):
    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.fc1_weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self.fc2_weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self._fp8_workspaces: dict[str, Any] = {
            "fc1_weight": _make_te_v3_ws(rows, cols),
            "fc2_weight": _make_te_v3_ws(rows, cols),
        }
        self.seen_flags: list[Any] = []

    def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
        self.seen_flags.append(is_first_microbatch)
        return x @ self.fc1_weight.t() + x @ self.fc2_weight.t()


class GroupedLinear(nn.Module):
    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.weight0 = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self.weight1 = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self._fp8_workspaces: dict[str, Any] = {
            "weight0": _make_te_v3_ws(rows, cols),
            "weight1": _make_te_v3_ws(rows, cols),
        }
        self.seen_flags: list[Any] = []

    def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
        self.seen_flags.append(is_first_microbatch)
        return x @ self.weight0.t() + x @ self.weight1.t()


def test_te_v3_uint8_nontransposed_and_padded_scales() -> None:
    _require_fp8()
    rows, cols = 160, 256  # R % 128 != 0 and (R // 32) = 5 % 4 != 0 exercises both pads
    ws = _make_te_v3_ws(rows, cols, sentinel=0xAA)
    mod = _MockTELinear(rows, cols, ws=ws)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    handle = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual", scale_is_inv=True)
    tgt = handle.targets[0]
    assert tgt.col_transposed is False
    assert tgt.row_data is not None and tgt.row_data.dtype == torch.float8_e4m3fn
    assert tgt.col_data is not None and tgt.col_data.dtype == torch.float8_e4m3fn
    assert tgt.row_data.data_ptr() == ws._rowwise_data.data_ptr()
    assert tgt.col_data.data_ptr() == ws._columnwise_data.data_ptr()
    assert tgt.row_scale is not None and tuple(tgt.row_scale.shape) == (rows, cols // 32)
    assert tgt.col_scale is not None and tuple(tgt.col_scale.shape) == (rows // 32, cols)
    assert tgt.row_scale.is_contiguous() and tgt.col_scale.is_contiguous()

    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    ref_rd, ref_rs, ref_cd, ref_cs = quantize_mxfp8_ue8m0_dual_ref(mod.weight, col_transposed=False)
    assert torch.equal(ws._rowwise_data, ref_rd.view(torch.uint8))
    assert torch.equal(ws._rowwise_scale_inv[:rows, :], ref_rs)
    assert torch.equal(ws._columnwise_data, ref_cd.view(torch.uint8))
    assert torch.equal(ws._columnwise_scale_inv[: (rows // 32), :], ref_cs)
    # cuBLAS padding rows remain untouched at sentinel 0xAA.
    assert bool((ws._rowwise_scale_inv[rows:, :] == 0xAA).all())
    assert bool((ws._columnwise_scale_inv[(rows // 32) :, :] == 0xAA).all())
    handle.detach()

    # Square R == C >= 128 stays strictly disjoint between Case A (non-transposed) and Case B.
    sq_ws = _make_te_v3_ws(128, 128)
    sq_mod = _MockTELinear(128, 128, ws=sq_ws)
    sq_tgt = FP8EpilogueTarget(param=sq_mod.weight, mode="mxfp8_ue8m0_dual", scale_is_inv=True)
    assert _bind_te_workspace(sq_mod, sq_tgt) is True
    assert sq_tgt.col_transposed is False
    sq_legacy = SimpleNamespace(
        _rowwise_data=torch.zeros((128, 128), dtype=torch.uint8),
        _rowwise_scale_inv=torch.zeros((128, 4), dtype=torch.uint8),
        _columnwise_data=torch.zeros((128, 128), dtype=torch.uint8),
        _columnwise_scale_inv=torch.zeros((128, 4), dtype=torch.uint8),
    )
    sq_mod._fp8_workspaces["weight"] = sq_legacy
    assert _bind_te_workspace(sq_mod, sq_tgt) is True
    assert sq_tgt.col_transposed is True


def test_te_v3_preswizzle_fail_closed_and_opt_in_unswizzle_idempotent() -> None:
    _require_fp8()
    ws = _make_te_v3_ws(64, 128, swizzled=True)
    mod = _MockTELinear(64, 128, ws=ws)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    x = torch.randn(2, 128, dtype=torch.bfloat16)

    # Default unswizzle_te_scales=False fails closed and leaves buffers unbound.
    h_closed = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual")
    tgt_c = h_closed.targets[0]
    assert tgt_c.row_data is None and tgt_c.col_data is None
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert not tgt_c.is_fresh(1)
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is True
    h_closed.detach()

    # Opt-in unswizzle_te_scales=True binds and clears flag on mark_fresh, idempotently.
    opt2 = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h_open = attach_te_fp8_epilogue(mod, opt2, mode="mxfp8_ue8m0_dual", unswizzle_te_scales=True)
    tgt_o = h_open.targets[0]
    assert _bind_te_workspace(mod, tgt_o, unswizzle_te_scales=True) is True
    assert _bind_te_workspace(mod, tgt_o, unswizzle_te_scales=True) is True
    assert sum(1 for cb in tgt_o._on_fresh if cb is _unswizzle_te_workspace) == 1
    assert ws._with_gemm_swizzled_scales is True

    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt2.step()
    assert tgt_o.is_fresh(1)
    assert ws._with_gemm_swizzled_scales is False
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is False

    # Re-binding a new swizzled workspace replaces the ref without duplicating callbacks.
    ws2 = _make_te_v3_ws(64, 128, swizzled=True)
    mod._fp8_workspaces["weight"] = ws2
    assert _bind_te_workspace(mod, tgt_o, unswizzle_te_scales=True) is True
    assert sum(1 for cb in tgt_o._on_fresh if cb is _unswizzle_te_workspace) == 1
    tgt_o.mark_fresh(1)
    assert ws2._with_gemm_swizzled_scales is False

    # Clearing workspace (recipe switch) unbinds target and blocks stale writes.
    mod._fp8_workspaces.clear()
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is True
    assert tgt_o.row_data is None and tgt_o.col_data is None
    assert not tgt_o.is_fresh(1)
    h_open.detach()


def test_te_v3_with_2d_quantization_fail_closed() -> None:
    _require_fp8()
    ws = _make_te_v3_ws(64, 128, with_2d=True)
    mod = _MockTELinear(64, 128, ws=ws)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual", unswizzle_te_scales=True)
    tgt = h.targets[0]
    assert tgt.row_data is None and tgt.col_data is None
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert not tgt.is_fresh(1)
    _ = mod(torch.randn(2, 128, dtype=torch.bfloat16), is_first_microbatch=True)
    assert mod.seen_flags[-1] is True
    h.detach()


@pytest.mark.parametrize(
    ("mod_cls", "attr_a", "attr_b"),
    [
        (LayerNormMLP, "fc1_weight", "fc2_weight"),
        (GroupedLinear, "weight0", "weight1"),
    ],
)
def test_te_v3_multi_weight_rebind_and_all_fresh_gating(
    mod_cls: type[nn.Module], attr_a: str, attr_b: str
) -> None:
    _require_fp8()
    mod: Any = mod_cls(64, 128)
    pa = getattr(mod, attr_a)
    pb = getattr(mod, attr_b)
    opt = ZipSRAdamW([pa, pb], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False)
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual")
    assert len(h.targets) == 2
    assert len(mod._forward_pre_hooks) == 1
    assert len(mod._forward_hooks) == 1
    assert len(mod._load_state_dict_post_hooks) == 1

    x = torch.randn(2, 128, dtype=torch.bfloat16)
    # Only 1 of 2 targets fresh -> is_first_microbatch must NOT be overridden.
    opt.step_single_param(pa, grad_override=torch.ones_like(pa) * 0.05)
    assert h.targets[0].is_fresh(1) and not h.targets[1].is_fresh(1)
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is True

    # Both fresh at cur_step >= 1 -> is_first_microbatch becomes False.
    opt.step_single_param(pb, grad_override=torch.ones_like(pb) * 0.05)
    assert h.targets[0].is_fresh(1) and h.targets[1].is_fresh(1)
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is False

    # load_state_dict(..., assign=True) rebinds each target by its param_attr and invalidates.
    old_a = getattr(mod, attr_a)
    old_b = getattr(mod, attr_b)
    sd = {attr_a: old_a.detach().clone(), attr_b: old_b.detach().clone()}
    mod.load_state_dict(sd, assign=True)
    new_a = getattr(mod, attr_a)
    new_b = getattr(mod, attr_b)
    assert new_a is not old_a and new_b is not old_b
    assert opt._fp8_epilogue_targets[id(new_a)] is h.targets[0]
    assert opt._fp8_epilogue_targets[id(new_b)] is h.targets[1]
    assert id(old_a) not in opt._fp8_epilogue_targets
    assert id(old_b) not in opt._fp8_epilogue_targets
    assert not h.targets[0].is_fresh(1) and not h.targets[1].is_fresh(1)
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is True
    h.detach()


def test_te_v3_is_fsdp2_fail_closed() -> None:
    _require_fp8()
    ws = _make_te_v3_ws(64, 128)
    mod = _MockTELinear(64, 128, ws=ws, is_fsdp2=True)
    assert _default_te_predicate(mod) is False

    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual", module_predicate=lambda _m: True)
    assert h.targets == []
    assert not opt._fp8_epilogue_targets

    # Direct _bind_te_workspace also refuses is_fsdp2=True and unbinds any prior buffers.
    tgt = FP8EpilogueTarget(
        param=mod.weight,
        mode="mxfp8_ue8m0_dual",
        row_data=ws._rowwise_data.view(torch.float8_e4m3fn),
        row_scale=ws._rowwise_scale_inv[:64, :],
        col_data=ws._columnwise_data.view(torch.float8_e4m3fn),
        col_scale=ws._columnwise_scale_inv[:2, :],
        fresh_step=1,
    )
    assert _bind_te_workspace(mod, tgt) is False
    assert tgt.row_data is None and tgt.col_data is None and tgt.fresh_step == -1
    h.detach()


def test_te_v3_fuse_wgrad_accumulation_never_overrides_flag() -> None:
    _require_fp8()
    ws = _make_te_v3_ws(64, 128)
    mod = _MockTELinear(64, 128, ws=ws, fuse_wgrad_accumulation=True)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual")
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert h.targets[0].is_fresh(1)
    _ = mod(torch.randn(2, 128, dtype=torch.bfloat16), is_first_microbatch=True)
    assert mod.seen_flags[-1] is True
    h.detach()


def test_raw_uint8_direct_launch_fails_closed_with_type_error() -> None:
    _require_fp8()
    p = torch.randn(32, 128, dtype=torch.bfloat16)
    p_before = p.clone()
    g = torch.randn_like(p) * 0.05
    r_u8 = torch.zeros((32, 128), dtype=torch.uint8)
    r_fp8 = torch.zeros((32, 128), dtype=torch.float8_e4m3fn)
    r_sc = torch.full((32, 4), 127, dtype=torch.uint8)
    c_u8 = torch.zeros((32, 128), dtype=torch.uint8)
    c_sc = torch.full((1, 128), 127, dtype=torch.uint8)

    st_a: dict[str, Any] = {}
    with pytest.raises(TypeError, match="row_data"):
        launch_zipsr_fp8_epilogue_step(
            p,
            g,
            st_a,
            mode="mxfp8_ue8m0_rowwise",
            row_data=r_u8,
            row_scale=r_sc,
            use_triton=False,
        )
    assert st_a == {} and torch.equal(p, p_before)

    st_b: dict[str, Any] = {}
    with pytest.raises(TypeError, match="col_data"):
        launch_zipsr_fp8_epilogue_step(
            p,
            g,
            st_b,
            mode="mxfp8_ue8m0_dual",
            row_data=r_fp8,
            row_scale=r_sc,
            col_data=c_u8,
            col_scale=c_sc,
            col_transposed=False,
            use_triton=False,
        )
    assert st_b == {} and torch.equal(p, p_before)


def test_te_v3_lazy_reswizzle_two_step_under_opt_in() -> None:
    _require_fp8()
    ws = _make_te_v3_ws(64, 128, swizzled=True)
    mod = _MockTELinear(64, 128, ws=ws)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual", unswizzle_te_scales=True)
    tgt = h.targets[0]
    x = torch.randn(2, 128, dtype=torch.bfloat16)

    # Step 1: opt.step() writes linear scales and clears preswizzle flag; forward hook runs.
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert tgt.is_fresh(1)
    assert ws._with_gemm_swizzled_scales is False
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is False

    # Simulate TE GEMM lazily re-swizzling ws before Step 2.
    ws._with_gemm_swizzled_scales = True
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert tgt.is_fresh(2)
    assert ws._with_gemm_swizzled_scales is False
    _ = mod(x, is_first_microbatch=True)
    assert mod.seen_flags[-1] is False
    h.detach()


def test_te_v3_workspace_swap_invalidates_fresh_step() -> None:
    _require_fp8()
    ws1 = _make_te_v3_ws(64, 128)
    mod = _MockTELinear(64, 128, ws=ws1)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual")
    tgt = h.targets[0]
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert tgt.is_fresh(1)

    ws2 = _make_te_v3_ws(64, 128)
    mod._fp8_workspaces["weight"] = ws2
    _ = mod(torch.randn(2, 128, dtype=torch.bfloat16), is_first_microbatch=True)
    assert tgt.fresh_step == -1
    assert mod.seen_flags[-1] is True
    assert tgt.row_data is not None and tgt.row_data.data_ptr() == ws2._rowwise_data.data_ptr()
    h.detach()


def test_te_v3_rowwise_unaligned_rows_padded_scales() -> None:
    _require_fp8()
    rows, cols = 50, 128  # R % 128 != 0 and R % 32 != 0
    ws = SimpleNamespace(
        _rowwise_data=torch.zeros((rows, cols), dtype=torch.uint8),
        _rowwise_scale_inv=torch.full((128, cols // 32), 0xAA, dtype=torch.uint8),
        _with_gemm_swizzled_scales=False,
        _quantizer=SimpleNamespace(with_2d_quantization=False),
    )
    mod = _MockTELinear(rows, cols, ws=ws)
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_rowwise", scale_is_inv=True)
    tgt = h.targets[0]
    assert tgt.row_data is not None and tgt.row_data.data_ptr() == ws._rowwise_data.data_ptr()
    assert tgt.row_scale is not None and tuple(tgt.row_scale.shape) == (rows, cols // 32)
    assert tgt.row_scale.is_contiguous()

    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    ref_rd, ref_rs = quantize_mxfp8_ue8m0_rowwise_ref(mod.weight)
    assert torch.equal(ws._rowwise_data, ref_rd.view(torch.uint8))
    assert torch.equal(ws._rowwise_scale_inv[:rows, :], ref_rs)
    assert bool((ws._rowwise_scale_inv[rows:, :] == 0xAA).all())
    h.detach()


def test_te_v3_noncontiguous_uint8_rowwise_rejected_and_stray_weight_key() -> None:
    _require_fp8()
    ws_good = _make_te_v3_ws(64, 128)
    mod = _MockTELinear(64, 128, ws=ws_good)
    tgt = FP8EpilogueTarget(param=mod.weight, mode="mxfp8_ue8m0_rowwise", scale_is_inv=True)
    assert _bind_te_workspace(mod, tgt) is True
    tgt.mark_fresh(1)

    non_contig = torch.zeros((128, 64), dtype=torch.uint8).t()
    assert non_contig.shape == (64, 128) and not non_contig.is_contiguous()
    mod._fp8_workspaces["weight"] = SimpleNamespace(
        _rowwise_data=non_contig,
        _rowwise_scale_inv=torch.full((128, 4), 127, dtype=torch.uint8),
        _with_gemm_swizzled_scales=False,
    )
    assert _bind_te_workspace(mod, tgt) is False
    assert tgt.row_data is None and tgt.row_scale is None and tgt.fresh_step == -1

    # Non-standard subclass with stray `weight` attr and populated `_fp8_workspaces={"fc1_weight": ...}`.
    class _CustomTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
            self.fc1_weight = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
            self._fp8_workspaces = {"fc1_weight": _make_te_v3_ws(64, 128)}

    assert _iter_te_weight_specs(_CustomTE()) == [("fc1_weight", "fc1_weight")]
