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
"""Pure CPU tests for MXFP8 SWIZZLE_32_4_4 layout, TE preswizzle binding, and Blackwell profile."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.kernels import backend
from zipsr_adamw.runtime.fp8_cache import (
    _bind_te_workspace,
    _unswizzle_te_workspace,
    attach_te_fp8_epilogue,
    invalidate_te_fp8_targets,
)
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import (
    launch_zipsr_fp8_epilogue_step,
    step_fp8_epilogue_cpu_ref,
    swizzle_mxfp8_scales_32_4_4_ref,
    unswizzle_mxfp8_scales_32_4_4_ref,
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _scalar_swizzle_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = int(scales.shape[0]), int(scales.shape[1])
    nrb, ncb = _cdiv(rows, 128), _cdiv(cols, 4)
    out = torch.zeros(nrb * ncb * 512, dtype=torch.uint8)
    for row in range(rows):
        r128 = row % 128
        for col in range(cols):
            flat_idx = (((row // 128) * ncb + (col // 4)) * 32 + (r128 % 32)) * 16 + (
                (r128 // 32) * 4 + (col % 4)
            )
            out[flat_idx] = scales[row, col]
    return out.view(nrb * 128, ncb * 4)


def _require_fp8() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")


def _init_4bit_state(numel: int, block_size: int = 128) -> dict[str, Any]:
    n_blk = numel // block_size
    return {
        "step": 0,
        "m_q": torch.full((numel // 2,), 0x77, dtype=torch.uint8),
        "m_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
        "v_q": torch.zeros(numel // 2, dtype=torch.uint8),
        "v_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
    }


def _make_swizzled_te_ws(
    rows: int, cols: int, *, col_transposed: bool = False, sentinel: int = 0xAA
) -> SimpleNamespace:
    row_blocks = cols // 32
    col_blocks = rows // 32
    r_nrb, r_ncb = _cdiv(rows, 128), _cdiv(row_blocks, 4)
    c_nrb, c_ncb = _cdiv(cols, 128), _cdiv(col_blocks, 4)
    c_shape = (cols, rows) if col_transposed else (rows, cols)
    c_sc_shape = (c_nrb * 128, c_ncb * 4) if col_transposed else (c_ncb * 4, c_nrb * 128)
    return SimpleNamespace(
        _rowwise_data=torch.zeros((rows, cols), dtype=torch.uint8),
        _rowwise_scale_inv=torch.full((r_nrb * 128, r_ncb * 4), sentinel, dtype=torch.uint8),
        _columnwise_data=torch.zeros(c_shape, dtype=torch.uint8),
        _columnwise_scale_inv=torch.full(c_sc_shape, sentinel, dtype=torch.uint8),
        _with_gemm_swizzled_scales=True,
        _quantizer=SimpleNamespace(with_2d_quantization=False),
    )


@pytest.mark.parametrize("shape", [(128, 4), (256, 8), (32, 4), (160, 5), (192, 6)])
def test_swizzle_32_4_4_bijection_and_te_formula_parity(shape: tuple[int, int]) -> None:
    rows, cols = shape
    scales = torch.arange(1, rows * cols + 1, dtype=torch.int64).remainder(255).to(torch.uint8)
    scales = scales.view(rows, cols)
    sw = swizzle_mxfp8_scales_32_4_4_ref(scales)
    sw_scalar = _scalar_swizzle_32_4_4(scales)
    nrb, ncb = _cdiv(rows, 128), _cdiv(cols, 4)
    assert sw.shape == (nrb * 128, ncb * 4)
    assert sw.numel() == nrb * ncb * 512
    assert torch.equal(sw, sw_scalar)
    # Round-trip exactness and strictly zero padding slots.
    rec = unswizzle_mxfp8_scales_32_4_4_ref(sw, rows, cols)
    assert torch.equal(rec, scales)
    assert int(sw.to(torch.int64).sum().item()) == int(scales.to(torch.int64).sum().item())
    assert int((sw != 0).sum().item()) == int((scales != 0).sum().item())


@pytest.mark.parametrize("shape", [(64, 128), (160, 128)])
@pytest.mark.parametrize(
    ("mode", "col_transposed"),
    [
        ("mxfp8_ue8m0_rowwise", True),
        ("mxfp8_ue8m0_dual", True),
        ("mxfp8_ue8m0_dual", False),
    ],
)
def test_step_fp8_epilogue_cpu_ref_swizzle_parity(
    shape: tuple[int, int], mode: str, col_transposed: bool
) -> None:
    _require_fp8()
    rows, cols = shape
    p0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    g = torch.randn_like(p0) * 0.05
    p_lin, p_sw = p0.clone(), p0.clone()
    st_lin = _init_4bit_state(rows * cols)
    st_sw = _init_4bit_state(rows * cols)

    rb, cb = cols // 32, rows // 32
    r_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, rb), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_sw = torch.full((_cdiv(rows, 128) * 128, _cdiv(rb, 4) * 4), 0xEE, dtype=torch.uint8)

    if mode == "mxfp8_ue8m0_dual":
        c_shape = (cols, rows) if col_transposed else (rows, cols)
        c_d_lin = torch.zeros(c_shape, dtype=torch.float8_e4m3fn)
        c_s_lin = torch.zeros((cols, cb) if col_transposed else (cb, cols), dtype=torch.uint8)
        c_d_sw = torch.zeros(c_shape, dtype=torch.float8_e4m3fn)
        c_s_sw_shape = (
            (_cdiv(cols, 128) * 128, _cdiv(cb, 4) * 4)
            if col_transposed
            else (_cdiv(cb, 4) * 4, _cdiv(cols, 128) * 128)
        )
        c_s_sw = torch.full(c_s_sw_shape, 0xEE, dtype=torch.uint8)
    else:
        c_d_lin = c_s_lin = c_d_sw = c_s_sw = None

    step_fp8_epilogue_cpu_ref(
        p_lin, g, st_lin, mode=mode, row_data=r_d_lin, row_scale=r_s_lin,
        col_data=c_d_lin, col_scale=c_s_lin, base_seed=17, col_transposed=col_transposed,
        swizzle_32_4_4=False,
    )  # fmt: skip
    step_fp8_epilogue_cpu_ref(
        p_sw, g, st_sw, mode=mode, row_data=r_d_sw, row_scale=r_s_sw,
        col_data=c_d_sw, col_scale=c_s_sw, base_seed=17, col_transposed=col_transposed,
        swizzle_32_4_4=True,
    )  # fmt: skip

    assert torch.equal(p_lin, p_sw)
    assert torch.equal(r_d_lin.view(torch.uint8), r_d_sw.view(torch.uint8))
    assert torch.equal(unswizzle_mxfp8_scales_32_4_4_ref(r_s_sw, rows, rb), r_s_lin)
    assert int((r_s_sw != 0).sum().item()) == int((r_s_lin != 0).sum().item())
    if mode == "mxfp8_ue8m0_dual":
        assert c_d_lin is not None and c_d_sw is not None
        assert c_s_lin is not None and c_s_sw is not None
        exp_c_lin = c_s_lin if col_transposed else c_s_lin.t().contiguous()
        assert torch.equal(c_d_lin.view(torch.uint8), c_d_sw.view(torch.uint8))
        assert torch.equal(unswizzle_mxfp8_scales_32_4_4_ref(c_s_sw, cols, cb), exp_c_lin)
        assert int((c_s_sw != 0).sum().item()) == int((c_s_lin != 0).sum().item())


def test_colwise_nontransposed_swizzle_matches_te_v3_kernel_formula() -> None:
    _require_fp8()
    rows, cols = 64, 128
    p0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    g = torch.randn_like(p0) * 0.05
    p_lin, p_sw = p0.clone(), p0.clone()
    r_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, cols // 32), dtype=torch.uint8)
    c_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_lin = torch.zeros((rows // 32, cols), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_sw = torch.full((128, 4), 0xEE, dtype=torch.uint8)
    c_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_sw = torch.full((4, 128), 0xEE, dtype=torch.uint8)
    assert c_s_sw.numel() == 512

    step_fp8_epilogue_cpu_ref(
        p_lin, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_lin, row_scale=r_s_lin,
        col_data=c_d_lin, col_scale=c_s_lin, base_seed=23, col_transposed=False,
        swizzle_32_4_4=False,
    )  # fmt: skip
    step_fp8_epilogue_cpu_ref(
        p_sw, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_sw, row_scale=r_s_sw,
        col_data=c_d_sw, col_scale=c_s_sw, base_seed=23, col_transposed=False,
        swizzle_32_4_4=True,
    )  # fmt: skip

    # Independent scalar mirror of TE v3 pack_mxfp8_columnwise_scales_for_batched_gemm_kernel.
    num_tiles_x = _cdiv(rows // 32, 4)
    expected = torch.zeros(512, dtype=torch.uint8)
    for feature in range(cols):
        r128 = feature % 128
        for scale_row in range(rows // 32):
            idx = (((feature // 128) * num_tiles_x + (scale_row // 4)) * 32 + (r128 % 32)) * 16 + (
                (r128 // 32) * 4 + (scale_row % 4)
            )
            expected[idx] = c_s_lin[scale_row, feature]
    assert torch.equal(c_s_sw.view(-1), expected)
    assert int((c_s_sw != 0).sum().item()) == int((c_s_lin != 0).sum().item())


def test_colwise_nontransposed_swizzle_multitile_160x256() -> None:
    _require_fp8()
    rows, cols = 160, 256  # rows // 32 = 5 (not divisible by 4) across 2x2 colwise macroblocks
    p0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    g = torch.randn_like(p0) * 0.05
    p_lin, p_sw = p0.clone(), p0.clone()
    r_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, cols // 32), dtype=torch.uint8)
    c_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_lin = torch.zeros((rows // 32, cols), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_sw = torch.full((256, 8), 0xEE, dtype=torch.uint8)
    c_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_sw = torch.full((8, 256), 0xEE, dtype=torch.uint8)
    assert c_s_sw.numel() == 2048

    step_fp8_epilogue_cpu_ref(
        p_lin, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_lin,
        row_scale=r_s_lin, col_data=c_d_lin, col_scale=c_s_lin, base_seed=31,
        col_transposed=False, swizzle_32_4_4=False,
    )  # fmt: skip
    step_fp8_epilogue_cpu_ref(
        p_sw, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_sw,
        row_scale=r_s_sw, col_data=c_d_sw, col_scale=c_s_sw, base_seed=31,
        col_transposed=False, swizzle_32_4_4=True,
    )  # fmt: skip

    num_tiles_x = _cdiv(rows // 32, 4)
    expected = torch.zeros(2048, dtype=torch.uint8)
    for feature in range(cols):
        r128 = feature % 128
        for scale_row in range(rows // 32):
            idx = (((feature // 128) * num_tiles_x + (scale_row // 4)) * 32 + (r128 % 32)) * 16 + (
                (r128 // 32) * 4 + (scale_row % 4)
            )
            expected[idx] = c_s_lin[scale_row, feature]
    assert torch.equal(c_s_sw.view(-1), expected)
    assert int((c_s_sw != 0).sum().item()) == int((c_s_lin != 0).sum().item())


def test_swizzle_p2_extra_guards_and_forward_hooks() -> None:
    _require_fp8()
    p = torch.randn(64, 128, dtype=torch.bfloat16)
    g = torch.randn_like(p) * 0.05
    r_d = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)
    c_d = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)

    # m == 0 rejected in swizzle_mxfp8_scales_32_4_4_ref.
    with pytest.raises(ValueError, match="non-empty"):
        swizzle_mxfp8_scales_32_4_4_ref(torch.zeros((0, 4), dtype=torch.uint8))

    # Non-contiguous scale buffer, bad col_scale numel/dtype in dual mode.
    non_contig_sc = torch.zeros((4, 128), dtype=torch.uint8).t()
    assert not non_contig_sc.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_rowwise", row_data=r_d,
            row_scale=non_contig_sc, swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="col_scale"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_dual", row_data=r_d,
            row_scale=torch.zeros((128, 4), dtype=torch.uint8), col_data=c_d,
            col_scale=torch.zeros((2, 128), dtype=torch.uint8), col_transposed=False,
            swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="col_scale"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_dual", row_data=r_d,
            row_scale=torch.zeros((128, 4), dtype=torch.uint8), col_data=c_d,
            col_scale=torch.zeros((4, 128), dtype=torch.int8), col_transposed=False,
            swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip

    class _MockTELinear(nn.Module):
        def __init__(self, ws: SimpleNamespace) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
            self._fp8_workspaces = {"weight": ws}
            self.seen_flags: list[Any] = []

        def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
            self.seen_flags.append(is_first_microbatch)
            return x @ self.weight.t()

    # Malformed 2D swizzled shapes (1, 512) and wrong transpose rejected fail-closed.
    ws_flat2d = _make_swizzled_te_ws(64, 128, col_transposed=False)
    ws_flat2d._rowwise_scale_inv = torch.zeros((1, 512), dtype=torch.uint8)
    m_bad1 = _MockTELinear(ws_flat2d)
    o_bad1 = ZipSRAdamW([m_bad1.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False)  # fmt: skip
    h_bad1 = attach_te_fp8_epilogue(m_bad1, o_bad1, mode="mxfp8_ue8m0_dual", swizzle_te_scales=True)
    assert h_bad1.targets[0].row_data is None and h_bad1.targets[0].swizzle_32_4_4 is False
    h_bad1.detach()

    ws_wrong_t = _make_swizzled_te_ws(64, 128, col_transposed=False)
    ws_wrong_t._columnwise_scale_inv = torch.zeros((128, 4), dtype=torch.uint8)
    m_bad2 = _MockTELinear(ws_wrong_t)
    o_bad2 = ZipSRAdamW([m_bad2.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False)  # fmt: skip
    h_bad2 = attach_te_fp8_epilogue(m_bad2, o_bad2, mode="mxfp8_ue8m0_dual", swizzle_te_scales=True)
    assert h_bad2.targets[0].col_data is None and h_bad2.targets[0].swizzle_32_4_4 is False
    h_bad2.detach()

    # Full forward pre-hook lifecycle: mod(x) -> opt.step() -> mod(x), plus re-zero on invalidate.
    ws_ok = _make_swizzled_te_ws(64, 128, col_transposed=False, sentinel=0xAA)
    m_ok = _MockTELinear(ws_ok)
    o_ok = ZipSRAdamW([m_ok.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False)  # fmt: skip
    h_ok = attach_te_fp8_epilogue(m_ok, o_ok, mode="mxfp8_ue8m0_dual", swizzle_te_scales=True)
    tgt = h_ok.targets[0]
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    m_ok(x, is_first_microbatch=True).float().sum().backward()
    assert m_ok.seen_flags[-1] is True
    o_ok.step()
    assert tgt.is_fresh(1)
    assert tgt.row_scale is not None and tgt.col_scale is not None
    r_snap = tgt.row_scale.clone()
    c_snap = tgt.col_scale.clone()
    assert int((r_snap != 0).sum().item()) > 0 and int((c_snap != 0).sum().item()) > 0
    _ = m_ok(x, is_first_microbatch=True)
    assert m_ok.seen_flags[-1] is False
    assert torch.equal(tgt.row_scale, r_snap) and torch.equal(tgt.col_scale, c_snap)
    # Invalidated target (fresh_step == -1) preserves live cached scales on is_first_microbatch=False
    # (grad_accum mb1..k), and re-zeros padded scales on is_first_microbatch=True even with same data_ptr().
    ws_ok._rowwise_scale_inv.fill_(0xBB)
    ws_ok._columnwise_scale_inv.fill_(0xBB)
    invalidate_te_fp8_targets(h_ok)
    assert tgt.fresh_step == -1
    _ = m_ok(x, is_first_microbatch=False)
    assert m_ok.seen_flags[-1] is False
    assert bool((ws_ok._rowwise_scale_inv == 0xBB).all())
    assert bool((ws_ok._columnwise_scale_inv == 0xBB).all())
    _ = m_ok(x, is_first_microbatch=True)
    assert m_ok.seen_flags[-1] is True
    assert bool((tgt.row_scale == 0).all()) and bool((tgt.col_scale == 0).all())
    h_ok.detach()


def test_swizzle_fail_closed_validations() -> None:
    _require_fp8()
    p = torch.randn(64, 128, dtype=torch.bfloat16)
    g = torch.randn_like(p) * 0.05
    r_d = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)

    with pytest.raises(ValueError, match="numel"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_rowwise", row_data=r_d,
            row_scale=torch.zeros((64, 4), dtype=torch.uint8), swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="uint8"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_rowwise", row_data=r_d,
            row_scale=torch.zeros(512, dtype=torch.int8), swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="unsupported"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="fp8_rowwise", row_data=r_d,
            row_scale=torch.ones(64, dtype=torch.float32), swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip

    class _MockTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16))
            self._fp8_workspaces = {"weight": _make_swizzled_te_ws(64, 128)}

    mod = _MockTE()
    opt = ZipSRAdamW([mod.weight], lr=1e-2, min_numel=128, use_triton=False)
    with pytest.raises(ValueError, match="Cannot pass both"):
        attach_te_fp8_epilogue(
            mod, opt, mode="mxfp8_ue8m0_dual", swizzle_te_scales=True, unswizzle_te_scales=True
        )


def test_te_v3_swizzle_bind_preserves_flag_removes_unswizzle_and_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_fp8()
    rows, cols = 160, 128  # R % 128 != 0 and (R // 32) = 5 % 4 != 0 exercises padding zero-init
    ws = _make_swizzled_te_ws(rows, cols, col_transposed=False, sentinel=0xAA)

    class _MockTELinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
            self._fp8_workspaces = {"weight": ws}
            self.seen_flags: list[Any] = []

        def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
            self.seen_flags.append(is_first_microbatch)
            return x @ self.weight.t()

    mod = _MockTELinear()
    opt = ZipSRAdamW(
        [mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    # Simulate an old _unswizzle_te_workspace callback attached before rebinding in swizzle mode.
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual", unswizzle_te_scales=True)
    tgt = h.targets[0]
    assert _unswizzle_te_workspace in tgt._on_fresh
    assert _bind_te_workspace(mod, tgt, swizzle_te_scales=True) is True
    assert tgt.swizzle_32_4_4 is True
    assert tgt.col_transposed is False
    assert tgt._te_unswizzle_ws is None
    assert _unswizzle_te_workspace not in tgt._on_fresh
    assert tgt.row_scale is not None and tgt.row_scale.numel() == _cdiv(rows, 128) * 512
    assert tgt.col_scale is not None and tgt.col_scale.numel() == _cdiv(cols, 128) * _cdiv(rows // 32, 4) * 512  # fmt: skip
    assert bool((tgt.row_scale == 0).all()) and bool((tgt.col_scale == 0).all())
    assert ws._with_gemm_swizzled_scales is True

    captured: dict[str, Any] = {}
    import zipsr_adamw.runtime.kernels.triton_fp8_epilogue as fp8_mod

    orig_launch = fp8_mod.launch_zipsr_fp8_epilogue_step

    def _spy(*args: Any, **kwargs: Any) -> str:
        captured["swizzle_32_4_4"] = kwargs.get("swizzle_32_4_4")
        captured["col_transposed"] = kwargs.get("col_transposed")
        return orig_launch(*args, **kwargs)

    monkeypatch.setattr(fp8_mod, "launch_zipsr_fp8_epilogue_step", _spy)
    mod.weight.grad = torch.randn_like(mod.weight) * 0.05
    opt.step()
    assert captured["swizzle_32_4_4"] is True
    assert captured["col_transposed"] is False
    assert ws._with_gemm_swizzled_scales is True
    assert tgt.is_fresh(1)
    h.detach()


@pytest.mark.parametrize(
    ("cap", "expected_stages"),
    [
        ((8, 0), 2),
        ((10, 0), 1),
        ((12, 0), 1),
    ],
)
def test_resolve_backend_profile_blackwell_num_stages(
    monkeypatch: pytest.MonkeyPatch, cap: tuple[int, int], expected_stages: int
) -> None:
    saved = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
        backend._BACKEND_PROFILE_CACHE.clear()
        prof = backend.resolve_backend_profile("cuda:0")
        assert prof.family == "cuda"
        assert prof.num_warps == 1
        assert prof.num_stages == expected_stages
        assert prof.blocks_per_program == 8
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved)


def test_te_lazy_workspace_post_hook_preserves_live_scales() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")

    class _LazyTELinear(nn.Module):
        def __init__(self, rows: int, cols: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
            self._fp8_workspaces: dict[str, Any] = {}
            self._rows, self._cols = rows, cols

        def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
            if "weight" not in self._fp8_workspaces:
                self._fp8_workspaces["weight"] = _make_swizzled_te_ws(
                    self._rows, self._cols, sentinel=0x7F
                )
            return x @ self.weight.t()

    mod = _LazyTELinear(64, 128)
    opt = ZipSRAdamW(mod, lr=1e-3, mode="bf16_sr_noeco", warn_untagged_params=False)
    h = attach_te_fp8_epilogue(mod, opt, mode="mxfp8_ue8m0_dual", swizzle_te_scales=True)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    mod(x)
    ws = mod._fp8_workspaces["weight"]
    assert bool((ws._rowwise_scale_inv == 0x7F).all())
    assert bool((ws._columnwise_scale_inv == 0x7F).all())
    h.detach()

    mod2 = _LazyTELinear(64, 128)
    opt2 = ZipSRAdamW(mod2, lr=1e-3, mode="bf16_sr_noeco", warn_untagged_params=False)
    h2 = attach_te_fp8_epilogue(mod2, opt2, mode="mxfp8_ue8m0_dual", swizzle_te_scales=True)
    ws2 = _make_swizzled_te_ws(64, 128, sentinel=0x7F)
    mod2._fp8_workspaces["weight"] = ws2
    mod2(x, is_first_microbatch=False)
    assert bool((ws2._rowwise_scale_inv == 0x7F).all())
    assert bool((ws2._columnwise_scale_inv == 0x7F).all())
    h2.detach()
