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
"""CPU regression tests for v0.2.8 plugin ABI, behavioral conformance, and delta_sync fixes."""

from __future__ import annotations

import subprocess
from typing import Any
from unittest.mock import patch

import torch

from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_SR_NOECO
from zipsr_adamw.kernels.plugin_api import (
    STATE_LAYOUT_CONTRACT,
    ZipSRKernelBackend,
    ZipSRMultiTensorKernelBackend,
    make_step_scalars_0d,
)
from zipsr_adamw.quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from zipsr_adamw.runtime.delta_sync import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    SparseTensorDelta,
    build_vllm_sparse_patch_payload,
    compress_delta_zstd1,
)
from zipsr_adamw.testing.backend_conformance import verify_backend_conformance


class _RefPlugin:
    """CPU reference plugin conforming to `ZipSRKernelBackend` + optional mutant knobs."""

    priority: int = 50

    def __init__(
        self,
        name: str = "ref_plugin",
        *,
        force_no_cautious: bool = False,
        swap_nibbles: bool = False,
        sqrt_v_scale: bool = False,
    ) -> None:
        self.name = name
        self._force_no_cautious = force_no_cautious
        self._swap_nibbles = swap_nibbles
        self._sqrt_v_scale = sqrt_v_scale

    def supports(
        self,
        *,
        device: torch.device | str,
        cc: tuple[int, int] | None,
        weight_mode: int,
        epilogue: int,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        m_codebook: str = "nf4",
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
    ) -> bool:
        del cc, use_cautious, m_nf4_sr
        return (
            torch.device(device).type == "cpu"
            and weight_mode == WEIGHT_MODE_BF16_SR_NOECO
            and epilogue == 0
            and param_dtype == torch.bfloat16
            and grad_dtype == torch.bfloat16
            and m_codebook == "nf4"
        )

    def step_single(
        self,
        *,
        param: torch.Tensor,
        grad: torch.Tensor,
        m_q: torch.Tensor,
        v_q: torch.Tensor,
        m_scale: torch.Tensor,
        v_scale: torch.Tensor,
        kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: torch.Tensor,
        param_id: int,
        weight_mode: int,
        epilogue: int,
        epilogue_buffers: Any | None,
        stream: Any | None,
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
    ) -> None:
        del inv_bc1_t, inv_bc2_t, epilogue, epilogue_buffers, stream
        if param.numel() % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(
                f"Expected param.numel() % {ADAMW4BIT_BLOCK_SIZE} == 0, got {param.numel()}"
            )
        eff_caut = False if self._force_no_cautious else bool(use_cautious)
        st = {
            "step": int(step_t.item()),
            "m_q": m_q,
            "v_q": v_q,
            "m_scale": m_scale,
            "v_scale": v_scale,
            "kahan_i8": kahan_i8,
        }
        step_quant_cpu_or_eager(
            param,
            grad,
            st,
            lr=float(lr_t.item()),
            b1=beta1,
            b2=beta2,
            eps=eps,
            wd=wd,
            base_seed=int(seed_u64) + int(param_id),
            capturable=False,
            use_cautious=eff_caut,
            eff_mode=weight_mode,
            state_format="packed",
            block_size=ADAMW4BIT_BLOCK_SIZE,
            philox_rounds=DEFAULT_PHILOX_ROUNDS,
            m_nf4_sr=bool(m_nf4_sr),
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
        )
        if self._swap_nibbles:
            lo = m_q & 0x0F
            hi = (m_q >> 4) & 0x0F
            m_q.copy_((lo << 4) | hi)
        if self._sqrt_v_scale:
            v_scale.copy_(v_scale.clamp(min=0.0).sqrt())


class _MultiTensorRefPlugin(_RefPlugin):
    min_mt: int = 1

    def prepare_multi(
        self,
        params: list[torch.Tensor],
        states: list[dict[str, torch.Tensor]],
        *,
        device: torch.device | str,
    ) -> Any:
        del device
        return list(zip(params, states, strict=True))

    def step_multi(
        self,
        handle: Any,
        grads: list[torch.Tensor],
        *,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        step_t: torch.Tensor,
        weight_mode: int,
        beta1: float,
        beta2: float,
        eps: float,
        wds: list[float],
        seeds_u64: list[int],
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
        stream: Any | None = None,
    ) -> None:
        for i, ((p, st), g) in enumerate(zip(handle, grads, strict=True)):
            self.step_single(
                param=p,
                grad=g,
                m_q=st["m_q"],
                v_q=st["v_q"],
                m_scale=st["m_scale"],
                v_scale=st["v_scale"],
                kahan_i8=st.get("kahan_i8"),
                lr_t=lr_t,
                inv_bc1_t=inv_bc1_t,
                inv_bc2_t=inv_bc2_t,
                wd=wds[i],
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                seed_u64=seeds_u64[i],
                step_t=step_t,
                param_id=0,
                weight_mode=weight_mode,
                epilogue=0,
                epilogue_buffers=None,
                stream=stream,
                use_cautious=use_cautious,
                m_nf4_sr=m_nf4_sr,
            )


def test_state_layout_contract_and_cautious_conformance_mutants() -> None:
    assert STATE_LAYOUT_CONTRACT == {
        "block_size": 128,
        "nibble_order": "lo_even_hi_odd",
        "v_scale_domain": "v",
    }

    # 1. Valid plugin passes both use_cautious=True and False.
    good = _RefPlugin("good")
    assert isinstance(good, ZipSRKernelBackend)
    rep_t = verify_backend_conformance(good, device="cpu", check_zero_sync=False, use_cautious=True)
    assert rep_t.passed, rep_t.failures
    assert rep_t.checks["cautious_semantics"] is True
    assert rep_t.checks["state_layout_contract"] is True

    # 2. Plugin ignoring use_cautious MUST fail True and PASS False.
    no_caut = _RefPlugin("no_caut", force_no_cautious=True)
    rep_bad_c = verify_backend_conformance(
        no_caut, device="cpu", check_zero_sync=False, use_cautious=True
    )
    assert not rep_bad_c.passed
    assert rep_bad_c.checks["cautious_semantics"] is False

    rep_ok_nc = verify_backend_conformance(
        no_caut, device="cpu", check_zero_sync=False, use_cautious=False
    )
    assert rep_ok_nc.passed, rep_ok_nc.failures
    assert rep_ok_nc.checks["cautious_semantics"] is True

    # 3. Nibble-swap mutant MUST fail state_layout_contract.
    rep_nib = verify_backend_conformance(
        _RefPlugin("nib_swap", swap_nibbles=True),
        device="cpu",
        check_zero_sync=False,
    )
    assert not rep_nib.passed
    assert rep_nib.checks["state_layout_contract"] is False

    # 4. sqrt(v) scale mutant MUST fail state_layout_contract.
    rep_sv = verify_backend_conformance(
        _RefPlugin("sqrt_v", sqrt_v_scale=True),
        device="cpu",
        check_zero_sync=False,
    )
    assert not rep_sv.passed
    assert rep_sv.checks["state_layout_contract"] is False


def test_multitensor_protocol_n1_n4_conformance() -> None:
    mt = _MultiTensorRefPlugin("mt_ref")
    assert isinstance(mt, ZipSRMultiTensorKernelBackend)
    rep = verify_backend_conformance(mt, device="cpu", check_zero_sync=False)
    assert rep.passed, rep.failures
    assert rep.checks["multitensor_n1_n4"] is True
    # Confirm 0-based step_t helper contract stays unchanged.
    _, _, _, st0 = make_step_scalars_0d("cpu", lr=1e-3, step=1, beta1=0.9, beta2=0.999)
    assert float(st0.item()) == 0.0


def test_delta_sync_vectorized_coalesce_zero_item_and_zstd_timeout() -> None:
    base_w = torch.arange(0, 64, dtype=torch.float32).to(torch.bfloat16)
    base_i16 = base_w.view(torch.int16).clone()

    idx1 = torch.tensor([1, 5, 10, 5], dtype=torch.int32)
    val1_ov = torch.tensor([0x3F80, 0x4000, 0x4040, 0x4080], dtype=torch.int16).view(torch.uint16)
    idx2 = torch.tensor([5, 10, 20], dtype=torch.int32)
    xor2 = torch.tensor([0x0003, 0x000F, 0x0011], dtype=torch.int16).view(torch.uint16)

    # Compute exact reference before patching .item().
    expected = base_i16.clone()
    for ii, vv in zip(idx1.tolist(), val1_ov.view(torch.int16).tolist(), strict=True):
        expected[ii] = vv
    for ii, vv in zip(idx2.tolist(), xor2.view(torch.int16).tolist(), strict=True):
        expected[ii] = expected[ii] ^ vv

    p1 = SparseTensorDelta("w", idx1, val1_ov, DELTA_MODE_OVERWRITE_U16)
    p2 = SparseTensorDelta("w", idx2, xor2, DELTA_MODE_XOR_U16)
    with patch.object(
        torch.Tensor,
        "item",
        side_effect=AssertionError(".item() must not be called in _coalesce_name_patches"),
    ):
        payload = build_vllm_sparse_patch_payload([p1, p2], base_weights={"w": base_w})
    out_idx, out_val = payload["w"]
    assert torch.equal(out_idx, torch.tensor([1, 5, 10, 20], dtype=torch.int32))
    assert torch.equal(
        out_val.view(torch.int16),
        expected.index_select(0, out_idx.to(torch.int64)),
    )

    # Also confirm pure-OVERWRITE multi-patch coalesce avoids .item().
    p3 = SparseTensorDelta("w", idx2, xor2, DELTA_MODE_OVERWRITE_U16)
    with patch.object(
        torch.Tensor,
        "item",
        side_effect=AssertionError(".item() must not be called in OVERWRITE coalesce"),
    ):
        ov_payload = build_vllm_sparse_patch_payload([p1, p3])
    ov_idx, ov_val = ov_payload["w"]
    assert torch.equal(ov_idx, torch.tensor([1, 5, 10, 20], dtype=torch.int32))
    ref_ov = torch.zeros(64, dtype=torch.int16)
    for ii, vv in zip(idx1.tolist(), val1_ov.view(torch.int16).tolist(), strict=True):
        ref_ov[ii] = vv
    for ii, vv in zip(idx2.tolist(), xor2.view(torch.int16).tolist(), strict=True):
        ref_ov[ii] = vv
    assert torch.equal(
        ov_val.view(torch.int16),
        ref_ov.index_select(0, ov_idx.to(torch.int64)),
    )

    # Verify CLI subprocess fallback passes explicit timeout=30.0.
    captured: dict[str, Any] = {}

    class _FakeRes:
        stdout = b"compressed"

    def _fake_run(*args: Any, **kwargs: Any) -> _FakeRes:
        captured["kwargs"] = kwargs
        return _FakeRes()

    import builtins

    real_import = builtins.__import__

    def _no_zstd(name: str, *a: Any, **kw: Any) -> Any:
        if name == "zstandard":
            raise ImportError("mock no zstandard")
        return real_import(name, *a, **kw)

    with (
        patch("builtins.__import__", side_effect=_no_zstd),
        patch("zipsr_adamw.runtime.delta_sync.shutil.which", return_value="/usr/bin/zstd"),
        patch("zipsr_adamw.runtime.delta_sync.subprocess.run", side_effect=_fake_run),
    ):
        assert compress_delta_zstd1(b"abc") == b"compressed"
    assert captured["kwargs"].get("timeout") == 30.0
    _ = subprocess
