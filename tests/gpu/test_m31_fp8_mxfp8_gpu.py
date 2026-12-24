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
"""GPU-only M3.1 FP8/MXFP8 fused epilogue parity, guards, and zero-spill tests."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.integrations.fp8_cache import (
    _default_torchao_predicate,
    attach_te_fp8_epilogue,
    attach_torchao_fp8_epilogue,
    make_precomputed_fp8_weight_cls,
)
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_INT8_KAHAN
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import (
    SUPPORTED_FP8_EPILOGUE_MODES,
    launch_zipsr_fp8_epilogue_step,
    quantize_fp8_rowwise_ref,
    quantize_fp8_tensorwise_ref,
    quantize_mxfp8_ue8m0_dual_ref,
    quantize_mxfp8_ue8m0_rowwise_ref,
    zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
    zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def test_plain_linear_excluded_all_backends_gpu(gpu_device: torch.device) -> None:
    mod = nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16)
    assert _default_torchao_predicate(mod) is False


def test_fp8_epilogue_4modes_and_guards_sm89_gpu(
    gpu_device: torch.device,
    is_hip: bool,
    cuda_cc: tuple[int, int],
    assert_kernel_spills,
) -> None:
    if is_hip or cuda_cc < (8, 9):
        pytest.skip("Requires CUDA SM89+ FP8 support")

    for mode in SUPPORTED_FP8_EPILOGUE_MODES:
        r, c = 256, 512
        p = torch.randn(r, c, dtype=torch.bfloat16, device=gpu_device)
        g = torch.randn(r, c, dtype=torch.bfloat16, device=gpu_device)
        nb = (r * c) // 128
        st = {
            "step": 0,
            "m_q": torch.full(((r * c) // 2,), 0x77, dtype=torch.uint8, device=gpu_device),
            "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=gpu_device),
            "v_q": torch.zeros(((r * c) // 2,), dtype=torch.uint8, device=gpu_device),
            "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=gpu_device),
        }
        rd = torch.empty((r, c), dtype=torch.float8_e4m3fn, device=gpu_device)
        cd = (
            torch.empty((c, r), dtype=torch.float8_e4m3fn, device=gpu_device)
            if mode == "mxfp8_ue8m0_dual"
            else None
        )
        cs = (
            torch.empty((c, r // 32), dtype=torch.uint8, device=gpu_device)
            if mode == "mxfp8_ue8m0_dual"
            else None
        )
        if mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
            rs = torch.full((r, c // 32), 127, dtype=torch.uint8, device=gpu_device)
            ab = None
        elif mode == "fp8_rowwise":
            rs = torch.ones((r,), dtype=torch.float32, device=gpu_device)
            ab = torch.zeros((r,), dtype=torch.float32, device=gpu_device)
        else:
            rs = torch.ones((1,), dtype=torch.float32, device=gpu_device)
            ab = torch.zeros((1,), dtype=torch.float32, device=gpu_device)
        launch_zipsr_fp8_epilogue_step(
            p,
            g,
            st,
            mode=mode,
            row_data=rd,
            row_scale=rs,
            col_data=cd,
            col_scale=cs,
            amax_buf=ab,
            lr=1e-3,
            weight_mode=1,
            base_seed=7,
        )
        torch.cuda.synchronize()
        if mode == "mxfp8_ue8m0_rowwise":
            ref_d, ref_s = quantize_mxfp8_ue8m0_rowwise_ref(p)
            assert int((rd.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
            assert int((rs != ref_s).sum().item()) == 0
            try:
                from torchao.prototype.mx_formats.mx_tensor import (  # type: ignore[import-not-found]
                    ScaleCalculationMode,
                    to_mx,
                )

                ao_s, ao_d = to_mx(
                    p.float(),
                    elem_dtype=torch.float8_e4m3fn,
                    block_size=32,
                    scaling_mode=ScaleCalculationMode.RCEIL,
                )
                assert int((rs.view(-1) != ao_s.view(torch.uint8).view(-1)).sum().item()) == 0
                assert int((rd.view(torch.uint8) != ao_d.view(torch.uint8)).sum().item()) == 0
            except ImportError:
                pass
        elif mode == "mxfp8_ue8m0_dual":
            assert cd is not None and cs is not None
            ref_rd, ref_rs, ref_cd, ref_cs = quantize_mxfp8_ue8m0_dual_ref(p)
            assert int((rd.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
            assert int((rs != ref_rs).sum().item()) == 0
            assert int((cd.view(torch.uint8) != ref_cd.view(torch.uint8)).sum().item()) == 0
            assert int((cs != ref_cs).sum().item()) == 0
        elif mode == "fp8_rowwise":
            assert ab is not None
            ref_d, ref_a = quantize_fp8_rowwise_ref(p, rs)
            assert int((rd.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
            assert float((ab - ref_a).abs().max().item()) == 0.0
        else:
            assert ab is not None
            ref_d, ref_a = quantize_fp8_tensorwise_ref(p, rs)
            assert int((rd.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
            assert float((ab - ref_a).abs().max().item()) == 0.0

    # Lazy kahan_i8 allocation on FP8 epilogue.
    p_k = torch.randn(128, 128, dtype=torch.bfloat16, device=gpu_device)
    g_k = torch.randn_like(p_k)
    nb_k = p_k.numel() // 128
    st_k = {
        "step": 0,
        "m_q": torch.full((p_k.numel() // 2,), 0x77, dtype=torch.uint8, device=gpu_device),
        "m_scale": torch.full((nb_k,), 1e-12, dtype=torch.float32, device=gpu_device),
        "v_q": torch.zeros((p_k.numel() // 2,), dtype=torch.uint8, device=gpu_device),
        "v_scale": torch.full((nb_k,), 1e-12, dtype=torch.float32, device=gpu_device),
    }
    rd_k = torch.empty_like(p_k, dtype=torch.float8_e4m3fn)
    rs_k = torch.full((128, 4), 127, dtype=torch.uint8, device=gpu_device)
    launch_zipsr_fp8_epilogue_step(
        p_k,
        g_k,
        st_k,
        mode="mxfp8_ue8m0_rowwise",
        row_data=rd_k,
        row_scale=rs_k,
        lr=1e-3,
        weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        base_seed=3,
    )
    torch.cuda.synchronize()
    assert "kahan_i8" in st_k and st_k["kahan_i8"].data_ptr() != p_k.data_ptr()

    # Delayed scale adaptation (|w| = 2000 -> no 448 clamp).
    m_d = nn.Sequential(nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16))
    with torch.no_grad():
        m_d[0].weight.fill_(2000.0)
    opt_d = ZipSRAdamW(m_d.parameters(), lr=1e-3, min_numel=128, use_triton=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h_d = attach_torchao_fp8_epilogue(
            m_d,
            opt_d,
            mode="fp8_rowwise",
            module_predicate=lambda mod: isinstance(mod, nn.Linear),
            allow_shadow_cache=True,
        )
    xd = torch.randn(2, 128, device=gpu_device, dtype=torch.bfloat16)
    m_d(xd).float().sum().backward()
    opt_d.step()
    m_d(xd).float().sum().backward()
    opt_d.step()
    torch.cuda.synchronize()
    deq_max = float(
        (h_d.targets[0].row_data.float() / h_d.targets[0].row_scale.reshape(-1, 1))
        .abs()
        .max()
        .item()
    )
    h_d.detach()
    assert deq_max > 1500.0

    # Optional torchao Float8Linear guard + picklable subclass check.
    try:
        from torchao.float8 import convert_to_float8_training  # type: ignore[import-not-found]
        from torchao.float8.fsdp_utils import (
            WeightWithDynamicFloat8CastTensor,  # type: ignore[import-not-found]
        )

        class _ToyAO(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(128, 128, bias=False)
                self.lm_head = nn.Linear(128, 64, bias=False)

        tao = _ToyAO().to(device=gpu_device, dtype=torch.bfloat16)
        convert_to_float8_training(tao, module_filter_fn=lambda _mod, fqn: fqn == "fc")
        assert _default_torchao_predicate(tao.fc) is True
        assert _default_torchao_predicate(tao.lm_head) is False
        opt_ao = ZipSRAdamW(tao.parameters(), lr=1e-3, min_numel=128, use_triton=True)
        with pytest.raises(ValueError):
            attach_torchao_fp8_epilogue(tao, opt_ao, mode="fp8_tensorwise")
        assert not getattr(opt_ao, "_fp8_epilogue_targets", {})
        sub_cls = make_precomputed_fp8_weight_cls(WeightWithDynamicFloat8CastTensor)
        assert sub_cls.__qualname__
    except ImportError:
        pass

    # step_single_param freshness advances on TE mock.
    class _MockTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(64, 128, dtype=torch.bfloat16, device=gpu_device)
            )
            ws = type(
                "W",
                (),
                {
                    "_rowwise_data": torch.empty(
                        64, 128, dtype=torch.float8_e4m3fn, device=gpu_device
                    ),
                    "_rowwise_scale_inv": torch.empty(64, 4, dtype=torch.uint8, device=gpu_device),
                },
            )()
            self._fp8_workspaces = {"weight": ws}
            self.is_first_microbatch = True

    te_m = _MockTE()
    opt_te = ZipSRAdamW([te_m.weight], lr=1e-2, min_numel=128, use_triton=True)
    h_te = attach_te_fp8_epilogue(te_m, opt_te, mode="mxfp8_ue8m0_rowwise")
    opt_te.step_single_param(te_m.weight, grad_override=torch.ones_like(te_m.weight) * 0.1)
    assert h_te.targets[0].is_fresh(1)
    opt_te.step_single_param(te_m.weight, grad_override=torch.ones_like(te_m.weight) * 0.1)
    assert h_te.targets[0].is_fresh(2)
    h_te.detach()

    assert_kernel_spills(
        (zipsr_adamw_4bit_fp8_epilogue_v3_kernel, zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel),
        "fp8_epilogue",
    )
