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
"""Pure offline CPU-only Triton compilation gate (zero GPU execution!).

Catches shape mismatches such as hardcoded `[64]` vectors inside `_philox4x32_scalar_hi`
when kernels launch with `BLOCK != 64` (e.g., `BLOCK=256`, `BLOCK=1024`).
"""

from __future__ import annotations

import pytest

from zipsr_adamw.integrations.rlvr_sync import _sr_cast_fp32_to_bf16_triton_kernel
from zipsr_adamw.kernels.triton_muon_int8 import (
    _muon_bf16_sr_writeback_kernel,
    _muon_int8_momentum_prepare_kernel,
)
from zipsr_adamw.kernels.triton_v3 import TRITON_ZIPSR_AVAILABLE


def _available_offline_targets() -> list[object]:
    if not TRITON_ZIPSR_AVAILABLE:
        return []
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget

    targets: list[object] = []
    if "amd" in tb.backends:
        targets.append(GPUTarget("hip", "gfx1101", 32))
    if "nvidia" in tb.backends:
        try:
            tgt = GPUTarget("cuda", 80, 32)
            # Only add NVIDIA target when ptxas/backend compiler can actually run offline.
            if tb.backends["nvidia"].compiler.supports_target(tgt):
                targets.append(tgt)
        except Exception:
            pass
    return targets


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_philox_veclen_and_muon_kernels() -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")

    for target in targets:
        # 1) M2.5 _muon_bf16_sr_writeback_kernel with BLOCK=256 (catches VEC_LEN!=64!).
        src_wb = ASTSource(
            fn=_muon_bf16_sr_writeback_kernel,
            signature={
                "p_ptr": "*bf16",
                "o_ptr": "*bf16",
                "numel": "i64",
                "decay": "fp32",
                "eff_lr": "fp32",
                "seed_u64": "i64",
                "step_lo": "u32",
                "step_hi": "u32",
            },
            constexprs={"N_ROUNDS": 7, "BLOCK": 256},
        )
        comp_wb = triton.compile(src_wb, target=target, options={"num_warps": 1, "num_stages": 1})
        assert comp_wb is not None

        # 2) M2.5 _muon_int8_momentum_prepare_kernel with BLOCK_C=128 and 64-bit offsets.
        src_prep = ASTSource(
            fn=_muon_int8_momentum_prepare_kernel,
            signature={
                "g_ptr": "*bf16",
                "mq_ptr": "*i8",
                "ms_ptr": "*fp32",
                "out_ptr": "*bf16",
                "rows": "i64",
                "cols": "i64",
                "n_blk": "i64",
                "beta": "fp32",
                "one_m_beta": "fp32",
            },
            constexprs={"IS_FIRST": False, "NESTEROV": True, "IS_E8M0": False, "BLOCK_C": 128},
        )
        comp_prep = triton.compile(src_prep, target=target, options={"num_warps": 1, "num_stages": 1})
        assert comp_prep is not None

        # 3) M2.3 _sr_cast_fp32_to_bf16_triton_kernel with BLOCK=1024 (catches VEC_LEN!=64!).
        src_sr = ASTSource(
            fn=_sr_cast_fp32_to_bf16_triton_kernel,
            signature={
                "in_ptr": "*fp32",
                "out_ptr": "*bf16",
                "numel_i64": "i64",
                "base_seed_i64": "i64",
                "step_counter_i64": "i64",
            },
            constexprs={"N_ROUNDS": 7, "BLOCK": 1024},
        )
        comp_sr = triton.compile(src_sr, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_sr is not None
