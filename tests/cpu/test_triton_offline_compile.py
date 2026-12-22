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

Covers all production Triton kernels:
  - `_muon_bf16_sr_writeback_kernel` and `_muon_int8_momentum_prepare_kernel` (M2.5)
  - `_sr_cast_fp32_to_bf16_triton_kernel` (M2.3)
  - `zipsr_adamw_4bit_single_v3_kernel` and `zipsr_adamw_4bit_multitensor_v3_kernel` (v3)
  - `zipsr_adamw_4bit_moe3d_v3_kernel` (M3.4 MoE3D)
  - `triton_bf16_fnv64_hash_kernel` (M3.3 FNV-1a-64 XOR patrol)
  - `zipsr_adamw_4bit_fp8_epilogue_v3_kernel` and `zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel`
    (M3.1 FP8/MXFP8 epilogue, compiled on NVIDIA SM89+ offline targets when supported)
"""

from __future__ import annotations

import pytest

from zipsr_adamw.distributed.replica_patrol import triton_bf16_fnv64_hash_kernel
from zipsr_adamw.integrations.rlvr_sync import _sr_cast_fp32_to_bf16_triton_kernel
from zipsr_adamw.kernels.backend import scan_kernel_spills
from zipsr_adamw.kernels.triton_emb_rowv import _emb_row_v_fp32_m_int8_kernel
from zipsr_adamw.kernels.triton_fp8_epilogue import (
    zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
    zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)
from zipsr_adamw.kernels.triton_moe3d import zipsr_adamw_4bit_moe3d_v3_kernel
from zipsr_adamw.kernels.triton_muon_int8 import (
    _muon_bf16_sr_writeback_kernel,
    _muon_int8_momentum_prepare_kernel,
)
from zipsr_adamw.kernels.triton_target_ema_epilogue import (
    zipsr_adamw_4bit_target_ema_v3_kernel,
)
from zipsr_adamw.kernels.triton_v3 import (
    TRITON_ZIPSR_AVAILABLE,
    zipsr_adamw_4bit_multitensor_v3_kernel,
    zipsr_adamw_4bit_single_v3_kernel,
)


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
            if tb.backends["nvidia"].compiler.supports_target(tgt):
                targets.append(tgt)
        except Exception:
            pass
    return targets


def _available_fp8_targets() -> list[object]:
    if not TRITON_ZIPSR_AVAILABLE:
        return []
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget

    targets: list[object] = []
    if "nvidia" in tb.backends:
        for cc in (90, 89):
            try:
                tgt = GPUTarget("cuda", cc, 32)
                if tb.backends["nvidia"].compiler.supports_target(tgt):
                    targets.append(tgt)
                    break
            except Exception:
                pass
    return targets


def _assert_zero_spills(comp: object, label: str) -> None:
    spills, issues = scan_kernel_spills(comp)
    assert spills == 0 and not issues, f"{label}: spills detected: {issues}"


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_philox_veclen_and_muon_kernels() -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")

    for target in targets:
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
        comp_prep = triton.compile(
            src_prep, target=target, options={"num_warps": 1, "num_stages": 1}
        )
        assert comp_prep is not None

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


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_v3_moe3d_and_patrol_kernels() -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")

    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"

        src_single = ASTSource(
            fn=zipsr_adamw_4bit_single_v3_kernel,
            signature={
                "p_ptr": "*bf16",
                "g_ptr": "*bf16",
                "m_q_ptr": "*u8",
                "m_scale_ptr": "*fp32",
                "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32",
                "kahan_ptr": "*i8",
                "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64",
                "n_elements": "i64",
                "lr": "fp32",
                "lr_ptr": "*fp32",
                "step_ptr": "*fp32",
                "lr_scale_ptr": "*fp32",
                "step_counter": "i64",
                "beta1": "fp32",
                "beta2": "fp32",
                "inv_bc1": "fp32",
                "bc1": "fp32",
                "inv_sqrt_bc2": "fp32",
                "eps": "fp32",
                "weight_decay": "fp32",
                "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32",
                "base_seed": "i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 2,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "CAPTURED_TENSORS": True,
                "HAS_LR_SCALE": True,
                "LUT_CACHE_MOD": cache_mod,
                "HAS_MONITOR": False,
            },
        )
        comp_single = triton.compile(
            src_single, target=target, options={"num_warps": 2, "num_stages": 1}
        )
        assert comp_single is not None
        _assert_zero_spills(comp_single, f"single_v3@{target}")

        src_mt = ASTSource(
            fn=zipsr_adamw_4bit_multitensor_v3_kernel,
            signature={
                "p_ptrs_ptr": "*i64",
                "g_ptrs_ptr": "*i64",
                "mq_ptrs_ptr": "*i64",
                "ms_ptrs_ptr": "*i64",
                "vq_ptrs_ptr": "*i64",
                "vs_ptrs_ptr": "*i64",
                "kahan_ptrs_ptr": "*i64",
                "cta_starts_ptr": "*i32",
                "n_blks_ptr": "*i32",
                "seeds_ptr": "*i64",
                "wds_ptr": "*fp32",
                "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64",
                "n_tensors": "i32",
                "lr": "fp32",
                "step_counter": "i64",
                "beta1": "fp32",
                "beta2": "fp32",
                "inv_bc1": "fp32",
                "bc1": "fp32",
                "inv_sqrt_bc2": "fp32",
                "eps": "fp32",
                "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1,
                "LOG2_T": 4,
                "P_IS_BF16": True,
                "G_IS_BF16": True,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 1,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": cache_mod,
                "HAS_MONITOR": False,
            },
        )
        comp_mt = triton.compile(src_mt, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_mt is not None
        _assert_zero_spills(comp_mt, f"multitensor_v3@{target}")

        src_moe = ASTSource(
            fn=zipsr_adamw_4bit_moe3d_v3_kernel,
            signature={
                "p_ptr": "*bf16",
                "g_ptr": "*bf16",
                "m_q_ptr": "*u8",
                "m_scale_ptr": "*fp32",
                "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32",
                "kahan_ptr": "*i8",
                "active_expert_mask_ptr": "*i8",
                "expert_steps_ptr": "*i64",
                "expert_id_map_ptr": "*i64",
                "lr_scale_ptr": "*fp32",
                "expert_numel": "i64",
                "blocks_per_expert": "i64",
                "lr": "fp32",
                "beta1": "fp32",
                "beta2": "fp32",
                "eps": "fp32",
                "weight_decay": "fp32",
                "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32",
                "base_seed_u64": "i64",
                "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64",
                "lr_ptr": "*fp32",
                "monitor_row_ptr": "*fp32",
                "monitor_cnt_ptr": "*i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1,
                "WEIGHT_MODE": 2,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "HAS_ACTIVE_MASK": True,
                "HAS_EXPERT_ID_MAP": False,
                "HAS_LR_SCALE": True,
                "SPARSE_PG_INDEXING": False,
                "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": cache_mod,
                "CAPTURED_TENSORS": True,
                "HAS_MONITOR": False,
            },
        )
        comp_moe = triton.compile(src_moe, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_moe is not None
        _assert_zero_spills(comp_moe, f"moe3d_v3@{target}")

        for canon_neg_zero in (True, False):
            src_patrol = ASTSource(
                fn=triton_bf16_fnv64_hash_kernel,
                signature={
                    "data_ptr": "*u16",
                    "out_ptr": "*i64",
                    "numel_i64": "i64",
                    "param_salt_i64": "i64",
                },
                constexprs={
                    "IS_32BIT": False,
                    "BLOCK": 1024,
                    "CANONICALIZE_SIGNED_ZERO": canon_neg_zero,
                },
            )
            comp_patrol = triton.compile(
                src_patrol, target=target, options={"num_warps": 4, "num_stages": 1}
            )
            assert comp_patrol is not None
            _assert_zero_spills(
                comp_patrol, f"fnv64_patrol(canon_neg_zero={canon_neg_zero})@{target}"
            )

        src_emb = ASTSource(
            fn=_emb_row_v_fp32_m_int8_kernel,
            signature={
                "p_ptr": "*fp32",
                "g_ptr": "*fp32",
                "v_row_ptr": "*fp32",
                "m_q_ptr": "*i8",
                "m_scale_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "n_blk": "i32",
                "inv_cols": "fp32",
                "lr": "fp32",
                "beta1": "fp32",
                "one_m_beta1": "fp32",
                "beta2": "fp32",
                "one_m_beta2": "fp32",
                "inv_bc1": "fp32",
                "inv_sqrt_bc2": "fp32",
                "eps": "fp32",
                "wd": "fp32",
                "lr_scale_ptr": "*fp32",
                "step_ptr": "*fp32",
            },
            constexprs={
                "IS_FIRST": False,
                "IS_BF16_P": False,
                "IS_BF16_G": False,
                "BLOCK_C": 128,
                "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True,
            },
        )
        comp_emb = triton.compile(src_emb, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_emb is not None
        _assert_zero_spills(comp_emb, f"emb_rowv_int8_m@{target}")


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_fp8_epilogue_kernels() -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_fp8_targets()
    if not targets:
        pytest.skip("No offline NVIDIA SM89+ Triton FP8 backend available in this environment.")

    for target in targets:
        src_ep = ASTSource(
            fn=zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
            signature={
                "p_ptr": "*bf16",
                "g_ptr": "*bf16",
                "m_q_ptr": "*u8",
                "m_scale_ptr": "*fp32",
                "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32",
                "kahan_ptr": "*i8",
                "fp8_row_data_ptr": "*fp8e4nv",
                "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32",
                "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64",
                "n_elements": "i64",
                "n_cols": "i64",
                "lr": "fp32",
                "step_counter": "i64",
                "beta1": "fp32",
                "beta2": "fp32",
                "inv_bc1": "fp32",
                "bc1": "fp32",
                "inv_sqrt_bc2": "fp32",
                "eps": "fp32",
                "weight_decay": "fp32",
                "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32",
                "base_seed": "i64",
                "lr_scale_ptr": "*fp32",
                "step_ptr": "*fp32",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 2,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": ".ca",
                "EPILOGUE_MODE": 0,
                "SCALE_IS_INV": False,
                "HAS_AMAX_OUT": False,
                "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True,
            },
        )
        comp_ep = triton.compile(src_ep, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_ep is not None
        _assert_zero_spills(comp_ep, f"fp8_epilogue@{target}")

        src_dual = ASTSource(
            fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
            signature={
                "p_ptr": "*bf16",
                "g_ptr": "*bf16",
                "m_q_ptr": "*u8",
                "m_scale_ptr": "*fp32",
                "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32",
                "kahan_ptr": "*i8",
                "row_data_ptr": "*fp8e4nv",
                "row_scale_ptr": "*u8",
                "col_data_ptr": "*fp8e4nv",
                "col_scale_ptr": "*u8",
                "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64",
                "n_rows": "i64",
                "n_cols": "i64",
                "lr": "fp32",
                "step_counter": "i64",
                "beta1": "fp32",
                "beta2": "fp32",
                "inv_bc1": "fp32",
                "bc1": "fp32",
                "inv_sqrt_bc2": "fp32",
                "eps": "fp32",
                "weight_decay": "fp32",
                "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32",
                "base_seed": "i64",
                "lr_scale_ptr": "*fp32",
                "step_ptr": "*fp32",
            },
            constexprs={
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 2,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": ".ca",
                "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True,
            },
        )
        comp_dual = triton.compile(
            src_dual, target=target, options={"num_warps": 4, "num_stages": 1}
        )
        assert comp_dual is not None
        _assert_zero_spills(comp_dual, f"mxfp8_dual_epilogue@{target}")


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
@pytest.mark.parametrize("m_stochastic", [False, True])
@pytest.mark.parametrize("target_mode", [0, 1])
def test_offline_compile_target_ema_epilogue_kernel(m_stochastic: bool, target_mode: int) -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")

    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"
        src_tgt = ASTSource(
            fn=zipsr_adamw_4bit_target_ema_v3_kernel,
            signature={
                "p_ptr": "*bf16",
                "g_ptr": "*bf16",
                "tgt_ptr": "*bf16",
                "tgt_kahan_ptr": "*i8",
                "m_q_ptr": "*u8",
                "m_scale_ptr": "*fp32",
                "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32",
                "kahan_ptr": "*i8",
                "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64",
                "n_elements": "i64",
                "lr": "fp32",
                "tau": "fp32",
                "step_counter": "i64",
                "beta1": "fp32",
                "beta2": "fp32",
                "inv_bc1": "fp32",
                "bc1": "fp32",
                "inv_sqrt_bc2": "fp32",
                "eps": "fp32",
                "weight_decay": "fp32",
                "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32",
                "base_seed": "i64",
                "lr_ptr": "*fp32",
                "lr_scale_ptr": "*fp32",
                "step_ptr": "*fp32",
                "tau_ptr": "*fp32",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 2,
                "TARGET_MODE": target_mode,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": m_stochastic,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": cache_mod,
                "HAS_LR_PTR": True,
                "HAS_LR_SCALE": True,
                "CAPTURED_TENSORS": True,
            },
        )
        comp = triton.compile(src_tgt, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp is not None
        _assert_zero_spills(
            comp, f"target_ema_v3(m_sr={m_stochastic},t_mode={target_mode})@{target}"
        )
