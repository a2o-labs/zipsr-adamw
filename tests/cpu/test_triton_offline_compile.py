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

from zipsr_adamw.core.kernels import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_FP8_MXFP8,
    EPILOGUE_MONITOR,
    EPILOGUE_NONE,
    EPILOGUE_TARGET_EMA,
    check_epilogue_supported,
    zipsr_moe3d_shell_kernel,
    zipsr_multitensor_shell_kernel,
    zipsr_mxfp8_dual_shell_kernel,
    zipsr_single_shell_kernel,
)
from zipsr_adamw.distributed.replica_patrol import triton_bf16_fnv64_hash_kernel
from zipsr_adamw.integrations.muon.triton_muon_int8 import (
    _muon_bf16_sr_writeback_kernel,
    _muon_int8_momentum_prepare_kernel,
)
from zipsr_adamw.integrations.rlvr_sync import _sr_cast_fp32_to_bf16_triton_kernel
from zipsr_adamw.kernels.backend import scan_kernel_spills
from zipsr_adamw.kernels.triton_moe3d import zipsr_adamw_4bit_moe3d_v3_kernel
from zipsr_adamw.kernels.triton_v3 import (
    TRITON_ZIPSR_AVAILABLE,
    zipsr_adamw_4bit_multitensor_v3_kernel,
    zipsr_adamw_4bit_single_v3_kernel,
)
from zipsr_adamw.runtime.kernels.triton_emb_rowv import _emb_row_v_fp32_m_int8_kernel
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import (
    zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
    zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)
from zipsr_adamw.runtime.kernels.triton_target_ema_epilogue import (
    zipsr_adamw_4bit_target_ema_v3_kernel,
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
        for cc in (80, 89, 90, 120):
            try:
                tgt = GPUTarget("cuda", cc, 32)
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
        for cc in (89, 90, 120):
            try:
                tgt = GPUTarget("cuda", cc, 32)
                if tb.backends["nvidia"].compiler.supports_target(tgt):
                    targets.append(tgt)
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
                "delta_idx_ptr": "*i32",
                "delta_val_ptr": "*u16",
                "delta_cursor_ptr": "*i32",
                "delta_ovf_ptr": "*i32",
                "delta_max_entries": "i64",
                "delta_cnt_b_ptr": "*u8",
                "delta_e_base": "i32",
            },
            constexprs={"N_ROUNDS": 7, "BLOCK": 256, "EPILOGUE": 0, "DELTA_MODE": 0},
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
                "fp8_row_data_ptr": "*u8",
                "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32",
                "n_cols": "i64",
                "tgt_ptr": "*bf16",
                "tgt_kahan_ptr": "*i8",
                "tau": "fp32",
                "tau_ptr": "*fp32",
                "monitor_row_ptr": "*fp32",
                "monitor_cnt_ptr": "*fp32",
                "delta_idx_ptr": "*i32",
                "delta_val_ptr": "*u16",
                "delta_cursor_ptr": "*i32",
                "delta_ovf_ptr": "*i32",
                "delta_max_entries": "i32",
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
                "HAS_LR_PTR": True,
                "HAS_LR_SCALE": True,
                "CAPTURED_STEP": False,
                "LUT_CACHE_MOD": cache_mod,
                "EPILOGUE": EPILOGUE_NONE,
                "FP8_SUBMODE": 0,
                "SCALE_IS_INV": False,
                "HAS_AMAX_OUT": False,
                "TARGET_MODE": 0,
                "M_CODEBOOK": 0,
                "DELTA_MODE": 0,
                "SWIZZLE_32_4_4": False,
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
                "n_blks_ptr": "*i64",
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
                "monitor_row_ptr": "*fp32",
                "monitor_cnt_ptr": "*fp32",
                "cap_scalars_ptr": "*fp32",
                "delta_idx_slab_ptr": "*i32",
                "delta_val_slab_ptr": "*u16",
                "delta_cursors_ptr": "*i32",
                "delta_ovfs_ptr": "*i32",
                "delta_slab_offs_ptr": "*i64",
                "delta_caps_ptr": "*i64",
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
                "EPILOGUE": EPILOGUE_NONE,
                "M_CODEBOOK": 0,
                "CAPTURED_SCALARS": False,
                "UNIFORM_CTAS_PER_TENSOR": 0,
                "DELTA_MODE": 0,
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
                "EPILOGUE": EPILOGUE_NONE,
                "M_CODEBOOK": 0,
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

    assert zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel is zipsr_mxfp8_dual_shell_kernel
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
                "fp8_row_data_ptr": "*fp8e4nv",
                "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32",
                "n_cols": "i64",
                "tgt_ptr": "*bf16",
                "tgt_kahan_ptr": "*i8",
                "tau": "fp32",
                "tau_ptr": "*fp32",
                "monitor_row_ptr": "*fp32",
                "monitor_cnt_ptr": "*fp32",
                "delta_idx_ptr": "*i32",
                "delta_val_ptr": "*u16",
                "delta_cursor_ptr": "*i32",
                "delta_ovf_ptr": "*i32",
                "delta_max_entries": "i32",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 2,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "CAPTURED_TENSORS": False,
                "HAS_LR_PTR": False,
                "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True,
                "LUT_CACHE_MOD": ".ca",
                "EPILOGUE": EPILOGUE_FP8_MXFP8,
                "FP8_SUBMODE": 0,
                "SCALE_IS_INV": False,
                "HAS_AMAX_OUT": False,
                "TARGET_MODE": 0,
                "M_CODEBOOK": 0,
                "DELTA_MODE": 0,
                "SWIZZLE_32_4_4": False,
            },
        )
        comp_ep = triton.compile(src_ep, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_ep is not None
        _assert_zero_spills(comp_ep, f"fp8_epilogue@{target}")

        src_ep_sw = ASTSource(
            fn=zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
            signature=src_ep.signature,
            constexprs={**src_ep.constants, "SWIZZLE_32_4_4": True},
        )
        comp_ep_sw = triton.compile(
            src_ep_sw, target=target, options={"num_warps": 2, "num_stages": 1}
        )
        assert comp_ep_sw is not None
        _assert_zero_spills(comp_ep_sw, f"fp8_epilogue_swizzle_32_4_4@{target}")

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
                "COL_TRANSPOSED": True,
                "SWIZZLE_32_4_4": False,
            },
        )
        comp_dual = triton.compile(
            src_dual, target=target, options={"num_warps": 4, "num_stages": 1}
        )
        assert comp_dual is not None
        _assert_zero_spills(comp_dual, f"mxfp8_dual_epilogue@{target}")

        src_dual_sw = ASTSource(
            fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
            signature=src_dual.signature,
            constexprs={**src_dual.constants, "COL_TRANSPOSED": True, "SWIZZLE_32_4_4": True},
        )
        comp_dual_sw = triton.compile(
            src_dual_sw, target=target, options={"num_warps": 4, "num_stages": 1}
        )
        assert comp_dual_sw is not None
        _assert_zero_spills(comp_dual_sw, f"mxfp8_dual_epilogue_swizzle_t@{target}")


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_mxfp8_dual_col_not_transposed() -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_fp8_targets()
    if not targets:
        pytest.skip("No offline NVIDIA SM89+ Triton FP8 backend available in this environment.")
    for target in targets:
        src_dual = ASTSource(
            fn=zipsr_mxfp8_dual_shell_kernel,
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
                "COL_TRANSPOSED": False,
                "SWIZZLE_32_4_4": False,
            },
        )
        comp_dual = triton.compile(
            src_dual, target=target, options={"num_warps": 4, "num_stages": 1}
        )
        assert comp_dual is not None
        _assert_zero_spills(comp_dual, f"mxfp8_dual_col_not_transposed@{target}")

        src_dual_sw = ASTSource(
            fn=zipsr_mxfp8_dual_shell_kernel,
            signature=src_dual.signature,
            constexprs={**src_dual.constants, "COL_TRANSPOSED": False, "SWIZZLE_32_4_4": True},
        )
        comp_dual_sw = triton.compile(
            src_dual_sw, target=target, options={"num_warps": 4, "num_stages": 1}
        )
        assert comp_dual_sw is not None
        _assert_zero_spills(comp_dual_sw, f"mxfp8_dual_col_not_transposed_swizzle@{target}")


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
                "fp8_row_data_ptr": "*u8",
                "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32",
                "n_cols": "i64",
                "tgt_ptr": "*bf16",
                "tgt_kahan_ptr": "*i8",
                "tau": "fp32",
                "tau_ptr": "*fp32",
                "monitor_row_ptr": "*fp32",
                "monitor_cnt_ptr": "*fp32",
                "delta_idx_ptr": "*i32",
                "delta_val_ptr": "*u16",
                "delta_cursor_ptr": "*i32",
                "delta_ovf_ptr": "*i32",
                "delta_max_entries": "i32",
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
                "CAPTURED_STEP": False,
                "CAPTURED_TENSORS": True,
                "EPILOGUE": EPILOGUE_TARGET_EMA,
                "FP8_SUBMODE": 0,
                "SCALE_IS_INV": False,
                "HAS_AMAX_OUT": False,
                "M_CODEBOOK": 0,
                "DELTA_MODE": 0,
                "SWIZZLE_32_4_4": False,
            },
        )
        comp = triton.compile(src_tgt, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp is not None
        _assert_zero_spills(
            comp, f"target_ema_v3(m_sr={m_stochastic},t_mode={target_mode})@{target}"
        )


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
@pytest.mark.parametrize(
    ("shell_name", "epilogue"),
    [
        ("single", EPILOGUE_NONE),
        ("single", EPILOGUE_TARGET_EMA),
        ("single", EPILOGUE_MONITOR),
        ("single", EPILOGUE_DIRTY_XOR_DELTA),
        ("multitensor", EPILOGUE_NONE),
        ("multitensor", EPILOGUE_MONITOR),
        ("multitensor", EPILOGUE_DIRTY_XOR_DELTA),
        ("moe3d", EPILOGUE_NONE),
        ("moe3d", EPILOGUE_MONITOR),
    ],
)
def test_offline_compile_wave3_shells_x_epilogues_zero_spills(
    shell_name: str, epilogue: int
) -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"
        if shell_name == "single":
            src = ASTSource(
                fn=zipsr_single_shell_kernel,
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
                    "fp8_row_data_ptr": "*u8",
                    "fp8_row_scale_ptr": "*u8",
                    "amax_out_ptr": "*fp32",
                    "n_cols": "i64",
                    "tgt_ptr": "*bf16",
                    "tgt_kahan_ptr": "*i8",
                    "tau": "fp32",
                    "tau_ptr": "*fp32",
                    "monitor_row_ptr": "*fp32",
                    "monitor_cnt_ptr": "*fp32",
                    "delta_idx_ptr": "*i32",
                    "delta_val_ptr": "*u16",
                    "delta_cursor_ptr": "*i32",
                    "delta_ovf_ptr": "*i32",
                    "delta_max_entries": "i32",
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
                    "HAS_LR_PTR": True,
                    "HAS_LR_SCALE": True,
                    "CAPTURED_STEP": False,
                    "LUT_CACHE_MOD": cache_mod,
                    "EPILOGUE": epilogue,
                    "FP8_SUBMODE": 0,
                    "SCALE_IS_INV": False,
                    "HAS_AMAX_OUT": False,
                    "TARGET_MODE": 1,
                    "M_CODEBOOK": 0,
                    "DELTA_MODE": 0,
                    "SWIZZLE_32_4_4": False,
                },
            )
        elif shell_name == "multitensor":
            src = ASTSource(
                fn=zipsr_multitensor_shell_kernel,
                signature={
                    "p_ptrs_ptr": "*i64",
                    "g_ptrs_ptr": "*i64",
                    "mq_ptrs_ptr": "*i64",
                    "ms_ptrs_ptr": "*i64",
                    "vq_ptrs_ptr": "*i64",
                    "vs_ptrs_ptr": "*i64",
                    "kahan_ptrs_ptr": "*i64",
                    "cta_starts_ptr": "*i32",
                    "n_blks_ptr": "*i64",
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
                    "monitor_row_ptr": "*fp32",
                    "monitor_cnt_ptr": "*fp32",
                    "cap_scalars_ptr": "*fp32",
                    "delta_idx_slab_ptr": "*i32",
                    "delta_val_slab_ptr": "*u16",
                    "delta_cursors_ptr": "*i32",
                    "delta_ovfs_ptr": "*i32",
                    "delta_slab_offs_ptr": "*i64",
                    "delta_caps_ptr": "*i64",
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
                    "EPILOGUE": epilogue,
                    "M_CODEBOOK": 0,
                    "CAPTURED_SCALARS": False,
                    "UNIFORM_CTAS_PER_TENSOR": 0,
                    "DELTA_MODE": 0,
                },
            )
        else:
            src = ASTSource(
                fn=zipsr_moe3d_shell_kernel,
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
                    "monitor_cnt_ptr": "*fp32",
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
                    "EPILOGUE": epilogue,
                    "M_CODEBOOK": 0,
                },
            )
        comp = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp is not None
        _assert_zero_spills(comp, f"{shell_name}(EPILOGUE={epilogue},nw=4)@{target}")


def test_wave3_reserved_dirty_xor_delta_and_u0_nf4_dyn4_parity() -> None:
    from unittest.mock import patch

    import torch

    from zipsr_adamw.core.step_cpu import (
        init_moe3d_expert_state,
        step_moe3d_cpu_ref,
        step_quant_cpu_or_eager,
    )
    from zipsr_adamw.kernels.triton_moe3d import launch_zipsr_moe3d_step
    from zipsr_adamw.kernels.triton_v3 import launch_zipsr_single_step
    from zipsr_adamw.quant import (
        DYN4_LEVELS_TUPLE,
        NF4_LEVELS_TUPLE,
        dequantize_table_block128,
        make_codebook_tensor,
        pack_uint4,
    )

    assert EPILOGUE_DIRTY_XOR_DELTA == 4
    check_epilogue_supported(EPILOGUE_DIRTY_XOR_DELTA)
    with pytest.raises(NotImplementedError, match="DIRTY_XOR_DELTA"):
        launch_zipsr_single_step(
            torch.zeros(128, dtype=torch.bfloat16),
            torch.zeros(128, dtype=torch.bfloat16),
            torch.full((64,), 0x77, dtype=torch.uint8),
            torch.full((1,), 1e-12, dtype=torch.float32),
            torch.zeros(64, dtype=torch.uint8),
            torch.full((1,), 1e-12, dtype=torch.float32),
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=10.0,
            bc1=0.1,
            inv_sqrt_bc2=31.6,
            eps=1e-8,
            weight_decay=0.0,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            base_seed=0,
            epilogue=EPILOGUE_DIRTY_XOR_DELTA,
        )
    with pytest.raises(NotImplementedError, match="DIRTY_XOR_DELTA"):
        p_m = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
        launch_zipsr_moe3d_step(
            p_m,
            p_m.clone(),
            init_moe3d_expert_state(p_m),
            lr=1e-3,
            epilogue=EPILOGUE_DIRTY_XOR_DELTA,
        )

    # Exact u=0 deterministic parity across all 16 NF4 and Dyn4 codebook levels.
    nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, torch.device("cpu"))
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, torch.device("cpu"))
    codes = torch.arange(16, dtype=torch.uint8).repeat(8)  # 128 elements hitting every level 0..15
    m_q_init = pack_uint4(codes.unsqueeze(0)).squeeze(0)
    v_q_init = pack_uint4(codes.unsqueeze(0)).squeeze(0)
    m_sc_init = torch.tensor([0.5], dtype=torch.float32)
    v_sc_init = torch.tensor([0.25], dtype=torch.float32)

    p_cpu = torch.linspace(-1.0, 1.0, 128, dtype=torch.bfloat16)
    p_moe = p_cpu.clone().view(1, 1, 128)
    g_cpu = torch.linspace(-0.2, 0.3, 128, dtype=torch.bfloat16)
    g_moe = g_cpu.clone().view(1, 1, 128)
    st_cpu = {
        "m_q": m_q_init.clone(),
        "m_scale": m_sc_init.clone(),
        "v_q": v_q_init.clone(),
        "v_scale": v_sc_init.clone(),
        "step": 1,
    }
    st_moe = {
        "m_q": m_q_init.clone().view(1, 1, 64),
        "m_scale": m_sc_init.clone().view(1, 1),
        "v_q": v_q_init.clone().view(1, 1, 64),
        "v_scale": v_sc_init.clone().view(1, 1),
        "expert_steps": torch.tensor([1], dtype=torch.int64),
        "step": 1,
    }

    def _zero_philox(*args: object, **kwargs: object) -> tuple[torch.Tensor, ...]:
        z = torch.zeros(64, dtype=torch.int64)
        return z, z, z, z

    assert (
        dequantize_table_block128(m_q_init, m_sc_init, nf4_tbl, 128, block_size=128)[:16].tolist()
        == (nf4_tbl * 0.5).tolist()
    )
    assert (
        dequantize_table_block128(v_q_init, v_sc_init, dyn4_tbl, 128, block_size=128)[:16].tolist()
        == (dyn4_tbl * 0.25).tolist()
    )

    with patch("zipsr_adamw.core.step_cpu.philox4x32", side_effect=_zero_philox):
        step_quant_cpu_or_eager(
            p_cpu, g_cpu, st_cpu, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.01,
            base_seed=0, capturable=False, use_cautious=True, eff_mode=1,
            state_format="packed", block_size=128, philox_rounds=7, m_nf4_sr=True,
            eco_ef_gain=0.0, eco_ef_cap=0.15,
        )  # fmt: skip
        step_moe3d_cpu_ref(
            p_moe, g_moe, st_moe, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01,
            base_seed=0, weight_mode=1, use_cautious=True, m_stochastic=True,
            lazy_expert_step=False,
        )  # fmt: skip

    assert float((p_cpu.float() - p_moe.view(-1).float()).abs().max().item()) == 0.0
    assert torch.equal(st_cpu["m_q"], st_moe["m_q"].view(-1))
    assert torch.equal(st_cpu["v_q"], st_moe["v_q"].view(-1))
    assert torch.equal(st_cpu["m_scale"], st_moe["m_scale"].view(-1))
    assert torch.equal(st_cpu["v_scale"], st_moe["v_scale"].view(-1))


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_mt_epilogue4_wm2_capturable_zero_spills() -> None:
    import triton
    from triton.compiler import ASTSource

    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        is_hip = getattr(target, "backend", "") == "hip"
        cache_mod = "" if is_hip else ".ca"
        sig = {
            "p_ptrs_ptr": "*i64",
            "g_ptrs_ptr": "*i64",
            "mq_ptrs_ptr": "*i64",
            "ms_ptrs_ptr": "*i64",
            "vq_ptrs_ptr": "*i64",
            "vs_ptrs_ptr": "*i64",
            "kahan_ptrs_ptr": "*i64",
            "cta_starts_ptr": "*i32",
            "n_blks_ptr": "*i64",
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
            "monitor_row_ptr": "*fp32",
            "monitor_cnt_ptr": "*fp32",
            "cap_scalars_ptr": "*fp32",
            "delta_idx_slab_ptr": "*i32",
            "delta_val_slab_ptr": "*u16",
            "delta_cursors_ptr": "*i32",
            "delta_ovfs_ptr": "*i32",
            "delta_slab_offs_ptr": "*i64",
            "delta_caps_ptr": "*i64",
        }
        base_constexprs = {
            "LOG2_T": 4,
            "P_IS_BF16": True,
            "G_IS_BF16": True,
            "IS_FIRST_STEP": False,
            "WEIGHT_MODE": 2,
            "USE_CAUTIOUS": True,
            "M_STOCHASTIC": False,
            "USE_L1_LUT": True,
            "PHILOX_ROUNDS": 7,
            "LUT_CACHE_MOD": cache_mod,
            "EPILOGUE": EPILOGUE_DIRTY_XOR_DELTA,
            "M_CODEBOOK": 0,
            "CAPTURED_SCALARS": True,
            "UNIFORM_CTAS_PER_TENSOR": 0,
            "DELTA_MODE": 1,
        }
        if not is_hip:
            src = ASTSource(
                fn=zipsr_multitensor_shell_kernel,
                signature=sig,
                constexprs={**base_constexprs, "BLOCKS_PER_PROGRAM": 8},
            )
            comp = triton.compile(src, target=target, options={"num_warps": 1, "num_stages": 1})
            _assert_zero_spills(comp, f"mt_ep4_wm2_cap_dm1_bpp8@{target}")
            continue

        # HIP (gfx1101): strict 0 spills for bpp=1 kernel body.
        src_b1 = ASTSource(
            fn=zipsr_multitensor_shell_kernel,
            signature=sig,
            constexprs={**base_constexprs, "BLOCKS_PER_PROGRAM": 1},
        )
        comp_b1 = triton.compile(src_b1, target=target, options={"num_warps": 1, "num_stages": 1})
        _assert_zero_spills(comp_b1, f"mt_ep4_wm2_cap_dm1_bpp1@{target}")

        # HIP (gfx1101) bpp=4 loop path: Triton 3.5.1 emits 0 spills, while Triton 3.9.0
        # RDNA3 loop-backedge allocator emits <= 8 SGPR lane-spills with 0 VGPR/scratch spills.
        # Live GPU 0-spill tuning for MT EPILOGUE=4 stays tracked under v0.3.0 (README/RELEASE_NOTES).
        src_b4 = ASTSource(
            fn=zipsr_multitensor_shell_kernel,
            signature=sig,
            constexprs={**base_constexprs, "BLOCKS_PER_PROGRAM": 4},
        )
        comp_b4 = triton.compile(src_b4, target=target, options={"num_warps": 1, "num_stages": 1})
        spills, issues = scan_kernel_spills(comp_b4)
        assert "amdgcn_scratch_op" not in issues, f"mt_ep4_bpp4@{target}: {issues}"
        assert not any(i.startswith("amdgcn_vgpr_spill_count") for i in issues), (
            f"mt_ep4_bpp4@{target}: {issues}"
        )
        assert not any(i.startswith("n_spills=") for i in issues), f"mt_ep4_bpp4@{target}: {issues}"
        assert spills <= 8, f"mt_ep4_bpp4@{target}: SGPR spill regressed: {issues}"


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_gfx942_wave64_zero_spills() -> None:
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if "amd" not in tb.backends:
        pytest.skip("AMD Triton backend not available in this environment.")
    target = GPUTarget("hip", "gfx942", 64)
    single_sig = {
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
        "fp8_row_data_ptr": "*u8",
        "fp8_row_scale_ptr": "*u8",
        "amax_out_ptr": "*fp32",
        "n_cols": "i64",
        "tgt_ptr": "*bf16",
        "tgt_kahan_ptr": "*i8",
        "tau": "fp32",
        "tau_ptr": "*fp32",
        "monitor_row_ptr": "*fp32",
        "monitor_cnt_ptr": "*fp32",
        "delta_idx_ptr": "*i32",
        "delta_val_ptr": "*u16",
        "delta_cursor_ptr": "*i32",
        "delta_ovf_ptr": "*i32",
        "delta_max_entries": "i32",
    }
    mt_sig = {
        "p_ptrs_ptr": "*i64",
        "g_ptrs_ptr": "*i64",
        "mq_ptrs_ptr": "*i64",
        "ms_ptrs_ptr": "*i64",
        "vq_ptrs_ptr": "*i64",
        "vs_ptrs_ptr": "*i64",
        "kahan_ptrs_ptr": "*i64",
        "cta_starts_ptr": "*i32",
        "n_blks_ptr": "*i64",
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
        "monitor_row_ptr": "*fp32",
        "monitor_cnt_ptr": "*fp32",
        "cap_scalars_ptr": "*fp32",
        "delta_idx_slab_ptr": "*i32",
        "delta_val_slab_ptr": "*u16",
        "delta_cursors_ptr": "*i32",
        "delta_ovfs_ptr": "*i32",
        "delta_slab_offs_ptr": "*i64",
        "delta_caps_ptr": "*i64",
    }
    for wm in (1, 2):
        src_s = ASTSource(
            fn=zipsr_single_shell_kernel,
            signature=single_sig,
            constexprs={
                "BLOCKS_PER_PROGRAM": 4,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": wm,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "CAPTURED_TENSORS": True,
                "HAS_LR_PTR": True,
                "HAS_LR_SCALE": True,
                "CAPTURED_STEP": False,
                "LUT_CACHE_MOD": "",
                "EPILOGUE": EPILOGUE_NONE,
                "FP8_SUBMODE": 0,
                "SCALE_IS_INV": False,
                "HAS_AMAX_OUT": False,
                "TARGET_MODE": 1,
                "M_CODEBOOK": 0,
                "DELTA_MODE": 0,
                "SWIZZLE_32_4_4": False,
            },
        )
        comp_s = triton.compile(src_s, target=target, options={"num_warps": 2, "num_stages": 1})
        assert ".wavefront_size: 64" in comp_s.asm["amdgcn"]
        _assert_zero_spills(comp_s, f"single_wm{wm}_cap_bpp4_nw2@gfx942")

        src_m = ASTSource(
            fn=zipsr_multitensor_shell_kernel,
            signature=mt_sig,
            constexprs={
                "BLOCKS_PER_PROGRAM": 4,
                "LOG2_T": 4,
                "P_IS_BF16": True,
                "G_IS_BF16": True,
                "IS_FIRST_STEP": False,
                "WEIGHT_MODE": wm,
                "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False,
                "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": "",
                "EPILOGUE": EPILOGUE_NONE,
                "M_CODEBOOK": 0,
                "CAPTURED_SCALARS": True,
                "UNIFORM_CTAS_PER_TENSOR": 0,
                "DELTA_MODE": 0,
            },
        )
        comp_m = triton.compile(src_m, target=target, options={"num_warps": 2, "num_stages": 1})
        assert ".wavefront_size: 64" in comp_m.asm["amdgcn"]
        _assert_zero_spills(comp_m, f"mt_wm{wm}_cap_bpp4_nw2@gfx942")
