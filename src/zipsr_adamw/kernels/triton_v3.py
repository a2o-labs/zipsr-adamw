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
"""Thin launcher & compatibility shim over the unified single Triton device core (`R1`).

All GPU step math lives strictly in `zipsr_adamw.core.kernels.step_device` and the
addressing shells live in `zipsr_adamw.core.kernels.shells`.
"""

from __future__ import annotations

from typing import Any

import torch

from .._dtensor import unwrap_local as _unwrap_plain_tensor
from ..core.kernels.shells import (
    _TRITON_OP_MODE,
    _step_single_captured_impl,
    _step_single_impl,
    _zipsr_mt_cap_prep_kernel,
    check_epilogue_supported,
)
from ..core.kernels.shells import (
    zipsr_multitensor_shell_kernel as zipsr_adamw_4bit_multitensor_v3_kernel,
)
from ..core.kernels.shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_single_v3_kernel,
)
from ..core.kernels.step_device import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_MONITOR,
    EPILOGUE_NONE,
)
from ..core.kernels.step_device import (
    _zipsr_adamw_block_step_device as _zipsr_v3_tile_update,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE
from ..seed import to_signed_i64
from . import backend as _backend
from .backend import (
    _ALLOWED_GRAD_DTYPES,
    _ALLOWED_PARAM_DTYPES,
    _BACKEND_PROFILE_CACHE,
    _L1_TABLE_CACHE,
    _WARNED_MAXNREG_DEVICES,
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    BackendProfile,
    _detect_hip_family,
    _is_compiling,
    _triton_jit,
    build_zipsr_v3_l1_tables,
    prepare_triton_launch_env,
    resolve_backend_profile,
    tl,
    tl_random,
    triton,
    validate_triton_kernel_dtypes,
)  # fmt: skip
from .philox_sr import (
    _bf16_half_ulp_f32,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
)  # fmt: skip
from .quant_device import (
    _dequant_dyn4_reg,
    _dequant_inv_dsqrt_dyn4_reg,
    _dequant_nf4_reg,
    _dequant_sqrt_dyn4_reg,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
)  # fmt: skip

__all__ = [
    "BackendProfile", "DEFAULT_BLOCKS_PER_PROGRAM", "TRITON_ZIPSR_AVAILABLE",
    "WEIGHT_MODE_BF16_INT8_KAHAN", "WEIGHT_MODE_BF16_RTN_ECO050", "WEIGHT_MODE_BF16_SR_NOECO",
    "WEIGHT_MODE_FP32_MASTER", "_ALLOWED_GRAD_DTYPES", "_ALLOWED_PARAM_DTYPES",
    "_BACKEND_PROFILE_CACHE", "_L1_TABLE_CACHE", "_WARNED_MAXNREG_DEVICES",
    "_bf16_half_ulp_f32", "_dequant_dyn4_reg", "_dequant_inv_dsqrt_dyn4_reg",
    "_dequant_nf4_reg", "_dequant_sqrt_dyn4_reg", "_detect_hip_family",
    "_fp32_to_bf16_sr_u16_triton", "_is_compiling", "_pack_kahan_i8_rtn_triton",
    "_philox4x32_scalar_hi", "_quant_nf4_rtn_reg_mul", "_quant_nf4_sr_l1_mul",
    "_quant_nf4_sr_reg_mul", "_quant_zipsr_dyn4_l1_nodiv", "_quant_zipsr_dyn4_reg_nodiv",
    "_supports_hip_launch_kwarg", "_supports_maxnreg", "_triton_jit", "_unwrap_plain_tensor",
    "_zipsr_v3_tile_update", "build_zipsr_v3_l1_tables", "launch_zipsr_multitensor_step",
    "launch_zipsr_single_step", "resolve_backend_profile", "tl", "tl_random", "triton",
    "triton_launch_kwargs", "validate_triton_kernel_dtypes",
    "zipsr_adamw_4bit_multitensor_v3_kernel", "zipsr_adamw_4bit_single_v3_kernel",
]  # fmt: skip


def _supports_hip_launch_kwarg(kernel_fn: Any, name: str) -> bool:
    return _backend._supports_hip_launch_kwarg(kernel_fn, name, available=TRITON_ZIPSR_AVAILABLE)


def _supports_maxnreg(kernel_fn: Any) -> bool:
    return _backend._supports_maxnreg(kernel_fn, available=TRITON_ZIPSR_AVAILABLE)


def triton_launch_kwargs(
    device: torch.device | str,
    *,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    kernel_fn: Any = None,
) -> dict[str, Any]:
    return _backend.triton_launch_kwargs(
        device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=kernel_fn,
        available=TRITON_ZIPSR_AVAILABLE,
    )


def launch_zipsr_single_step(
    p: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    kahan: torch.Tensor | None,
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int,
    step_t: torch.Tensor | None = None,
    step_counter: int = 0,
    blocks_per_program: int | None = None,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    lr_scale: torch.Tensor | None = None,
    epilogue: int = EPILOGUE_NONE,
    monitor_row: torch.Tensor | None = None,
    monitor_cnt: torch.Tensor | None = None,
    m_codebook: str = "nf4",
) -> None:
    """Launch the single-tensor Triton shell with strict validation and backend guards."""
    check_epilogue_supported(epilogue)
    if int(epilogue) == EPILOGUE_MONITOR and _is_compiling():
        epilogue = EPILOGUE_NONE
    if int(epilogue) == EPILOGUE_DIRTY_XOR_DELTA:
        raise NotImplementedError(
            "Use runtime.kernels.triton_delta_epilogue.launch_zipsr_delta_epilogue_step for EPILOGUE_DIRTY_XOR_DELTA (4)."
        )
    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    p_plain = _unwrap_plain_tensor(p)
    g_plain = _unwrap_plain_tensor(g)
    m_q_plain = _unwrap_plain_tensor(m_q)
    m_sc_plain = _unwrap_plain_tensor(m_scale)
    v_q_plain = _unwrap_plain_tensor(v_q)
    v_sc_plain = _unwrap_plain_tensor(v_scale)
    validate_triton_kernel_dtypes(p_plain, g_plain, strict=True)

    n_el = p_plain.numel()
    if n_el == 0 or (n_el % ADAMW4BIT_BLOCK_SIZE) != 0:
        raise ValueError(
            f"launch_zipsr_single_step requires non-empty numel divisible by {ADAMW4BIT_BLOCK_SIZE}, got {n_el}."
        )
    exp_q, exp_sc = n_el // 2, n_el // ADAMW4BIT_BLOCK_SIZE
    if g_plain.numel() != n_el:
        raise ValueError(f"Gradient numel mismatch: expected {n_el}, got {g_plain.numel()}.")
    if m_q_plain.numel() != exp_q or v_q_plain.numel() != exp_q:
        raise ValueError(
            f"Quantized code buffer numel mismatch: expected {exp_q}, got m_q={m_q_plain.numel()}, v_q={v_q_plain.numel()}."
        )
    if m_sc_plain.numel() != exp_sc or v_sc_plain.numel() != exp_sc:
        raise ValueError(
            f"Scale buffer numel mismatch: expected {exp_sc}, got m_scale={m_sc_plain.numel()}, v_scale={v_sc_plain.numel()}."
        )
    k_plain = (
        torch.empty(0, dtype=torch.int8, device=p_plain.device)
        if kahan is None
        else _unwrap_plain_tensor(kahan)
    )
    if kahan is not None and k_plain.numel() != n_el:
        raise ValueError(f"Kahan buffer numel mismatch: expected {n_el}, got {k_plain.numel()}.")

    has_lr_scale = lr_scale is not None
    lr_scale_t = (
        lr_scale.to(device=p_plain.device, dtype=torch.float32).reshape(())
        if lr_scale is not None
        else torch.empty(0, dtype=torch.float32, device=p_plain.device)
    )
    _prof, eff_bpp, eff_lut, eff_cache_mod, packed_tbl, sqrt_pair_u64, lkwargs, m_cb_id = (
        prepare_triton_launch_env(
            p_plain.device, kernel_fn=zipsr_adamw_4bit_single_v3_kernel,
            blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut,
            m_codebook=m_codebook, num_warps=num_warps, num_stages=num_stages,
            maxnreg=maxnreg, waves_per_eu=waves_per_eu, available=TRITON_ZIPSR_AVAILABLE,
            launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
            profile_fn=resolve_backend_profile,
        )
    )  # fmt: skip
    eff_maxnreg = int(lkwargs["maxnreg"]) if "maxnreg" in lkwargs else -1
    eff_wpe = int(lkwargs["waves_per_eu"]) if "waves_per_eu" in lkwargs else -1
    is_captured = any(isinstance(x, torch.Tensor) for x in (lr, step_t, inv_bc1, bc1, inv_sqrt_bc2))
    if int(epilogue) == EPILOGUE_MONITOR:
        if monitor_row is None or monitor_cnt is None:
            raise ValueError("EPILOGUE_MONITOR requires non-None monitor_row and monitor_cnt buffers.")  # fmt: skip
        if is_captured:
            raise ValueError("EPILOGUE_MONITOR is not supported with capturable/Tensor-lr launch.")
        m_row, m_cnt = _unwrap_plain_tensor(monitor_row), _unwrap_plain_tensor(monitor_cnt)
        if any(t.dtype is not torch.float32 or t.device != p_plain.device or not t.is_contiguous() or t.numel() < 9 for t in (m_row, m_cnt)):  # fmt: skip
            raise ValueError("EPILOGUE_MONITOR requires contiguous float32 monitor_row/monitor_cnt with numel >= 9 on param device.")  # fmt: skip
        monitor_row, monitor_cnt = m_row, m_cnt
    if is_captured:
        if step_t is None:
            raise ValueError(
                "Capturable Triton launch with Tensor lr/bias-correction requires 0-D Tensor step_t "
                "(avoids float(0-D Tensor) host synchronization)."
            )
        lr_t = (
            lr.to(device=p_plain.device, dtype=torch.float32).reshape(())
            if isinstance(lr, torch.Tensor)
            else torch.full((), float(lr), dtype=torch.float32, device=p_plain.device)
        )
        step_dev = step_t.to(device=p_plain.device, dtype=torch.float32).reshape(())
        cap_fn = (
            torch.ops.zipsr_adamw.step_single_captured
            if _TRITON_OP_MODE in ("triton_op", "custom_op")
            else _step_single_captured_impl
        )
        cap_fn(
            p_plain, g_plain, m_q_plain, m_sc_plain, v_q_plain, v_sc_plain, k_plain,
            lr_scale_t, packed_tbl, sqrt_pair_u64, lr_t, step_dev,
            float(beta1), float(beta2), float(eps), float(weight_decay),
            float(eco_ef_gain), float(eco_ef_cap), to_signed_i64(int(base_seed)),
            eff_bpp, int(weight_mode), bool(use_cautious), bool(m_stochastic),
            bool(eff_lut), int(philox_rounds), has_lr_scale,
            int(lkwargs["num_warps"]), int(lkwargs["num_stages"]),
            eff_maxnreg, eff_cache_mod, eff_wpe, m_cb_id,
        )  # fmt: skip
        return

    if int(epilogue) == EPILOGUE_MONITOR:
        grid = (triton.cdiv(n_el // ADAMW4BIT_BLOCK_SIZE, eff_bpp),)
        zipsr_adamw_4bit_single_v3_kernel[grid](
            p_plain, g_plain, m_q_plain, m_sc_plain, v_q_plain, v_sc_plain, k_plain, packed_tbl,
            sqrt_pair_u64, n_el, float(lr), p_plain, p_plain, lr_scale_t, int(step_counter),
            float(beta1), float(beta2), float(inv_bc1), float(bc1), float(inv_sqrt_bc2),
            float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap),
            to_signed_i64(int(base_seed)), monitor_row_ptr=monitor_row, monitor_cnt_ptr=monitor_cnt,
            BLOCKS_PER_PROGRAM=eff_bpp, IS_FIRST_STEP=bool(is_first_step),
            WEIGHT_MODE=int(weight_mode), USE_CAUTIOUS=bool(use_cautious),
            M_STOCHASTIC=bool(m_stochastic), USE_L1_LUT=bool(eff_lut),
            PHILOX_ROUNDS=int(philox_rounds), CAPTURED_TENSORS=False, HAS_LR_SCALE=has_lr_scale,
            LUT_CACHE_MOD=eff_cache_mod, EPILOGUE=EPILOGUE_MONITOR, M_CODEBOOK=m_cb_id, **lkwargs,
        )  # fmt: skip
        return
    run_fn = (
        torch.ops.zipsr_adamw.step_single
        if _TRITON_OP_MODE in ("triton_op", "custom_op")
        else _step_single_impl
    )
    run_fn(
        p_plain, g_plain, m_q_plain, m_sc_plain, v_q_plain, v_sc_plain, k_plain,
        lr_scale_t, packed_tbl, sqrt_pair_u64, float(lr), int(step_counter),
        float(beta1), float(beta2), float(inv_bc1), float(bc1), float(inv_sqrt_bc2),
        float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap),
        to_signed_i64(int(base_seed)), eff_bpp, bool(is_first_step),
        int(weight_mode), bool(use_cautious), bool(m_stochastic), bool(eff_lut),
        int(philox_rounds), has_lr_scale,
        int(lkwargs["num_warps"]), int(lkwargs["num_stages"]),
        eff_maxnreg, eff_cache_mod, eff_wpe, m_cb_id,
    )  # fmt: skip


def launch_zipsr_multitensor_step(
    bucket: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float,
    beta2: float,
    inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    eps: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    step_counter: int = 0,
    blocks_per_program: int | None = None,
    is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    philox_rounds: int = 7,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    epilogue: int = EPILOGUE_NONE,
    monitor_row: torch.Tensor | None = None,
    monitor_cnt: torch.Tensor | None = None,
    m_codebook: str = "nf4",
    capturable: bool = False,
) -> None:
    """Launch batched multi-tensor shell in eager mode, or single-tensor `triton_op` if compiling."""
    check_epilogue_supported(epilogue)
    if int(epilogue) == EPILOGUE_MONITOR and _is_compiling():
        epilogue = EPILOGUE_NONE
    if int(epilogue) == EPILOGUE_DIRTY_XOR_DELTA:
        raise NotImplementedError(
            "Use runtime.kernels.triton_delta_epilogue.launch_zipsr_multitensor_delta_epilogue_step for EPILOGUE_DIRTY_XOR_DELTA (4)."
        )
    if _is_compiling():
        for entry in bucket["entries"]:
            launch_zipsr_single_step(
                entry["p"], entry["g"], entry["m_q"], entry["m_scale"],
                entry["v_q"], entry["v_scale"], entry.get("kahan"),
                lr=lr, beta1=beta1, beta2=beta2, inv_bc1=inv_bc1, bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2, eps=eps, weight_decay=entry["wd"],
                eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, base_seed=entry["seed"],
                step_counter=step_counter, blocks_per_program=blocks_per_program,
                is_first_step=is_first_step, weight_mode=weight_mode,
                use_cautious=use_cautious, m_stochastic=m_stochastic,
                use_l1_lut=use_l1_lut, philox_rounds=philox_rounds,
                num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg,
                waves_per_eu=waves_per_eu, epilogue=EPILOGUE_NONE, m_codebook=m_codebook,
            )  # fmt: skip
        return

    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    is_cap = bool(capturable)
    if not is_cap and any(isinstance(x, torch.Tensor) for x in (lr, inv_bc1, bc1, inv_sqrt_bc2)):
        raise ValueError("launch_zipsr_multitensor_step requires scalar float hparams unless capturable=True.")  # fmt: skip
    device = bucket["device"]
    _prof, eff_bpp, eff_lut, eff_cache_mod, packed_tbl, sqrt_pair_u64, lkwargs, m_cb_id = (
        prepare_triton_launch_env(
            device, kernel_fn=zipsr_adamw_4bit_multitensor_v3_kernel,
            blocks_per_program=blocks_per_program, use_mt_bpp=True, use_l1_lut=use_l1_lut,
            m_codebook=m_codebook, num_warps=num_warps, num_stages=num_stages,
            maxnreg=maxnreg, waves_per_eu=waves_per_eu, available=TRITON_ZIPSR_AVAILABLE,
            launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
            profile_fn=resolve_backend_profile,
        )
    )  # fmt: skip
    if int(epilogue) == EPILOGUE_MONITOR and (monitor_row is None or monitor_cnt is None):
        raise ValueError("EPILOGUE_MONITOR requires non-None monitor_row and monitor_cnt buffers.")
    if "blocks_per_program" in bucket and eff_bpp != int(bucket["blocks_per_program"]):
        raise ValueError(
            f"Multi-tensor bucket built with blocks_per_program={bucket['blocks_per_program']}, got {eff_bpp}."
        )
    total_ctas, n_tensors = int(bucket["total_ctas"]), int(bucket["n_tensors"])
    log2_t = max(1, n_tensors.bit_length())
    cap_sc_ptr = bucket["cap_scalars"] if is_cap else packed_tbl
    if is_cap:
        if isinstance(lr, torch.Tensor):
            lr_is_t, lr_dev, lr_val = True, lr.to(device=device, dtype=torch.float32).reshape(()), 0.0  # fmt: skip
        else:
            lr_is_t, lr_dev, lr_val = False, cap_sc_ptr, float(lr)
        _zipsr_mt_cap_prep_kernel[(1,)](bucket["step_ptrs"], n_tensors, lr_dev, lr_val, float(beta1), float(beta2), cap_sc_ptr, LR_FROM_PTR=lr_is_t, BLOCK=128)  # fmt: skip
        lr_s, step_s, ib1_s, bc1_s, ib2_s, eff_first = 0.0, 0, 1.0, 1.0, 1.0, False
    else:
        lr_s, step_s, ib1_s, bc1_s, ib2_s, eff_first = float(lr), int(step_counter), float(inv_bc1), float(bc1), float(inv_sqrt_bc2), bool(is_first_step)  # fmt: skip
    zipsr_adamw_4bit_multitensor_v3_kernel[(total_ctas,)](
        bucket["p_ptrs"], bucket["g_ptrs"], bucket["mq_ptrs"], bucket["ms_ptrs"],
        bucket["vq_ptrs"], bucket["vs_ptrs"], bucket["kahan_ptrs"],
        bucket["cta_starts"], bucket["n_blks"], bucket["seeds"], bucket["wds"],
        packed_tbl, sqrt_pair_u64, n_tensors, lr_s, step_s,
        float(beta1), float(beta2), ib1_s, bc1_s, ib2_s,
        float(eps), float(eco_ef_gain), float(eco_ef_cap),
        monitor_row_ptr=monitor_row if monitor_row is not None else packed_tbl,
        monitor_cnt_ptr=monitor_cnt if monitor_cnt is not None else packed_tbl,
        cap_scalars_ptr=cap_sc_ptr, BLOCKS_PER_PROGRAM=eff_bpp, LOG2_T=log2_t,
        P_IS_BF16=bool(bucket["p_is_bf16"]), G_IS_BF16=bool(bucket["g_is_bf16"]),
        IS_FIRST_STEP=eff_first, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_stochastic),
        USE_L1_LUT=bool(eff_lut), PHILOX_ROUNDS=int(philox_rounds),
        LUT_CACHE_MOD=eff_cache_mod, EPILOGUE=int(epilogue), M_CODEBOOK=m_cb_id,
        CAPTURED_SCALARS=is_cap, UNIFORM_CTAS_PER_TENSOR=int(bucket.get("uniform_ctas_per_tensor", 0)),
        **lkwargs,
    )  # fmt: skip
