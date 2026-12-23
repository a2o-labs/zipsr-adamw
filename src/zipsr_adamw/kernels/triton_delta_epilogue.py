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
"""Single-pass zero-`W_old` dirty/XOR delta epilogue launcher (`EPILOGUE_DIRTY_XOR_DELTA = 4`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from .._dtensor import is_dtensor, unwrap_local
from ..core.kernels.shells import check_epilogue_supported, zipsr_single_shell_kernel
from ..core.kernels.step_device import EPILOGUE_DIRTY_XOR_DELTA
from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from ..seed import to_signed_i64
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    build_zipsr_v3_l1_tables,
    m_codebook_id,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)

DELTA_MODE_OVERWRITE_U16: int = 0
DELTA_MODE_XOR_U16: int = 1
_I32_MAX: int = (1 << 31) - 1
_VALID_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})


@dataclass
class DeltaBuffers:
    """Preallocated static buffers for CUDAGraph-safe bounded sparse delta emission."""

    idx_i32: torch.Tensor
    val_u16: torch.Tensor
    cursor_i32: torch.Tensor
    overflow_i32: torch.Tensor
    max_entries: int

    def reset(self) -> None:
        self.cursor_i32.zero_()
        self.overflow_i32.zero_()

    def read_count_and_overflow(self) -> tuple[int, bool]:
        return int(self.cursor_i32.item()), int(self.overflow_i32.item()) != 0


def allocate_delta_buffers(max_entries: int, device: torch.device | str) -> DeltaBuffers:
    cap = int(max_entries)
    if cap < 0 or cap > _I32_MAX:
        raise ValueError(f"max_entries must be in [0, {_I32_MAX}], got {max_entries}")
    dev = torch.device(device)
    return DeltaBuffers(torch.empty(cap, dtype=torch.int32, device=dev), torch.empty(cap, dtype=torch.uint16, device=dev), torch.zeros((), dtype=torch.int32, device=dev), torch.zeros((), dtype=torch.int32, device=dev), cap)  # fmt: skip


def _check_tensor_spec(t: torch.Tensor, *, name: str, dev: torch.device, dt: torch.dtype, numel: int | None = None) -> None:  # fmt: skip
    if t.device != dev or t.dtype != dt or not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous {dt} on {dev}, got {t.dtype} on {t.device}.")
    if numel is not None and t.numel() != numel:
        raise ValueError(f"{name} numel mismatch: got {t.numel()}, expected {numel}.")


def _unwrap_check(t: torch.Tensor, name: str, allow_sharded: bool) -> torch.Tensor:
    if is_dtensor(t) and not allow_sharded:
        pls = tuple(getattr(t, "placements", ()))
        if any(getattr(pl, "is_shard", lambda: False)() for pl in pls):
            raise ValueError(f"Sharded DTensor {name!r} rejected; pass allow_sharded_dtensor=True.")
    return unwrap_local(t)


def _cpu_delta_emit(w_old: torch.Tensor, w_new: torch.Tensor, bufs: DeltaBuffers, *, delta_mode: int) -> None:  # fmt: skip
    old_i16, new_i16 = w_old.view(-1).view(torch.int16), w_new.view(-1).view(torch.int16)
    dirty_idx = torch.nonzero(old_i16 != new_i16, as_tuple=False).flatten().to(torch.int32)
    n_new = int(dirty_idx.numel())
    if n_new == 0:
        return
    base = int(bufs.cursor_i32.item())
    bufs.cursor_i32.fill_(base + n_new)
    if base >= 0 and (base + n_new) <= int(bufs.max_entries):
        d_l = dirty_idx.long()
        nv = new_i16.index_select(0, d_l)
        emit = (old_i16.index_select(0, d_l) ^ nv) if delta_mode == DELTA_MODE_XOR_U16 else nv
        bufs.idx_i32[base : base + n_new].copy_(dirty_idx)
        bufs.val_u16[base : base + n_new].copy_(emit.view(torch.uint16))
    else:
        bufs.overflow_i32.fill_(1)


def launch_zipsr_delta_epilogue_step(
    p: torch.Tensor, g: torch.Tensor, state: dict[str, Any], delta_buffers: DeltaBuffers, *,
    lr: float | torch.Tensor, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    weight_decay: float = 0.0, eco_ef_gain: float = 0.0, eco_ef_cap: float = 0.15,
    base_seed: int = 0, step_t: torch.Tensor | None = None, step_counter: int | None = None,
    is_first_step: bool | None = None, weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True, m_nf4_sr: bool = False, m_codebook: str = "nf4",
    use_l1_lut: bool = True, philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16, blocks_per_program: int | None = None,
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, lr_scale: torch.Tensor | None = None,
    use_triton: bool = True, capturable: bool = False, reset_buffers: bool = True,
    allow_sharded_dtensor: bool = False,
) -> str:  # fmt: skip
    """Execute one BF16 ZipSR step emitting sparse dirty/XOR entries without snapshotting `W_old`."""
    check_epilogue_supported(EPILOGUE_DIRTY_XOR_DELTA)
    if int(weight_mode) == WEIGHT_MODE_FP32_MASTER:
        raise NotImplementedError("EPILOGUE_DIRTY_XOR_DELTA (4) supports BF16 weight modes (1/2/3) only.")  # fmt: skip
    if int(delta_mode) not in _VALID_DELTA_MODES:
        raise ValueError(f"Unsupported delta_mode={delta_mode}; expected {sorted(_VALID_DELTA_MODES)}.")  # fmt: skip
    if str(m_codebook) != "nf4":
        raise NotImplementedError("EPILOGUE_DIRTY_XOR_DELTA (4) supports m_codebook='nf4' only.")
    p_plain = _unwrap_check(p, "p", allow_sharded_dtensor)
    g_plain = _unwrap_check(g, "g", allow_sharded_dtensor)
    if p_plain.dtype != torch.bfloat16:
        raise TypeError(f"EPILOGUE_DIRTY_XOR_DELTA (4) requires bfloat16 param, got {p_plain.dtype}.")  # fmt: skip
    n_el = p_plain.numel()
    if n_el == 0 or n_el > _I32_MAX or (n_el % ADAMW4BIT_BLOCK_SIZE) != 0 or g_plain.numel() != n_el:  # fmt: skip
        raise ValueError(f"Invalid numel={n_el} or grad numel={g_plain.numel()} (max={_I32_MAX}).")
    dev = p_plain.device
    m_q = _unwrap_check(state["m_q"], "state.m_q", allow_sharded_dtensor)
    m_sc = _unwrap_check(state["m_scale"], "state.m_scale", allow_sharded_dtensor)
    v_q = _unwrap_check(state["v_q"], "state.v_q", allow_sharded_dtensor)
    v_sc = _unwrap_check(state["v_scale"], "state.v_scale", allow_sharded_dtensor)
    n_blk = n_el // ADAMW4BIT_BLOCK_SIZE
    _check_tensor_spec(m_q, name="m_q", dev=dev, dt=torch.uint8, numel=n_el // 2)
    _check_tensor_spec(v_q, name="v_q", dev=dev, dt=torch.uint8, numel=n_el // 2)
    _check_tensor_spec(m_sc, name="m_scale", dev=dev, dt=torch.float32, numel=n_blk)
    _check_tensor_spec(v_sc, name="v_scale", dev=dev, dt=torch.float32, numel=n_blk)
    cap = int(delta_buffers.max_entries)
    if cap < 0 or cap > _I32_MAX:
        raise ValueError(f"delta_buffers.max_entries={cap} outside [0, {_I32_MAX}].")
    for tn, tt, dt, ne in (("idx_i32", delta_buffers.idx_i32, torch.int32, cap), ("val_u16", delta_buffers.val_u16, torch.uint16, cap), ("cursor_i32", delta_buffers.cursor_i32, torch.int32, 1), ("overflow_i32", delta_buffers.overflow_i32, torch.int32, 1)):  # fmt: skip
        _check_tensor_spec(tt, name=tn, dev=dev, dt=dt, numel=ne)
    if reset_buffers:
        delta_buffers.reset()
    can_triton = (
        use_triton and TRITON_ZIPSR_AVAILABLE and dev.type in ("cuda", "xpu")
        and p_plain.is_contiguous() and g_plain.is_contiguous()
        and validate_triton_kernel_dtypes(p_plain, g_plain, strict=False)
    )  # fmt: skip
    if capturable and not can_triton:
        raise RuntimeError("capturable=True requires Triton GPU delta epilogue path.")
    if not can_triton:
        st_cpu = {**state, "m_q": m_q, "m_scale": m_sc, "v_q": v_q, "v_scale": v_sc}
        st_cpu["step"] = step_t if step_t is not None else ((int(step_counter) - 1) if step_counter is not None else (0 if is_first_step is True else st_cpu.get("step", 0)))  # fmt: skip
        w_old = p_plain.detach().clone()
        step_quant_cpu_or_eager(p_plain, g_plain, st_cpu, lr=lr, b1=beta1, b2=beta2, eps=eps, wd=weight_decay, base_seed=base_seed, capturable=capturable, use_cautious=use_cautious, eff_mode=weight_mode, state_format="packed", block_size=ADAMW4BIT_BLOCK_SIZE, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr, eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale, m_codebook=m_codebook)  # fmt: skip
        state["step"] = st_cpu.get("step", state.get("step", 0))
        _cpu_delta_emit(w_old, p_plain.detach(), delta_buffers, delta_mode=int(delta_mode))
        return "cpu_ref"
    use_cap = bool(capturable or step_t is not None or isinstance(lr, torch.Tensor) or isinstance(state.get("step"), torch.Tensor))  # fmt: skip
    if use_cap:
        st_step = state.get("step") if step_t is None else step_t
        if not isinstance(st_step, torch.Tensor) or st_step.dtype != torch.float32 or st_step.device != dev or st_step.ndim != 0:  # fmt: skip
            raise ValueError("Capturable delta launch requires 0-D float32 step_t on param device.")
        lr_t = lr.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(lr, torch.Tensor) else torch.full((), float(lr), dtype=torch.float32, device=dev)  # fmt: skip
        ok_lr = torch.isfinite(lr_t) & (lr_t >= 0.0)
        if lr_scale is not None:
            lrs_d = _unwrap_check(lr_scale, "lr_scale", allow_sharded_dtensor).to(device=dev, dtype=torch.float32).reshape(())  # fmt: skip
            ok_lr = ok_lr & torch.isfinite(lrs_d) & (lrs_d > 0.0) & torch.isfinite(lr_t * lrs_d)
        else:
            lrs_d = m_sc
        st_step.add_(ok_lr.to(torch.float32))
        step_dev, lr_sc_t = st_step, lrs_d
        inv_bc1, bc1, inv_sbc2, eff_step_int, eff_first, lr_f = 1.0, 1.0, 1.0, 0, False, 0.0
    else:
        lr_f = float(lr)
        if not (math.isfinite(lr_f) and lr_f >= 0.0):
            return "triton"
        lr_sc_t = _unwrap_check(lr_scale, "lr_scale", allow_sharded_dtensor).to(device=dev, dtype=torch.float32).reshape(()) if lr_scale is not None else m_sc  # fmt: skip
        prev = int(state.get("step", 0)) if step_counter is None else (int(step_counter) - 1)
        eff_step_int = prev + 1 if step_counter is None else int(step_counter)
        eff_first = (prev == 0) if is_first_step is None else bool(is_first_step)
        bc1, bc2 = max(1.0 - float(beta1) ** eff_step_int, 1e-30), max(1.0 - float(beta2) ** eff_step_int, 1e-30)  # fmt: skip
        inv_bc1, inv_sbc2, lr_t, step_dev = 1.0 / bc1, 1.0 / (bc2**0.5), p_plain, m_sc
        state["step"] = eff_step_int
    k_buf = state.get("kahan_i8")
    if k_buf is None and int(weight_mode) == WEIGHT_MODE_BF16_INT8_KAHAN:
        k_buf = torch.zeros(n_el, dtype=torch.int8, device=dev)
        state["kahan_i8"] = k_buf
    k_plain = _unwrap_check(k_buf, "kahan_i8", allow_sharded_dtensor) if k_buf is not None else torch.empty(0, dtype=torch.int8, device=dev)  # fmt: skip
    if k_buf is not None:
        _check_tensor_spec(k_plain, name="kahan_i8", dev=dev, dt=torch.int8, numel=n_el)
    prof = resolve_backend_profile(dev)
    bpp = prof.blocks_per_program if blocks_per_program is None else int(blocks_per_program)
    eff_lut = bool(use_l1_lut and prof.use_l1_lut)
    packed_tbl, sqrt_pair_u64 = build_zipsr_v3_l1_tables(dev, m_codebook=m_codebook)
    lkw = triton_launch_kwargs(dev, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu, kernel_fn=zipsr_single_shell_kernel)  # fmt: skip
    zipsr_single_shell_kernel[(triton.cdiv(n_blk, bpp),)](
        p_plain, g_plain, m_q, m_sc, v_q, v_sc, k_plain, packed_tbl, sqrt_pair_u64, n_el, lr_f, lr_t, step_dev, lr_sc_t, eff_step_int, float(beta1), float(beta2), float(inv_bc1), float(bc1), float(inv_sbc2), float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap), to_signed_i64(int(base_seed)),
        fp8_row_data_ptr=p_plain, fp8_row_scale_ptr=m_sc, amax_out_ptr=m_sc, n_cols=1, tgt_ptr=p_plain, tgt_kahan_ptr=k_plain, tau=0.0, tau_ptr=m_sc, monitor_row_ptr=m_sc, monitor_cnt_ptr=m_sc,
        BLOCKS_PER_PROGRAM=bpp, IS_FIRST_STEP=eff_first, WEIGHT_MODE=int(weight_mode), USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr), USE_L1_LUT=eff_lut, PHILOX_ROUNDS=int(philox_rounds),
        CAPTURED_TENSORS=use_cap, HAS_LR_PTR=use_cap, HAS_LR_SCALE=(lr_scale is not None), LUT_CACHE_MOD=(prof.lut_cache_mod or ".ca"), EPILOGUE=EPILOGUE_DIRTY_XOR_DELTA, M_CODEBOOK=m_codebook_id(m_codebook),
        delta_idx_ptr=delta_buffers.idx_i32, delta_val_ptr=delta_buffers.val_u16, delta_cursor_ptr=delta_buffers.cursor_i32, delta_ovf_ptr=delta_buffers.overflow_i32, delta_max_entries=cap, DELTA_MODE=int(delta_mode), **lkw,
    )  # fmt: skip
    return "triton"


__all__ = ["DELTA_MODE_OVERWRITE_U16", "DELTA_MODE_XOR_U16", "DeltaBuffers", "allocate_delta_buffers", "launch_zipsr_delta_epilogue_step"]  # fmt: skip
