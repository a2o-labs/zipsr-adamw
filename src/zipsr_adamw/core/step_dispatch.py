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
"""Parameter-group resolution, state initialization, MoE3D launch, and MT bucket caching."""

from __future__ import annotations

import warnings
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any, cast

import torch
import torch.nn as nn

from .._dtensor import is_dtensor, unwrap_local, wrap_like_dtensor
from ..distributed.state_subclass import ZipSRState4Bit, wrap_local_state_for_dtensor
from ..grouping import split_zipsr_named_params, split_zipsr_param_groups
from ..kernels.backend import WEIGHT_MODE_BF16_INT8_KAHAN, resolve_backend_profile
from ..kernels.triton_moe3d import (
    detect_active_expert_mask,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
)
from ..monitor import active_monitor_step, record_optimizer_step_stats
from ..quant import GUARDED_ABSMAX_EPS
from ..seed import to_signed_i64


def resolve_init_param_groups(
    params: (
        nn.Module
        | Iterable[torch.Tensor]
        | Iterable[tuple[str, torch.Tensor]]
        | Iterable[dict[str, Any]]
    ),
    *,
    lr: float | torch.Tensor,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    emb_state_fp32: bool,
    warn_untagged_params: bool,
    emb_state_mode: str = "4bit",
) -> tuple[Any, bool]:
    """Normalize `nn.Module`, `(name, param)` pairs, or param groups; return `(groups, warned)`."""
    if isinstance(params, nn.Module):
        quant_groups, fp32_groups, _emb_ids, _norm_ids = split_zipsr_param_groups(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            promote_embeddings=True,
            promote_norms=True,
            promote_dtypes=False,
            emb_state_fp32=emb_state_fp32,
            emb_state_mode=emb_state_mode,
        )
        return quant_groups + fp32_groups, False

    params_list = list(params)
    is_named_pairs = bool(params_list) and all(
        isinstance(item, tuple)
        and len(item) == 2
        and isinstance(item[0], str)
        and isinstance(item[1], torch.Tensor)
        for item in params_list
    )
    if is_named_pairs:
        quant_groups, fp32_groups, _emb_ids, _norm_ids = split_zipsr_named_params(
            cast(list[tuple[str, torch.Tensor]], params_list),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            promote_embeddings=True,
            promote_norms=True,
            emb_state_fp32=emb_state_fp32,
            emb_state_mode=emb_state_mode,
        )
        return quant_groups + fp32_groups, False

    warned = False
    is_raw_tensors = bool(params_list) and all(
        isinstance(item, torch.Tensor) for item in params_list
    )
    if is_raw_tensors and warn_untagged_params:
        has_multi = len(params_list) >= 2
        p0 = params_list[0] if params_list else None
        has_vocab_2d = (
            len(params_list) == 1
            and isinstance(p0, torch.Tensor)
            and p0.ndim == 2
            and p0.shape[0] >= 16384
            and p0.shape[0] >= 4 * p0.shape[1]
        )
        if has_multi or has_vocab_2d:
            warned = True
            warnings.warn(
                "ZipSRAdamW received raw untagged parameters without zipsr_emb / "
                "zipsr_norm / cautious_exempt metadata. Pass the nn.Module directly "
                "(ZipSRAdamW(model)), pass model.named_parameters(), or use "
                "build_zipsr_adamw(model) for automatic Emb32/LN32 and cautious "
                "exemptions (pass warn_untagged_params=False to silence).",
                UserWarning,
                stacklevel=3,
            )
    return params_list, warned


def should_use_emb_rowv(optimizer: Any, p: torch.Tensor, group: dict[str, Any]) -> bool:
    """Return True iff `p` should use `row_v_int8_m` (`Shard(1)` DTensors fall back to FP32)."""
    want = bool(group.get("emb_row_v_int8_m", False)) or (
        getattr(optimizer, "emb_state_mode", "4bit") == "row_v_int8_m"
        and bool(group.get("zipsr_emb", False))
    )
    if not want:
        return False
    p_local = unwrap_local(p)
    if p_local.ndim < 2 or int(p_local.numel()) == 0:
        return False
    if is_dtensor(p):
        for pl in p.placements:  # type: ignore[attr-defined]
            if type(pl).__name__ == "Shard" and int(pl.dim) != 0:
                return False
    return True


def step_emb_rowv_param(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    capturable: bool,
    lr_scale: torch.Tensor | None = None,
) -> None:
    """Dispatch a `row_v_int8_m` embedding step unwrapping any `Shard(0)` DTensor state."""
    from ..kernels.triton_emb_rowv import launch_emb_rowv_int8_m_step

    local_st = {
        "step": st["step"],
        "v_row": unwrap_local(st["v_row"]),
        "m_q_i8": unwrap_local(st["m_q_i8"]),
        "m_scale_i8": unwrap_local(st["m_scale_i8"]),
    }
    launch_emb_rowv_int8_m_step(
        p_local,
        g_local,
        local_st,
        lr=lr,
        beta1=b1,
        beta2=b2,
        eps=eps,
        weight_decay=wd,
        capturable=capturable,
        use_triton=optimizer.use_triton,
        lr_scale=lr_scale,
    )
    st["step"] = local_st["step"]
    optimizer._param_step_host[id(p)] = int(optimizer._param_step_host.get(id(p), 0)) + 1


def maybe_step_emb_rowv(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    group: dict[str, Any],
    st: dict[str, Any],
    lr_scale: torch.Tensor | None = None,
) -> bool:
    """Run a `row_v_int8_m` embedding step if eligible for `p`, returning True if handled."""
    if not should_use_emb_rowv(optimizer, p, group):
        return False
    b1, b2 = group["betas"]
    step_emb_rowv_param(
        optimizer,
        p,
        p_local,
        g_local,
        st,
        lr=group["lr"],
        b1=float(b1),
        b2=float(b2),
        eps=float(group["eps"]),
        wd=float(group["weight_decay"]),
        capturable=bool(group.get("capturable", optimizer.capturable)),
        lr_scale=lr_scale,
    )
    return True


def init_param_state(
    p: torch.Tensor,
    group: dict[str, Any],
    *,
    use_fp32_state: bool,
    capturable: bool,
    eff_mode: int,
    block_size: int,
    state_format: str,
    use_moe3d: bool,
    use_emb_rowv: bool = False,
) -> dict[str, Any]:
    """Allocate initial optimizer state dictionary for `p` (FP32, row-v, MoE3D, subclass, or packed)."""
    p_local = unwrap_local(p)
    dev = p_local.device
    step_val: int | torch.Tensor = (
        torch.zeros((), dtype=torch.float32, device=dev) if capturable else 0
    )
    if use_emb_rowv:
        from ..kernels.triton_emb_rowv import init_emb_rowv_state

        est = init_emb_rowv_state(p_local, capturable=capturable, block_c=block_size)
        if is_dtensor(p):
            global_v = int(p.shape[0])
            for ek in ("v_row", "m_q_i8", "m_scale_i8"):
                et = est[ek]
                est[ek] = wrap_like_dtensor(et, p, shape=(global_v,) + tuple(et.shape[1:]))
        return est
    if use_fp32_state:
        ea_loc = torch.zeros_like(p_local, dtype=torch.float32)
        es_loc = torch.zeros_like(p_local, dtype=torch.float32)
        ea_val = wrap_like_dtensor(ea_loc, p)
        es_val = wrap_like_dtensor(es_loc, p)
        st_fp32: dict[str, Any] = {
            "step": step_val,
            "exp_avg": ea_val,
            "exp_avg_sq": es_val,
        }
        if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN and p_local.dtype == torch.bfloat16:
            if is_dtensor(p):
                k_loc = torch.zeros(p_local.shape, dtype=torch.int8, device=dev)
                st_fp32["kahan_i8"] = wrap_like_dtensor(k_loc, p)
            else:
                st_fp32["kahan_i8"] = torch.zeros(p_local.numel(), dtype=torch.int8, device=dev)
        return st_fp32

    if use_moe3d:
        moe_st = init_moe3d_expert_state(p_local, weight_mode=eff_mode, device=dev)
        if is_dtensor(p):
            for pl in p.placements:  # type: ignore[attr-defined]
                if type(pl).__name__ == "Shard" and int(pl.dim) != 0:
                    raise ValueError(
                        f"FSDP2 MoE3D state requires Shard(0) along expert dim 0, got {pl!r}"
                    )
            global_e = int(p.shape[0])
            for mk in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8"):
                mt = moe_st.get(mk)
                if isinstance(mt, torch.Tensor):
                    g_shape = (global_e,) + tuple(mt.shape[1:])
                    moe_st[mk] = wrap_like_dtensor(mt, p, shape=g_shape)
        moe_st["step"] = step_val
        return moe_st

    numel = p_local.numel()
    n_blk = numel // block_size
    st: dict[str, Any] = {"step": step_val}
    if state_format == "subclass":
        m_sub = ZipSRState4Bit.zeros(
            p_local.shape, kind="nf4", device=dev, dtype=torch.float32, block_size=block_size
        )
        v_sub = ZipSRState4Bit.zeros(
            p_local.shape, kind="dyn4", device=dev, dtype=torch.float32, block_size=block_size
        )
        st["exp_avg"] = wrap_local_state_for_dtensor(m_sub, p)
        st["exp_avg_sq"] = wrap_local_state_for_dtensor(v_sub, p)
    else:
        st["m_q"] = torch.full((numel // 2,), 0x77, dtype=torch.uint8, device=dev)
        st["m_scale"] = torch.full((n_blk,), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev)
        st["v_q"] = torch.zeros(numel // 2, dtype=torch.uint8, device=dev)
        st["v_scale"] = torch.full((n_blk,), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev)
    if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
        if is_dtensor(p):
            k_loc = torch.zeros(p_local.shape, dtype=torch.int8, device=dev)
            st["kahan_i8"] = wrap_like_dtensor(k_loc, p)
        else:
            st["kahan_i8"] = torch.zeros(numel, dtype=torch.int8, device=dev)
    return st


def run_moe3d_step(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    group: dict[str, Any],
    st: dict[str, Any],
    p_idx: int,
    global_p_idx: int,
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    capturable: bool,
    lr_scale: torch.Tensor | None,
) -> torch.Tensor | None:
    """Dispatch a grouped 3D/4D MoE parameter update and re-wrap lazy `kahan_i8` DTensors."""
    use_cap = bool(
        capturable or isinstance(lr, torch.Tensor) or isinstance(st.get("step"), torch.Tensor)
    )
    base_seed_moe = optimizer._derive_seed(p, group, p_idx, global_p_idx, 0)
    eff_mode_moe = optimizer._effective_weight_mode(p_local)
    moe_step_st: dict[str, Any] = {
        mk: (unwrap_local(mv) if isinstance(mv, torch.Tensor) else mv)
        for mk, mv in st.items()
        if mk in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8", "step")
    }
    mon = getattr(optimizer, "monitor", None)
    mon_on = mon is not None and getattr(mon, "enabled", True)
    active_mask = (
        detect_active_expert_mask(g_local) if (mon_on and optimizer.lazy_expert_step) else None
    )
    mon_row: torch.Tensor | None = None
    mon_cnt: torch.Tensor | None = None
    if mon is not None and mon_on and not use_cap and mon.device == p_local.device:
        slot_i = getattr(mon, "_active_slot_int", None)
        if slot_i is not None:
            mon_row = mon.ring[slot_i]
            mon_cnt = mon.counts[slot_i]
    launch_zipsr_moe3d_step(
        p_local,
        g_local,
        moe_step_st,
        lr=lr if use_cap else float(lr),
        beta1=float(b1),
        beta2=float(b2),
        eps=eps,
        weight_decay=wd,
        eco_ef_gain=optimizer.eco_ef_gain,
        eco_ef_cap=optimizer.eco_ef_cap,
        base_seed=to_signed_i64(base_seed_moe),
        weight_mode=eff_mode_moe,
        use_cautious=optimizer._should_apply_cautious(p, group),
        m_stochastic=optimizer.m_nf4_sr,
        use_l1_lut=optimizer.use_l1_lut,
        lazy_expert_step=optimizer.lazy_expert_step,
        active_expert_mask=active_mask,
        lr_scale=lr_scale,
        philox_rounds=optimizer.philox_rounds,
        blocks_per_program=optimizer.blocks_per_program,
        num_warps=optimizer.triton_num_warps,
        num_stages=optimizer.triton_num_stages,
        maxnreg=optimizer.triton_maxnreg,
        waves_per_eu=optimizer.triton_waves_per_eu,
        use_triton=optimizer.use_triton,
        capturable=use_cap,
        monitor_row=mon_row,
        monitor_cnt=mon_cnt,
    )
    st["step"] = moe_step_st["step"]
    if "kahan_i8" in moe_step_st and "kahan_i8" not in st:
        k_new = moe_step_st["kahan_i8"]
        if is_dtensor(p):
            g_sh = (int(p.shape[0]),) + tuple(k_new.shape[1:])
            k_new = wrap_like_dtensor(k_new, p, shape=g_sh)
        st["kahan_i8"] = k_new
    return active_mask


def build_or_get_mt_bucket(
    mt_cache: OrderedDict[Any, Any],
    mt_cache_max_entries: int,
    topo_key: tuple[Any, ...],
    items: list[dict[str, Any]],
    *,
    blocks_per_program: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Cache static multi-tensor pointer tables per topology with race-free `g_ptrs` staging."""
    dev = items[0]["p_local"].device
    bpp = int(
        resolve_backend_profile(dev).blocks_per_program_mt
        if blocks_per_program is None
        else blocks_per_program
    )
    static_sig = tuple(
        (
            it["p_local"].data_ptr(),
            it["m_q"].data_ptr(),
            it["m_scale"].data_ptr(),
            it["v_q"].data_ptr(),
            it["v_scale"].data_ptr(),
            it["kahan"].data_ptr() if it["kahan"] is not None else 0,
            int(it["n_blk"]),
            int(it["seed_i64"]),
            float(it["wd"]),
        )
        for it in items
    )
    g_ptr_vals = tuple(int(it["g_local"].data_ptr()) for it in items)

    cached = mt_cache.get(topo_key)
    if cached is not None and cached["static_sig"] == static_sig:
        mt_cache.move_to_end(topo_key)
        if cached["last_g_sig"] != g_ptr_vals:
            g_host_new = torch.tensor(g_ptr_vals, dtype=torch.int64, device="cpu")
            cached["g_ptrs"].copy_(g_host_new)
            cached["last_g_sig"] = g_ptr_vals
        for entry, it in zip(cached["entries"], items, strict=True):
            entry["g"] = it["g_local"]
        return cached, False

    cta_starts: list[int] = []
    n_blks: list[int] = []
    cur = 0
    for it in items:
        cta_starts.append(cur)
        nb = int(it["n_blk"])
        n_blks.append(nb)
        cur += (nb + bpp - 1) // bpp

    entries = [
        {
            "p": it["p_local"],
            "g": it["g_local"],
            "m_q": it["m_q"],
            "m_scale": it["m_scale"],
            "v_q": it["v_q"],
            "v_scale": it["v_scale"],
            "kahan": it["kahan"],
            "wd": float(it["wd"]),
            "seed": int(it["seed_i64"]),
        }
        for it in items
    ]
    g_dev = torch.tensor(g_ptr_vals, dtype=torch.int64, device=dev)

    bucket: dict[str, Any] = {
        "static_sig": static_sig,
        "last_g_sig": g_ptr_vals,
        "device": dev,
        "blocks_per_program": bpp,
        "n_tensors": len(items),
        "total_ctas": cur,
        "p_is_bf16": items[0]["p_local"].dtype == torch.bfloat16,
        "g_is_bf16": items[0]["g_local"].dtype == torch.bfloat16,
        "entries": entries,
        "p_ptrs": torch.tensor(
            [it["p_local"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "g_ptrs": g_dev,
        "mq_ptrs": torch.tensor(
            [it["m_q"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "ms_ptrs": torch.tensor(
            [it["m_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "vq_ptrs": torch.tensor(
            [it["v_q"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "vs_ptrs": torch.tensor(
            [it["v_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "kahan_ptrs": torch.tensor(
            [it["kahan"].data_ptr() if it["kahan"] is not None else 0 for it in items],
            dtype=torch.int64,
            device=dev,
        ),
        "cta_starts": torch.tensor(cta_starts, dtype=torch.int32, device=dev),
        "n_blks": torch.tensor(n_blks, dtype=torch.int64, device=dev),
        "seeds": torch.tensor([int(it["seed_i64"]) for it in items], dtype=torch.int64, device=dev),
        "wds": torch.tensor([float(it["wd"]) for it in items], dtype=torch.float32, device=dev),
    }
    mt_cache[topo_key] = bucket
    mt_cache.move_to_end(topo_key)
    while len(mt_cache) > mt_cache_max_entries:
        mt_cache.popitem(last=False)
    return bucket, True


def extract_q_state(st: dict[str, Any], state_format: str) -> tuple[torch.Tensor, ...]:
    """Return `(m_q, m_scale, v_q, v_scale)` for packed or `ZipSRState4Bit` subclass state."""
    if state_format == "subclass":
        m_obj = unwrap_local(st["exp_avg"])
        v_obj = unwrap_local(st["exp_avg_sq"])
        return m_obj.codes, m_obj.scale, v_obj.codes, v_obj.scale
    return st["m_q"], st["m_scale"], st["v_q"], st["v_scale"]


def try_launch_triton_single(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    eff_mode: int,
    use_cautious: bool,
    lr_scale: torch.Tensor | None,
    triton_available: bool,
    is_triton_device_fn: Any,
    validate_dtypes_fn: Any,
    launch_single_fn: Any,
) -> bool:
    """Attempt single-tensor Triton v3 dispatch; return True if handled, False for eager fallback."""
    dev_triton = is_triton_device_fn(p_local.device)
    if optimizer.use_triton and triton_available and dev_triton:
        if not g_local.is_contiguous():
            g_local = g_local.contiguous()
        if not p_local.is_contiguous() and id(p) not in optimizer._warned_non_contig_ids:
            optimizer._warned_non_contig_ids.add(id(p))
            warnings.warn(
                f"Non-contiguous accelerator parameter (shape={tuple(p_local.shape)}); "
                "falling back to PyTorch eager path (allocates temporary Philox tensors).",
                UserWarning,
                stacklevel=3,
            )

    can_triton = (
        optimizer.use_triton
        and triton_available
        and dev_triton
        and p_local.is_contiguous()
        and g_local.is_contiguous()
    )
    if can_triton and not validate_dtypes_fn(p_local, g_local, strict=False):
        if id(p) not in optimizer._warned_dtype_fallback_ids:
            optimizer._warned_dtype_fallback_ids.add(id(p))
            warnings.warn(
                f"Falling back to PyTorch eager path for unsupported Triton dtypes "
                f"param={p_local.dtype}, grad={g_local.dtype}.",
                UserWarning,
                stacklevel=3,
            )
        can_triton = False
    if not can_triton:
        return False

    bpp_s = (
        optimizer.blocks_per_program
        if optimizer.blocks_per_program is not None
        else resolve_backend_profile(p_local.device).blocks_per_program
    )
    m_q, m_scale, v_q, v_scale = extract_q_state(st, optimizer.state_format)
    kahan = unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None
    if capturable or lr_scale is not None:
        step_t = st["step"]
        if not isinstance(step_t, torch.Tensor):
            step_t = torch.tensor(float(step_t), dtype=torch.float32, device=p_local.device)
            st["step"] = step_t
        if lr_scale is not None:
            lr_sc_dev = lr_scale.to(device=p_local.device, dtype=torch.float32).reshape(())
            step_t.add_((lr_sc_dev > 0.0).to(dtype=step_t.dtype))
        else:
            lr_sc_dev = None
            step_t.add_(1.0)
        launch_single_fn(
            p_local,
            g_local,
            m_q,
            m_scale,
            v_q,
            v_scale,
            kahan,
            lr=lr,
            beta1=b1,
            beta2=b2,
            inv_bc1=1.0,
            bc1=1.0,
            inv_sqrt_bc2=1.0,
            eps=eps,
            weight_decay=wd,
            eco_ef_gain=optimizer.eco_ef_gain,
            eco_ef_cap=optimizer.eco_ef_cap,
            base_seed=base_seed,
            step_t=step_t,
            blocks_per_program=bpp_s,
            is_first_step=False,
            weight_mode=eff_mode,
            use_cautious=use_cautious,
            m_stochastic=optimizer.m_nf4_sr,
            use_l1_lut=optimizer.use_l1_lut,
            philox_rounds=optimizer.philox_rounds,
            num_warps=optimizer.triton_num_warps,
            num_stages=optimizer.triton_num_stages,
            maxnreg=optimizer.triton_maxnreg,
            waves_per_eu=optimizer.triton_waves_per_eu,
            lr_scale=lr_sc_dev,
        )
        return True

    prev_step_int = (
        int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    )
    step_next = prev_step_int + 1
    st["step"] = step_next
    bc1 = 1.0 - (b1**step_next)
    bc2 = 1.0 - (b2**step_next)
    launch_single_fn(
        p_local,
        g_local,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan,
        lr=lr,
        beta1=b1,
        beta2=b2,
        inv_bc1=1.0 / max(bc1, 1e-30),
        bc1=bc1,
        inv_sqrt_bc2=1.0 / max(bc2, 1e-30) ** 0.5,
        eps=eps,
        weight_decay=wd,
        eco_ef_gain=optimizer.eco_ef_gain,
        eco_ef_cap=optimizer.eco_ef_cap,
        base_seed=base_seed,
        step_counter=step_next,
        blocks_per_program=bpp_s,
        is_first_step=(prev_step_int == 0),
        weight_mode=eff_mode,
        use_cautious=use_cautious,
        m_stochastic=optimizer.m_nf4_sr,
        use_l1_lut=optimizer.use_l1_lut,
        philox_rounds=optimizer.philox_rounds,
        num_warps=optimizer.triton_num_warps,
        num_stages=optimizer.triton_num_stages,
        maxnreg=optimizer.triton_maxnreg,
        waves_per_eu=optimizer.triton_waves_per_eu,
    )
    return True


def flush_mt_buckets(
    optimizer: Any,
    mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]],
    *,
    is_accelerator_tensor_fn: Any,
    get_device_module_fn: Any,
    launch_single_fn: Any,
    launch_mt_fn: Any,
) -> None:
    """Flush grouped multi-tensor Triton buckets (or single-tensor fast path for size-1)."""
    for m_items in mt_buckets.values():
        first = m_items[0]
        bc1 = 1.0 - (first["b1"] ** first["step_next"])
        bc2 = 1.0 - (first["b2"] ** first["step_next"])
        inv_bc1 = 1.0 / max(bc1, 1e-30)
        inv_sqrt_bc2 = 1.0 / (max(bc2, 1e-30) ** 0.5)
        dev = first["p_local"].device
        if len(m_items) == 1:
            bpp_s = (
                optimizer.blocks_per_program
                if optimizer.blocks_per_program is not None
                else resolve_backend_profile(dev).blocks_per_program
            )
            launch_single_fn(
                first["p_local"],
                first["g_local"],
                first["m_q"],
                first["m_scale"],
                first["v_q"],
                first["v_scale"],
                first["kahan"],
                lr=first["lr_f"],
                beta1=first["b1"],
                beta2=first["b2"],
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=first["eps"],
                weight_decay=first["wd"],
                eco_ef_gain=optimizer.eco_ef_gain,
                eco_ef_cap=optimizer.eco_ef_cap,
                base_seed=first["seed_i64"],
                step_counter=first["step_next"],
                blocks_per_program=bpp_s,
                is_first_step=first["is_first"],
                weight_mode=first["eff_mode"],
                use_cautious=first["use_cautious"],
                m_stochastic=optimizer.m_nf4_sr,
                use_l1_lut=optimizer.use_l1_lut,
                philox_rounds=optimizer.philox_rounds,
                num_warps=optimizer.triton_num_warps,
                num_stages=optimizer.triton_num_stages,
                maxnreg=optimizer.triton_maxnreg,
                waves_per_eu=optimizer.triton_waves_per_eu,
            )
            record_optimizer_step_stats(
                optimizer.monitor,
                step=active_monitor_step(optimizer),
                st=first.get("st"),
            )
            continue
        bpp_mt = (
            optimizer.blocks_per_program
            if optimizer.blocks_per_program is not None
            else resolve_backend_profile(dev).blocks_per_program_mt
        )
        stream_key = 0
        if is_accelerator_tensor_fn(first["p_local"]):
            try:
                cur_s = get_device_module_fn(dev).current_stream(dev)
                stream_key = int(
                    getattr(cur_s, "cuda_stream", getattr(cur_s, "xpu_stream", id(cur_s)))
                )
            except Exception:
                stream_key = 0
        topo_key = (
            str(dev),
            stream_key,
            bpp_mt,
            first["p_local"].dtype == torch.bfloat16,
            first["g_local"].dtype == torch.bfloat16,
            first["eff_mode"],
            first["use_cautious"],
            tuple(id(it["p_local"]) for it in m_items),
        )
        bucket = optimizer._build_or_get_mt_bucket(topo_key, m_items, blocks_per_program=bpp_mt)
        launch_mt_fn(
            bucket,
            lr=first["lr_f"],
            beta1=first["b1"],
            beta2=first["b2"],
            inv_bc1=inv_bc1,
            bc1=bc1,
            inv_sqrt_bc2=inv_sqrt_bc2,
            eps=first["eps"],
            eco_ef_gain=optimizer.eco_ef_gain,
            eco_ef_cap=optimizer.eco_ef_cap,
            step_counter=first["step_next"],
            blocks_per_program=bpp_mt,
            is_first_step=first["is_first"],
            weight_mode=first["eff_mode"],
            use_cautious=first["use_cautious"],
            m_stochastic=optimizer.m_nf4_sr,
            use_l1_lut=optimizer.use_l1_lut,
            philox_rounds=optimizer.philox_rounds,
            num_warps=optimizer.triton_num_warps,
            num_stages=optimizer.triton_num_stages,
            maxnreg=optimizer.triton_maxnreg,
            waves_per_eu=optimizer.triton_waves_per_eu,
        )
        if optimizer.monitor is not None and getattr(optimizer.monitor, "enabled", True):
            m_step = active_monitor_step(optimizer)
            for it in m_items:
                record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))


def enqueue_mt_if_eligible(
    optimizer: Any,
    mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]],
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    group: dict[str, Any],
    st: dict[str, Any],
    local_idx: int,
    global_idx: int,
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    triton_available: bool,
    is_triton_device_fn: Any,
    validate_dtypes_fn: Any,
) -> bool:
    """Append parameter to `mt_buckets` if eligible for multi-tensor Triton launch."""
    raw_mt_cap = (
        resolve_backend_profile(p_local.device).mt_max_numel
        if optimizer.mt_max_numel is None
        else optimizer.mt_max_numel
    )
    eff_mt_cap = None if raw_mt_cap < 0 else int(raw_mt_cap)
    can_mt = (
        optimizer.use_triton
        and triton_available
        and is_triton_device_fn(p_local.device)
        and not isinstance(lr, torch.Tensor)
        and p_local.is_contiguous()
        and validate_dtypes_fn(p_local, g_local, strict=False)
        and (eff_mt_cap is None or p_local.numel() <= eff_mt_cap)
    )
    if not can_mt:
        return False
    if not g_local.is_contiguous():
        g_local = g_local.contiguous()
    eff_mode = optimizer._effective_weight_mode(p_local)
    use_cautious = optimizer._should_apply_cautious(p, group)
    prev_s = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    step_next = prev_s + 1
    st["step"] = step_next
    m_q, m_scale, v_q, v_scale = extract_q_state(st, optimizer.state_format)
    base_seed = optimizer._derive_seed(p, group, local_idx, global_idx, 0)
    mkey = (
        str(p_local.device),
        p_local.dtype == torch.bfloat16,
        g_local.dtype == torch.bfloat16,
        prev_s == 0,
        eff_mode,
        use_cautious,
        float(lr),
        b1,
        b2,
        eps,
        step_next,
    )
    mt_buckets.setdefault(mkey, []).append(
        {
            "p_local": p_local,
            "g_local": g_local,
            "st": st,
            "m_q": m_q,
            "m_scale": m_scale,
            "v_q": v_q,
            "v_scale": v_scale,
            "kahan": unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None,
            "n_blk": p_local.numel() // optimizer.block_size,
            "seed_i64": to_signed_i64(base_seed),
            "wd": wd,
            "lr_f": float(lr),
            "b1": b1,
            "b2": b2,
            "eps": eps,
            "is_first": prev_s == 0,
            "eff_mode": eff_mode,
            "use_cautious": use_cautious,
            "step_next": step_next,
        }
    )
    return True


def maybe_dispatch_fp8_epilogue(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    eff_mode: int,
    use_cautious: bool,
    lr_scale: torch.Tensor | None,
) -> bool:
    """Dispatch fused FP8/MXFP8 epilogue if `p` is registered; return False for normal path."""
    reg = optimizer._fp8_epilogue_targets
    if not reg:
        return False
    target = reg.get(id(p))
    if target is None:
        return False
    # RT030-03: during TE BF16 warmup (before workspace buffers exist), fall through cleanly.
    if target.row_data is None:
        return False
    if target.mode in ("fp8_rowwise", "fp8_tensorwise") and target.row_scale is None:
        return False
    if target.mode == "mxfp8_ue8m0_dual" and (target.col_data is None or target.col_scale is None):
        return False
    from ..kernels.triton_fp8_epilogue import launch_zipsr_fp8_epilogue_step

    launch_zipsr_fp8_epilogue_step(
        p_local,
        g_local,
        st,
        mode=target.mode,
        row_data=target.row_data,
        row_scale=target.row_scale,
        col_data=target.col_data,
        col_scale=target.col_scale,
        amax_buf=target.amax_buf,
        scale_is_inv=target.scale_is_inv,
        lr=lr,
        beta1=b1,
        beta2=b2,
        eps=eps,
        weight_decay=wd,
        base_seed=base_seed,
        capturable=capturable,
        use_cautious=use_cautious,
        weight_mode=eff_mode,
        state_format=optimizer.state_format,
        block_size=optimizer.block_size,
        philox_rounds=optimizer.philox_rounds,
        m_nf4_sr=optimizer.m_nf4_sr,
        use_l1_lut=optimizer.use_l1_lut,
        eco_ef_gain=optimizer.eco_ef_gain,
        eco_ef_cap=optimizer.eco_ef_cap,
        blocks_per_program=optimizer.blocks_per_program,
        num_warps=optimizer.triton_num_warps,
        num_stages=optimizer.triton_num_stages,
        use_triton=optimizer.use_triton,
        lr_scale=lr_scale,
    )
    # RT030-03: roll delayed-scale factor forward after step t so step t+1 never clamps at +-448.
    if target.delayed_scale_update and target.amax_buf is not None:
        target.update_delayed_scale_from_amax()
    # RT030-15 / RT021-04: host-side per-param counter eliminates GPU _global_step off-by-one without .item().
    sv = st.get("step", 0)
    host_map = getattr(optimizer, "_param_step_host", None)
    if not isinstance(host_map, dict):
        host_map = {}
        try:
            optimizer._param_step_host = host_map
        except Exception:
            pass
    if isinstance(sv, torch.Tensor):
        if sv.device.type == "cpu":
            fresh_idx = int(sv.item())
        else:
            prev_h = int(host_map.get(id(p), int(getattr(optimizer, "_global_step", 0))))
            fresh_idx = prev_h + 1
    else:
        fresh_idx = int(sv)
    host_map[id(p)] = fresh_idx
    target.mark_fresh(fresh_idx)
    return True
