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
"""Canonical Schema v2 state metadata, validation, serialization, and migration helpers."""

from __future__ import annotations

import copy
import dataclasses
import math
import warnings
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from .._dtensor import unwrap_local
from ..kernels.backend import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    validate_m_codebook_meta,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from .runtime_meta import get_logical_shape
from .state_subclass import ZipSRState4Bit
from .step_cpu import moe_expert_state_geometry

ZIPSR_STATE_SCHEMA_VERSION: int = 2

SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)

MODE_TO_INT: dict[str, int] = {
    "fp32_master": WEIGHT_MODE_FP32_MASTER,
    "bf16_sr_noeco": WEIGHT_MODE_BF16_SR_NOECO,
    "bf16_int8_kahan": WEIGHT_MODE_BF16_INT8_KAHAN,
    "bf16_rtn_eco050": WEIGHT_MODE_BF16_RTN_ECO050,
}

REQUIRED_META_KEYS: tuple[str, ...] = (
    "schema_version",
    "mode",
    "block_size",
    "philox_rounds",
    "use_l1_lut",
    "use_cautious",
    "cautious_2d_only",
    "m_nf4_sr",
    "emb_state_fp32",
)

STATE_KEY_EXPECTED_DTYPES: dict[str, torch.dtype] = {
    "m_q": torch.uint8,
    "v_q": torch.uint8,
    "m_scale": torch.float32,
    "v_scale": torch.float32,
    "kahan_i8": torch.int8,
    "v_row": torch.float32,
    "m_q_i8": torch.int8,
    "m_scale_i8": torch.float32,
    "exp_avg": torch.float32,
    "exp_avg_sq": torch.float32,
    "ema_grad_norm": torch.float32,
    "ema_norm_step": torch.int64,
    "expert_steps": torch.int64,
    "expert_log_decay_acc": torch.float32,
}


def validate_group_hparams(group: dict[str, Any]) -> None:
    """Validate optimizer hyperparameters for a single param group."""
    lr = group["lr"]
    if isinstance(lr, torch.Tensor):
        if lr.numel() != 1:
            raise ValueError(f"Tensor lr must be scalar (0-D/1-elem), got shape={tuple(lr.shape)}")
        if not bool(group.get("capturable", False)) and float(lr.item()) < 0.0:
            raise ValueError(f"Invalid learning rate: {float(lr.item())}")
    elif float(lr) < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")

    b1, b2 = group["betas"]
    if not (0.0 <= float(b1) < 1.0):
        raise ValueError(f"Invalid beta parameter at index 0: {b1}")
    if not (0.0 <= float(b2) < 1.0):
        raise ValueError(f"Invalid beta parameter at index 1: {b2}")
    if float(group["eps"]) < 0.0:
        raise ValueError(f"Invalid epsilon value: {group['eps']}")
    if float(group["weight_decay"]) < 0.0:
        raise ValueError(f"Invalid weight_decay value: {group['weight_decay']}")
    if "mode" in group and group["mode"] is not None and str(group["mode"]) not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported per-group mode={group['mode']!r}; expected one of {SUPPORTED_MODES}"
        )


def resolve_logical_param_shape(p: torch.Tensor) -> tuple[int, ...]:
    """Resolve local logical shape, honoring sentinel logical-shape registry metadata."""
    p_local = unwrap_local(p)
    raw_log_sh = get_logical_shape(p)
    if p_local.numel() == 0 and raw_log_sh:
        return tuple(int(d) for d in raw_log_sh)
    return tuple(int(d) for d in p_local.shape)


def build_state_meta(
    *, mode: str, block_size: int, philox_rounds: int, use_l1_lut: bool, use_cautious: bool,
    cautious_2d_only: bool, m_nf4_sr: bool, emb_state_fp32: bool,
    triton_kernel_version: str = "v3", expert_chunked_3d: bool = False,
    ema_world_size: int | None = None, emb_state_mode: str = "4bit", m_codebook: str = "nf4",
) -> dict[str, Any]:  # fmt: skip
    """Construct canonical Schema v2 `zipsr_meta` header."""
    ws = (int(dist.get_world_size()) if (dist.is_available() and dist.is_initialized()) else 1) if ema_world_size is None else int(ema_world_size)  # fmt: skip
    return {
        "schema_version": ZIPSR_STATE_SCHEMA_VERSION, "mode": mode, "block_size": int(block_size),
        "philox_rounds": int(philox_rounds), "use_l1_lut": bool(use_l1_lut),
        "use_cautious": bool(use_cautious), "cautious_2d_only": bool(cautious_2d_only),
        "m_nf4_sr": bool(m_nf4_sr), "emb_state_fp32": bool(emb_state_fp32),
        "emb_state_mode": str(emb_state_mode), "triton_kernel_version": str(triton_kernel_version),
        "expert_chunked_3d": bool(expert_chunked_3d), "ema_world_size": ws,
        **({"m_codebook": str(m_codebook)} if str(m_codebook) != "nf4" else {}),
    }  # fmt: skip


def validate_state_meta(
    meta: dict[str, Any],
    expected: dict[str, Any],
    *,
    expert_chunked_3d: bool | None = None,
) -> None:
    """Fail closed if checkpoint `zipsr_meta` disagrees with live optimizer configuration."""
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Checkpoint zipsr_meta missing required keys: {missing}")
    for key in REQUIRED_META_KEYS:
        if meta[key] != expected[key]:
            raise ValueError(
                f"Checkpoint zipsr_meta mismatch on {key!r}: "
                f"checkpoint={meta[key]!r} vs optimizer={expected[key]!r}"
            )
    exp_moe = expected.get("expert_chunked_3d") if expert_chunked_3d is None else expert_chunked_3d
    if (
        "expert_chunked_3d" in meta
        and exp_moe is not None
        and bool(meta["expert_chunked_3d"]) != bool(exp_moe)
    ):
        raise ValueError(
            f"Checkpoint zipsr_meta mismatch on 'expert_chunked_3d': "
            f"checkpoint={meta['expert_chunked_3d']!r} vs optimizer={exp_moe!r}"
        )
    if "emb_state_mode" in meta and "emb_state_mode" in expected:
        if str(meta["emb_state_mode"]) != str(expected["emb_state_mode"]):
            raise ValueError(
                f"Checkpoint zipsr_meta mismatch on 'emb_state_mode': "
                f"checkpoint={meta['emb_state_mode']!r} vs optimizer={expected['emb_state_mode']!r}"
            )
    validate_m_codebook_meta(meta, expected)


def validate_state_tensor_dtypes(state_map: dict[Any, dict[str, Any]]) -> None:
    """Validate dtypes of all state entries (plain tensors, DTensors, and `ZipSRState4Bit`)."""
    for pid, st in state_map.items():
        for k, v in st.items():
            if k == "step":
                continue
            v_local = unwrap_local(v) if isinstance(v, torch.Tensor) else v
            if isinstance(v_local, ZipSRState4Bit):
                if (
                    v_local.codes.dtype is not torch.uint8
                    or v_local.scale.dtype is not torch.float32
                ):
                    raise ValueError(
                        f"Invalid ZipSRState4Bit internal dtypes for param {pid}[{k}]: "
                        f"codes={v_local.codes.dtype}, scale={v_local.scale.dtype}"
                    )
                continue
            expected = STATE_KEY_EXPECTED_DTYPES.get(k)
            if (
                expected is not None
                and isinstance(v_local, torch.Tensor)
                and v_local.dtype != expected
            ):
                raise ValueError(
                    f"State dtype mismatch for param {pid}[{k}]: "
                    f"got {v_local.dtype}, expected {expected}"
                )


def _assert_no_dataclasses(obj: Any, ctx: str) -> None:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        raise ValueError(f"Custom dataclass {type(obj).__name__} forbidden inside {ctx}.")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_dataclasses(v, f"{ctx}[{k!r}]")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_dataclasses(v, f"{ctx}[{i}]")


def serialize_state_dict(optimizer: Any, sd: dict[str, Any]) -> dict[str, Any]:
    """Attach Schema v2 `zipsr_meta`, `ema_world_size`, and JSON-safe `param_shapes` metadata."""
    meta = optimizer._build_meta()
    ws = int(meta["ema_world_size"])
    pid_to_shape: dict[Any, list[int]] = {}
    for g_live, g_saved in zip(optimizer.param_groups, sd.get("param_groups", []), strict=False):
        for p_live, pid_saved in zip(
            g_live.get("params", ()), g_saved.get("params", ()), strict=False
        ):
            pid_to_shape[pid_saved] = [int(d) for d in resolve_logical_param_shape(p_live)]
    param_shapes: dict[str, list[int]] = {}
    for pid, st in list(sd.get("state", {}).items()):
        if not isinstance(st, dict):
            continue
        needs_copy = False
        st_copy = st
        if "ema_grad_norm" in st and "ema_world_size" not in st:
            st_copy = dict(st_copy)
            st_copy["ema_world_size"] = ws
            needs_copy = True
        cur_ps = st.get("param_shape")
        if "param_shape" in st:
            st_copy = dict(st_copy) if needs_copy else dict(st)
            st_copy.pop("param_shape", None)
            needs_copy = True
        if "m_q" in st_copy:
            if cur_ps is not None and tuple(int(d) for d in cur_ps) != (0,):
                param_shapes[str(pid)] = [int(d) for d in cur_ps]
            elif pid in pid_to_shape:
                param_shapes[str(pid)] = pid_to_shape[pid]
        for k, v in st_copy.items():
            if not isinstance(v, (torch.Tensor, int, float)):
                raise ValueError(
                    f"Non-DCP-safe state leaf for param {pid}[{k}]: got {type(v).__name__}; "
                    "expected torch.Tensor, int, or float."
                )
        if needs_copy:
            sd["state"][pid] = st_copy
    if param_shapes:
        meta["param_shapes"] = param_shapes
    _assert_no_dataclasses(meta, "zipsr_meta")
    _assert_no_dataclasses(sd.get("param_groups", ()), "param_groups")
    sd["zipsr_meta"] = meta
    return sd


def deserialize_load_state_dict(
    optimizer: Any,
    state_dict: dict[str, Any],
    *,
    load_hparams: bool = True,
    strict_meta: bool = True,
    allow_dcp_stripped: bool = True,
    _map_device: torch.device | None = None,
) -> None:
    """Validate and load a Schema v2 `state_dict` into `optimizer`."""
    meta = state_dict.get("zipsr_meta")
    ema_ws: Any = None
    if meta is None:
        if strict_meta and not allow_dcp_stripped:
            raise ValueError("Checkpoint is missing required 'zipsr_meta' header (Schema v2).")
        if strict_meta and allow_dcp_stripped and not optimizer._warned_dcp_stripped_meta:
            optimizer._warned_dcp_stripped_meta = True
            warnings.warn(
                "Checkpoint is missing top-level 'zipsr_meta' (likely stripped by PyTorch DCP "
                "get_state_dict); proceeding with tensor dtype/shape/block_size validation. "
                "Pass allow_dcp_stripped=False to fail closed on missing headers.",
                UserWarning,
                stacklevel=3,
            )
        saved_st_scan = state_dict.get("state", {})
        live_cb = str(getattr(optimizer, "m_codebook", "nf4"))
        if isinstance(saved_st_scan, dict):
            has_untagged_mq = False
            saw_cb_tag = False
            for _st_v in saved_st_scan.values():
                if not isinstance(_st_v, dict):
                    continue
                if _st_v.get("ema_world_size") is not None and ema_ws is None:
                    ema_ws = _st_v.get("ema_world_size")
                mq_raw = unwrap_local(_st_v["m_q"]) if "m_q" in _st_v else None
                if isinstance(mq_raw, ZipSRState4Bit):
                    saw_cb_tag = True
                    validate_m_codebook_meta({"m_codebook": mq_raw.kind}, {"m_codebook": live_cb})
                elif _st_v.get("m_codebook") is not None:
                    saw_cb_tag = True
                    validate_m_codebook_meta(_st_v, {"m_codebook": live_cb})
                elif "m_q" in _st_v:
                    has_untagged_mq = True
            if live_cb != "nf4" and has_untagged_mq and not saw_cb_tag:
                raise ValueError(f"DCP-stripped checkpoint lacks m_codebook tag for {live_cb!r}.")
    else:
        if not isinstance(meta, dict):
            raise ValueError(f"zipsr_meta must be a dict, got {type(meta).__name__}")
        if strict_meta:
            optimizer._validate_meta(meta)
        else:
            validate_m_codebook_meta(meta, {"m_codebook": str(getattr(optimizer, "m_codebook", "nf4"))})  # fmt: skip
        ema_ws = meta.get("ema_world_size")
    if (
        ema_ws is not None
        and dist.is_available()
        and dist.is_initialized()
        and int(ema_ws) != int(dist.get_world_size())
    ):
        warnings.warn(
            f"Checkpoint ema_world_size={int(ema_ws)} differs from live "
            f"world_size={int(dist.get_world_size())}. Call "
            "validate_or_rescale_ema_norm_for_world_size(state_dict, target_world_size=...) "
            "before load_state_dict() to rescale shard-local ema_grad_norm.",
            UserWarning,
            stacklevel=3,
        )

    saved_groups = state_dict["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"loaded state dict has {len(saved_groups)} param groups, "
            f"expected {len(optimizer.param_groups)}. For staged unfreezing resume, "
            "invoke unfreeze_module_for_zipsr(...) to match Phase 2 groups before load_state_dict()."
        )
    param_lens = [len(g["params"]) for g in optimizer.param_groups]
    saved_lens = [len(g["params"]) for g in saved_groups]
    if param_lens != saved_lens:
        raise ValueError(
            f"loaded state dict param_group sizes {saved_lens} do not match live {param_lens}"
        )

    id_map: dict[Any, nn.Parameter] = {}
    for g_live, g_saved in zip(optimizer.param_groups, saved_groups, strict=True):
        for p_live, p_saved_id in zip(g_live["params"], g_saved["params"], strict=True):
            id_map[p_saved_id] = p_live

    saved_state = state_dict["state"]
    optimizer._validate_state_tensor_dtypes(saved_state)

    meta_shapes = meta.get("param_shapes", {}) if isinstance(meta, dict) else {}
    new_state: dict[nn.Parameter, dict[str, Any]] = {}
    for saved_pid, st_dict in saved_state.items():
        p_live = id_map.get(saved_pid)
        if p_live is None:
            continue
        p_local = unwrap_local(p_live)
        logical_shape = resolve_logical_param_shape(p_live)
        raw_meta_sh = (
            meta_shapes.get(str(saved_pid), meta_shapes.get(saved_pid))
            if isinstance(meta_shapes, dict)
            else None
        )
        if p_local.numel() == 0:
            ms_tup = tuple(int(d) for d in raw_meta_sh) if raw_meta_sh is not None else ()
            ls_tup = tuple(int(d) for d in st_dict["param_shape"]) if st_dict.get("param_shape") is not None else ()  # fmt: skip
            if ms_tup and ms_tup != (0,):
                logical_shape = ms_tup
            elif ls_tup and ls_tup != (0,):
                logical_shape = ls_tup
            elif not logical_shape or logical_shape == (0,):
                raise ValueError(f"Missing logical shape for empty/offloaded param {saved_pid}; supply zipsr_meta['param_shapes'] or logical-shape registry (DCP stripped? check allow_dcp_stripped=False).")  # fmt: skip
        p_numel = int(math.prod(logical_shape))
        target_dev = p_local.device if _map_device is None else torch.device(_map_device)
        cached_info = optimizer._param_index_cache.get(id(p_live))
        live_group = cached_info[0] if cached_info is not None else None
        is_cap = optimizer.capturable or bool(
            live_group.get("capturable", False) if live_group is not None else False
        )
        loaded_entry: dict[str, Any] = {}
        for k, v in st_dict.items():
            if k == "step":
                if isinstance(v, torch.Tensor):
                    if is_cap:
                        loaded_entry["step"] = (
                            v.to(device=target_dev, dtype=torch.float32).clone().reshape(())
                        )
                    else:
                        loaded_entry["step"] = v.to(device=target_dev).clone()
                else:
                    if is_cap:
                        loaded_entry["step"] = torch.tensor(
                            float(v), dtype=torch.float32, device=target_dev
                        )
                    else:
                        loaded_entry["step"] = int(v)
            elif isinstance(v, torch.Tensor):
                v_local = unwrap_local(v)
                if isinstance(v_local, ZipSRState4Bit):
                    if v_local.block_size != optimizer.block_size:
                        raise ValueError(
                            f"State block_size mismatch for param {saved_pid}[{k}]: "
                            f"got {v_local.block_size}, expected {optimizer.block_size}"
                        )
                    if tuple(v_local._shape) != logical_shape:
                        raise ValueError(
                            f"State shape mismatch for param {saved_pid}[{k}]: "
                            f"got {tuple(v_local._shape)}, expected {logical_shape}"
                        )
                    loaded_entry[k] = v.to(device=target_dev, dtype=v_local.dtype).clone()
                else:
                    _validate_loaded_plain_state_shape(
                        k, v_local, saved_pid, st_dict, logical_shape, p_numel, optimizer.block_size
                    )
                    expected_dt = STATE_KEY_EXPECTED_DTYPES.get(k, v_local.dtype)
                    loaded_entry[k] = v.to(device=target_dev, dtype=expected_dt).clone()
            else:
                loaded_entry[k] = copy.deepcopy(v)
        new_state[p_live] = loaded_entry

    optimizer.state.clear()
    for p_live, st_entry in new_state.items():
        optimizer.state[p_live] = st_entry

    if load_hparams:
        for g_live, g_saved in zip(optimizer.param_groups, saved_groups, strict=True):
            for k, v in g_saved.items():
                if k == "params":
                    continue
                if k == "lr" and isinstance(g_live.get("lr"), torch.Tensor):
                    val_f = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                    g_live["lr"].fill_(val_f)
                elif k == "param_names":
                    g_live["param_names"] = list(v)
                else:
                    g_live[k] = copy.deepcopy(v)
            validate_group_hparams(g_live)

    optimizer._fp32_state_decision_cache.clear()
    optimizer._mt_cache.clear()
    host_step_map = getattr(optimizer, "_param_step_host", None)
    if isinstance(host_step_map, dict):
        host_step_map.clear()
    fp8_reg = getattr(optimizer, "_fp8_epilogue_targets", None)
    if fp8_reg:
        for _tgt in fp8_reg.values():
            _tgt.invalidate()


def _validate_loaded_plain_state_shape(
    k: str,
    v_local: torch.Tensor,
    saved_pid: Any,
    st_dict: dict[str, Any],
    logical_shape: tuple[int, ...],
    p_numel: int,
    block_size: int,
) -> None:
    is_moe_st = "expert_steps" in st_dict and len(logical_shape) >= 3
    if k in ("ema_grad_norm", "ema_norm_step"):
        if v_local.ndim != 0:
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[{k}]: "
                f"expected 0-D scalar tensor, got shape {tuple(v_local.shape)}"
            )
    elif k == "expert_steps":
        if len(logical_shape) < 3 or tuple(v_local.shape) != (int(logical_shape[0]),):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
    elif is_moe_st and k in ("m_q", "v_q"):
        n_e, _e_ne, b_e = moe_expert_state_geometry(logical_shape)
        exp_sh = (n_e, b_e, block_size // 2)
        if tuple(v_local.shape) != exp_sh:
            raise ValueError(
                f"MoE state shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)}, expected {exp_sh}"
            )
    elif is_moe_st and k in ("m_scale", "v_scale"):
        n_e, _e_ne, b_e = moe_expert_state_geometry(logical_shape)
        exp_sh2 = (n_e, b_e)
        if tuple(v_local.shape) != exp_sh2:
            raise ValueError(
                f"MoE state shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)}, expected {exp_sh2}"
            )
    elif k in ("m_q", "v_q") and v_local.numel() * 2 != p_numel:
        raise ValueError(
            f"State shape mismatch for param {saved_pid}[{k}]: "
            f"got {v_local.numel()} bytes, expected {p_numel // 2}"
        )
    elif k in ("m_scale", "v_scale") and v_local.numel() * block_size != p_numel:
        raise ValueError(
            f"State block_size/shape mismatch for param {saved_pid}[{k}]: "
            f"got {v_local.numel()} scales for numel={p_numel}, block_size={block_size}"
        )
    elif is_moe_st and k == "kahan_i8":
        n_e, e_ne, _b_e = moe_expert_state_geometry(logical_shape)
        exp_ksh = (n_e, e_ne)
        if tuple(v_local.shape) != exp_ksh:
            raise ValueError(
                f"MoE state shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)}, expected {exp_ksh}"
            )
    elif k == "kahan_i8" and v_local.numel() != p_numel:
        raise ValueError(
            f"State shape mismatch for param {saved_pid}[{k}]: "
            f"got {v_local.numel()}, expected {p_numel}"
        )
    elif k in ("exp_avg", "exp_avg_sq") and tuple(v_local.shape) != logical_shape:
        raise ValueError(
            f"State shape mismatch for param {saved_pid}[{k}]: "
            f"got {tuple(v_local.shape)}, expected {logical_shape}"
        )
    elif k == "v_row":
        if len(logical_shape) < 2 or tuple(v_local.shape) != (int(logical_shape[0]),):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[v_row]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
    elif k == "m_q_i8":
        v_dim = int(logical_shape[0]) if len(logical_shape) >= 2 else 0
        d_dim = p_numel // v_dim if v_dim > 0 else -1
        if len(logical_shape) < 2 or tuple(v_local.shape) != (v_dim, d_dim):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[m_q_i8]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
    elif k == "m_scale_i8":
        v_dim = int(logical_shape[0]) if len(logical_shape) >= 2 else 0
        d_dim = p_numel // v_dim if v_dim > 0 else -1
        n_blk = (d_dim + block_size - 1) // block_size if d_dim >= 0 else -1
        if len(logical_shape) < 2 or tuple(v_local.shape) != (v_dim, n_blk):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[m_scale_i8]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )


class _StateProbeStats(tuple):
    """3-tuple `(n_quant, n_fp32, state_bytes)` carrying odd-dim fallback telemetry attrs."""

    num_odd_dim_fp32_fallback: int
    odd_dim_fp32_fallback_bytes: int

    def __new__(
        cls,
        n_quant: int,
        n_fp32: int,
        state_bytes: int,
        *,
        num_odd_dim_fp32_fallback: int = 0,
        odd_dim_fp32_fallback_bytes: int = 0,
    ) -> _StateProbeStats:
        self = super().__new__(cls, (n_quant, n_fp32, state_bytes))
        self.num_odd_dim_fp32_fallback = int(num_odd_dim_fp32_fallback)
        self.odd_dim_fp32_fallback_bytes = int(odd_dim_fp32_fallback_bytes)
        return self


def compute_state_probe_stats(
    state: dict[Any, dict[str, Any]],
    *,
    odd_dim_fallback_map: dict[int, tuple[str, int]] | None = None,
) -> _StateProbeStats:
    """Count `(num_quantized_params, num_fp32_params, state_bytes)` plus odd-dim telemetry."""
    n_quant = 0
    n_fp32 = 0
    state_bytes = 0
    for st in state.values():
        if "m_q" in st:
            n_quant += 1
            state_bytes += sum(
                unwrap_local(t).numel() * unwrap_local(t).element_size()
                for k, t in st.items()
                if k != "step" and isinstance(t, torch.Tensor)
            )
        else:
            ea_raw = st.get("exp_avg")
            ea_local = unwrap_local(ea_raw) if isinstance(ea_raw, torch.Tensor) else ea_raw
            if isinstance(ea_local, ZipSRState4Bit):
                n_quant += 1
                es_raw = st.get("exp_avg_sq")
                es_local = unwrap_local(es_raw) if isinstance(es_raw, torch.Tensor) else es_raw
                state_bytes += ea_local.codes.numel() + ea_local.scale.numel() * 4
                if isinstance(es_local, ZipSRState4Bit):
                    state_bytes += es_local.codes.numel() + es_local.scale.numel() * 4
                if "kahan_i8" in st and isinstance(st["kahan_i8"], torch.Tensor):
                    k_loc = unwrap_local(st["kahan_i8"])
                    state_bytes += k_loc.numel() * k_loc.element_size()
                for extra_k in ("ema_grad_norm", "ema_norm_step", "expert_steps"):
                    extra_t = st.get(extra_k)
                    if isinstance(extra_t, torch.Tensor):
                        ex_loc = unwrap_local(extra_t)
                        state_bytes += ex_loc.numel() * ex_loc.element_size()
            else:
                n_fp32 += 1
                state_bytes += sum(
                    unwrap_local(t).numel() * unwrap_local(t).element_size()
                    for k, t in st.items()
                    if k != "step" and isinstance(t, torch.Tensor)
                )
    n_odd = len(odd_dim_fallback_map) if odd_dim_fallback_map else 0
    odd_bytes = (
        sum(int(b) for _n, b in odd_dim_fallback_map.values()) if odd_dim_fallback_map else 0
    )
    return _StateProbeStats(
        n_quant,
        n_fp32,
        state_bytes,
        num_odd_dim_fp32_fallback=n_odd,
        odd_dim_fp32_fallback_bytes=odd_bytes,
    )


def migrate_v1_state_dict(
    state_dict: dict[str, Any],
    *,
    mode: str | None = None,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_l1_lut: bool = True,
    use_cautious: bool = True,
    cautious_2d_only: bool = True,
    m_nf4_sr: bool = False,
    emb_state_fp32: bool = False,
) -> dict[str, Any]:
    """Migrate a legacy Schema v1 `state_dict` (`"m"`/`"v"`, 3-key meta) to Schema v2 (`P2-03`)."""
    if "state" not in state_dict or "param_groups" not in state_dict:
        raise ValueError("Invalid optimizer state_dict: missing 'state' or 'param_groups'.")
    old_meta = state_dict.get("zipsr_meta")
    if isinstance(old_meta, dict):
        ver = int(old_meta.get("schema_version", 1))
        if ver == ZIPSR_STATE_SCHEMA_VERSION:
            return copy.deepcopy(state_dict)
        if ver != 1:
            raise ValueError(f"Unsupported source schema_version={ver}; expected 1 or 2.")
        resolved_mode = str(mode if mode is not None else old_meta.get("mode", "bf16_sr_noeco"))
        resolved_bs = int(old_meta.get("block_size", block_size))
        resolved_rounds = int(old_meta.get("philox_rounds", philox_rounds))
        resolved_lut = bool(old_meta.get("use_l1_lut", use_l1_lut))
        resolved_cautious = bool(old_meta.get("use_cautious", use_cautious))
        resolved_c2d = bool(old_meta.get("cautious_2d_only", cautious_2d_only))
        resolved_mnf4 = bool(old_meta.get("m_nf4_sr", m_nf4_sr))
        resolved_emb = bool(old_meta.get("emb_state_fp32", emb_state_fp32))
    else:
        resolved_mode = str(mode if mode is not None else "bf16_sr_noeco")
        resolved_bs = int(block_size)
        resolved_rounds = int(philox_rounds)
        resolved_lut = bool(use_l1_lut)
        resolved_cautious = bool(use_cautious)
        resolved_c2d = bool(cautious_2d_only)
        resolved_mnf4 = bool(m_nf4_sr)
        resolved_emb = bool(emb_state_fp32)

    if resolved_mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode={resolved_mode!r}; expected one of {SUPPORTED_MODES}")

    new_state: dict[Any, dict[str, Any]] = {}
    for pid, st_old in state_dict["state"].items():
        st_new: dict[str, Any] = {}
        for k, v in st_old.items():
            if k == "m" and "exp_avg" not in st_old:
                st_new["exp_avg"] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            elif k == "v" and "exp_avg_sq" not in st_old:
                st_new["exp_avg_sq"] = (
                    v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                )
            else:
                st_new[k] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        new_state[pid] = st_new

    new_groups = copy.deepcopy(state_dict["param_groups"])
    new_meta = {
        "schema_version": ZIPSR_STATE_SCHEMA_VERSION,
        "mode": resolved_mode,
        "block_size": resolved_bs,
        "philox_rounds": resolved_rounds,
        "use_l1_lut": resolved_lut,
        "use_cautious": resolved_cautious,
        "cautious_2d_only": resolved_c2d,
        "m_nf4_sr": resolved_mnf4,
        "emb_state_fp32": resolved_emb,
        "triton_kernel_version": "v3",
    }
    return {"state": new_state, "param_groups": new_groups, "zipsr_meta": new_meta}
