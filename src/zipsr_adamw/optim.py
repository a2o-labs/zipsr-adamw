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
"""Clean-room ZipSR-AdamW optimizer (`Schema v2`, `capturable`, HSDP SR seeds, Triton v3)."""

from __future__ import annotations

import copy
import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import Optimizer

from ._device import (
    get_device_module,
    is_accelerator_tensor,
    is_triton_device,
)
from .controller import DEFAULT_TRANSIENT_FP32_MIN_GA, ZipsrEmb32StepController
from .distributed.ddp_controller import DDPTransientFP32GradController
from .distributed.state_subclass import ZipSRState4Bit, wrap_local_state_for_dtensor
from .grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _name_matches_patterns,
    match_exempt_cautious_param_ids,
    split_zipsr_named_params,
    split_zipsr_param_groups,
)
from .kernels.triton_moe3d import (
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
    moe_expert_state_geometry,
)
from .kernels.triton_v3 import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    _is_compiling,
    launch_zipsr_multitensor_step,
    launch_zipsr_single_step,
    resolve_backend_profile,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from .quant import (
    ADAMW4BIT_BLOCK_SIZE,
    ADAMW4BIT_MIN_NUMEL,
    DEFAULT_PHILOX_ROUNDS,
    DYN4_LEVELS_TUPLE,
    FP32_MAX,
    GUARDED_ABSMAX_EPS,
    NF4_LEVELS_TUPLE,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    dyn4_sr_prob_and_quant_nodiv,
    fp32_to_bf16_sr_u16,
    make_codebook_tensor,
    pack_kahan_i8_rtn,
    pack_uint4,
    philox4x32,
    quantize_nf4_rtn_codes,
    quantize_nf4_sr_codes,
)
from .seed import (
    compute_ddp_sr_step_seed,
    derive_hsdp_sr_seed,
    extract_dtensor_shard_coord,
    to_signed_i64,
)

ZIPSR_STATE_SCHEMA_VERSION: int = 2

SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)

_MODE_TO_INT: dict[str, int] = {
    "fp32_master": WEIGHT_MODE_FP32_MASTER,
    "bf16_sr_noeco": WEIGHT_MODE_BF16_SR_NOECO,
    "bf16_int8_kahan": WEIGHT_MODE_BF16_INT8_KAHAN,
    "bf16_rtn_eco050": WEIGHT_MODE_BF16_RTN_ECO050,
}

_REQUIRED_META_KEYS: tuple[str, ...] = (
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

_STATE_KEY_EXPECTED_DTYPES: dict[str, torch.dtype] = {
    "m_q": torch.uint8,
    "v_q": torch.uint8,
    "m_scale": torch.float32,
    "v_scale": torch.float32,
    "kahan_i8": torch.int8,
    "exp_avg": torch.float32,
    "exp_avg_sq": torch.float32,
    "ema_grad_norm": torch.float32,
    "ema_norm_step": torch.int64,
    "expert_steps": torch.int64,
}


def _validate_group_hparams(group: dict[str, Any]) -> None:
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


def _unwrap_local(t: torch.Tensor) -> torch.Tensor:
    if hasattr(t, "to_local"):
        return t.to_local()
    return t


def _is_zero_lr(lr: float | torch.Tensor) -> bool:
    if isinstance(lr, torch.Tensor):
        if lr.device.type == "cpu":
            return float(lr.item()) == 0.0
        return False
    return float(lr) == 0.0


def _apply_cautious_block128(
    upd: torch.Tensor,
    m_new: torch.Tensor,
    g: torch.Tensor,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> torch.Tensor:
    n_blk = upd.numel() // block_size
    m_2d = m_new.view(n_blk, block_size)
    g_2d = g.view(n_blk, block_size)
    cm = ((m_2d * g_2d) > 0.0).to(dtype=torch.float32)
    act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
    scaled = upd.view(n_blk, block_size) * cm * (float(block_size) / act)
    return scaled.reshape(-1)


class ZipSRAdamW(Optimizer):
    """Masterless BF16 + 4-bit stochastic-rounded AdamW optimizer (`Schema v2`).

    Features:
      - Block-128 `NF4` first moment + preconditioner-space `Dyn4` second moment with SR.
      - Serializable param-group tags (`zipsr_emb`, `zipsr_norm`, `fp32_state`, `cautious_exempt`,
        `param_names`) surviving `state_dict` / `load_state_dict`.
      - Strict `state_dict` Schema v2 validation (`zipsr_meta`) with `load_hparams=False`
        (TorchTitan `#6663`) and `strict_meta=False` (flat DCP resume).
      - `capturable=True` device-side 0-D `step` / `lr` Tensor path with zero `.item()` sync.
      - Zero-step materialization on empty state + `lr == 0.0` (TorchTitan `init_optim_state`).
      - Clean `zero_grad(set_to_none=False)` preserving zeroed `p.grad` while releasing extra
        controller transient FP32 gradient buffers.
      - Optional HSDP/FSDP2/TP/EP deterministic SR seeding via `derive_hsdp_sr_seed`.
    """

    def __init__(
        self,
        params: (
            nn.Module
            | Iterable[torch.Tensor]
            | Iterable[tuple[str, torch.Tensor]]
            | Iterable[dict[str, Any]]
        ),
        lr: float | torch.Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        mode: str = "bf16_sr_noeco",
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        min_numel: int = ADAMW4BIT_MIN_NUMEL,
        use_cautious: bool = True,
        cautious_2d_only: bool = True,
        exempt_cautious_param_ids: set[int] | None = None,
        m_nf4_sr: bool = False,
        emb_state_fp32: bool = False,
        eco_ef_gain: float | None = None,
        eco_ef_cap: float = 0.15,
        philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
        use_triton: bool = True,
        use_l1_lut: bool = True,
        triton_kernel_version: str = "v3",
        triton_num_warps: int | None = None,
        triton_num_stages: int | None = None,
        triton_maxnreg: int | None = None,
        triton_waves_per_eu: int | None = None,
        blocks_per_program: int | None = None,
        mt_max_numel: int | None = None,
        mt_cache_max_entries: int = 128,
        capturable: bool = False,
        global_seed: int = 0,
        sharded_optimizer: bool = False,
        rank: int = 0,
        state_format: str = "packed",
        step_controller: ZipsrEmb32StepController | None = None,
        warn_untagged_params: bool = True,
        expert_chunked_3d: bool = False,
        lazy_expert_step: bool = False,
    ) -> None:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode={mode!r}; expected one of {SUPPORTED_MODES}")
        if int(block_size) != ADAMW4BIT_BLOCK_SIZE:
            raise ValueError(
                f"ZipSRAdamW currently supports block_size={ADAMW4BIT_BLOCK_SIZE} only, got {block_size}"
            )
        if state_format not in ("packed", "subclass", "auto"):
            raise ValueError(
                f"state_format must be 'packed', 'subclass', or 'auto', got {state_format!r}"
            )
        eff_eco_gain = (0.5 if mode == "bf16_rtn_eco050" else 0.0) if eco_ef_gain is None else float(eco_ef_gain)
        # DIFF-1 guard: forbid ECO error-feedback injection in SR-only no-ECO mode.
        if mode == "bf16_sr_noeco" and eff_eco_gain > 0.0:
            raise ValueError(
                f"eco_ef_gain={eff_eco_gain} (> 0.0) is incompatible with mode='bf16_sr_noeco'; "
                "use mode='bf16_rtn_eco050' for ECO feedback or set eco_ef_gain=0.0."
            )
        if float(eco_ef_cap) < 0.0:
            raise ValueError(f"eco_ef_cap must be >= 0.0, got {eco_ef_cap}")

        self.mode = mode
        self.weight_mode = _MODE_TO_INT[mode]
        self.block_size = int(block_size)
        self.min_numel = int(min_numel)
        self.use_cautious = bool(use_cautious)
        self.cautious_2d_only = bool(cautious_2d_only)
        self.exempt_cautious_param_ids = (
            set(exempt_cautious_param_ids) if exempt_cautious_param_ids is not None else set()
        )
        self.m_nf4_sr = bool(m_nf4_sr)
        self.emb_state_fp32 = bool(emb_state_fp32)
        self.eco_ef_gain = eff_eco_gain
        self.eco_ef_cap = float(eco_ef_cap)
        self.philox_rounds = int(philox_rounds)
        self.use_triton = bool(use_triton)
        self.use_l1_lut = bool(use_l1_lut)
        self.triton_kernel_version = str(triton_kernel_version)
        self.triton_num_warps = triton_num_warps
        self.triton_num_stages = int(triton_num_stages) if triton_num_stages is not None else None
        self.triton_maxnreg = triton_maxnreg
        self.triton_waves_per_eu = int(triton_waves_per_eu) if triton_waves_per_eu is not None else None
        self.blocks_per_program: int | None = (
            int(blocks_per_program) if blocks_per_program is not None else None
        )
        self.mt_max_numel = int(mt_max_numel) if mt_max_numel is not None else None
        self._mt_cache_max_entries = max(1, int(mt_cache_max_entries))
        self.capturable = bool(capturable)
        self.global_seed = int(global_seed)
        self.sharded_optimizer = bool(sharded_optimizer)
        self.rank = int(rank)
        self._step_controller = step_controller
        self.expert_chunked_3d = bool(expert_chunked_3d)
        self.lazy_expert_step = bool(lazy_expert_step)

        self._warned_non_multiple_ids: set[int] = set()
        self._warned_dtype_fallback_ids: set[int] = set()
        self._warned_non_contig_ids: set[int] = set()
        self._warned_tp_moe3d_ids: set[int] = set()
        self._warned_dcp_stripped_meta: bool = False
        self._warned_untagged_params: bool = False
        self._fp32_state_decision_cache: dict[int, bool] = {}
        self._param_index_cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        self._mt_cache: OrderedDict[Any, Any] = OrderedDict()
        self._mt_cache_builds: int = 0
        self._transient_grad_overrides: dict[int, torch.Tensor] = {}

        resolved_params: Any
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
                emb_state_fp32=self.emb_state_fp32,
            )
            resolved_params = quant_groups + fp32_groups
        else:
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
                    params_list,
                    lr=lr,
                    weight_decay=weight_decay,
                    betas=betas,
                    eps=eps,
                    promote_embeddings=True,
                    promote_norms=True,
                    emb_state_fp32=self.emb_state_fp32,
                )
                resolved_params = quant_groups + fp32_groups
            else:
                is_raw_tensors = bool(params_list) and all(
                    isinstance(item, torch.Tensor) for item in params_list
                )
                if is_raw_tensors and warn_untagged_params and not self._warned_untagged_params:
                    has_multi = len(params_list) >= 2
                    has_vocab_2d = (
                        len(params_list) == 1
                        and params_list[0].ndim == 2
                        and params_list[0].shape[0] >= 16384
                        and params_list[0].shape[0] >= 4 * params_list[0].shape[1]
                    )
                    if has_multi or has_vocab_2d:
                        self._warned_untagged_params = True
                        warnings.warn(
                            "ZipSRAdamW received raw untagged parameters without zipsr_emb / "
                            "zipsr_norm / cautious_exempt metadata. Pass the nn.Module directly "
                            "(ZipSRAdamW(model)), pass model.named_parameters(), or use "
                            "build_zipsr_adamw(model) for automatic Emb32/LN32 and cautious "
                            "exemptions (pass warn_untagged_params=False to silence).",
                            UserWarning,
                            stacklevel=2,
                        )
                resolved_params = params_list

        defaults: dict[str, Any] = {
            "lr": lr,
            "betas": tuple(float(b) for b in betas),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "capturable": bool(capturable),
        }
        super().__init__(resolved_params, defaults)

        if state_format == "auto":
            has_dtensor = any(
                hasattr(p, "device_mesh") and hasattr(p, "placements")
                for g in self.param_groups
                for p in g["params"]
            )
            self.state_format = "subclass" if has_dtensor else "packed"
        else:
            self.state_format = state_format

        self._rebuild_param_index_cache()
        for g in self.param_groups:
            _validate_group_hparams(g)

    def _rebuild_param_index_cache(self) -> None:
        cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        global_idx = 0
        for group in self.param_groups:
            for local_idx, p in enumerate(group["params"]):
                cache[id(p)] = (group, local_idx, global_idx)
                global_idx += 1
        self._param_index_cache = cache

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        # Preserve serializable `param_names` list aligned with PyTorch 2.14+ group invariants.
        has_named_groups = any("param_names" in g for g in self.param_groups)
        pg_in = dict(param_group)
        orig_names = pg_in.get("param_names")
        if orig_names is None and has_named_groups:
            raw_ps = pg_in.get("params", ())
            ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
            pg_in["params"] = ps_list
            pg_in["param_names"] = [str(getattr(p, "_zipsr_name", "")) for p in ps_list]
        super().add_param_group(pg_in)
        if orig_names is not None:
            self.param_groups[-1]["param_names"] = list(orig_names)
        elif has_named_groups and "param_names" in pg_in:
            self.param_groups[-1]["param_names"] = list(pg_in["param_names"])
        _validate_group_hparams(self.param_groups[-1])
        self._rebuild_param_index_cache()
        self._fp32_state_decision_cache.clear()
        self._mt_cache.clear()

    def _build_meta(self) -> dict[str, Any]:
        ws = int(dist.get_world_size()) if (dist.is_available() and dist.is_initialized()) else 1
        return {
            "schema_version": ZIPSR_STATE_SCHEMA_VERSION,
            "mode": self.mode,
            "block_size": self.block_size,
            "philox_rounds": self.philox_rounds,
            "use_l1_lut": self.use_l1_lut,
            "use_cautious": self.use_cautious,
            "cautious_2d_only": self.cautious_2d_only,
            "m_nf4_sr": self.m_nf4_sr,
            "emb_state_fp32": self.emb_state_fp32,
            "triton_kernel_version": self.triton_kernel_version,
            "expert_chunked_3d": bool(self.expert_chunked_3d),
            "ema_world_size": ws,
        }

    def _validate_meta(self, meta: dict[str, Any]) -> None:
        missing = [k for k in _REQUIRED_META_KEYS if k not in meta]
        if missing:
            raise ValueError(f"Checkpoint zipsr_meta missing required keys: {missing}")
        expected = self._build_meta()
        for key in _REQUIRED_META_KEYS:
            if meta[key] != expected[key]:
                raise ValueError(
                    f"Checkpoint zipsr_meta mismatch on {key!r}: "
                    f"checkpoint={meta[key]!r} vs optimizer={expected[key]!r}"
                )
        if "expert_chunked_3d" in meta and bool(meta["expert_chunked_3d"]) != bool(self.expert_chunked_3d):
            raise ValueError(
                f"Checkpoint zipsr_meta mismatch on 'expert_chunked_3d': "
                f"checkpoint={meta['expert_chunked_3d']!r} vs optimizer={self.expert_chunked_3d!r}"
            )

    def _validate_state_tensor_dtypes(self, state_map: dict[Any, dict[str, Any]]) -> None:
        for pid, st in state_map.items():
            for k, v in st.items():
                if k == "step":
                    continue
                v_local = _unwrap_local(v) if isinstance(v, torch.Tensor) else v
                if isinstance(v_local, ZipSRState4Bit):
                    if v_local.codes.dtype is not torch.uint8 or v_local.scale.dtype is not torch.float32:
                        raise ValueError(
                            f"Invalid ZipSRState4Bit internal dtypes for param {pid}[{k}]: "
                            f"codes={v_local.codes.dtype}, scale={v_local.scale.dtype}"
                        )
                    continue
                expected = _STATE_KEY_EXPECTED_DTYPES.get(k)
                if expected is not None and isinstance(v_local, torch.Tensor) and v_local.dtype != expected:
                    raise ValueError(
                        f"State dtype mismatch for param {pid}[{k}]: "
                        f"got {v_local.dtype}, expected {expected}"
                    )

    def state_dict(self) -> dict[str, Any]:
        """Return Schema v2 `state_dict` preserving exact dtypes and invoking PyTorch hooks."""
        sd = super().state_dict()
        # Restore exact tensor dtypes if PyTorch cloned anything unexpectedly; preserve references.
        meta = self._build_meta()
        sd["zipsr_meta"] = meta
        ws = int(meta["ema_world_size"])
        pid_to_shape: dict[Any, tuple[int, ...]] = {}
        for g_live, g_saved in zip(self.param_groups, sd.get("param_groups", []), strict=False):
            for p_live, pid_saved in zip(g_live.get("params", ()), g_saved.get("params", ()), strict=False):
                p_loc_s = _unwrap_local(p_live)
                raw_log_sh = getattr(p_live, "_zipsr_logical_shape", None)
                if p_loc_s.numel() == 0 and raw_log_sh:
                    pid_to_shape[pid_saved] = tuple(int(d) for d in raw_log_sh)
                else:
                    pid_to_shape[pid_saved] = tuple(int(d) for d in p_loc_s.shape)
        for pid, st in list(sd.get("state", {}).items()):
            if not isinstance(st, dict):
                continue
            needs_copy = False
            st_copy = st
            if "ema_grad_norm" in st and "ema_world_size" not in st:
                st_copy = dict(st_copy)
                st_copy["ema_world_size"] = ws
                needs_copy = True
            cur_ps = st_copy.get("param_shape")
            if (
                "m_q" in st_copy
                and (cur_ps is None or tuple(int(d) for d in cur_ps) == (0,))
                and pid in pid_to_shape
            ):
                if not needs_copy:
                    st_copy = dict(st_copy)
                    needs_copy = True
                st_copy["param_shape"] = pid_to_shape[pid]
            if needs_copy:
                sd["state"][pid] = st_copy
        return sd

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
        allow_dcp_stripped: bool = True,
        _map_device: torch.device | None = None,
    ) -> None:
        """Load a Schema v2 checkpoint with fail-closed validation and dtype/shape preservation.

        Args:
            state_dict: Checkpoint dictionary returned by `state_dict()` or PyTorch DCP.
            load_hparams: If False, preserve live `param_groups` hyperparameters (`lr`,
                `weight_decay`, `betas`, `eps`, `capturable`) per TorchTitan `#6663`.
            strict_meta: If True and `zipsr_meta` is present, fail closed on any header mismatch.
                When `zipsr_meta` is absent (e.g., stripped by PyTorch DCP `get_state_dict`),
                `allow_dcp_stripped=True` emits a single `UserWarning` and proceeds with strict
                dtype, shape, and `block_size` checks; pass `allow_dcp_stripped=False` to reject
                missing headers outright.
            allow_dcp_stripped: Compatibility flag permitting DCP-stripped dicts lacking
                top-level `zipsr_meta` while still rejecting tampered/mismatched headers.
        """
        meta = state_dict.get("zipsr_meta")
        ema_ws: Any = None
        if meta is None:
            if strict_meta and not allow_dcp_stripped:
                raise ValueError(
                    "Checkpoint is missing required 'zipsr_meta' header (Schema v2)."
                )
            if strict_meta and allow_dcp_stripped and not self._warned_dcp_stripped_meta:
                self._warned_dcp_stripped_meta = True
                warnings.warn(
                    "Checkpoint is missing top-level 'zipsr_meta' (likely stripped by PyTorch DCP "
                    "get_state_dict); proceeding with tensor dtype/shape/block_size validation. "
                    "Pass allow_dcp_stripped=False to fail closed on missing headers.",
                    UserWarning,
                    stacklevel=2,
                )
            saved_st_scan = state_dict.get("state", {})
            if isinstance(saved_st_scan, dict):
                for _st_v in saved_st_scan.values():
                    if isinstance(_st_v, dict) and _st_v.get("ema_world_size") is not None:
                        ema_ws = _st_v.get("ema_world_size")
                        break
        else:
            if not isinstance(meta, dict):
                raise ValueError(f"zipsr_meta must be a dict, got {type(meta).__name__}")
            if strict_meta:
                self._validate_meta(meta)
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
                stacklevel=2,
            )

        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} param groups, "
                f"expected {len(self.param_groups)}"
            )
        param_lens = [len(g["params"]) for g in self.param_groups]
        saved_lens = [len(g["params"]) for g in saved_groups]
        if param_lens != saved_lens:
            raise ValueError(
                f"loaded state dict param_group sizes {saved_lens} do not match live {param_lens}"
            )

        id_map: dict[Any, nn.Parameter] = {}
        for g_live, g_saved in zip(self.param_groups, saved_groups, strict=True):
            for p_live, p_saved_id in zip(g_live["params"], g_saved["params"], strict=True):
                id_map[p_saved_id] = p_live

        saved_state = state_dict["state"]
        self._validate_state_tensor_dtypes(saved_state)

        new_state: dict[nn.Parameter, dict[str, Any]] = {}
        for saved_pid, st_dict in saved_state.items():
            p_live = id_map.get(saved_pid)
            if p_live is None:
                continue
            p_local = _unwrap_local(p_live)
            raw_log_sh = getattr(p_live, "_zipsr_logical_shape", None)
            if p_local.numel() == 0 and raw_log_sh:
                logical_shape = tuple(int(d) for d in raw_log_sh)
            else:
                logical_shape = tuple(int(d) for d in p_local.shape)
            p_numel = int(math.prod(logical_shape))
            target_dev = p_local.device if _map_device is None else torch.device(_map_device)
            cached_info = self._param_index_cache.get(id(p_live))
            live_group = cached_info[0] if cached_info is not None else None
            is_cap = self.capturable or bool(live_group.get("capturable", False) if live_group is not None else False)
            loaded_entry: dict[str, Any] = {}
            for k, v in st_dict.items():
                if k == "step":
                    if isinstance(v, torch.Tensor):
                        if is_cap:
                            loaded_entry["step"] = v.to(device=target_dev, dtype=torch.float32).clone().reshape(())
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
                    v_local = _unwrap_local(v)
                    if isinstance(v_local, ZipSRState4Bit):
                        if v_local.block_size != self.block_size:
                            raise ValueError(
                                f"State block_size mismatch for param {saved_pid}[{k}]: "
                                f"got {v_local.block_size}, expected {self.block_size}"
                            )
                        if tuple(v_local._shape) != logical_shape:
                            raise ValueError(
                                f"State shape mismatch for param {saved_pid}[{k}]: "
                                f"got {tuple(v_local._shape)}, expected {logical_shape}"
                            )
                        loaded_entry[k] = v.to(device=target_dev, dtype=v_local.dtype).clone()
                    else:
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
                            exp_sh = (n_e, b_e, self.block_size // 2)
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
                        elif k in ("m_scale", "v_scale") and v_local.numel() * self.block_size != p_numel:
                            raise ValueError(
                                f"State block_size/shape mismatch for param {saved_pid}[{k}]: "
                                f"got {v_local.numel()} scales for numel={p_numel}, block_size={self.block_size}"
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
                        expected_dt = _STATE_KEY_EXPECTED_DTYPES.get(k, v_local.dtype)
                        loaded_entry[k] = v.to(device=target_dev, dtype=expected_dt).clone()
                else:
                    loaded_entry[k] = copy.deepcopy(v)
            new_state[p_live] = loaded_entry

        self.state.clear()
        for p_live, st_entry in new_state.items():
            self.state[p_live] = st_entry

        if load_hparams:
            for g_live, g_saved in zip(self.param_groups, saved_groups, strict=True):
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
                _validate_group_hparams(g_live)

        self._fp32_state_decision_cache.clear()
        self._mt_cache.clear()

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear native gradients and release controller transient FP32 buffers.

        When `set_to_none=False`, allocated `p.grad` tensors are zeroed in-place and preserved,
        while extra transient `_fp32_grads` buffers on the attached controller are released.
        """
        super().zero_grad(set_to_none=set_to_none)
        if self._step_controller is not None:
            self._step_controller.release_transient_grads(clear_native_grads=set_to_none)

    def _effective_weight_mode(self, p_local: torch.Tensor) -> int:
        """Keep full 23-bit mantissa precision for non-BF16 (e.g. FP32) parameters (`P0-04`)."""
        if p_local.dtype != torch.bfloat16:
            return WEIGHT_MODE_FP32_MASTER
        return self.weight_mode

    def _should_use_moe3d(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.expert_chunked_3d:
            return False
        p_local = _unwrap_local(p)
        if p_local.ndim not in (3, 4):
            return False
        if math.prod(p_local.shape[1:]) < self.block_size:
            return False
        if hasattr(p, "placements"):
            for pl in p.placements:  # type: ignore[attr-defined]
                if type(pl).__name__ == "Shard" and int(pl.dim) != 0:
                    pid = id(p)
                    if pid not in self._warned_tp_moe3d_ids:
                        self._warned_tp_moe3d_ids.add(pid)
                        warnings.warn(
                            f"MoE3D expert-chunked state requires Shard(0) along expert dim 0, "
                            f"got {pl!r}; falling back to dense/FP32 per-shard state.",
                            UserWarning,
                            stacklevel=3,
                        )
                    return False
        if "is_moe_grouped" in group:
            return bool(group["is_moe_grouped"])
        return True

    def _should_use_fp32_state(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        pid = id(p)
        is_registered = pid in self._param_index_cache
        if is_registered:
            cached = self._fp32_state_decision_cache.get(pid)
            if cached is not None:
                return cached
        p_local = _unwrap_local(p)
        decision = False
        if bool(group.get("fp32_state", False)):
            decision = True
        elif self.emb_state_fp32 and bool(group.get("zipsr_emb", False)):
            decision = True
        elif p_local.ndim < 2:
            # 1D norms/biases always use FP32 optimizer state even when hidden_size >= 4096.
            decision = True
        elif int(p.numel()) == 0:
            decision = True
        elif self._should_use_moe3d(p, group) and int(p.numel()) >= self.min_numel:
            # Tail-masked 3D/4D grouped experts isolate block-128 scales per expert instead of flat fallback.
            decision = False
        elif int(p.numel()) < self.min_numel:
            # Use global p.numel() so uneven FSDP2/DTensor shards agree on state type across ranks.
            decision = True
        else:
            # Pure analytical, zero-collective alignment check (prevents uneven-shard hangs & 2->4 DCP crashes).
            g_shape = tuple(int(s) for s in p.shape)
            if hasattr(p, "device_mesh") and hasattr(p, "placements"):
                unaligned = (int(p.numel()) % self.block_size) != 0
                for pl in p.placements:  # type: ignore[attr-defined]
                    if type(pl).__name__ == "Shard":
                        s_dim = int(pl.dim)
                        other_prod = math.prod(g_shape[:s_dim] + g_shape[s_dim + 1 :]) if len(g_shape) > 1 else 1
                        if (other_prod % self.block_size) != 0:
                            unaligned = True
                            break
                if unaligned:
                    if pid not in self._warned_non_multiple_ids:
                        self._warned_non_multiple_ids.add(pid)
                        warnings.warn(
                            f"DTensor shape={g_shape} with placements={p.placements!r} is not "  # type: ignore[attr-defined]
                            f"topology-invariantly divisible by block_size={self.block_size}; "
                            "falling back to FP32 optimizer state.",
                            UserWarning,
                            stacklevel=3,
                        )
                    decision = True
            else:
                n_local = int(p_local.numel())
                if (n_local % self.block_size) != 0:
                    if pid not in self._warned_non_multiple_ids:
                        self._warned_non_multiple_ids.add(pid)
                        warnings.warn(
                            f"Parameter with numel={n_local} (>= {self.min_numel}) is not divisible by "
                            f"block_size={self.block_size}; falling back to FP32 optimizer state.",
                            UserWarning,
                            stacklevel=3,
                        )
                    decision = True
        if is_registered:
            self._fp32_state_decision_cache[pid] = decision
        return decision

    def _should_apply_cautious(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.use_cautious:
            return False
        if bool(group.get("cautious_exempt", False)):
            return False
        if id(p) in self.exempt_cautious_param_ids:
            return False
        p_local = _unwrap_local(p)
        if self.cautious_2d_only and p_local.ndim < 2:
            return False
        return True

    def _derive_seed(
        self,
        p: torch.Tensor,
        group: dict[str, Any],
        p_idx: int,
        global_p_idx: int,
        step_int: int,
    ) -> int:
        """Derive full 64-bit unsigned seed (`k0, k1` both populated; zero 31-bit folding)."""
        names = group.get("param_names")
        fqn = names[p_idx] if (names is not None and p_idx < len(names)) else f"p{global_p_idx}"
        shard_coord = extract_dtensor_shard_coord(p)
        if shard_coord or self.global_seed != 0:
            return derive_hsdp_sr_seed(self.global_seed, step_int, fqn, shard_coord)
        return compute_ddp_sr_step_seed(
            step_int,
            global_p_idx,
            rank=self.rank,
            sharded_optimizer=self.sharded_optimizer,
        )

    def _init_param_state(
        self,
        p: torch.Tensor,
        group: dict[str, Any],
        *,
        use_fp32_state: bool,
        capturable: bool,
    ) -> dict[str, Any]:
        p_local = _unwrap_local(p)
        dev = p_local.device
        eff_mode = self._effective_weight_mode(p_local)
        step_val: int | torch.Tensor = (
            torch.zeros((), dtype=torch.float32, device=dev) if capturable else 0
        )
        if use_fp32_state:
            ea_loc = torch.zeros_like(p_local, dtype=torch.float32)
            es_loc = torch.zeros_like(p_local, dtype=torch.float32)
            if hasattr(p, "device_mesh") and hasattr(p, "placements"):
                from torch.distributed.tensor import DTensor

                ea_val: torch.Tensor = DTensor.from_local(
                    ea_loc,
                    device_mesh=p.device_mesh,  # type: ignore[attr-defined]
                    placements=p.placements,  # type: ignore[attr-defined]
                    run_check=False,
                    shape=p.shape,
                    stride=p.stride(),
                ).to(p.device)
                es_val: torch.Tensor = DTensor.from_local(
                    es_loc,
                    device_mesh=p.device_mesh,  # type: ignore[attr-defined]
                    placements=p.placements,  # type: ignore[attr-defined]
                    run_check=False,
                    shape=p.shape,
                    stride=p.stride(),
                ).to(p.device)
            else:
                ea_val = ea_loc
                es_val = es_loc
            st_fp32: dict[str, Any] = {
                "step": step_val,
                "exp_avg": ea_val,
                "exp_avg_sq": es_val,
            }
            if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN and p_local.dtype == torch.bfloat16:
                if hasattr(p, "device_mesh") and hasattr(p, "placements"):
                    from torch.distributed.tensor import DTensor

                    k_loc = torch.zeros(p_local.shape, dtype=torch.int8, device=dev)
                    st_fp32["kahan_i8"] = DTensor.from_local(
                        k_loc,
                        device_mesh=p.device_mesh,  # type: ignore[attr-defined]
                        placements=p.placements,  # type: ignore[attr-defined]
                        run_check=False,
                        shape=p.shape,
                        stride=p.stride(),
                    ).to(p.device)
                else:
                    st_fp32["kahan_i8"] = torch.zeros(p_local.numel(), dtype=torch.int8, device=dev)
            return st_fp32
        if self._should_use_moe3d(p, group):
            moe_st = init_moe3d_expert_state(p_local, weight_mode=eff_mode, device=dev)
            if hasattr(p, "device_mesh") and hasattr(p, "placements"):
                from torch.distributed.tensor import DTensor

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
                        g_stride_list = [1] * len(g_shape)
                        for d_i in range(len(g_shape) - 2, -1, -1):
                            g_stride_list[d_i] = g_stride_list[d_i + 1] * g_shape[d_i + 1]
                        moe_st[mk] = DTensor.from_local(
                            mt,
                            device_mesh=p.device_mesh,  # type: ignore[attr-defined]
                            placements=p.placements,  # type: ignore[attr-defined]
                            run_check=False,
                            shape=torch.Size(g_shape),
                            stride=tuple(g_stride_list),
                        ).to(p.device)
            moe_st["step"] = step_val
            return moe_st
        numel = p_local.numel()
        n_blk = numel // self.block_size
        st: dict[str, Any] = {"step": step_val}
        if self.state_format == "subclass":
            m_sub = ZipSRState4Bit.zeros(
                p_local.shape, kind="nf4", device=dev, dtype=torch.float32, block_size=self.block_size
            )
            v_sub = ZipSRState4Bit.zeros(
                p_local.shape, kind="dyn4", device=dev, dtype=torch.float32, block_size=self.block_size
            )
            st["exp_avg"] = wrap_local_state_for_dtensor(m_sub, p)
            st["exp_avg_sq"] = wrap_local_state_for_dtensor(v_sub, p)
        else:
            st["m_q"] = torch.full((numel // 2,), 0x77, dtype=torch.uint8, device=dev)
            st["m_scale"] = torch.full((n_blk,), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev)
            st["v_q"] = torch.zeros(numel // 2, dtype=torch.uint8, device=dev)
            st["v_scale"] = torch.full((n_blk,), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev)
        if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
            if hasattr(p, "device_mesh") and hasattr(p, "placements"):
                from torch.distributed.tensor import DTensor

                k_loc = torch.zeros(p_local.shape, dtype=torch.int8, device=dev)
                st["kahan_i8"] = DTensor.from_local(
                    k_loc,
                    device_mesh=p.device_mesh,  # type: ignore[attr-defined]
                    placements=p.placements,  # type: ignore[attr-defined]
                    run_check=False,
                    shape=p.shape,
                    stride=p.stride(),
                ).to(p.device)
            else:
                st["kahan_i8"] = torch.zeros(numel, dtype=torch.int8, device=dev)
        return st

    def _writeback_bf16_policy(
        self,
        p_local: torch.Tensor,
        w_flat: torch.Tensor,
        upd: torch.Tensor,
        m_new: torch.Tensor,
        g_flat: torch.Tensor,
        den: torch.Tensor,
        st: dict[str, Any],
        *,
        lr_f: float | torch.Tensor,
        bc1: float | torch.Tensor,
        decay: float | torch.Tensor,
        eff_mode: int,
        base_seed: int,
        step_counter: int | torch.Tensor,
        lr_sc_dev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply mode-specific weight writeback (FP32 master / BF16 SR / Kahan / bounded ECO)."""
        keep_mask = (lr_sc_dev > 0.0) if lr_sc_dev is not None else None
        is_lr_t = isinstance(lr_f, torch.Tensor)
        nz_lr = (lr_f != 0.0) if is_lr_t else (float(lr_f) != 0.0)

        def _ideal(w_base: torch.Tensor) -> torch.Tensor:
            w_dec = w_base * decay
            if is_lr_t:
                return torch.where(nz_lr, w_dec - lr_f * upd, w_dec)  # type: ignore[arg-type]
            return (w_dec - lr_f * upd) if nz_lr else w_dec

        if eff_mode == WEIGHT_MODE_FP32_MASTER:
            w_ideal = _ideal(w_flat)
            w_out = w_ideal.to(dtype=p_local.dtype).view_as(p_local)
            p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
            return m_new

        if eff_mode == WEIGHT_MODE_BF16_SR_NOECO:
            w_ideal = _ideal(w_flat)
            n_el = w_ideal.numel()
            pair_offs = torch.arange((n_el + 1) // 2, device=w_ideal.device, dtype=torch.int64)
            r0, _r1, _r2, _r3 = philox4x32(
                base_seed, pair_offs, step_counter=step_counter, n_rounds=self.philox_rounds
            )
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
            w_out = fp32_to_bf16_sr_u16(w_ideal, r16).to(dtype=p_local.dtype).view_as(p_local)
            p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
            return m_new

        if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
            k_buf = st.get("kahan_i8")
            if k_buf is None:
                k_buf = torch.zeros(w_flat.numel(), dtype=torch.int8, device=w_flat.device)
                st["kahan_i8"] = k_buf
            k_flat = _unwrap_local(k_buf).reshape(-1)
            if not is_lr_t and float(lr_f) == 0.0 and float(decay) == 1.0:
                return m_new
            k_prev = k_flat.to(dtype=torch.float32)
            w_eff = w_flat + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_flat)
            w_ideal = _ideal(w_eff)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_bf16_f32 = w_bf16.to(dtype=torch.float32)
            k_new = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))
            if is_lr_t:
                zero_noop = (lr_f == 0.0) & (decay == 1.0)  # type: ignore[operator]
                eff_keep = (~zero_noop) if keep_mask is None else (keep_mask & (~zero_noop))
                k_flat.copy_(torch.where(eff_keep, k_new, k_flat))
                w_out = w_bf16.to(dtype=p_local.dtype).view_as(p_local)
                p_local.copy_(torch.where(eff_keep.view_as(p_local), w_out, p_local))
            else:
                k_flat.copy_(torch.where(keep_mask, k_new, k_flat) if keep_mask is not None else k_new)
                w_out = w_bf16.to(dtype=p_local.dtype).view_as(p_local)
                p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
            return m_new

        # WEIGHT_MODE_BF16_RTN_ECO050
        w_ideal = _ideal(w_flat)
        w_bf16 = w_ideal.to(dtype=torch.bfloat16)
        w_out = w_bf16.to(dtype=p_local.dtype).view_as(p_local)
        p_local.copy_(torch.where(keep_mask, w_out, p_local) if keep_mask is not None else w_out)
        inv_lr = (
            1.0 / torch.clamp(lr_f, min=1e-8)
            if is_lr_t
            else 1.0 / max(float(lr_f), 1e-8)
        )
        fb = self.eco_ef_gain * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr
        if is_lr_t:
            fb = torch.where(nz_lr, fb, torch.zeros_like(fb))  # type: ignore[arg-type]
        elif not nz_lr:
            fb = torch.zeros_like(fb)
        cap = torch.maximum(m_new.abs(), g_flat.abs()) * self.eco_ef_cap
        m_out = m_new + torch.clamp(fb, min=-cap, max=cap)
        if keep_mask is not None:
            return torch.where(keep_mask, m_out, m_new)
        if is_lr_t:
            return torch.where(nz_lr, m_out, m_new)  # type: ignore[arg-type]
        return m_out if nz_lr else m_new

    def _step_fp32_state_param(
        self,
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
        use_cautious: bool,
        base_seed: int = 0,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        m = _unwrap_local(st["exp_avg"])
        v = _unwrap_local(st["exp_avg_sq"])
        g_f32 = g_local.to(dtype=torch.float32)
        lr_sc_dev = (
            lr_scale.to(device=p_local.device, dtype=torch.float32).reshape(())
            if lr_scale is not None
            else None
        )

        use_tensor_step = capturable or (lr_sc_dev is not None)
        if use_tensor_step:
            step_t = st["step"]
            if not isinstance(step_t, torch.Tensor):
                step_t = torch.tensor(float(step_t), dtype=torch.float32, device=p_local.device)
                st["step"] = step_t
            step_inc: float | torch.Tensor = (
                (lr_sc_dev > 0.0).to(dtype=torch.float32) if lr_sc_dev is not None else 1.0
            )
            step_t.add_(step_inc)
            bc1: float | torch.Tensor = 1.0 - (b1 ** step_t)
            bc2: float | torch.Tensor = 1.0 - (b2 ** step_t)
            inv_sqrt_bc2: float | torch.Tensor = torch.rsqrt(torch.clamp(bc2, min=1e-30))
            lr_t: float | torch.Tensor = (
                lr.to(device=p_local.device, dtype=torch.float32)
                if isinstance(lr, torch.Tensor)
                else float(lr)
            )
            step_counter: int | torch.Tensor = step_t
        else:
            prev_s = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
            step_next = prev_s + 1
            st["step"] = step_next
            bc1 = 1.0 - (b1 ** step_next)
            bc2 = 1.0 - (b2 ** step_next)
            inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
            lr_t = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
            step_counter = step_next

        if lr_sc_dev is not None:
            lr_t = lr_t * lr_sc_dev
            keep_mask = lr_sc_dev > 0.0
            m_next = b1 * m + (1.0 - b1) * g_f32
            v_next = b2 * v + (1.0 - b2) * (g_f32 * g_f32)
            m.copy_(torch.where(keep_mask, m_next, m))
            v.copy_(torch.where(keep_mask, v_next, v))
        else:
            m.mul_(b1).add_(g_f32, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g_f32, g_f32, value=1.0 - b2)
        den = torch.sqrt(torch.clamp(v, min=0.0)) * inv_sqrt_bc2 + eps
        upd = (m / (bc1 if not isinstance(bc1, torch.Tensor) else torch.clamp(bc1, min=1e-30))) / den
        if use_cautious and upd.numel() >= self.block_size and upd.numel() % self.block_size == 0:
            upd = _apply_cautious_block128(upd.reshape(-1), m.reshape(-1), g_f32.reshape(-1)).view_as(upd)

        eff_mode = self._effective_weight_mode(p_local)
        decay: float | torch.Tensor = 1.0 - lr_t * wd
        if eff_mode == WEIGHT_MODE_FP32_MASTER:
            w = p_local.to(dtype=torch.float32)
            if wd != 0.0:
                w = w * decay
            if isinstance(lr_t, torch.Tensor):
                w = torch.where(lr_t != 0.0, w - lr_t * upd, w)
            elif float(lr_t) != 0.0:
                w = w - lr_t * upd
            w_out = w.to(dtype=p_local.dtype)
            p_local.copy_(torch.where(lr_sc_dev > 0.0, w_out, p_local) if lr_sc_dev is not None else w_out)
        else:
            m_store = self._writeback_bf16_policy(
                p_local,
                p_local.reshape(-1).to(dtype=torch.float32),
                upd.reshape(-1),
                m.reshape(-1),
                g_f32.reshape(-1),
                den.reshape(-1),
                st,
                lr_f=lr_t,
                bc1=bc1,
                decay=decay,
                eff_mode=eff_mode,
                base_seed=base_seed,
                step_counter=step_counter,
                lr_sc_dev=lr_sc_dev,
            )
            if eff_mode == WEIGHT_MODE_BF16_RTN_ECO050:
                m.copy_(m_store.view_as(m))

    def _step_quant_cpu_or_eager(
        self,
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
        use_cautious: bool,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        numel = p_local.numel()
        n_blk = numel // self.block_size
        dev = p_local.device
        eff_mode = self._effective_weight_mode(p_local)
        lr_sc_dev = (
            lr_scale.to(device=dev, dtype=torch.float32).reshape(())
            if lr_scale is not None
            else None
        )

        use_tensor_step = capturable or (lr_sc_dev is not None)
        if use_tensor_step:
            step_t = st["step"]
            if not isinstance(step_t, torch.Tensor):
                step_t = torch.tensor(float(step_t), dtype=torch.float32, device=dev)
                st["step"] = step_t
            step_inc: float | torch.Tensor = (
                (lr_sc_dev > 0.0).to(dtype=torch.float32) if lr_sc_dev is not None else 1.0
            )
            step_t.add_(step_inc)
            bc1: float | torch.Tensor = 1.0 - (b1 ** step_t)
            bc2: float | torch.Tensor = 1.0 - (b2 ** step_t)
            inv_bc1: float | torch.Tensor = 1.0 / torch.clamp(bc1, min=1e-30)
            inv_sqrt_bc2: float | torch.Tensor = torch.rsqrt(torch.clamp(bc2, min=1e-30))
            lr_f: float | torch.Tensor = (
                lr.to(device=dev, dtype=torch.float32)
                if isinstance(lr, torch.Tensor)
                else torch.tensor(float(lr), dtype=torch.float32, device=dev)
            )
            if lr_sc_dev is not None:
                lr_f = lr_f * lr_sc_dev
            is_first_step = False
            step_counter: int | torch.Tensor = step_t
        else:
            prev_step = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
            is_first_step = prev_step == 0
            step_next = prev_step + 1
            st["step"] = step_next
            bc1 = 1.0 - (b1 ** step_next)
            bc2 = 1.0 - (b2 ** step_next)
            inv_bc1 = 1.0 / max(bc1, 1e-30)
            inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
            lr_f = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
            step_counter = step_next

        if self.state_format == "subclass":
            m_obj = _unwrap_local(st["exp_avg"])
            v_obj = _unwrap_local(st["exp_avg_sq"])
            m_q, m_scale = m_obj.codes, m_obj.scale
            v_q, v_scale = v_obj.codes, v_obj.scale
        else:
            m_q, m_scale = st["m_q"], st["m_scale"]
            v_q, v_scale = st["v_q"], st["v_scale"]

        w_flat = p_local.reshape(-1).to(dtype=torch.float32)
        g_flat = g_local.reshape(-1).to(dtype=torch.float32)

        if is_first_step:
            m_prev = torch.zeros_like(w_flat)
            v_prev = torch.zeros_like(w_flat)
        else:
            nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, dev)
            dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
            m_prev = dequantize_table_block128(m_q, m_scale, nf4_tbl, numel, block_size=self.block_size)
            v_prev = dequantize_table_block128(v_q, v_scale, dyn4_tbl, numel, block_size=self.block_size)
            if use_tensor_step:
                is_first_mask = (step_t <= 1.5).to(dtype=torch.float32)
                m_prev = m_prev * (1.0 - is_first_mask)
                v_prev = v_prev * (1.0 - is_first_mask)

        m_new = b1 * m_prev + (1.0 - b1) * g_flat
        v_new = b2 * v_prev + (1.0 - b2) * (g_flat * g_flat)
        if lr_sc_dev is not None:
            keep_mask = lr_sc_dev > 0.0
            m_new = torch.where(keep_mask, m_new, m_prev)
            v_new = torch.where(keep_mask, v_new, v_prev)
        v_pos = torch.clamp(v_new, min=0.0)
        sqrt_v_bc2 = torch.sqrt(v_pos) * inv_sqrt_bc2
        den = sqrt_v_bc2 + eps
        inv_den = 1.0 / den
        upd = (m_new * inv_bc1) * inv_den

        if use_cautious:
            upd = _apply_cautious_block128(upd, m_new, g_flat, block_size=self.block_size)

        pair_offs = torch.arange(numel // 2, device=dev, dtype=torch.int64)
        r0, r1, r2, r3 = philox4x32(
            base_seed, pair_offs, step_counter=step_counter, n_rounds=self.philox_rounds
        )
        decay = 1.0 - lr_f * wd
        is_lr_t = isinstance(lr_f, torch.Tensor)
        nz_lr = (lr_f != 0.0) if is_lr_t else (float(lr_f) != 0.0)

        def _ideal_q(w_base: torch.Tensor) -> torch.Tensor:
            w_dec = w_base * decay
            if is_lr_t:
                return torch.where(nz_lr, w_dec - lr_f * upd, w_dec)  # type: ignore[arg-type]
            return (w_dec - lr_f * upd) if nz_lr else w_dec

        if eff_mode == WEIGHT_MODE_FP32_MASTER:
            w_ideal = _ideal_q(w_flat)
            w_out = w_ideal.to(dtype=p_local.dtype)
            m_store = m_new
        elif eff_mode == WEIGHT_MODE_BF16_SR_NOECO:
            w_ideal = _ideal_q(w_flat)
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
            w_out = fp32_to_bf16_sr_u16(w_ideal, r16).to(dtype=p_local.dtype)
            m_store = m_new
        elif eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
            k_buf = st.get("kahan_i8")
            if k_buf is None:
                k_buf = torch.zeros(numel, dtype=torch.int8, device=dev)
                st["kahan_i8"] = k_buf
            k_flat = _unwrap_local(k_buf).reshape(-1)
            if not is_lr_t and float(lr_f) == 0.0 and float(wd) == 0.0:
                w_out = w_flat.to(dtype=p_local.dtype)
            else:
                k_prev = k_flat.to(dtype=torch.float32)
                w_eff = w_flat + (k_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(w_flat)
                w_ideal = _ideal_q(w_eff)
                w_bf16 = w_ideal.to(dtype=torch.bfloat16)
                w_bf16_f32 = w_bf16.to(dtype=torch.float32)
                k_new = pack_kahan_i8_rtn(w_ideal - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32))
                if is_lr_t:
                    zero_noop = (lr_f == 0.0) & (decay == 1.0)  # type: ignore[operator]
                    eff_keep = (~zero_noop) if lr_sc_dev is None else ((lr_sc_dev > 0.0) & (~zero_noop))
                    k_flat.copy_(torch.where(eff_keep, k_new, k_flat))
                    w_out = torch.where(eff_keep, w_bf16.to(dtype=p_local.dtype), w_flat.to(dtype=p_local.dtype))
                else:
                    if lr_sc_dev is not None:
                        k_flat.copy_(torch.where(lr_sc_dev > 0.0, k_new, k_flat))
                    else:
                        k_flat.copy_(k_new)
                    w_out = w_bf16.to(dtype=p_local.dtype)
            m_store = m_new
        else:  # WEIGHT_MODE_BF16_RTN_ECO050
            w_ideal = _ideal_q(w_flat)
            w_bf16 = w_ideal.to(dtype=torch.bfloat16)
            w_out = w_bf16.to(dtype=p_local.dtype)
            inv_lr = (
                1.0 / torch.clamp(lr_f, min=1e-8)
                if is_lr_t
                else 1.0 / max(float(lr_f), 1e-8)
            )
            fb = self.eco_ef_gain * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr
            if is_lr_t:
                fb = torch.where(nz_lr, fb, torch.zeros_like(fb))  # type: ignore[arg-type]
            elif not nz_lr:
                fb = torch.zeros_like(fb)
            cap = torch.maximum(m_new.abs(), g_flat.abs()) * self.eco_ef_cap
            m_eco = m_new + torch.clamp(fb, min=-cap, max=cap)
            if lr_sc_dev is not None:
                m_store = torch.where(lr_sc_dev > 0.0, m_eco, m_new)
            elif is_lr_t:
                m_store = torch.where(nz_lr, m_eco, m_new)  # type: ignore[arg-type]
            else:
                m_store = m_eco if nz_lr else m_new

        if lr_sc_dev is not None:
            keep_mask = lr_sc_dev > 0.0
            p_local.copy_(torch.where(keep_mask, w_out.view_as(p_local), p_local))
        else:
            p_local.copy_(w_out.view_as(p_local))

        m_2d = m_store.view(n_blk, self.block_size)
        v_2d = v_pos.view(n_blk, self.block_size)
        # Clamp block scales to [GUARDED_ABSMAX_EPS, FP32_MAX] to block Inf -> NaN contagion (P2-01).
        m_sc_new = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
        v_sc_new = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
        inv_m_sc = (1.0 / m_sc_new).view(n_blk, 1)
        inv_v_sc = (1.0 / v_sc_new).view(n_blk, 1)
        scale_sqrt_bc2 = (torch.sqrt(v_sc_new) * inv_sqrt_bc2).view(n_blk, 1)
        inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)

        if self.m_nf4_sr:
            um = (
                torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1)
                .reshape(n_blk, self.block_size)
                .to(dtype=torch.float32)
                * 1.52587890625e-05
            )
            q_m = quantize_nf4_sr_codes(m_2d, inv_m_sc, um)
        else:
            q_m = quantize_nf4_rtn_codes(m_2d, inv_m_sc)

        uv = (
            torch.stack(((r1 >> 8) & 0xFFFFFF, (r2 >> 8) & 0xFFFFFF), dim=1)
            .reshape(n_blk, self.block_size)
            .to(dtype=torch.float32)
            * 5.960464477539063e-08
        )
        q_v, _ = dyn4_sr_prob_and_quant_nodiv(
            v_2d,
            sqrt_v_bc2.view(n_blk, self.block_size),
            inv_den.view(n_blk, self.block_size),
            inv_v_sc,
            scale_sqrt_bc2,
            inv_scale_sqrt_bc2,
            eps,
            uv,
        )
        m_q_new = pack_uint4(q_m)
        v_q_new = pack_uint4(q_v)
        if lr_sc_dev is not None:
            keep_mask = lr_sc_dev > 0.0
            m_q.copy_(torch.where(keep_mask, m_q_new, m_q))
            v_q.copy_(torch.where(keep_mask, v_q_new, v_q))
            m_scale.copy_(torch.where(keep_mask, m_sc_new, m_scale))
            v_scale.copy_(torch.where(keep_mask, v_sc_new, v_scale))
        else:
            m_q.copy_(m_q_new)
            v_q.copy_(v_q_new)
            m_scale.copy_(m_sc_new)
            v_scale.copy_(v_sc_new)

    def _step_one_param(
        self,
        p: torch.Tensor,
        group: dict[str, Any],
        p_idx: int,
        global_p_idx: int,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        g = grad_override if grad_override is not None else self._transient_grad_overrides.get(id(p), p.grad)
        if g is None:
            return
        if g.is_sparse:
            raise RuntimeError("ZipSRAdamW does not support sparse gradients")
        if torch.is_complex(p) or torch.is_complex(g):
            raise RuntimeError("ZipSRAdamW does not support complex parameters or gradients")

        p_local = _unwrap_local(p)
        g_local = _unwrap_local(g)
        if p_local.numel() == 0:
            return

        lr = group["lr"]
        b1, b2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        capturable = bool(group.get("capturable", self.capturable))
        use_fp32_state = self._should_use_fp32_state(p, group)

        st = self.state.get(p)
        if st is None or "step" not in st:
            init_st = self._init_param_state(p, group, use_fp32_state=use_fp32_state, capturable=capturable)
            if st is None:
                st = init_st
            else:
                for k, v in init_st.items():
                    st.setdefault(k, v)
            self.state[p] = st
            # Zero-step materialization guard for TorchTitan `init_optim_state` (`lr == 0.0`).
            if not capturable and _is_zero_lr(lr):
                return

        if use_fp32_state:
            base_seed_fp32 = self._derive_seed(p, group, p_idx, global_p_idx, 0)
            self._step_fp32_state_param(
                p_local,
                g_local,
                st,
                lr=lr,
                b1=float(b1),
                b2=float(b2),
                eps=eps,
                wd=wd,
                capturable=capturable,
                use_cautious=self._should_apply_cautious(p, group),
                base_seed=base_seed_fp32,
                lr_scale=lr_scale,
            )
            return

        if self._should_use_moe3d(p, group):
            if capturable or isinstance(lr, torch.Tensor) or isinstance(st.get("step"), torch.Tensor):
                raise ValueError(
                    "capturable=True / Tensor lr is not supported on grouped 3D/4D MoE kernels yet; "
                    "pass capturable=False (use lr_scale for lagged clipping / NaN fusing)."
                )
            base_seed_moe = self._derive_seed(p, group, p_idx, global_p_idx, 0)
            eff_mode_moe = self._effective_weight_mode(p_local)
            moe_step_st: dict[str, Any] = {
                mk: (_unwrap_local(mv) if isinstance(mv, torch.Tensor) else mv)
                for mk, mv in st.items()
                if mk in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8", "step")
            }
            launch_zipsr_moe3d_step(
                p_local,
                g_local,
                moe_step_st,
                lr=float(lr),
                beta1=float(b1),
                beta2=float(b2),
                eps=eps,
                weight_decay=wd,
                eco_ef_gain=self.eco_ef_gain,
                eco_ef_cap=self.eco_ef_cap,
                base_seed=to_signed_i64(base_seed_moe),
                weight_mode=eff_mode_moe,
                use_cautious=self._should_apply_cautious(p, group),
                m_stochastic=self.m_nf4_sr,
                use_l1_lut=self.use_l1_lut,
                lazy_expert_step=self.lazy_expert_step,
                lr_scale=lr_scale,
                philox_rounds=self.philox_rounds,
                blocks_per_program=self.blocks_per_program,
                num_warps=self.triton_num_warps,
                num_stages=self.triton_num_stages,
                maxnreg=self.triton_maxnreg,
                waves_per_eu=self.triton_waves_per_eu,
                use_triton=self.use_triton,
            )
            st["step"] = moe_step_st["step"]
            if "kahan_i8" in moe_step_st and "kahan_i8" not in st:
                k_new = moe_step_st["kahan_i8"]
                if hasattr(p, "device_mesh") and hasattr(p, "placements"):
                    from torch.distributed.tensor import DTensor

                    g_sh = (int(p.shape[0]),) + tuple(k_new.shape[1:])
                    g_st = [1] * len(g_sh)
                    for d_i in range(len(g_sh) - 2, -1, -1):
                        g_st[d_i] = g_st[d_i + 1] * g_sh[d_i + 1]
                    k_new = DTensor.from_local(
                        k_new,
                        device_mesh=p.device_mesh,  # type: ignore[attr-defined]
                        placements=p.placements,  # type: ignore[attr-defined]
                        run_check=False,
                        shape=torch.Size(g_sh),
                        stride=tuple(g_st),
                    ).to(p.device)
                st["kahan_i8"] = k_new
            return

        # Static per-(param, shard) 64-bit seed; step counter advances in Philox (ctr2, ctr3)
        # so `capturable=True` replays stay unbiased across steps (P0-01, P2-06).
        base_seed = self._derive_seed(p, group, p_idx, global_p_idx, 0)
        eff_mode = self._effective_weight_mode(p_local)
        use_cautious = self._should_apply_cautious(p, group)
        dev_triton = is_triton_device(p_local.device)

        if self.use_triton and TRITON_ZIPSR_AVAILABLE and dev_triton:
            if not g_local.is_contiguous():
                g_local = g_local.contiguous()
            if not p_local.is_contiguous():
                pid = id(p)
                if pid not in self._warned_non_contig_ids:
                    self._warned_non_contig_ids.add(pid)
                    warnings.warn(
                        f"Non-contiguous accelerator parameter (shape={tuple(p_local.shape)}); "
                        "falling back to PyTorch eager path (allocates temporary Philox tensors).",
                        UserWarning,
                        stacklevel=3,
                    )

        # Dispatch to Triton v3 on CUDA/ROCm/XPU when enabled, contiguous, and dtype-compatible.
        can_triton = (
            self.use_triton
            and TRITON_ZIPSR_AVAILABLE
            and dev_triton
            and p_local.is_contiguous()
            and g_local.is_contiguous()
        )
        if can_triton and not validate_triton_kernel_dtypes(p_local, g_local, strict=False):
            pid = id(p)
            if pid not in self._warned_dtype_fallback_ids:
                self._warned_dtype_fallback_ids.add(pid)
                warnings.warn(
                    f"Falling back to PyTorch eager path for unsupported Triton dtypes "
                    f"param={p_local.dtype}, grad={g_local.dtype}.",
                    UserWarning,
                    stacklevel=3,
                )
            can_triton = False

        if can_triton:
            bpp_s = (
                self.blocks_per_program
                if self.blocks_per_program is not None
                else resolve_backend_profile(p_local.device).blocks_per_program
            )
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
                if self.state_format == "subclass":
                    m_obj = _unwrap_local(st["exp_avg"])
                    v_obj = _unwrap_local(st["exp_avg_sq"])
                    m_q, m_scale = m_obj.codes, m_obj.scale
                    v_q, v_scale = v_obj.codes, v_obj.scale
                else:
                    m_q, m_scale = st["m_q"], st["m_scale"]
                    v_q, v_scale = st["v_q"], st["v_scale"]

                launch_zipsr_single_step(
                    p_local,
                    g_local,
                    m_q,
                    m_scale,
                    v_q,
                    v_scale,
                    _unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None,
                    lr=lr,
                    beta1=float(b1),
                    beta2=float(b2),
                    inv_bc1=1.0,
                    bc1=1.0,
                    inv_sqrt_bc2=1.0,
                    eps=eps,
                    weight_decay=wd,
                    eco_ef_gain=self.eco_ef_gain,
                    eco_ef_cap=self.eco_ef_cap,
                    base_seed=base_seed,
                    step_t=step_t,
                    blocks_per_program=bpp_s,
                    is_first_step=False,
                    weight_mode=eff_mode,
                    use_cautious=use_cautious,
                    m_stochastic=self.m_nf4_sr,
                    use_l1_lut=self.use_l1_lut,
                    philox_rounds=self.philox_rounds,
                    num_warps=self.triton_num_warps,
                    num_stages=self.triton_num_stages,
                    maxnreg=self.triton_maxnreg,
                    waves_per_eu=self.triton_waves_per_eu,
                    lr_scale=lr_sc_dev,
                )
                return

            prev_step_int = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
            is_first = prev_step_int == 0
            step_next = prev_step_int + 1
            st["step"] = step_next
            bc1 = 1.0 - (float(b1) ** step_next)
            bc2 = 1.0 - (float(b2) ** step_next)
            inv_bc1 = 1.0 / max(bc1, 1e-30)
            inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))

            if self.state_format == "subclass":
                m_obj = _unwrap_local(st["exp_avg"])
                v_obj = _unwrap_local(st["exp_avg_sq"])
                m_q, m_scale = m_obj.codes, m_obj.scale
                v_q, v_scale = v_obj.codes, v_obj.scale
            else:
                m_q, m_scale = st["m_q"], st["m_scale"]
                v_q, v_scale = st["v_q"], st["v_scale"]

            launch_zipsr_single_step(
                p_local,
                g_local,
                m_q,
                m_scale,
                v_q,
                v_scale,
                _unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None,
                lr=lr,
                beta1=float(b1),
                beta2=float(b2),
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=eps,
                weight_decay=wd,
                eco_ef_gain=self.eco_ef_gain,
                eco_ef_cap=self.eco_ef_cap,
                base_seed=base_seed,
                step_counter=step_next,
                blocks_per_program=bpp_s,
                is_first_step=is_first,
                weight_mode=eff_mode,
                use_cautious=use_cautious,
                m_stochastic=self.m_nf4_sr,
                use_l1_lut=self.use_l1_lut,
                philox_rounds=self.philox_rounds,
                num_warps=self.triton_num_warps,
                num_stages=self.triton_num_stages,
                maxnreg=self.triton_maxnreg,
                waves_per_eu=self.triton_waves_per_eu,
            )
            return

        # Emit maxnreg warning even on CPU if explicitly requested by caller for cross-platform safety.
        if self.triton_maxnreg is not None:
            triton_launch_kwargs(
                p_local.device,
                num_warps=self.triton_num_warps,
                num_stages=self.triton_num_stages,
                maxnreg=self.triton_maxnreg,
            )

        self._step_quant_cpu_or_eager(
            p_local,
            g_local,
            st,
            lr=lr,
            b1=float(b1),
            b2=float(b2),
            eps=eps,
            wd=wd,
            base_seed=base_seed,
            capturable=capturable,
            use_cautious=use_cautious,
            lr_scale=lr_scale,
        )

    def _flush_fp32_foreach_bucket(self, items: list[dict[str, Any]]) -> None:
        """Vectorize FP32-state non-cautious updates (FP32 and batched BF16-SR) via `torch._foreach_*`."""
        first = items[0]
        b1, b2, eps, wd = first["b1"], first["b2"], first["eps"], first["wd"]
        lr_f = first["lr_f"]
        step_next = first["step_next"]
        eff_mode = int(first.get("eff_mode", WEIGHT_MODE_FP32_MASTER))
        bc1 = 1.0 - (b1 ** step_next)
        bc2 = 1.0 - (b2 ** step_next)
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
        step_size = lr_f / max(bc1, 1e-30)

        ps = [it["p_local"] for it in items]
        gs = [
            it["g_local"] if it["g_local"].dtype is torch.float32 else it["g_local"].to(dtype=torch.float32)
            for it in items
        ]
        ms = [_unwrap_local(it["st"]["exp_avg"]) for it in items]
        vs = [_unwrap_local(it["st"]["exp_avg_sq"]) for it in items]

        torch._foreach_mul_(ms, b1)
        torch._foreach_add_(ms, gs, alpha=1.0 - b1)
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
        denoms = torch._foreach_sqrt(vs)
        torch._foreach_mul_(denoms, inv_sqrt_bc2)
        torch._foreach_add_(denoms, eps)

        if eff_mode == WEIGHT_MODE_FP32_MASTER:
            if wd != 0.0 and lr_f != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr_f * wd)
            if lr_f != 0.0:
                torch._foreach_addcdiv_(ps, ms, denoms, value=-step_size)
            return

        # Batched BF16-SR writeback (single concatenated Philox4x32 pass with exact per-tensor seeds).
        w_f32s = [p.reshape(-1).to(dtype=torch.float32) for p in ps]
        if wd != 0.0 and lr_f != 0.0:
            torch._foreach_mul_(w_f32s, 1.0 - lr_f * wd)
        if lr_f != 0.0:
            ms_flat = [m.reshape(-1) for m in ms]
            ds_flat = [d.reshape(-1) for d in denoms]
            torch._foreach_addcdiv_(w_f32s, ms_flat, ds_flat, value=-step_size)
        dev = ps[0].device
        sizes = [int(w.numel()) for w in w_f32s]
        pair_sizes = [(n + 1) // 2 for n in sizes]
        w_cat = torch.cat(w_f32s, dim=0)
        seed_chunks = [
            torch.full((pn,), int(to_signed_i64(it["base_seed"])), device=dev, dtype=torch.int64)
            for it, pn in zip(items, pair_sizes, strict=True)
        ]
        offs_chunks = [torch.arange(pn, device=dev, dtype=torch.int64) for pn in pair_sizes]
        r0, _r1, _r2, _r3 = philox4x32(
            torch.cat(seed_chunks, dim=0),
            torch.cat(offs_chunks, dim=0),
            step_counter=step_next,
            n_rounds=self.philox_rounds,
        )
        r16_all = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
        # Extract exact per-tensor slices matching per-param Philox offset layout.
        if all((n % 2) == 0 for n in sizes):
            w_out_cat = fp32_to_bf16_sr_u16(w_cat, r16_all[: w_cat.numel()]).to(dtype=ps[0].dtype)
            pos = 0
            for p, n in zip(ps, sizes, strict=True):
                p.copy_(w_out_cat[pos : pos + n].view_as(p))
                pos += n
        else:
            r_parts: list[torch.Tensor] = []
            r_pos = 0
            for n, pn in zip(sizes, pair_sizes, strict=True):
                r_parts.append(r16_all[r_pos : r_pos + n])
                r_pos += pn * 2
            w_out_cat = fp32_to_bf16_sr_u16(w_cat, torch.cat(r_parts, dim=0)).to(dtype=ps[0].dtype)
            pos = 0
            for p, n in zip(ps, sizes, strict=True):
                p.copy_(w_out_cat[pos : pos + n].view_as(p))
                pos += n

    def _build_or_get_mt_bucket(
        self,
        topo_key: tuple[Any, ...],
        items: list[dict[str, Any]],
        *,
        blocks_per_program: int | None = None,
    ) -> dict[str, Any]:
        """Cache static multi-tensor pointer tables per topology with race-free `g_ptrs` H2D staging (RC-1/RT-04)."""
        dev = items[0]["p_local"].device
        if blocks_per_program is None:
            blocks_per_program = (
                self.blocks_per_program
                if self.blocks_per_program is not None
                else resolve_backend_profile(dev).blocks_per_program_mt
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

        cached = self._mt_cache.get(topo_key)
        if cached is not None and cached["static_sig"] == static_sig:
            self._mt_cache.move_to_end(topo_key)
            if cached["last_g_sig"] != g_ptr_vals:
                # Fresh unpinned 1D staging tensor avoids mutating a live async H2D pinned buffer on CPU.
                g_host_new = torch.tensor(g_ptr_vals, dtype=torch.int64, device="cpu")
                cached["g_ptrs"].copy_(g_host_new)
                cached["last_g_sig"] = g_ptr_vals
            # Refresh live tensor references for compile fallback without reallocating GPU tables.
            for entry, it in zip(cached["entries"], items, strict=True):
                entry["g"] = it["g_local"]
            return cached

        cta_starts: list[int] = []
        n_blks: list[int] = []
        cur = 0
        bpp = int(blocks_per_program)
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
        n = len(items)
        g_dev = torch.tensor(g_ptr_vals, dtype=torch.int64, device=dev)

        bucket: dict[str, Any] = {
            "static_sig": static_sig,
            "last_g_sig": g_ptr_vals,
            "device": dev,
            "blocks_per_program": bpp,
            "n_tensors": n,
            "total_ctas": cur,
            "p_is_bf16": items[0]["p_local"].dtype == torch.bfloat16,
            "g_is_bf16": items[0]["g_local"].dtype == torch.bfloat16,
            "entries": entries,
            "p_ptrs": torch.tensor([it["p_local"].data_ptr() for it in items], dtype=torch.int64, device=dev),
            "g_ptrs": g_dev,
            "mq_ptrs": torch.tensor([it["m_q"].data_ptr() for it in items], dtype=torch.int64, device=dev),
            "ms_ptrs": torch.tensor([it["m_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev),
            "vq_ptrs": torch.tensor([it["v_q"].data_ptr() for it in items], dtype=torch.int64, device=dev),
            "vs_ptrs": torch.tensor([it["v_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev),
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
        self._mt_cache[topo_key] = bucket
        self._mt_cache.move_to_end(topo_key)
        self._mt_cache_builds += 1
        while len(self._mt_cache) > self._mt_cache_max_entries:
            self._mt_cache.popitem(last=False)
        return bucket

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single parameter in O(1) via cached index map (`step_in_backward=True`)."""
        info = self._param_index_cache.get(id(param))
        if info is None:
            self._rebuild_param_index_cache()
            info = self._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        with torch.no_grad():
            self._step_one_param(
                param,
                group,
                local_idx,
                global_idx,
                grad_override=grad_override,
                lr_scale=lr_scale,
            )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        """Perform a single optimization step following the standard PyTorch `Optimizer` contract."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_mt_or_foreach = not _is_compiling()
        mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        fp32_foreach_buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        fp32_fallback_items: list[dict[str, Any]] = []

        with torch.no_grad():
            global_idx = 0
            for group in self.param_groups:
                lr = group["lr"]
                b1, b2 = group["betas"]
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                capturable = bool(group.get("capturable", self.capturable))

                for local_idx, p in enumerate(group["params"]):
                    g = self._transient_grad_overrides.get(id(p), p.grad)
                    if (
                        not use_mt_or_foreach
                        or capturable
                        or g is None
                        or g.is_sparse
                        or torch.is_complex(p)
                        or torch.is_complex(g)
                        or self._should_use_moe3d(p, group)
                    ):
                        self._step_one_param(p, group, local_idx, global_idx)
                        global_idx += 1
                        continue

                    p_local = _unwrap_local(p)
                    g_local = _unwrap_local(g)
                    if p_local.numel() == 0:
                        global_idx += 1
                        continue

                    use_fp32_state = self._should_use_fp32_state(p, group)
                    st = self.state.get(p)
                    if st is None or "step" not in st:
                        init_st = self._init_param_state(p, group, use_fp32_state=use_fp32_state, capturable=False)
                        if st is None:
                            st = init_st
                        else:
                            for k, v in init_st.items():
                                st.setdefault(k, v)
                        self.state[p] = st
                        if _is_zero_lr(lr):
                            global_idx += 1
                            continue

                    # Fast `torch._foreach_*` path for FP32-state non-cautious params (FP32 and BF16-SR).
                    if use_fp32_state:
                        use_cautious = self._should_apply_cautious(p, group)
                        eff_mode_fp32 = self._effective_weight_mode(p_local)
                        can_foreach_fp32 = (
                            (
                                p_local.dtype is torch.float32
                                or (
                                    p_local.dtype is torch.bfloat16
                                    and eff_mode_fp32 == WEIGHT_MODE_BF16_SR_NOECO
                                )
                            )
                            and not use_cautious
                            and not isinstance(lr, torch.Tensor)
                            and hasattr(torch, "_foreach_addcmul_")
                        )
                        base_seed_fp32 = self._derive_seed(p, group, local_idx, global_idx, 0)
                        if can_foreach_fp32:
                            prev_s = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
                            step_next = prev_s + 1
                            st["step"] = step_next
                            fkey = (
                                str(p_local.device),
                                p_local.dtype,
                                eff_mode_fp32,
                                float(lr),
                                float(b1),
                                float(b2),
                                eps,
                                wd,
                                step_next,
                            )
                            fp32_foreach_buckets.setdefault(fkey, []).append(
                                {
                                    "p_local": p_local,
                                    "g_local": g_local,
                                    "st": st,
                                    "b1": float(b1),
                                    "b2": float(b2),
                                    "eps": eps,
                                    "wd": wd,
                                    "lr_f": float(lr),
                                    "step_next": step_next,
                                    "eff_mode": eff_mode_fp32,
                                    "base_seed": base_seed_fp32,
                                }
                            )
                        else:
                            fp32_fallback_items.append(
                                {
                                    "p_local": p_local,
                                    "g_local": g_local,
                                    "st": st,
                                    "lr": lr,
                                    "b1": float(b1),
                                    "b2": float(b2),
                                    "eps": eps,
                                    "wd": wd,
                                    "use_cautious": use_cautious,
                                    "base_seed": base_seed_fp32,
                                }
                            )
                        global_idx += 1
                        continue

                    # Multi-tensor Triton v3 bucket routing (eager, non-capturable CUDA/ROCm/XPU).
                    raw_mt_cap = (
                        resolve_backend_profile(p_local.device).mt_max_numel
                        if self.mt_max_numel is None
                        else self.mt_max_numel
                    )
                    eff_mt_cap = None if raw_mt_cap < 0 else int(raw_mt_cap)
                    can_mt = (
                        self.use_triton
                        and TRITON_ZIPSR_AVAILABLE
                        and is_triton_device(p_local.device)
                        and not isinstance(lr, torch.Tensor)
                        and p_local.is_contiguous()
                        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
                        and (eff_mt_cap is None or p_local.numel() <= eff_mt_cap)
                    )
                    if can_mt:
                        if not g_local.is_contiguous():
                            g_local = g_local.contiguous()
                        eff_mode = self._effective_weight_mode(p_local)
                        use_cautious = self._should_apply_cautious(p, group)
                        prev_s = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
                        is_first = prev_s == 0
                        step_next = prev_s + 1
                        st["step"] = step_next
                        if self.state_format == "subclass":
                            m_obj = _unwrap_local(st["exp_avg"])
                            v_obj = _unwrap_local(st["exp_avg_sq"])
                            m_q, m_scale = m_obj.codes, m_obj.scale
                            v_q, v_scale = v_obj.codes, v_obj.scale
                        else:
                            m_q, m_scale = st["m_q"], st["m_scale"]
                            v_q, v_scale = st["v_q"], st["v_scale"]
                        base_seed = self._derive_seed(p, group, local_idx, global_idx, 0)
                        mkey = (
                            str(p_local.device),
                            p_local.dtype == torch.bfloat16,
                            g_local.dtype == torch.bfloat16,
                            is_first,
                            eff_mode,
                            use_cautious,
                            float(lr),
                            float(b1),
                            float(b2),
                            eps,
                            step_next,
                        )
                        mt_buckets.setdefault(mkey, []).append(
                            {
                                "p_local": p_local,
                                "g_local": g_local,
                                "m_q": m_q,
                                "m_scale": m_scale,
                                "v_q": v_q,
                                "v_scale": v_scale,
                                "kahan": _unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None,
                                "n_blk": p_local.numel() // self.block_size,
                                "seed_i64": to_signed_i64(base_seed),
                                "wd": wd,
                                "lr_f": float(lr),
                                "b1": float(b1),
                                "b2": float(b2),
                                "eps": eps,
                                "is_first": is_first,
                                "eff_mode": eff_mode,
                                "use_cautious": use_cautious,
                                "step_next": step_next,
                            }
                        )
                        global_idx += 1
                        continue

                    self._step_one_param(p, group, local_idx, global_idx)
                    global_idx += 1

            # Flush multi-tensor Triton buckets FIRST so heavy GPU kernels overlap CPU norm dispatch (`FIND-07`).
            for _mkey, m_items in mt_buckets.items():
                first = m_items[0]
                bc1 = 1.0 - (first["b1"] ** first["step_next"])
                bc2 = 1.0 - (first["b2"] ** first["step_next"])
                inv_bc1 = 1.0 / max(bc1, 1e-30)
                inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
                if len(m_items) == 1:
                    bpp_s = (
                        self.blocks_per_program
                        if self.blocks_per_program is not None
                        else resolve_backend_profile(first["p_local"].device).blocks_per_program
                    )
                    launch_zipsr_single_step(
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
                        eco_ef_gain=self.eco_ef_gain,
                        eco_ef_cap=self.eco_ef_cap,
                        base_seed=first["seed_i64"],
                        step_counter=first["step_next"],
                        blocks_per_program=bpp_s,
                        is_first_step=first["is_first"],
                        weight_mode=first["eff_mode"],
                        use_cautious=first["use_cautious"],
                        m_stochastic=self.m_nf4_sr,
                        use_l1_lut=self.use_l1_lut,
                        philox_rounds=self.philox_rounds,
                        num_warps=self.triton_num_warps,
                        num_stages=self.triton_num_stages,
                        maxnreg=self.triton_maxnreg,
                        waves_per_eu=self.triton_waves_per_eu,
                    )
                else:
                    dev = first["p_local"].device
                    bpp_mt = (
                        self.blocks_per_program
                        if self.blocks_per_program is not None
                        else resolve_backend_profile(dev).blocks_per_program_mt
                    )
                    stream_key = 0
                    if is_accelerator_tensor(first["p_local"]):
                        try:
                            cur_s = get_device_module(dev).current_stream(dev)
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
                    bucket = self._build_or_get_mt_bucket(
                        topo_key, m_items, blocks_per_program=bpp_mt
                    )
                    launch_zipsr_multitensor_step(
                        bucket,
                        lr=first["lr_f"],
                        beta1=first["b1"],
                        beta2=first["b2"],
                        inv_bc1=inv_bc1,
                        bc1=bc1,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        eps=first["eps"],
                        eco_ef_gain=self.eco_ef_gain,
                        eco_ef_cap=self.eco_ef_cap,
                        step_counter=first["step_next"],
                        blocks_per_program=bpp_mt,
                        is_first_step=first["is_first"],
                        weight_mode=first["eff_mode"],
                        use_cautious=first["use_cautious"],
                        m_stochastic=self.m_nf4_sr,
                        use_l1_lut=self.use_l1_lut,
                        philox_rounds=self.philox_rounds,
                        num_warps=self.triton_num_warps,
                        num_stages=self.triton_num_stages,
                        maxnreg=self.triton_maxnreg,
                        waves_per_eu=self.triton_waves_per_eu,
                    )

            for f_items in fp32_foreach_buckets.values():
                if len(f_items) == 1:
                    it = f_items[0]
                    # Revert step bump before calling single-param helper cleanly.
                    it["st"]["step"] = it["step_next"] - 1
                    self._step_fp32_state_param(
                        it["p_local"],
                        it["g_local"],
                        it["st"],
                        lr=it["lr_f"],
                        b1=it["b1"],
                        b2=it["b2"],
                        eps=it["eps"],
                        wd=it["wd"],
                        capturable=False,
                        use_cautious=False,
                        base_seed=it["base_seed"],
                    )
                else:
                    self._flush_fp32_foreach_bucket(f_items)

            for fb in fp32_fallback_items:
                self._step_fp32_state_param(
                    fb["p_local"],
                    fb["g_local"],
                    fb["st"],
                    lr=fb["lr"],
                    b1=fb["b1"],
                    b2=fb["b2"],
                    eps=fb["eps"],
                    wd=fb["wd"],
                    capturable=False,
                    use_cautious=fb["use_cautious"],
                    base_seed=fb["base_seed"],
                )
        return loss

    def step_with_probe(self, closure: Callable[[], Any] | None = None) -> dict[str, Any]:
        """Run `step(closure)` and return lightweight state telemetry (unwrapping DTensor)."""
        loss = self.step(closure=closure)
        n_quant = 0
        n_fp32 = 0
        state_bytes = 0
        for st in self.state.values():
            if "m_q" in st:
                n_quant += 1
                state_bytes += sum(
                    _unwrap_local(t).numel() * _unwrap_local(t).element_size()
                    for k, t in st.items()
                    if k != "step" and isinstance(t, torch.Tensor)
                )
            else:
                ea_raw = st.get("exp_avg")
                ea_local = _unwrap_local(ea_raw) if isinstance(ea_raw, torch.Tensor) else ea_raw
                if isinstance(ea_local, ZipSRState4Bit):
                    n_quant += 1
                    es_raw = st.get("exp_avg_sq")
                    es_local = _unwrap_local(es_raw) if isinstance(es_raw, torch.Tensor) else es_raw
                    state_bytes += (
                        ea_local.codes.numel()
                        + ea_local.scale.numel() * 4
                        + es_local.codes.numel()
                        + es_local.scale.numel() * 4
                    )
                    if "kahan_i8" in st and isinstance(st["kahan_i8"], torch.Tensor):
                        k_loc = _unwrap_local(st["kahan_i8"])
                        state_bytes += k_loc.numel() * k_loc.element_size()
                    for extra_k in ("ema_grad_norm", "ema_norm_step", "expert_steps"):
                        extra_t = st.get(extra_k)
                        if isinstance(extra_t, torch.Tensor):
                            ex_loc = _unwrap_local(extra_t)
                            state_bytes += ex_loc.numel() * ex_loc.element_size()
                else:
                    n_fp32 += 1
                    state_bytes += sum(
                        _unwrap_local(t).numel() * _unwrap_local(t).element_size()
                        for k, t in st.items()
                        if k != "step" and isinstance(t, torch.Tensor)
                    )
        return {
            "loss": loss,
            "num_quantized_params": n_quant,
            "num_fp32_params": n_fp32,
            "state_bytes": state_bytes,
        }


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
                st_new["exp_avg_sq"] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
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


ZIPSRSynthAdamW = ZipSRAdamW


@dataclass
class ZipSRBundle:
    """Turnkey bundle returned by `build_zipsr_adamw`."""

    optimizer: ZipSRAdamW
    controller: ZipsrEmb32StepController | None
    ddp_controller: DDPTransientFP32GradController | None
    emb_param_ids: set[int]
    norm_param_ids: set[int]


def build_zipsr_adamw(
    model: nn.Module,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    mode: str = "bf16_sr_noeco",
    use_cautious: bool = True,
    cautious_2d_only: bool = True,
    exempt_cautious_patterns: Sequence[str] | None = None,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    cast_2d_to_bf16: bool = True,
    m_nf4_sr: bool = False,
    emb_state_fp32: bool = False,
    eco_ef_gain: float | None = None,
    eco_ef_cap: float = 0.15,
    use_triton: bool = True,
    use_l1_lut: bool = True,
    triton_num_warps: int | None = None,
    triton_num_stages: int | None = None,
    triton_maxnreg: int | None = None,
    triton_waves_per_eu: int | None = None,
    blocks_per_program: int | None = None,
    mt_max_numel: int | None = None,
    capturable: bool = False,
    grad_accum: int = 1,
    use_transient_fp32_grad: bool | str = "auto",
    transient_fp32_min_grad_accum: int = DEFAULT_TRANSIENT_FP32_MIN_GA,
    scale_grads_by_inv_ga: bool = False,
    step_in_backward: bool = False,
    max_grad_norm: float | None = None,
    per_param_clip_norm: float | None = None,
    lagged_global_clip: bool = False,
    lagged_clip_ema_beta: float = 0.0,
    use_ddp_transient_hook: bool = False,
    ddp_async_comm: bool = True,
    process_group: Any | None = None,
    scaler: Any | None = None,
    global_seed: int = 0,
    sharded_optimizer: bool = False,
    rank: int = 0,
    state_format: str = "packed",
    create_step_controller: bool = True,
    expert_chunked_3d: bool = False,
    lazy_expert_step: bool = False,
) -> ZipSRBundle:
    """Build a configured `ZipSRAdamW` optimizer plus optional step/DDP controllers.

    - Defaults to `emb_state_fp32=False` (FP32 embedding weights + 4-bit moments: ~3.70 B/p on GPT-2 124M).
    - Casts quantized 2D+ non-embedding/non-norm FP32 weights to BF16 when `mode != 'fp32_master'`
      and `cast_2d_to_bf16=True` (masterless BF16).
    - Raises `ValueError` immediately if `use_ddp_transient_hook=True` and
      `step_in_backward=True` are both requested.
    - For sensitive SFT/RLVR microbatching at `grad_accum=2..4`, pass
      `transient_fp32_min_grad_accum=2` or `use_transient_fp32_grad=True` to avoid BF16
      in-place accumulation drift (default `transient_fp32_min_grad_accum=5`).
    - When `step_in_backward=True`, pass `lagged_global_clip=True` with `max_grad_norm > 0`
      for zero-host-sync lagged-step global norm clipping (optional `lagged_clip_ema_beta`).
    """
    if use_ddp_transient_hook and step_in_backward:
        raise ValueError(
            "use_ddp_transient_hook=True cannot be combined with step_in_backward=True."
        )

    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    quant_groups, fp32_groups, emb_ids, norm_ids = split_zipsr_param_groups(
        model,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        emb_state_fp32=emb_state_fp32,
        exempt_cautious_patterns=pats,
    )
    if mode != "fp32_master" and cast_2d_to_bf16:
        cast_count = 0
        has_bf16_linear = False
        for grp in quant_groups:
            if bool(grp.get("fp32_state", False)):
                continue
            p_names = grp.get("param_names") or [""] * len(grp["params"])
            for name, p in zip(p_names, grp["params"], strict=True):
                if name and _name_matches_patterns(name, ("lora_a", "lora_b")):
                    continue
                p_loc = _unwrap_local(p)
                if (
                    p_loc.is_floating_point()
                    and p_loc.dtype == torch.float32
                    and p_loc.ndim >= 2
                    and id(p) not in emb_ids
                    and id(p) not in norm_ids
                ):
                    p.data = p.data.to(dtype=torch.bfloat16)
                    cast_count += 1
                    has_bf16_linear = True
                elif (
                    p_loc.is_floating_point()
                    and p_loc.dtype == torch.bfloat16
                    and p_loc.ndim >= 2
                ):
                    has_bf16_linear = True
        if (cast_count > 0 or has_bf16_linear) and (emb_ids or norm_ids):
            warnings.warn(
                f"build_zipsr_adamw cast {cast_count} 2D parameter(s) to BF16 while keeping "
                "promoted embeddings/norms in FP32. Run forward passes under "
                "torch.amp.autocast(..., dtype=torch.bfloat16) or pass cast_2d_to_bf16=False "
                "to avoid mixed-dtype Linear errors.",
                UserWarning,
                stacklevel=2,
            )

    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    all_groups = quant_groups + fp32_groups

    optimizer = ZipSRAdamW(
        all_groups,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        mode=mode,
        use_cautious=use_cautious,
        cautious_2d_only=cautious_2d_only,
        exempt_cautious_param_ids=exempt_ids,
        m_nf4_sr=m_nf4_sr,
        emb_state_fp32=emb_state_fp32,
        eco_ef_gain=eco_ef_gain,
        eco_ef_cap=eco_ef_cap,
        use_triton=use_triton,
        use_l1_lut=use_l1_lut,
        triton_num_warps=triton_num_warps,
        triton_num_stages=triton_num_stages,
        triton_maxnreg=triton_maxnreg,
        triton_waves_per_eu=triton_waves_per_eu,
        blocks_per_program=blocks_per_program,
        mt_max_numel=mt_max_numel,
        capturable=capturable,
        global_seed=global_seed,
        sharded_optimizer=sharded_optimizer,
        rank=rank,
        state_format=state_format,
        expert_chunked_3d=expert_chunked_3d,
        lazy_expert_step=lazy_expert_step,
    )

    ddp_ctl: DDPTransientFP32GradController | None = None
    if use_ddp_transient_hook:
        ddp_ctl = DDPTransientFP32GradController(
            model,
            optimizer,
            grad_accum=grad_accum,
            scale_grads_by_inv_ga=scale_grads_by_inv_ga,
            async_comm=ddp_async_comm,
            process_group=process_group,
            max_grad_norm=max_grad_norm,
            use_transient_fp32_grad=True
            if use_transient_fp32_grad is True
            else (grad_accum >= transient_fp32_min_grad_accum if use_transient_fp32_grad == "auto" else False),
            transient_fp32_min_grad_accum=transient_fp32_min_grad_accum
            if use_transient_fp32_grad == "auto"
            else None,
        )

    step_ctl: ZipsrEmb32StepController | None = None
    if create_step_controller:
        step_ctl = ZipsrEmb32StepController(
            model,
            optimizer,
            grad_accum=grad_accum,
            use_transient_fp32_grad=use_transient_fp32_grad,
            transient_fp32_min_grad_accum=transient_fp32_min_grad_accum,
            scale_grads_by_inv_ga=scale_grads_by_inv_ga,
            step_in_backward=step_in_backward,
            max_grad_norm=max_grad_norm,
            per_param_clip_norm=per_param_clip_norm,
            lagged_global_clip=lagged_global_clip,
            lagged_clip_ema_beta=lagged_clip_ema_beta,
            ddp_controller=ddp_ctl,
            scaler=scaler,
        )
        optimizer._step_controller = step_ctl

    return ZipSRBundle(
        optimizer=optimizer,
        controller=step_ctl,
        ddp_controller=ddp_ctl,
        emb_param_ids=emb_ids,
        norm_param_ids=norm_ids,
    )
