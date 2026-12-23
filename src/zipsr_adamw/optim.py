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

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from ._device import get_device_module, is_accelerator_tensor, is_triton_device
from ._dtensor import is_dtensor as _is_dtensor
from ._dtensor import unwrap_local as _unwrap_local
from .core.plugin import (
    StepContext,
    StepControllerProtocol,
    ZipSRPlugin,
    active_monitor_step,
    begin_opt_monitor,
    finish_opt_monitor,
    record_optimizer_step_stats,
)
from .core.runtime_meta import get_param_name
from .core.schema import (
    MODE_TO_INT as _MODE_TO_INT,
)
from .core.schema import (
    REQUIRED_META_KEYS as _REQUIRED_META_KEYS,
)
from .core.schema import (
    STATE_KEY_EXPECTED_DTYPES as _STATE_KEY_EXPECTED_DTYPES,
)
from .core.schema import (
    SUPPORTED_MODES,
    ZIPSR_STATE_SCHEMA_VERSION,
    build_state_meta,
    compute_state_probe_stats,
    deserialize_load_state_dict,
    migrate_v1_state_dict,
    serialize_state_dict,
    validate_state_meta,
    validate_state_tensor_dtypes,
)
from .core.schema import (
    validate_group_hparams as _validate_group_hparams,
)
from .core.step_cpu import (
    apply_cautious_block128 as _apply_cautious_block128,
)
from .core.step_cpu import (
    flush_fp32_foreach_bucket,
    step_fp32_state_param,
    step_quant_cpu_or_eager,
    writeback_bf16_policy,
)
from .core.step_cpu import (
    is_zero_lr as _is_zero_lr,
)
from .core.step_dispatch import (
    apply_target_ema_fp32_param,
    build_or_get_mt_bucket,
    enqueue_mt_if_eligible,
    flush_fp32_buckets,
    flush_mt_buckets,
    flush_odd_dim_fp32_summary,
    init_param_state,
    maybe_dispatch_any_epilogue,
    maybe_step_emb_rowv,
    record_odd_dim_fp32_fallback,
    resolve_init_param_groups,
    run_moe3d_step,
    should_use_emb_rowv,
    try_launch_triton_single,
    validate_add_param_group_dtensor,
)
from .kernels.backend import validate_m_codebook
from .kernels.triton_emb_rowv import normalize_emb_state_mode, resolve_preset
from .kernels.triton_v3 import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    _is_compiling,
    launch_zipsr_multitensor_step,
    launch_zipsr_single_step,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from .quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL, DEFAULT_PHILOX_ROUNDS
from .seed import compute_ddp_sr_step_seed, derive_hsdp_sr_seed, extract_dtensor_shard_coord

__all__ = [
    "SUPPORTED_MODES",
    "ZIPSRSynthAdamW",
    "ZIPSR_STATE_SCHEMA_VERSION",
    "ZipSRAdamW",
    "_MODE_TO_INT",
    "_REQUIRED_META_KEYS",
    "_STATE_KEY_EXPECTED_DTYPES",
    "_apply_cautious_block128",
    "_is_zero_lr",
    "_unwrap_local",
    "_validate_group_hparams",
    "migrate_v1_state_dict",
]


class ZipSRAdamW(Optimizer):
    """Masterless BF16 + 4-bit stochastic-rounded AdamW optimizer (`Schema v2`)."""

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
        mode: str | None = None,
        block_size: int = ADAMW4BIT_BLOCK_SIZE,
        min_numel: int = ADAMW4BIT_MIN_NUMEL,
        use_cautious: bool | None = None,
        cautious_2d_only: bool = True,
        exempt_cautious_param_ids: set[int] | None = None,
        m_nf4_sr: bool = False,
        m_codebook: str = "nf4",
        emb_state_fp32: bool = False,
        emb_state_mode: str | None = None,
        preset: str | None = None,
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
        step_controller: StepControllerProtocol | None = None,
        monitor: Any | None = None,
        warn_untagged_params: bool = True,
        warn_non_multiple: str = "summary",
        expert_chunked_3d: bool = False,
        lazy_expert_step: bool = False,
    ) -> None:
        if warn_non_multiple not in ("summary", "once", "per_param", "silent"):
            raise ValueError(f"Invalid warn_non_multiple={warn_non_multiple!r}")
        mode, use_cautious, emb_raw = resolve_preset(
            preset, mode=mode, use_cautious=use_cautious, emb_state_mode=emb_state_mode
        )
        canon_emb_mode, emb_state_fp32 = normalize_emb_state_mode(
            emb_raw, emb_state_fp32=emb_state_fp32
        )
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
        eff_eco_gain = (
            (0.5 if mode == "bf16_rtn_eco050" else 0.0)
            if eco_ef_gain is None
            else float(eco_ef_gain)
        )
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
        self.m_codebook = validate_m_codebook(m_codebook, m_nf4_sr=self.m_nf4_sr)
        self.emb_state_fp32 = bool(emb_state_fp32)
        self.emb_state_mode = canon_emb_mode
        self.eco_ef_gain = eff_eco_gain
        self.eco_ef_cap = float(eco_ef_cap)
        self.philox_rounds = int(philox_rounds)
        self.use_triton = bool(use_triton)
        self.use_l1_lut = bool(use_l1_lut)
        self.triton_kernel_version = str(triton_kernel_version)
        self.triton_num_warps = triton_num_warps
        self.triton_num_stages = int(triton_num_stages) if triton_num_stages is not None else None
        self.triton_maxnreg = triton_maxnreg
        self.triton_waves_per_eu = (
            int(triton_waves_per_eu) if triton_waves_per_eu is not None else None
        )
        self.blocks_per_program: int | None = (
            int(blocks_per_program) if blocks_per_program is not None else None
        )
        self.mt_max_numel = int(mt_max_numel) if mt_max_numel is not None else None
        self._mt_cache_max_entries = max(1, int(mt_cache_max_entries))
        self.capturable = bool(capturable)
        self.global_seed = int(global_seed)
        self.sharded_optimizer = bool(sharded_optimizer)
        self.rank = int(rank)
        self._step_controller: StepControllerProtocol | None = step_controller
        self._plugins: dict[str, ZipSRPlugin] = OrderedDict()
        self.monitor = monitor
        self._monitor_step_idx: int = 0
        self._monitor_step_t: torch.Tensor | None = None
        self._monitor_step_begun: bool = False
        self._pending_step_fences: list[Any] = []
        self._global_step: int = 0
        self._param_step_host: dict[int, int] = {}
        self._fp8_epilogue_targets: dict[int, Any] = {}
        self._target_ema_targets: dict[int, Any] = {}
        self.expert_chunked_3d = bool(expert_chunked_3d)
        self.lazy_expert_step = bool(lazy_expert_step)

        self._warned_non_multiple_ids: set[int] = set()
        self.warn_non_multiple = str(warn_non_multiple)
        self._odd_dim_fp32_fallback_map: dict[int, tuple[str, int]] = {}
        self._odd_dim_summary_emitted: bool = False
        self._state_format_requested: str = state_format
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

        resolved_params, warned = resolve_init_param_groups(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            emb_state_fp32=self.emb_state_fp32,
            emb_state_mode=self.emb_state_mode,
            warn_untagged_params=warn_untagged_params,
        )
        self._warned_untagged_params = warned

        defaults: dict[str, Any] = {
            "lr": lr,
            "betas": tuple(float(b) for b in betas),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "capturable": bool(capturable),
        }
        super().__init__(resolved_params, defaults)

        if state_format == "auto":
            has_dtensor = any(_is_dtensor(p) for g in self.param_groups for p in g["params"])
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
        has_named_groups = any("param_names" in g for g in self.param_groups)
        pg_in = dict(param_group)
        orig_names = pg_in.get("param_names")
        if orig_names is None and has_named_groups:
            raw_ps = pg_in.get("params", ())
            ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
            pg_in["params"] = ps_list
            pg_in["param_names"] = [get_param_name(p, pg_in) for p in ps_list]
        _validate_group_hparams({**self.defaults, **pg_in})
        validate_add_param_group_dtensor(self, pg_in)
        super().add_param_group(pg_in)
        if orig_names is not None:
            self.param_groups[-1]["param_names"] = list(orig_names)
        elif has_named_groups and "param_names" in pg_in:
            self.param_groups[-1]["param_names"] = list(pg_in["param_names"])
        self._rebuild_param_index_cache()
        self._fp32_state_decision_cache.clear()
        self._mt_cache.clear()

    def _build_meta(self) -> dict[str, Any]:
        return build_state_meta(
            mode=self.mode, block_size=self.block_size, philox_rounds=self.philox_rounds,
            use_l1_lut=self.use_l1_lut, use_cautious=self.use_cautious,
            cautious_2d_only=self.cautious_2d_only, m_nf4_sr=self.m_nf4_sr,
            m_codebook=self.m_codebook, emb_state_fp32=self.emb_state_fp32,
            emb_state_mode=self.emb_state_mode, triton_kernel_version=self.triton_kernel_version,
            expert_chunked_3d=self.expert_chunked_3d,
        )  # fmt: skip

    def _validate_meta(self, meta: dict[str, Any]) -> None:
        validate_state_meta(meta, self._build_meta(), expert_chunked_3d=self.expert_chunked_3d)

    def _validate_state_tensor_dtypes(self, state_map: dict[Any, dict[str, Any]]) -> None:
        validate_state_tensor_dtypes(state_map)

    def state_dict(self) -> dict[str, Any]:
        """Return Schema v2 `state_dict` preserving exact dtypes and invoking PyTorch hooks."""
        return serialize_state_dict(self, super().state_dict())

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
        allow_dcp_stripped: bool = True,
        _map_device: torch.device | None = None,
    ) -> None:
        """Load a Schema v2 checkpoint with fail-closed validation and dtype/shape preservation."""
        deserialize_load_state_dict(
            self,
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=_map_device,
        )

    def register_plugin(self, plugin: ZipSRPlugin) -> None:
        if not isinstance(plugin, ZipSRPlugin):
            raise TypeError(f"Expected a ZipSRPlugin instance, got {type(plugin).__name__}")
        pname = str(plugin.name)
        if not pname:
            raise ValueError("ZipSRPlugin.name must be a non-empty string.")
        prev = self._plugins.get(pname)
        if prev is not None and prev is not plugin:
            prev.on_detach(self)
        self._plugins[pname] = plugin
        plugin.on_attach(self)

    def unregister_plugin(self, name: str) -> ZipSRPlugin | None:
        plugin = self._plugins.pop(str(name), None)
        if plugin is not None:
            plugin.on_detach(self)
        return plugin

    def get_plugin(self, name: str) -> ZipSRPlugin | None:
        return self._plugins.get(str(name))

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear native gradients and release controller transient FP32 buffers."""
        super().zero_grad(set_to_none=set_to_none)
        if self._step_controller is not None:
            self._step_controller.release_transient_grads(clear_native_grads=set_to_none)

    def _effective_weight_mode(
        self, p_local: torch.Tensor, group: dict[str, Any] | None = None
    ) -> int:
        if p_local.dtype != torch.bfloat16:
            return WEIGHT_MODE_FP32_MASTER
        g_mode = group.get("mode") if group is not None else None
        return _MODE_TO_INT[str(g_mode)] if g_mode is not None else self.weight_mode

    def _should_use_moe3d(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.expert_chunked_3d:
            return False
        p_local = _unwrap_local(p)
        if p_local.ndim not in (3, 4) or math.prod(p_local.shape[1:]) < self.block_size:
            return False
        if hasattr(p, "placements"):
            for pl in p.placements:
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
        return bool(group["is_moe_grouped"]) if "is_moe_grouped" in group else True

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
        elif (
            (self.emb_state_fp32 or self.emb_state_mode == "row_v_int8_m")
            and bool(group.get("zipsr_emb", False))
            and not should_use_emb_rowv(self, p, group)
        ):
            decision = True
        elif p_local.ndim < 2 or int(p.numel()) == 0:
            decision = True
        elif self._should_use_moe3d(p, group) and int(p.numel()) >= self.min_numel:
            decision = False
        elif int(p.numel()) < self.min_numel:
            decision = True
        else:
            g_shape = tuple(int(s) for s in p.shape)
            if _is_dtensor(p):
                unaligned = (int(p.numel()) % self.block_size) != 0
                for pl in p.placements:  # type: ignore[attr-defined]
                    if type(pl).__name__ == "Shard":
                        s_dim = int(pl.dim)
                        other_prod = (
                            math.prod(g_shape[:s_dim] + g_shape[s_dim + 1 :])
                            if len(g_shape) > 1
                            else 1
                        )
                        if (other_prod % self.block_size) != 0 or (
                            s_dim == len(g_shape) - 1
                            and (int(p_local.shape[s_dim]) % self.block_size) != 0
                        ):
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
                    record_odd_dim_fp32_fallback(self, p, n_local)
                    decision = True
        if is_registered:
            self._fp32_state_decision_cache[pid] = decision
        return decision

    def _should_apply_cautious(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.use_cautious or bool(group.get("cautious_exempt", False)):
            return False
        if id(p) in self.exempt_cautious_param_ids:
            return False
        return not (self.cautious_2d_only and _unwrap_local(p).ndim < 2)

    def _derive_seed(
        self, p: torch.Tensor, group: dict[str, Any], p_idx: int, global_p_idx: int, step_int: int
    ) -> int:
        names = group.get("param_names")
        fqn = names[p_idx] if (names is not None and p_idx < len(names)) else f"p{global_p_idx}"
        shard_coord = extract_dtensor_shard_coord(p)
        if shard_coord or self.global_seed != 0:
            return derive_hsdp_sr_seed(self.global_seed, step_int, fqn, shard_coord)
        return compute_ddp_sr_step_seed(
            step_int, global_p_idx, rank=self.rank, sharded_optimizer=self.sharded_optimizer
        )

    def _init_param_state(
        self, p: torch.Tensor, group: dict[str, Any], *, use_fp32_state: bool, capturable: bool
    ) -> dict[str, Any]:
        return init_param_state(
            p,
            group,
            use_fp32_state=use_fp32_state,
            capturable=capturable,
            eff_mode=self._effective_weight_mode(_unwrap_local(p), group),
            block_size=self.block_size,
            state_format=self.state_format,
            use_moe3d=self._should_use_moe3d(p, group),
            use_emb_rowv=should_use_emb_rowv(self, p, group),
        )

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
        return writeback_bf16_policy(
            p_local,
            w_flat,
            upd,
            m_new,
            g_flat,
            den,
            st,
            lr_f=lr_f,
            bc1=bc1,
            decay=decay,
            eff_mode=eff_mode,
            base_seed=base_seed,
            step_counter=step_counter,
            philox_rounds=self.philox_rounds,
            eco_ef_gain=self.eco_ef_gain,
            eco_ef_cap=self.eco_ef_cap,
            lr_sc_dev=lr_sc_dev,
        )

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
        group: dict[str, Any] | None = None,
    ) -> None:
        step_fp32_state_param(
            p_local,
            g_local,
            st,
            lr=lr,
            b1=b1,
            b2=b2,
            eps=eps,
            wd=wd,
            capturable=capturable,
            use_cautious=use_cautious,
            eff_mode=self._effective_weight_mode(p_local, group),
            block_size=self.block_size,
            philox_rounds=self.philox_rounds,
            eco_ef_gain=self.eco_ef_gain,
            eco_ef_cap=self.eco_ef_cap,
            base_seed=base_seed,
            lr_scale=lr_scale,
        )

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
        group: dict[str, Any] | None = None,
    ) -> None:
        step_quant_cpu_or_eager(
            p_local,
            g_local,
            st,
            lr=lr,
            b1=b1,
            b2=b2,
            eps=eps,
            wd=wd,
            base_seed=base_seed,
            capturable=capturable,
            use_cautious=use_cautious,
            eff_mode=self._effective_weight_mode(p_local, group),
            state_format=self.state_format,
            block_size=self.block_size,
            philox_rounds=self.philox_rounds,
            m_nf4_sr=self.m_nf4_sr,
            m_codebook=self.m_codebook,
            eco_ef_gain=self.eco_ef_gain,
            eco_ef_cap=self.eco_ef_cap,
            lr_scale=lr_scale,
        )

    def _flush_fp32_foreach_bucket(self, items: list[dict[str, Any]]) -> None:
        flush_fp32_foreach_bucket(items, philox_rounds=self.philox_rounds)

    def _build_or_get_mt_bucket(
        self,
        topo_key: tuple[Any, ...],
        items: list[dict[str, Any]],
        *,
        blocks_per_program: int | None = None,
    ) -> dict[str, Any]:
        bpp = self.blocks_per_program if blocks_per_program is None else blocks_per_program
        bucket, built_new = build_or_get_mt_bucket(
            self._mt_cache, self._mt_cache_max_entries, topo_key, items, blocks_per_program=bpp
        )
        if built_new:
            self._mt_cache_builds += 1
        return bucket

    def _get_or_init_state(
        self, p: torch.Tensor, group: dict[str, Any], *, use_fp32_state: bool, capturable: bool
    ) -> tuple[dict[str, Any], bool]:
        st = self.state.get(p)
        if st is None or "step" not in st:
            init_st = self._init_param_state(
                p, group, use_fp32_state=use_fp32_state, capturable=capturable
            )
            if st is None:
                st = init_st
            else:
                for k, v in init_st.items():
                    st.setdefault(k, v)
            self.state[p] = st
            return st, True
        return st, False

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
        g = (
            grad_override
            if grad_override is not None
            else self._transient_grad_overrides.get(id(p), p.grad)
        )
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

        lr, (b1, b2) = group["lr"], group["betas"]
        eps, wd = float(group["eps"]), float(group["weight_decay"])
        capturable = bool(group.get("capturable", self.capturable))
        use_fp32_state = self._should_use_fp32_state(p, group)

        st, initialized = self._get_or_init_state(
            p, group, use_fp32_state=use_fp32_state, capturable=capturable
        )
        if initialized and not capturable and _is_zero_lr(lr):
            return

        if maybe_step_emb_rowv(self, p, p_local, g_local, group, st, lr_scale):
            return
        if use_fp32_state:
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
                base_seed=self._derive_seed(p, group, p_idx, global_p_idx, 0),
                lr_scale=lr_scale,
                group=group,
            )
            apply_target_ema_fp32_param(self, p, p_local, lr_scale=lr_scale)
            return

        if self._should_use_moe3d(p, group):
            am = run_moe3d_step(
                self,
                p,
                p_local,
                g_local,
                group,
                st,
                p_idx,
                global_p_idx,
                lr=lr,
                b1=float(b1),
                b2=float(b2),
                eps=eps,
                wd=wd,
                capturable=capturable,
                lr_scale=lr_scale,
            )
            record_optimizer_step_stats(
                self.monitor,
                step=active_monitor_step(self),
                st=st,
                lr_scale=lr_scale,
                active_mask=am,
            )
            return

        base_seed = self._derive_seed(p, group, p_idx, global_p_idx, 0)
        eff_mode = self._effective_weight_mode(p_local, group)
        use_cautious = self._should_apply_cautious(p, group)
        if maybe_dispatch_any_epilogue(
            self,
            p,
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
            eff_mode=eff_mode,
            use_cautious=use_cautious,
            lr_scale=lr_scale,
        ):
            record_optimizer_step_stats(
                self.monitor, step=active_monitor_step(self), st=st, lr_scale=lr_scale
            )
            return
        if try_launch_triton_single(
            self,
            p,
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
            eff_mode=eff_mode,
            use_cautious=use_cautious,
            lr_scale=lr_scale,
            triton_available=TRITON_ZIPSR_AVAILABLE,
            is_triton_device_fn=is_triton_device,
            validate_dtypes_fn=validate_triton_kernel_dtypes,
            launch_single_fn=launch_zipsr_single_step,
        ):
            record_optimizer_step_stats(
                self.monitor, step=active_monitor_step(self), st=st, lr_scale=lr_scale
            )
            return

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
            group=group,
        )
        record_optimizer_step_stats(
            self.monitor, step=active_monitor_step(self), st=st, lr_scale=lr_scale
        )

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single parameter in O(1) via cached index map (`step_in_backward=True`)."""
        while self._pending_step_fences:
            self._pending_step_fences.pop(0)()
        info = self._param_index_cache.get(id(param))
        if info is None:
            self._rebuild_param_index_cache()
            info = self._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        with torch.no_grad():
            if not self._monitor_step_begun:
                begin_opt_monitor(self)
            self._step_one_param(
                param, group, local_idx, global_idx, grad_override=grad_override, lr_scale=lr_scale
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
            self._global_step += 1
            step_ctx: StepContext | None = None
            if self._plugins:
                step_ctx = StepContext(
                    step=self._global_step,
                    loss=float(loss) if isinstance(loss, (int, float)) else None,
                )
                for _plugin in list(self._plugins.values()):
                    _plugin.on_step_pre(self, step_ctx)
            begin_opt_monitor(self)
            global_idx = 0
            for group in self.param_groups:
                lr, (b1, b2) = group["lr"], group["betas"]
                eps, wd = float(group["eps"]), float(group["weight_decay"])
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
                        or should_use_emb_rowv(self, p, group)
                    ):
                        self._step_one_param(p, group, local_idx, global_idx)
                        global_idx += 1
                        continue

                    p_local, g_local = _unwrap_local(p), _unwrap_local(g)
                    if p_local.numel() == 0:
                        global_idx += 1
                        continue

                    use_fp32_state = self._should_use_fp32_state(p, group)
                    st, initialized = self._get_or_init_state(
                        p, group, use_fp32_state=use_fp32_state, capturable=False
                    )
                    if initialized and _is_zero_lr(lr):
                        global_idx += 1
                        continue

                    if use_fp32_state:
                        use_cautious = self._should_apply_cautious(p, group)
                        eff_mode_fp32 = self._effective_weight_mode(p_local, group)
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
                            prev_s = (
                                int(st["step"].item())
                                if isinstance(st["step"], torch.Tensor)
                                else int(st["step"])
                            )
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
                                    "p": p,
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
                                    "group": group,
                                }
                            )
                        else:
                            fp32_fallback_items.append(
                                {
                                    "p": p,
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
                                    "group": group,
                                }
                            )
                        global_idx += 1
                        continue

                    if (
                        id(p) not in self._fp8_epilogue_targets
                        and id(p) not in self._target_ema_targets
                        and enqueue_mt_if_eligible(
                            self,
                            mt_buckets,
                            p,
                            p_local,
                            g_local,
                            group,
                            st,
                            local_idx,
                            global_idx,
                            lr=lr,
                            b1=float(b1),
                            b2=float(b2),
                            eps=eps,
                            wd=wd,
                            triton_available=TRITON_ZIPSR_AVAILABLE,
                            is_triton_device_fn=is_triton_device,
                            validate_dtypes_fn=validate_triton_kernel_dtypes,
                        )
                    ):
                        global_idx += 1
                        continue

                    self._step_one_param(p, group, local_idx, global_idx)
                    global_idx += 1

            flush_mt_buckets(
                self,
                mt_buckets,
                is_accelerator_tensor_fn=is_accelerator_tensor,
                get_device_module_fn=get_device_module,
                launch_single_fn=launch_zipsr_single_step,
                launch_mt_fn=launch_zipsr_multitensor_step,
            )
            flush_fp32_buckets(self, fp32_foreach_buckets, fp32_fallback_items)
            finish_opt_monitor(self, use_mt_or_foreach)
            if step_ctx is not None and self._plugins:
                for _plugin in list(self._plugins.values()):
                    _plugin.on_step_post(self, step_ctx)
            flush_odd_dim_fp32_summary(self)
        return loss

    def step_with_probe(self, closure: Callable[[], Any] | None = None) -> dict[str, Any]:
        """Run `step(closure)` and return lightweight state telemetry (unwrapping DTensor)."""
        loss = self.step(closure=closure)
        ps = compute_state_probe_stats(
            self.state, odd_dim_fallback_map=self._odd_dim_fp32_fallback_map
        )
        return {
            "loss": loss,
            "num_quantized_params": ps[0],
            "num_fp32_params": ps[1],
            "state_bytes": ps[2],
            "num_odd_dim_fp32_fallback": ps.num_odd_dim_fp32_fallback,
            "odd_dim_fp32_fallback_bytes": ps.odd_dim_fp32_fallback_bytes,
        }


ZIPSRSynthAdamW = ZipSRAdamW
