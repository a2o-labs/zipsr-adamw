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
from ._dtensor import has_non_dim0_shard, wrap_like_dtensor
from ._dtensor import is_dtensor as _is_dtensor
from ._dtensor import unwrap_local as _unwrap_local
from .core.config import (
    KernelConfig,
    MoEConfig,
    PrecisionConfig,
    emit_startup_summary,
    resolve_optimizer_configs,
)
from .core.grouping_policy import resolve_preset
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
    flush_lazy_expert_decay_state,
    step_fp32_state_param,
    step_quant_cpu_or_eager,
    validate_cold_wd_policy,
    writeback_bf16_policy,
)
from .core.step_cpu import (
    is_zero_lr as _is_zero_lr,
)
from .core.step_dispatch import (
    _is_cuda_capturing,
    apply_target_ema_fp32_param,
    build_or_get_mt_bucket,
    check_dtensor_block_aligned,
    enqueue_fp32_step_item,
    enqueue_mt_if_eligible,
    flush_fp32_buckets,
    flush_mt_buckets,
    flush_odd_dim_fp32_summary,
    init_kernel_backend_state,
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
from .kernels.plugin_api import ZipSRKernelBackend
from .kernels.triton_v3 import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_FP32_MASTER,
    _is_compiling,
    launch_zipsr_multitensor_step,
    launch_zipsr_single_step,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)
from .seed import compute_ddp_sr_step_seed, derive_hsdp_sr_seed, extract_dtensor_shard_coord

__all__ = [
    "SUPPORTED_MODES", "ZIPSRSynthAdamW", "ZIPSR_STATE_SCHEMA_VERSION", "ZipSRAdamW",
    "_MODE_TO_INT", "_REQUIRED_META_KEYS", "_STATE_KEY_EXPECTED_DTYPES",
    "_apply_cautious_block128", "_is_zero_lr", "_unwrap_local", "_validate_group_hparams",
    "migrate_v1_state_dict",
]  # fmt: skip


_UNSET: Any = object()


class ZipSRAdamW(Optimizer):
    """Masterless BF16 + 4-bit stochastic-rounded AdamW optimizer (`Schema v2`)."""

    def __init__(
        self,
        params: nn.Module | Iterable[torch.Tensor] | Iterable[tuple[str, torch.Tensor]] | Iterable[dict[str, Any]],
        lr: float | torch.Tensor = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = _UNSET,
        *,
        profile: str | None = None,
        precision: PrecisionConfig | None = None,
        kernel: KernelConfig | None = None,
        moe: MoEConfig | None = None,
        quiet_startup_summary: bool = False,
        mode: str | None = None,
        block_size: int = _UNSET,
        min_numel: int = _UNSET,
        use_cautious: bool | None = None,
        cautious_2d_only: bool = _UNSET,
        exempt_cautious_param_ids: set[int] | None = None,
        m_nf4_sr: bool = _UNSET,
        m_codebook: str = _UNSET,
        emb_state_fp32: bool = False,
        emb_state_mode: str | None = None,
        preset: str | None = None,
        eco_ef_gain: float | None = None,
        eco_ef_cap: float = _UNSET,
        philox_rounds: int = _UNSET,
        use_triton: bool = _UNSET,
        use_l1_lut: bool = _UNSET,
        triton_kernel_version: str = "v3",
        triton_num_warps: int | None = None,
        triton_num_stages: int | None = None,
        triton_maxnreg: int | None = None,
        triton_waves_per_eu: int | None = None,
        blocks_per_program: int | None = None,
        mt_max_numel: int | None = None,
        mt_cache_max_entries: int = _UNSET,
        use_hw_bf16_sr: str | bool = _UNSET,
        capturable: bool = _UNSET,
        global_seed: int = 0,
        sharded_optimizer: bool = False,
        rank: int = 0,
        state_format: str = "packed",
        step_controller: StepControllerProtocol | None = None,
        monitor: Any | None = None,
        warn_untagged_params: bool = True,
        warn_non_multiple: str = "summary",
        expert_chunked_3d: bool = _UNSET,
        lazy_expert_step: bool = _UNSET,
        cold_wd_policy: str = _UNSET,
        kernel_backend: str | ZipSRKernelBackend | None = None,
    ) -> None:  # fmt: skip
        if warn_non_multiple not in ("summary", "once", "per_param", "silent"):
            raise ValueError(f"Invalid warn_non_multiple={warn_non_multiple!r}")
        if state_format not in ("packed", "subclass", "auto"):
            raise ValueError(f"state_format must be 'packed', 'subclass', or 'auto', got {state_format!r}")  # fmt: skip
        p_cfg, k_cfg, m_cfg, prof_name, eff_wd, emb_state_fp32 = resolve_optimizer_configs(
            profile=profile, preset=preset, precision=precision, kernel=kernel, moe=moe,
            flat={
                "weight_decay": weight_decay, "mode": mode, "block_size": block_size, "min_numel": min_numel,
                "use_cautious": use_cautious, "cautious_2d_only": cautious_2d_only,
                "m_nf4_sr": m_nf4_sr, "m_codebook": m_codebook, "emb_state_fp32": emb_state_fp32,
                "emb_state_mode": emb_state_mode, "eco_ef_gain": eco_ef_gain, "eco_ef_cap": eco_ef_cap,
                "philox_rounds": philox_rounds, "use_triton": use_triton, "use_l1_lut": use_l1_lut,
                "triton_num_warps": triton_num_warps, "triton_num_stages": triton_num_stages,
                "triton_maxnreg": triton_maxnreg, "triton_waves_per_eu": triton_waves_per_eu,
                "blocks_per_program": blocks_per_program, "mt_max_numel": mt_max_numel,
                "mt_cache_max_entries": mt_cache_max_entries, "use_hw_bf16_sr": use_hw_bf16_sr,
                "capturable": capturable, "expert_chunked_3d": expert_chunked_3d,
                "lazy_expert_step": lazy_expert_step, "cold_wd_policy": cold_wd_policy,
                "kernel_backend": kernel_backend if kernel_backend is not None else _UNSET,
            },
            unset_token=_UNSET, lr=lr, resolve_legacy_preset=resolve_preset,
        )  # fmt: skip
        self.precision_config, self.kernel_config, self.moe_config = p_cfg, k_cfg, m_cfg
        self.profile_name = prof_name
        self.mode, self.weight_mode = p_cfg.mode, _MODE_TO_INT[p_cfg.mode]
        self.block_size, self.min_numel = p_cfg.block_size, p_cfg.min_numel
        self.use_cautious, self.cautious_2d_only = p_cfg.use_cautious, p_cfg.cautious_2d_only
        self.exempt_cautious_param_ids = set(exempt_cautious_param_ids) if exempt_cautious_param_ids is not None else set()  # fmt: skip
        self.m_nf4_sr = p_cfg.m_nf4_sr
        self.m_codebook = validate_m_codebook(p_cfg.m_codebook, m_nf4_sr=self.m_nf4_sr)
        self.emb_state_fp32, self.emb_state_mode = bool(emb_state_fp32), p_cfg.emb_state_mode
        self.eco_ef_gain, self.eco_ef_cap = float(p_cfg.eco_ef_gain or 0.0), p_cfg.eco_ef_cap
        self.philox_rounds = p_cfg.philox_rounds
        self.use_triton, self.use_l1_lut = k_cfg.use_triton, k_cfg.use_l1_lut
        self.triton_kernel_version = str(triton_kernel_version)
        self.triton_num_warps, self.triton_num_stages = k_cfg.num_warps, k_cfg.num_stages
        self.triton_maxnreg, self.triton_waves_per_eu = k_cfg.maxnreg, k_cfg.waves_per_eu
        self.blocks_per_program, self.mt_max_numel = k_cfg.blocks_per_program, k_cfg.mt_max_numel
        self._mt_cache_max_entries = k_cfg.mt_cache_max_entries
        self.use_hw_bf16_sr = k_cfg.use_hw_bf16_sr
        self.capturable, self.global_seed = k_cfg.capturable, int(global_seed)
        self.sharded_optimizer, self.rank = bool(sharded_optimizer), int(rank)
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
        self.expert_chunked_3d, self.lazy_expert_step = m_cfg.expert_chunked_3d, m_cfg.lazy_expert_step  # fmt: skip
        self.cold_wd_policy: str = validate_cold_wd_policy(m_cfg.cold_wd_policy)
        self._active_expert_masks: dict[int, torch.Tensor] = {}

        self._warned_non_multiple_ids: set[int] = set()
        self.warn_non_multiple = str(warn_non_multiple)
        self._odd_dim_fp32_fallback_map: dict[int, tuple[str, int]] = {}
        self._odd_dim_summary_emitted: bool = False
        self._state_format_requested: str = state_format
        self._warned_dtype_fallback_ids: set[int] = set()
        self._warned_non_contig_ids: set[int] = set()
        self._warned_tp_moe3d_ids: set[int] = set()
        self._warned_dcp_stripped_meta: bool = False
        self._fp32_state_decision_cache: dict[int, bool] = {}
        self._param_index_cache: dict[int, tuple[dict[str, Any], int, int]] = {}
        self._mt_cache: OrderedDict[Any, Any] = OrderedDict()
        self._mt_cache_builds: int = 0
        self._transient_grad_overrides: dict[int, torch.Tensor] = {}
        self._plugin_mt_handles: dict[Any, Any] = {}
        self._plugin_scalar_bufs: dict[Any, Any] = {}
        eff_kb = kernel_backend if kernel_backend is not None else (k_cfg.backend if kernel is not None else None)  # fmt: skip
        init_kernel_backend_state(self, eff_kb)

        resolved_params, warned = resolve_init_param_groups(
            params, lr=lr, weight_decay=eff_wd, betas=betas, eps=eps,
            emb_state_fp32=self.emb_state_fp32, emb_state_mode=self.emb_state_mode,
            warn_untagged_params=warn_untagged_params,
        )  # fmt: skip
        self._warned_untagged_params = warned
        defaults = {"lr": lr, "betas": tuple(float(b) for b in betas), "eps": float(eps), "weight_decay": eff_wd, "capturable": self.capturable}  # fmt: skip
        super().__init__(resolved_params, defaults)
        if state_format == "auto":
            self.state_format = "subclass" if any(_is_dtensor(p) for g in self.param_groups for p in g["params"]) else "packed"  # fmt: skip
        else:
            self.state_format = state_format
        self._rebuild_param_index_cache()
        for g in self.param_groups:
            _validate_group_hparams(g)
        emit_startup_summary(
            self, profile_name=self.profile_name, quiet=bool(quiet_startup_summary)
        )

    def _policy_kw(self, p_local: torch.Tensor, group: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "eff_mode": self._effective_weight_mode(p_local, group),
            "philox_rounds": self.philox_rounds,
            "eco_ef_gain": self.eco_ef_gain,
            "eco_ef_cap": self.eco_ef_cap,
        }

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
        self._plugin_mt_handles.clear()
        self._plugin_scalar_bufs.clear()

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

    def flush_lazy_wd(self) -> int:
        """Alias for `flush_lazy_expert_decay()`."""
        return self.flush_lazy_expert_decay()

    def state_dict(self) -> dict[str, Any]:
        """Return Schema v2 `state_dict` preserving exact dtypes and flushing pending lazy WD."""
        if self.lazy_expert_step and self.cold_wd_policy == "lazy_exact":
            for st in self.state.values():
                if isinstance(st, dict) and "expert_log_decay_acc" in st and "log_decay_acc" in st:
                    if any(_is_cuda_capturing(_unwrap_local(p).device) for g in self.param_groups for p in g["params"]):  # fmt: skip
                        raise RuntimeError("Cannot flush lazy_exact WD in state_dict() during active CUDA Graph capture.")  # fmt: skip
                    self.flush_lazy_expert_decay()
                    break
        return serialize_state_dict(self, super().state_dict())

    def load_state_dict(
        self, state_dict: dict[str, Any], *, load_hparams: bool = True, strict_meta: bool = True,
        allow_dcp_stripped: bool = True, _map_device: torch.device | None = None,
    ) -> None:  # fmt: skip
        """Load a Schema v2 checkpoint with fail-closed validation and dtype/shape preservation."""
        deserialize_load_state_dict(
            self,
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=_map_device,
        )
        self._plugin_mt_handles.clear()
        self._plugin_scalar_bufs.clear()

    def switch_mode(self, mode: str) -> dict[str, Any]:
        """Hot-switch quantized BF16 mode between `'bf16_sr_noeco'` and `'bf16_int8_kahan'`."""
        allowed = ("bf16_sr_noeco", "bf16_int8_kahan")
        if mode not in allowed or self.mode not in allowed:
            raise ValueError(f"switch_mode supports {allowed} only (from={self.mode!r}, to={mode!r})")  # fmt: skip
        if self.eco_ef_gain != 0.0:
            raise ValueError(f"switch_mode requires eco_ef_gain == 0.0, got {self.eco_ef_gain!r}")
        for dev in {_unwrap_local(p).device for g in self.param_groups for p in g["params"]}:
            if _is_cuda_capturing(dev):
                raise RuntimeError("Cannot call switch_mode() during active CUDA Graph capture.")
        from_mode, k_alloc, k_freed, skipped_fp32, skipped_ovr = self.mode, 0, 0, 0, 0
        self.mode, self.weight_mode = mode, _MODE_TO_INT[mode]
        sw_ints = (_MODE_TO_INT["bf16_sr_noeco"], _MODE_TO_INT["bf16_int8_kahan"])
        for g in self.param_groups:
            g_ovr = g.get("mode")
            is_ext_ovr = g_ovr is not None and g_ovr not in allowed
            if g_ovr in allowed:
                g["mode"] = mode
            if not is_ext_ovr and g.get("weight_mode") in sw_ints:
                g["weight_mode"] = self.weight_mode
            for p in g["params"]:
                st = self.state.get(p)
                if st is None or "step" not in st:
                    continue
                p_loc = _unwrap_local(p)
                if is_ext_ovr:
                    skipped_ovr += 1
                    continue
                if should_use_emb_rowv(self, p, g) or p_loc.dtype != torch.bfloat16 or p_loc.numel() == 0:  # fmt: skip
                    skipped_fp32 += 1
                    continue
                if mode == "bf16_int8_kahan" and st.get("kahan_i8") is None:
                    if "expert_steps" in st:
                        k_loc = torch.zeros((int(p_loc.shape[0]), math.prod(p_loc.shape[1:])), dtype=torch.int8, device=p_loc.device)  # fmt: skip
                        st["kahan_i8"] = wrap_like_dtensor(k_loc, p, shape=(int(p.shape[0]),) + tuple(k_loc.shape[1:])) if _is_dtensor(p) else k_loc  # fmt: skip
                    elif _is_dtensor(p):
                        st["kahan_i8"] = wrap_like_dtensor(torch.zeros(p_loc.shape, dtype=torch.int8, device=p_loc.device), p)  # fmt: skip
                    else:
                        st["kahan_i8"] = torch.zeros(p_loc.numel(), dtype=torch.int8, device=p_loc.device)  # fmt: skip
                    k_alloc += 1
                elif mode == "bf16_sr_noeco" and "kahan_i8" in st:
                    st.pop("kahan_i8", None)
                    k_freed += 1
        self._mt_cache.clear()
        self._plugin_mt_handles.clear()
        self._fp32_state_decision_cache.clear()
        return {"from_mode": from_mode, "to_mode": mode, "kahan_allocated": k_alloc, "kahan_freed": k_freed, "skipped_fp32": skipped_fp32, "skipped_override": skipped_ovr}  # fmt: skip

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

    def set_active_expert_mask(self, param: torch.Tensor, mask: torch.Tensor | None) -> None:
        """Supply per-expert bool/uint8 mask or `tokens_per_expert` counts to skip grad scans."""
        if mask is None:
            self._active_expert_masks.pop(id(param), None)
            return
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"active_expert_mask must be a torch.Tensor or None, got {type(mask).__name__}")  # fmt: skip
        self._active_expert_masks[id(param)] = mask

    def flush_lazy_expert_decay(self) -> int:
        """Flush closed-form cold-expert weight decay catch-up before eval or checkpoint save."""
        total = 0
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state.get(p)
                    if st is not None:
                        total += flush_lazy_expert_decay_state(p, st)
        return total

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear native gradients and release controller transient FP32 buffers."""
        super().zero_grad(set_to_none=set_to_none)
        if self._step_controller is not None:
            self._step_controller.release_transient_grads(clear_native_grads=set_to_none)

    def _effective_weight_mode(self, p_local: torch.Tensor, group: dict[str, Any] | None = None) -> int:  # fmt: skip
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
        if hasattr(p, "placements") and has_non_dim0_shard(p.placements):
            pid = id(p)
            if pid not in self._warned_tp_moe3d_ids:
                self._warned_tp_moe3d_ids.add(pid)
                warnings.warn(f"MoE3D expert-chunked state requires Shard(0) along expert dim 0, got {p.placements!r}; falling back to dense/FP32 per-shard state.", UserWarning, stacklevel=3)  # fmt: skip
            return False
        return bool(group["is_moe_grouped"]) if "is_moe_grouped" in group else True

    def _should_use_fp32_state(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        pid = id(p)
        is_registered = pid in self._param_index_cache
        if is_registered and (cached := self._fp32_state_decision_cache.get(pid)) is not None:
            return cached
        p_local = _unwrap_local(p)
        decision = False
        if bool(group.get("fp32_state", False)) or (
            (self.emb_state_fp32 or self.emb_state_mode == "row_v_int8_m")
            and bool(group.get("zipsr_emb", False)) and not should_use_emb_rowv(self, p, group)
        ) or p_local.ndim < 2 or int(p.numel()) == 0:  # fmt: skip
            decision = True
        elif self._should_use_moe3d(p, group) and int(p.numel()) >= self.min_numel:
            decision = False
        elif int(p.numel()) < self.min_numel:
            decision = True
        elif _is_dtensor(p):
            if not check_dtensor_block_aligned(p, p_local, self.block_size):
                if pid not in self._warned_non_multiple_ids:
                    self._warned_non_multiple_ids.add(pid)
                    warnings.warn(f"DTensor shape={tuple(int(s) for s in p.shape)} with placements={p.placements!r} is not topology-invariantly divisible by block_size={self.block_size}; falling back to FP32 optimizer state.", UserWarning, stacklevel=3)  # type: ignore[attr-defined]  # fmt: skip
                decision = True
        elif (n_local := int(p_local.numel())) % self.block_size != 0:
            record_odd_dim_fp32_fallback(self, p, n_local)
            decision = True
        if is_registered:
            self._fp32_state_decision_cache[pid] = decision
        return decision

    def _should_apply_cautious(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.use_cautious or bool(group.get("cautious_exempt", False)) or id(p) in self.exempt_cautious_param_ids:  # fmt: skip
            return False
        return not (self.cautious_2d_only and _unwrap_local(p).ndim < 2)

    def _derive_seed(self, p: torch.Tensor, group: dict[str, Any], p_idx: int, global_p_idx: int, step_int: int) -> int:  # fmt: skip
        names = group.get("param_names")
        fqn = names[p_idx] if (names is not None and p_idx < len(names)) else f"p{global_p_idx}"
        shard_coord = extract_dtensor_shard_coord(p)
        if shard_coord or self.global_seed != 0:
            return derive_hsdp_sr_seed(self.global_seed, step_int, fqn, shard_coord)
        return compute_ddp_sr_step_seed(step_int, global_p_idx, rank=self.rank, sharded_optimizer=self.sharded_optimizer)  # fmt: skip

    def _init_param_state(self, p: torch.Tensor, group: dict[str, Any], *, use_fp32_state: bool, capturable: bool) -> dict[str, Any]:  # fmt: skip
        return init_param_state(
            p, group, use_fp32_state=use_fp32_state, capturable=capturable,
            eff_mode=self._effective_weight_mode(_unwrap_local(p), group),
            block_size=self.block_size, state_format=self.state_format,
            use_moe3d=self._should_use_moe3d(p, group), use_emb_rowv=should_use_emb_rowv(self, p, group),
        )  # fmt: skip

    def _writeback_bf16_policy(
        self, p_local: torch.Tensor, w_flat: torch.Tensor, upd: torch.Tensor, m_new: torch.Tensor,
        g_flat: torch.Tensor, den: torch.Tensor, st: dict[str, Any], *,
        lr_f: float | torch.Tensor, bc1: float | torch.Tensor, decay: float | torch.Tensor,
        eff_mode: int, base_seed: int, step_counter: int | torch.Tensor,
        lr_sc_dev: torch.Tensor | None = None,
    ) -> torch.Tensor:  # fmt: skip
        return writeback_bf16_policy(
            p_local, w_flat, upd, m_new, g_flat, den, st, lr_f=lr_f, bc1=bc1, decay=decay,
            base_seed=base_seed, step_counter=step_counter, lr_sc_dev=lr_sc_dev,
            **{**self._policy_kw(p_local, None), "eff_mode": eff_mode},
        )  # fmt: skip

    def _step_fp32_state_param(
        self, p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
        lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float, capturable: bool,
        use_cautious: bool, base_seed: int = 0, lr_scale: torch.Tensor | None = None,
        group: dict[str, Any] | None = None,
    ) -> None:  # fmt: skip
        step_fp32_state_param(
            p_local, g_local, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, capturable=capturable,
            use_cautious=use_cautious, block_size=self.block_size, base_seed=base_seed,
            lr_scale=lr_scale, **self._policy_kw(p_local, group),
        )  # fmt: skip

    def _step_quant_cpu_or_eager(
        self, p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
        lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float, base_seed: int,
        capturable: bool, use_cautious: bool, lr_scale: torch.Tensor | None = None,
        group: dict[str, Any] | None = None,
    ) -> None:  # fmt: skip
        step_quant_cpu_or_eager(
            p_local, g_local, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, base_seed=base_seed,
            capturable=capturable, use_cautious=use_cautious, state_format=self.state_format,
            block_size=self.block_size, m_nf4_sr=self.m_nf4_sr, m_codebook=self.m_codebook,
            lr_scale=lr_scale, **self._policy_kw(p_local, group),
        )  # fmt: skip

    def _flush_fp32_foreach_bucket(self, items: list[dict[str, Any]]) -> None:
        flush_fp32_foreach_bucket(items, philox_rounds=self.philox_rounds)

    def _build_or_get_mt_bucket(self, topo_key: tuple[Any, ...], items: list[dict[str, Any]], *, blocks_per_program: int | None = None) -> dict[str, Any]:  # fmt: skip
        bpp = self.blocks_per_program if blocks_per_program is None else blocks_per_program
        bucket, built_new = build_or_get_mt_bucket(self._mt_cache, self._mt_cache_max_entries, topo_key, items, blocks_per_program=bpp)  # fmt: skip
        if built_new:
            self._mt_cache_builds += 1
        return bucket

    def _get_or_init_state(self, p: torch.Tensor, group: dict[str, Any], *, use_fp32_state: bool, capturable: bool) -> tuple[dict[str, Any], bool]:  # fmt: skip
        st = self.state.get(p)
        if st is None or "step" not in st:
            init_st = self._init_param_state(p, group, use_fp32_state=use_fp32_state, capturable=capturable)  # fmt: skip
            if st is None:
                st = init_st
            else:
                for k, v in init_st.items():
                    st.setdefault(k, v)
            self.state[p] = st
            return st, True
        return st, False

    def _step_one_param(
        self, p: torch.Tensor, group: dict[str, Any], p_idx: int, global_p_idx: int, *,
        grad_override: torch.Tensor | None = None, lr_scale: torch.Tensor | None = None,
    ) -> None:  # fmt: skip
        g = grad_override if grad_override is not None else self._transient_grad_overrides.get(id(p), p.grad)  # fmt: skip
        if g is None:
            return
        if g.is_sparse:
            raise RuntimeError("ZipSRAdamW does not support sparse gradients")
        if torch.is_complex(p) or torch.is_complex(g):
            raise RuntimeError("ZipSRAdamW does not support complex parameters or gradients")
        p_local, g_local = _unwrap_local(p), _unwrap_local(g)
        if p_local.numel() == 0:
            return
        lr, (b1, b2) = group["lr"], group["betas"]
        eps, wd = float(group["eps"]), float(group["weight_decay"])
        capturable = bool(group.get("capturable", self.capturable))
        use_fp32_state = self._should_use_fp32_state(p, group)
        st, initialized = self._get_or_init_state(p, group, use_fp32_state=use_fp32_state, capturable=capturable)  # fmt: skip
        if initialized and not capturable and _is_zero_lr(lr):
            return
        if maybe_step_emb_rowv(self, p, p_local, g_local, group, st, lr_scale):
            return
        if use_fp32_state:
            self._step_fp32_state_param(p_local, g_local, st, lr=lr, b1=float(b1), b2=float(b2), eps=eps, wd=wd, capturable=capturable, use_cautious=self._should_apply_cautious(p, group), base_seed=self._derive_seed(p, group, p_idx, global_p_idx, 0), lr_scale=lr_scale, group=group)  # fmt: skip
            apply_target_ema_fp32_param(self, p, p_local, lr_scale=lr_scale)
            return
        if self._should_use_moe3d(p, group):
            am = run_moe3d_step(self, p, p_local, g_local, group, st, p_idx, global_p_idx, lr=lr, b1=float(b1), b2=float(b2), eps=eps, wd=wd, capturable=capturable, lr_scale=lr_scale)  # fmt: skip
            record_optimizer_step_stats(self.monitor, step=active_monitor_step(self), st=st, lr_scale=lr_scale, active_mask=am)  # fmt: skip
            return
        base_seed = self._derive_seed(p, group, p_idx, global_p_idx, 0)
        eff_mode, use_cautious = self._effective_weight_mode(p_local, group), self._should_apply_cautious(p, group)  # fmt: skip
        ep_kw = dict(lr=lr, b1=float(b1), b2=float(b2), eps=eps, wd=wd, base_seed=base_seed, capturable=capturable, eff_mode=eff_mode, use_cautious=use_cautious, lr_scale=lr_scale)  # fmt: skip
        if maybe_dispatch_any_epilogue(
            self, p, p_local, g_local, st, **ep_kw
        ) or try_launch_triton_single(
            self,
            p,
            p_local,
            g_local,
            st,
            triton_available=TRITON_ZIPSR_AVAILABLE,
            is_triton_device_fn=is_triton_device,
            validate_dtypes_fn=validate_triton_kernel_dtypes,
            launch_single_fn=launch_zipsr_single_step,
            param_id=global_p_idx,
            **ep_kw,
        ):
            record_optimizer_step_stats(self.monitor, step=active_monitor_step(self), st=st, lr_scale=lr_scale)  # fmt: skip
            return
        if self.triton_maxnreg is not None:
            triton_launch_kwargs(p_local.device, num_warps=self.triton_num_warps, num_stages=self.triton_num_stages, maxnreg=self.triton_maxnreg)  # fmt: skip
        self._step_quant_cpu_or_eager(p_local, g_local, st, lr=lr, b1=float(b1), b2=float(b2), eps=eps, wd=wd, base_seed=base_seed, capturable=capturable, use_cautious=use_cautious, lr_scale=lr_scale, group=group)  # fmt: skip
        record_optimizer_step_stats(self.monitor, step=active_monitor_step(self), st=st, lr_scale=lr_scale)  # fmt: skip

    def step_single_param(self, param: torch.Tensor, *, grad_override: torch.Tensor | None = None, lr_scale: torch.Tensor | None = None) -> None:  # fmt: skip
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
            self._step_one_param(param, group, local_idx, global_idx, grad_override=grad_override, lr_scale=lr_scale)  # fmt: skip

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
                step_ctx = StepContext(step=self._global_step, loss=float(loss) if isinstance(loss, (int, float)) else None, metadata={"raw_loss": loss} if loss is not None else {})  # fmt: skip
                for _plugin in list(self._plugins.values()):
                    _plugin.on_step_pre(self, step_ctx)
                    if step_ctx.skip_step:
                        self._global_step -= 1
                        return loss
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
                    st, initialized = self._get_or_init_state(p, group, use_fp32_state=use_fp32_state, capturable=capturable)  # fmt: skip
                    if initialized and not capturable and _is_zero_lr(lr):
                        global_idx += 1
                        continue
                    if use_fp32_state:
                        if capturable:
                            self._step_one_param(p, group, local_idx, global_idx)
                        else:
                            enqueue_fp32_step_item(self, fp32_foreach_buckets, fp32_fallback_items, p, p_local, g_local, group, st, local_idx, global_idx, lr=lr, b1=float(b1), b2=float(b2), eps=eps, wd=wd)  # fmt: skip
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
                            capturable=capturable,
                        )
                    ):
                        global_idx += 1
                        continue
                    self._step_one_param(p, group, local_idx, global_idx)
                    global_idx += 1
            flush_mt_buckets(
                self, mt_buckets, is_accelerator_tensor_fn=is_accelerator_tensor,
                get_device_module_fn=get_device_module, launch_single_fn=launch_zipsr_single_step,
                launch_mt_fn=launch_zipsr_multitensor_step,
            )  # fmt: skip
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
        ps = compute_state_probe_stats(self.state, odd_dim_fallback_map=self._odd_dim_fp32_fallback_map)  # fmt: skip
        return {
            "loss": loss, "num_quantized_params": ps[0], "num_fp32_params": ps[1],
            "state_bytes": ps[2], "num_odd_dim_fp32_fallback": ps.num_odd_dim_fp32_fallback,
            "odd_dim_fp32_fallback_bytes": ps.odd_dim_fp32_fallback_bytes,
        }  # fmt: skip


ZIPSRSynthAdamW = ZipSRAdamW
