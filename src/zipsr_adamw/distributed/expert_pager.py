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
"""Expert-granular pinned-host pager extending `CPUOffloadZipSR` for 30B-80B MoE SFT.

Design invariants:
  - For 3D `[E, O, I]` and 4D `[E, 2, F, D]` grouped-expert parameters, stores per-expert
    4-bit states `[E, blocks_per_expert, 64]` + scales `[E, blocks_per_expert]` + `expert_steps[E]`
    in (pinned) host RAM (wrapped as CPU-mirror `DTensor`s on FSDP2 parameters) and skips
    H2D/D2H completely for cold experts (`active_expert_mask[e] == 0`).
  - Uses the inherited 4096-byte aligned contiguous `_AlignedSlabPool` with ring-buffered async
    D2H writeback (no per-parameter blocking `ev_d2h.synchronize()`).
  - Fail-closed `MemoryError` check if persistent host bytes + staging slabs exceed
    `host_ram_budget_gb` and `nvme_spill_dir is None`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable
from typing import Any, Literal

import torch

from .._device import get_device_module, is_accelerator_tensor
from .._dtensor import unwrap_local as _unwrap_local
from ..core.runtime_meta import clear_host_weight, clear_logical_shape, get_logical_shape
from ..kernels.triton_moe3d import (
    detect_active_expert_mask,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
    moe_expert_state_geometry,
)
from ..optim import ZipSRAdamW
from ..runtime.host_dma import create_device_event
from .cpu_offload import CPUOffloadZipSR, _state_dict_to_host
from .moe_weight_hooks import ExpertLRUCache, attach_dual_paged_moe_hooks

PageMode = Literal["states_only", "weights_and_states"]


def _evict_non_moe_gpu_scalars(host_st: dict[str, Any]) -> None:
    """Move any accelerator metadata scalars (e.g. `ema_grad_norm`) placed in `host_st` to CPU."""
    for mk in ("ema_grad_norm", "ema_norm_step"):
        val = host_st.get(mk)
        if isinstance(val, torch.Tensor) and val.device.type != "cpu":
            host_st[mk] = _unwrap_local(val).detach().to(device="cpu").clone()


def estimate_moe_host_ram_bytes(
    n_params: int,
    *,
    weight_bpp: float = 2.0,
    state_bpp: float = 1.0625,
    staging_bytes: int = 256 * 1024 * 1024,
    host_ram_budget_gb: float = 112.0,
    total_system_ram_gb: float = 128.0,
    warn_on_exceed: bool = True,
) -> dict[str, Any]:
    """Estimate host RAM requirements for full-parameter MoE BF16 + ZipSR 4-bit training.

    Uses decimal GB (`1e9` bytes) to align with RAM module capacities (`128 GB`, `91.9 GB`, `160 GB`).
    """
    n_p = float(n_params)
    wt_bytes = n_p * float(weight_bpp)
    st_bytes = n_p * float(state_bpp)
    comb_bytes = wt_bytes + st_bytes
    total_bytes = comb_bytes + float(staging_bytes)
    wt_gb = wt_bytes / 1e9
    st_gb = st_bytes / 1e9
    comb_gb = comb_bytes / 1e9
    total_gb = total_bytes / 1e9
    fp32_oom_gb = (n_p * 12.0) / 1e9
    compression_vs_fp32_oom = fp32_oom_gb / max(comb_gb, 1e-9)
    fits_budget = total_gb <= float(host_ram_budget_gb)
    fits_128gb = comb_gb <= float(total_system_ram_gb)

    warning_msg: str | None = None
    if comb_gb > float(total_system_ram_gb):
        recommended_mode = "nvme_spill_or_fp8_cold_weights"
        warning_msg = (
            f"Estimated MoE full-parameter footprint ({comb_gb:.1f} GB: "
            f"weights={wt_gb:.1f} GB + 4-bit state={st_gb:.1f} GB) exceeds "
            f"{total_system_ram_gb:.1f} GB host RAM. Configure nvme_spill_dir or "
            "FP8/NF4 cold weight storage instead of RAM-resident BF16 weights."
        )
    elif not fits_budget:
        recommended_mode = "states_only_or_nvme_spill"
        warning_msg = (
            f"Estimated MoE footprint with staging ({total_gb:.1f} GB) exceeds "
            f"host_ram_budget_gb={host_ram_budget_gb:.1f} GB inside "
            f"{total_system_ram_gb:.1f} GB RAM; consider page_mode='states_only' "
            "or nvme_spill_dir."
        )
    else:
        recommended_mode = "weights_and_states"

    if warn_on_exceed and warning_msg is not None:
        warnings.warn(warning_msg, UserWarning, stacklevel=2)

    return {
        "n_params": int(n_params),
        "weight_bytes": int(wt_bytes),
        "state_bytes": int(st_bytes),
        "combined_persistent_bytes": int(comb_bytes),
        "staging_bytes": int(staging_bytes),
        "total_bytes": int(total_bytes),
        "weight_gb": wt_gb,
        "state_gb": st_gb,
        "combined_persistent_gb": comb_gb,
        "total_gb": total_gb,
        "fp32_oom_gb": fp32_oom_gb,
        "compression_vs_fp32_oom": compression_vs_fp32_oom,
        "fits_budget": bool(fits_budget),
        "fits_128gb": bool(fits_128gb),
        "recommended_mode": recommended_mode,
        "warning": warning_msg,
    }


class ExpertPagedZipSR(CPUOffloadZipSR):
    """Per-expert pinned-host pager extending `CPUOffloadZipSR` for 30B-80B MoE SFT.

    Skips H2D/D2H transfers and optimizer updates completely for cold experts
    (`active_expert_mask[e] == 0`) while isolating block-128 scales per expert.

    Note: `hot_cache_experts` is a **global** LRU slot budget shared across all
    wrapped `(layer_id, param_idx, expert_id)` entries (for example,
    `8 layers x 2 tensors x 4 active experts = 64` entries).
    """

    def __init__(
        self,
        params_or_optimizer: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | ZipSRAdamW,
        *,
        page_mode: PageMode = "states_only",
        model: torch.nn.Module | None = None,
        cold_weight_dtype: str = "bf16",
        hot_cache_experts: int = 0,
        hot_cache_mb: int = 0,
        grad_accum: int = 1,
        host_ram_budget_gb: float = 112.0,
        nvme_spill_dir: str | None = None,
        prefetch_depth: int = 2,
        pin_memory: bool = True,
        lazy_expert_step: bool = True,
        lazy_skip_cold_experts: bool | None = None,
        strict_ram_budget: bool = True,
        defer_hook_attach: bool = False,
        **optimizer_kwargs: Any,
    ) -> None:
        if page_mode not in ("states_only", "weights_and_states"):
            raise ValueError(
                f"page_mode must be 'states_only' or 'weights_and_states', got {page_mode!r}"
            )
        norm_cold_dtype = str(cold_weight_dtype).lower()
        if norm_cold_dtype == "bfloat16":
            norm_cold_dtype = "bf16"
        if norm_cold_dtype != "bf16":
            warnings.warn(
                "ExpertPagedZipSR(cold_weight_dtype=...) placeholder parameter is deprecated and will be removed in v0.4; only 'bf16' is supported.",
                FutureWarning,
                stacklevel=2,
            )
            raise ValueError(
                f"cold_weight_dtype={cold_weight_dtype!r} is intentionally blocked as a masterless-SR "
                "safety guardrail: BF16 cold weights preserve exact theta_t == q_t updates "
                "(MiniCPM5-15B ~44.1-45.9 GB, Qwen3-30B-A3B ~91.9-93.5 GB inside 128 GB RAM). "
                "For FP8/MXFP8 GEMM acceleration, use the M3.1 single-pass read-only epilogue cache "
                "(zipsr_adamw.integrations.fp8_cache) instead."
            )
        if nvme_spill_dir is not None:
            warnings.warn(
                "ExpertPagedZipSR(nvme_spill_dir=...) placeholder parameter is deprecated and will be removed in v0.4; NVMe spill is an explicit non-goal.",
                FutureWarning,
                stacklevel=2,
            )
            raise ValueError(
                "ExpertPagedZipSR nvme_spill_dir offloading is an explicit low-priority non-goal "
                "(3.0625 B/p already fits 50B models in 143.8 GiB RAM and Qwen3-30B-A3B in 93.5 GB); "
                "pass nvme_spill_dir=None."
            )
        if float(host_ram_budget_gb) <= 0.0:
            raise ValueError(f"host_ram_budget_gb must be > 0, got {host_ram_budget_gb}")
        if int(prefetch_depth) < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if bool(optimizer_kwargs.get("capturable", False)) or (
            isinstance(params_or_optimizer, ZipSRAdamW)
            and (
                bool(params_or_optimizer.capturable)
                or any(bool(g.get("capturable", False)) for g in params_or_optimizer.param_groups)
            )
        ):
            raise ValueError(
                "capturable=True is not supported on ExpertPagedZipSR while host paging is active; "
                "pass capturable=False."
            )

        if model is None and isinstance(params_or_optimizer, torch.nn.Module):
            model = params_or_optimizer
        if page_mode == "weights_and_states" and model is None and not defer_hook_attach:
            raise ValueError(
                "ExpertPagedZipSR(page_mode='weights_and_states') requires model=<nn.Module> "
                "(or pass defer_hook_attach=True to attach dual-paged hooks later)."
            )

        is_pre_built_opt = isinstance(params_or_optimizer, ZipSRAdamW)
        if not is_pre_built_opt:
            optimizer_kwargs.setdefault("expert_chunked_3d", True)
        super().__init__(
            params_or_optimizer,
            pin_memory=pin_memory,
            double_buffer=(int(prefetch_depth) >= 2),
            prefetch_depth=int(prefetch_depth),
            **optimizer_kwargs,
        )
        self.page_mode: PageMode = page_mode
        self.cold_weight_dtype: str = norm_cold_dtype
        self.grad_accum: int = int(grad_accum)
        self.host_ram_budget_gb = float(host_ram_budget_gb)
        self.nvme_spill_dir = nvme_spill_dir
        self.lazy_expert_step = bool(
            lazy_expert_step if lazy_skip_cold_experts is None else lazy_skip_cold_experts
        )
        self.lazy_skip_cold_experts = self.lazy_expert_step
        self.strict_ram_budget = bool(strict_ram_budget)
        self._next_sib_slot: int = 0

        # Dual-paging state (`page_mode="weights_and_states"`).
        self.host_weights: dict[torch.Tensor, torch.Tensor] = {}
        self._host_weight_raws: dict[torch.Tensor, torch.Tensor] = {}
        self._host_weight_pinned: dict[torch.Tensor, bool] = {}
        self._lru_cache = ExpertLRUCache(max_experts=hot_cache_experts, max_mb=hot_cache_mb)
        self._ckpt_layers: set[int] = set()
        self._fwd_seen_layers: set[int] = set()
        self._bwd_weight_pin: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._layer_micro_step: dict[int, int] = {}
        self._grad_accum_bufs: dict[int, dict[int, torch.Tensor]] = {}
        self._pending_sparse_grads: dict[torch.Tensor, dict[int, torch.Tensor]] = {}
        self._pending_sparse_meta: dict[torch.Tensor, tuple[int, int]] = {}
        self._staged_sparse_grads: dict[
            torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, int, int]]
        ] = {}
        self.max_pinned_layers_seen: int = 0
        self.bwd_pin_hits: int = 0
        self.weight_bytes_transferred: int = 0
        self.weight_bytes_skipped: int = 0
        self.moe_hook_handle: Any | None = None
        self._closed: bool = False

        if not bool(self.base_optimizer.expert_chunked_3d):
            warnings.warn(
                "ExpertPagedZipSR received an optimizer with expert_chunked_3d=False; "
                "per-expert lazy paging is inactive (falling back to whole-tensor offload). "
                "Pass expert_chunked_3d=True when constructing ZipSRAdamW.",
                UserWarning,
                stacklevel=2,
            )
        else:
            n_moe_matched = sum(
                1
                for g in self.base_optimizer.param_groups
                for p in g["params"]
                if self._is_moe_grouped_param(p, g)
            )
            if n_moe_matched == 0:
                warnings.warn(
                    "ExpertPagedZipSR matched 0 grouped 3D/4D MoE parameters; per-expert lazy "
                    "paging is inactive (falling back to whole-tensor offload). Check parameter "
                    "names or group metadata ('is_moe_grouped').",
                    UserWarning,
                    stacklevel=2,
                )

        # Cumulative paging accounting telemetry.
        self.experts_total_seen: int = 0
        self.experts_active_transferred: int = 0
        self.experts_cold_skipped: int = 0
        self.bytes_transferred_estimate: int = 0
        self.bytes_skipped_estimate: int = 0

        if self.strict_ram_budget:
            self._check_host_ram_budget()

        if self.page_mode == "weights_and_states" and model is not None:
            self.moe_hook_handle = attach_dual_paged_moe_hooks(model, self)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register a param group while rejecting `capturable=True` and enforcing RAM budget."""
        if bool(param_group.get("capturable", False)):
            raise ValueError(
                "capturable=True is not supported on ExpertPagedZipSR while host paging is active; "
                "pass capturable=False."
            )
        super().add_param_group(param_group)
        if self.strict_ram_budget:
            try:
                self._check_host_ram_budget()
            except MemoryError:
                self.base_optimizer.param_groups.pop()
                self.base_optimizer._rebuild_param_index_cache()
                self.base_optimizer._fp32_state_decision_cache.clear()
                self.base_optimizer._mt_cache.clear()
                raise

    def _param_logical_shape(self, p: torch.Tensor) -> tuple[int, ...]:
        if p in self.host_weights:
            return tuple(int(d) for d in self.host_weights[p].shape)
        ls = get_logical_shape(p)
        if ls is not None:
            return tuple(int(d) for d in ls)
        return tuple(int(d) for d in _unwrap_local(p).shape)

    def detach_moe_hooks(self) -> None:
        if self.moe_hook_handle is not None:
            self.moe_hook_handle.detach()
            self.moe_hook_handle = None

    def close(self) -> None:
        """Idempotently flush DMA, detach MoE hooks, restore weights safely, and release slab pools."""
        if self._closed:
            return
        self._closed = True
        try:
            self.flush_async()
        finally:
            try:
                self.detach_moe_hooks()
                # Preserve any live weights when defer_hook_attach=True left host_weights populated.
                from .moe_weight_hooks import _safe_restore_param

                for p, hw in list(self.host_weights.items()):
                    _safe_restore_param(p, hw)
                    clear_logical_shape(p)
                    clear_host_weight(p)
            finally:
                self._bwd_weight_pin.clear()
                self._ckpt_layers.clear()
                self._fwd_seen_layers.clear()
                self._lru_cache.clear()
                self._grad_accum_bufs.clear()
                self._layer_micro_step.clear()
                self._pending_sparse_grads.clear()
                self._pending_sparse_meta.clear()
                self._staged_sparse_grads.clear()
                self.host_weights.clear()
                self._host_weight_raws.clear()
                self._host_weight_pinned.clear()
                self._slab_pool.close()
                self.base_optimizer._mt_cache.clear()

    def __enter__(self) -> ExpertPagedZipSR:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def _is_moe_grouped_param(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.base_optimizer.expert_chunked_3d:
            return False
        flag = group.get("is_moe_grouped", None)
        if flag is False:
            return False
        sh = self._param_logical_shape(p)
        if len(sh) not in (3, 4):
            return False
        if math.prod(sh[1:]) < self.base_optimizer.block_size:
            return False
        return True

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        self._grad_accum_bufs.clear()
        self._layer_micro_step.clear()
        self._pending_sparse_grads.clear()
        self._pending_sparse_meta.clear()
        self._staged_sparse_grads.clear()
        self._ckpt_layers.clear()
        self._fwd_seen_layers.clear()
        self._bwd_weight_pin.clear()

    def _check_host_ram_budget(self) -> None:
        total_state_bytes = int(self._slab_pool.host_bytes())
        total_weight_bytes = 0
        seen: set[int] = set()
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                p_loc = _unwrap_local(p)
                sh = self._param_logical_shape(p)
                numel = math.prod(sh) if sh else 0
                if self.base_optimizer._should_use_fp32_state(p, g):
                    bpp = 8.0
                    if (
                        self.base_optimizer.mode == "bf16_int8_kahan"
                        and p_loc.dtype == torch.bfloat16
                    ):
                        bpp += 1.0
                else:
                    bpp = 1.0625
                    if (
                        self.base_optimizer.mode == "bf16_int8_kahan"
                        and p_loc.dtype == torch.bfloat16
                    ):
                        bpp += 1.0
                total_state_bytes += int(math.ceil(numel * bpp))
                if self.page_mode == "weights_and_states" and self._is_moe_grouped_param(p, g):
                    elem_sz = (
                        int(self.host_weights[p].element_size())
                        if p in self.host_weights
                        else int(p_loc.element_size())
                    )
                    total_weight_bytes += int(numel * elem_sz)
        # Account for already-attached dual-paged weights even if frozen / outside param_groups.
        for hp, hw in self.host_weights.items():
            if id(hp) not in seen:
                total_weight_bytes += int(hw.numel() * hw.element_size())
        est_gb = float(total_state_bytes + total_weight_bytes) / 1e9
        if est_gb > self.host_ram_budget_gb:
            raise MemoryError(
                f"ExpertPagedZipSR persistent host footprint ({est_gb:.4f} GB: "
                f"weights={float(total_weight_bytes) / 1e9:.4f} GB, "
                f"states+slabs={float(total_state_bytes) / 1e9:.4f} GB) "
                f"exceeds host_ram_budget_gb={self.host_ram_budget_gb:.4f} GB and nvme_spill_dir is None."
            )

    def report_device_vs_host_bytes(self) -> dict[str, int]:
        """Extend byte accounting with dual-paged `host_weights` and device `_lru_cache`."""
        rep = super().report_device_vs_host_bytes()
        host_wt_bytes = sum(int(t.numel() * t.element_size()) for t in self.host_weights.values())
        host_wt_pinned = sum(
            int(t.numel() * t.element_size()) for t in self.host_weights.values() if t.is_pinned()
        )
        lru_dev_bytes = int(self._lru_cache.cur_bytes)
        rep["host_weight_bytes"] = int(host_wt_bytes)
        rep["device_lru_bytes"] = int(lru_dev_bytes)
        rep["param_host_bytes"] = int(rep["param_host_bytes"]) + int(host_wt_bytes)
        rep["state_device_bytes"] = int(rep["state_device_bytes"]) + lru_dev_bytes
        rep["persistent_state_device_bytes"] = (
            int(rep["persistent_state_device_bytes"]) + lru_dev_bytes
        )
        rep["state_pinned_host_bytes"] = int(rep["state_pinned_host_bytes"]) + int(host_wt_pinned)
        rep["device_total_bytes"] = int(rep["param_device_bytes"]) + int(rep["state_device_bytes"])
        rep["host_total_bytes"] = int(rep["param_host_bytes"]) + int(rep["state_host_bytes"])
        rep["total_bytes"] = int(rep["device_total_bytes"]) + int(rep["host_total_bytes"])
        return rep

    def _ensure_moe_host_state(self, p: torch.Tensor) -> tuple[dict[str, Any], bool]:
        existing = self.host_state.get(p)
        if existing is not None and "expert_steps" in existing:
            _evict_non_moe_gpu_scalars(existing)
            return existing, False
        p_ref = self.host_weights[p] if p in self.host_weights else _unwrap_local(p)
        p_loc = _unwrap_local(p)
        eff_mode = self.base_optimizer._effective_weight_mode(p_ref)
        raw_st = init_moe3d_expert_state(p_ref, weight_mode=eff_mode, device=torch.device("cpu"))
        host_st = _state_dict_to_host(
            raw_st,
            use_pin_memory=self.use_pin_memory,
            target_device=p_loc.device if p_loc.device.type != "cpu" else None,
            ref_param=p,
        )
        # Merge any pre-existing non-MoE keys (e.g. ema_grad_norm, ema_norm_step, ema_world_size) onto CPU.
        if existing is not None:
            for ek, ev in existing.items():
                if ek in host_st:
                    continue
                if isinstance(ev, torch.Tensor):
                    host_st[ek] = _unwrap_local(ev).detach().to(device="cpu").clone()
                else:
                    host_st[ek] = ev
        _evict_non_moe_gpu_scalars(host_st)
        self.host_state[p] = host_st
        return host_st, True

    def _step_moe_param_paged(
        self,
        p: torch.Tensor,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
        active_expert_mask: torch.Tensor | None = None,
        active_idx_cpu: torch.Tensor | None = None,
        slot_idx: int = 0,
    ) -> None:
        g = (
            grad_override
            if grad_override is not None
            else self._transient_grad_overrides.get(id(p), p.grad)
        )
        if g is None:
            return
        p_loc = _unwrap_local(p)
        g_loc = _unwrap_local(g)
        num_experts, expert_numel, blocks_per_expert = moe_expert_state_geometry(p_loc.shape)
        if num_experts == 0 or expert_numel == 0:
            return

        host_st, newly_init = self._ensure_moe_host_state(p)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        if newly_init and not capturable and self._group_lr_is_zero(group):
            return

        if active_expert_mask is None:
            eff_mask = (
                detect_active_expert_mask(g_loc)
                if self.lazy_expert_step
                else torch.ones(num_experts, dtype=torch.uint8, device=g_loc.device)
            )
        else:
            eff_mask = active_expert_mask.to(device=g_loc.device, dtype=torch.uint8).reshape(
                num_experts
            )

        if active_idx_cpu is not None:
            idx_cpu = active_idx_cpu.to(device="cpu", dtype=torch.int64).reshape(-1)
            n_active = int(idx_cpu.numel())
            active_idx_t = idx_cpu.to(device=p_loc.device, dtype=torch.int64)
        else:
            active_idx_t = torch.nonzero(eff_mask > 0, as_tuple=False).reshape(-1)
            n_active = int(active_idx_t.numel())
            idx_cpu = (
                active_idx_t.to(device="cpu", dtype=torch.int64)
                if is_accelerator_tensor(p_loc)
                else active_idx_t
            )

        n_cold = num_experts - n_active
        has_kahan = "kahan_i8" in host_st
        bytes_per_expert_state = (
            blocks_per_expert * (64 + 64 + 4 + 4) + 8 + (expert_numel if has_kahan else 0)
        )
        # Count bidirectional round-trip (H2D + D2H = 2x) accurately (`FIND-10`).
        self.experts_total_seen += num_experts
        self.experts_active_transferred += n_active
        self.experts_cold_skipped += n_cold
        self.bytes_transferred_estimate += 2 * n_active * bytes_per_expert_state
        self.bytes_skipped_estimate += 2 * n_cold * bytes_per_expert_state

        if n_active == 0:
            host_st["step"] = int(host_st.get("step", 0)) + 1
            return

        base_seed = self.base_optimizer._derive_seed(p, group, local_idx, global_idx, 0)
        eff_mode = self.base_optimizer._effective_weight_mode(p_loc)
        use_cautious = self.base_optimizer._should_apply_cautious(p, group)
        lr = group["lr"]
        if isinstance(lr, torch.Tensor) or capturable:
            raise ValueError(
                "capturable=True / Tensor lr is not supported on ExpertPagedZipSR MoE3D params yet; "
                "pass capturable=False."
            )
        lr_f = float(lr)
        b1, b2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])

        if not is_accelerator_tensor(p_loc):
            # Synchronous zero-copy CPU execution (unwrap CPU-mirror DTensor views if present).
            local_st: dict[str, Any] = {
                mk: (_unwrap_local(mv) if isinstance(mv, torch.Tensor) else mv)
                for mk, mv in host_st.items()
                if mk in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8", "step")
            }
            launch_zipsr_moe3d_step(
                p_loc,
                g_loc,
                local_st,
                lr=lr_f,
                beta1=float(b1),
                beta2=float(b2),
                eps=eps,
                weight_decay=wd,
                eco_ef_gain=self.base_optimizer.eco_ef_gain,
                eco_ef_cap=self.base_optimizer.eco_ef_cap,
                base_seed=base_seed,
                weight_mode=eff_mode,
                use_cautious=use_cautious,
                m_stochastic=self.base_optimizer.m_nf4_sr,
                m_codebook=getattr(self.base_optimizer, "m_codebook", "nf4"),
                use_l1_lut=self.base_optimizer.use_l1_lut,
                lazy_expert_step=True,
                active_expert_mask=eff_mask,
                lr_scale=lr_scale,
                philox_rounds=self.base_optimizer.philox_rounds,
                use_triton=False,
            )
            host_st["step"] = int(local_st.get("step", host_st.get("step", 0)))
            _evict_non_moe_gpu_scalars(host_st)
            return

        # Accelerator path: 4KB-aligned contiguous slab slot + ring-buffered async D2H writeback.
        dev = p_loc.device
        mod = get_device_module(dev)
        streams = self._get_copy_streams(dev)
        cur_stream = mod.current_stream(dev)
        q_bytes = max(1, (self.base_optimizer.block_size // 2))
        keys = ("m_q", "m_scale", "v_q", "v_scale", "expert_steps") + (
            ("kahan_i8",) if has_kahan else ()
        )
        specs: list[tuple[torch.dtype, tuple[int, ...]]] = [
            (torch.uint8, (n_active, blocks_per_expert, q_bytes)),
            (torch.float32, (n_active, blocks_per_expert)),
            (torch.uint8, (n_active, blocks_per_expert, q_bytes)),
            (torch.float32, (n_active, blocks_per_expert)),
            (torch.int64, (n_active,)),
        ]
        if has_kahan:
            specs.append((torch.int8, (n_active, expert_numel)))

        need_bytes = self._slab_pool.estimate_packed_bytes(specs)
        s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
            dev,
            need_bytes,
            slot_idx=slot_idx,
            need_device=True,
            use_pin_memory=self.use_pin_memory,
        )
        assert d_slot is not None
        st_stream = streams[s_idx % len(streams)]

        # Gather active experts into the contiguous pinned host slab slot.
        h_views: dict[str, torch.Tensor] = {}
        sub_st: dict[str, Any] = {"step": int(host_st.get("step", 0))}
        for k, (dt, sh) in zip(keys, specs, strict=True):
            h_v = h_slot.view(dt, sh)
            d_v = d_slot.view(dt, sh)
            torch.index_select(_unwrap_local(host_st[k]), 0, idx_cpu, out=h_v)
            h_views[k] = h_v
            sub_st[k] = d_v

        # Single coalesced H2D DMA burst for all active expert state tensors.
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_h2d = create_device_event(dev)
            ev_h2d.record(st_stream)
        cur_stream.wait_event(ev_h2d)

        launch_zipsr_moe3d_step(
            p_loc,
            g_loc,
            sub_st,
            lr=lr_f,
            beta1=float(b1),
            beta2=float(b2),
            eps=eps,
            weight_decay=wd,
            eco_ef_gain=self.base_optimizer.eco_ef_gain,
            eco_ef_cap=self.base_optimizer.eco_ef_cap,
            base_seed=base_seed,
            weight_mode=eff_mode,
            use_cautious=use_cautious,
            m_stochastic=self.base_optimizer.m_nf4_sr,
            m_codebook=getattr(self.base_optimizer, "m_codebook", "nf4"),
            use_l1_lut=self.base_optimizer.use_l1_lut,
            lazy_expert_step=False,
            expert_id_map=active_idx_t,
            lr_scale=lr_scale,
            sparse_pg_indexing=True,
            philox_rounds=self.base_optimizer.philox_rounds,
            num_warps=self.base_optimizer.triton_num_warps,
            num_stages=self.base_optimizer.triton_num_stages,
            maxnreg=self.base_optimizer.triton_maxnreg,
            waves_per_eu=self.base_optimizer.triton_waves_per_eu,
            use_triton=self.base_optimizer.use_triton,
        )

        # Single coalesced async D2H DMA burst; scatter back on slot reuse or flush_async().
        ev_cmp = create_device_event(dev)
        ev_cmp.record(cur_stream)
        st_stream.wait_event(ev_cmp)
        with mod.stream(st_stream):
            h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_d2h = create_device_event(dev)
            ev_d2h.record(st_stream)
        h_slot.event = ev_d2h
        d_slot.event = ev_d2h
        host_st["step"] = int(sub_st.get("step", host_st.get("step", 0)))
        idx_cpu_ref = idx_cpu.clone()

        def _scatter_back(
            _hst: dict[str, Any] = host_st,
            _keys: tuple[str, ...] = keys,
            _hviews: dict[str, torch.Tensor] = h_views,
            _idx: torch.Tensor = idx_cpu_ref,
        ) -> None:
            for mk in _keys:
                _unwrap_local(_hst[mk]).index_copy_(0, _idx, _hviews[mk])

        h_slot.pending_callbacks.append(_scatter_back)
        _evict_non_moe_gpu_scalars(host_st)

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single param (routing MoE3D params through ring-buffered `_step_moe_param_paged`)."""
        info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        g = (
            grad_override
            if grad_override is not None
            else self._transient_grad_overrides.get(id(param), param.grad)
        )
        if g is None and param not in self._pending_sparse_grads:
            return
        with torch.no_grad():
            if param in self._pending_sparse_grads and self._pending_sparse_grads[param]:
                from .moe_weight_hooks import commit_pending_sparse_grad

                commit_pending_sparse_grad(self, param, lr_scale=lr_scale)
                return
            if g is None:
                return
            if self._is_moe_grouped_param(param, group):
                s_idx = self._next_sib_slot
                self._next_sib_slot = (s_idx + 1) % self._slab_pool.n_slots
                self._step_moe_param_paged(
                    param,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=grad_override,
                    lr_scale=lr_scale,
                    slot_idx=s_idx,
                )
            elif is_accelerator_tensor(_unwrap_local(param)):
                self._step_params_device(
                    [(group, local_idx, global_idx, param, grad_override, lr_scale)]
                )
            else:
                self._step_param_cpu(
                    param,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=grad_override,
                    lr_scale=lr_scale,
                )

    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Compute global L2 norm across live `p.grad` and `_pending_sparse_grads`, clipping in-place."""
        mn = float(max_norm)
        grads: list[torch.Tensor] = []
        seen_ids: set[int] = set()
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                sp_map = self._pending_sparse_grads.get(p)
                if sp_map:
                    for gt in sp_map.values():
                        grads.append(gt)
                else:
                    live_g = self._transient_grad_overrides.get(pid, p.grad)
                    if live_g is not None:
                        grads.append(live_g)
        if not grads:
            return torch.tensor(0.0, dtype=torch.float32)
        sq_sums = torch.stack([(t.detach().float().norm(2) ** 2).to(device="cpu") for t in grads])
        total_norm = torch.sqrt(sq_sums.sum())
        if bool(torch.isfinite(total_norm).item()) and float(total_norm.item()) > mn:
            coef = mn / (float(total_norm.item()) + 1e-6)
            for t in grads:
                t.mul_(coef)
        return total_norm

    def step(
        self,
        closure: Callable[[], Any] | None = None,
        *,
        active_expert_masks: dict[int, torch.Tensor] | None = None,
        lr_scale: torch.Tensor | float | None = 1.0,
    ) -> Any:
        """Run one optimizer step, paging only active experts for 3D/4D MoE parameters."""
        if self._closed:
            raise RuntimeError("ExpertPagedZipSR has been closed.")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if lr_scale is None:
            scale_val = 1.0
            lr_sc_t: torch.Tensor | None = None
        elif isinstance(lr_scale, torch.Tensor):
            scale_val = float(lr_scale.item())
            lr_sc_t = lr_scale
        else:
            scale_val = float(lr_scale)
            lr_sc_t = None if scale_val == 1.0 else torch.tensor(scale_val, dtype=torch.float32)

        if scale_val == 0.0:
            # Clear deferred sparse grads and transient caches without mutating weights/states.
            self._pending_sparse_grads.clear()
            self._pending_sparse_meta.clear()
            self._staged_sparse_grads.clear()
            self._grad_accum_bufs.clear()
            self._ckpt_layers.clear()
            self._fwd_seen_layers.clear()
            self._bwd_weight_pin.clear()
            self._layer_micro_step.clear()
            return loss

        cpu_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
        dev_items: list[
            tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        ] = []
        moe_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
        with torch.no_grad():
            global_idx = 0
            for group in self.base_optimizer.param_groups:
                for local_idx, p in enumerate(group["params"]):
                    g = self._transient_grad_overrides.get(id(p), p.grad)
                    if g is not None:
                        if self._is_moe_grouped_param(p, group):
                            moe_items.append((group, local_idx, global_idx, p))
                        elif is_accelerator_tensor(_unwrap_local(p)):
                            dev_items.append((group, local_idx, global_idx, p, None, lr_sc_t))
                        else:
                            cpu_items.append((group, local_idx, global_idx, p))
                    global_idx += 1

            # Batch active-expert mask detection into ONE D2H sync across all MoE params (`FIND-10`).
            batched_masks: dict[int, torch.Tensor] = {}
            batched_idx_cpu: dict[int, torch.Tensor] = {}
            if moe_items and active_expert_masks is None and self.lazy_expert_step:
                gpu_masks: list[tuple[int, torch.Tensor]] = []
                for _g, _li, _gi, p in moe_items:
                    raw_g = self._transient_grad_overrides.get(id(p), p.grad)
                    if raw_g is None:
                        continue
                    g_loc = _unwrap_local(raw_g)
                    m = detect_active_expert_mask(g_loc)
                    if is_accelerator_tensor(m):
                        gpu_masks.append((id(p), m))
                    else:
                        batched_masks[id(p)] = m
                        batched_idx_cpu[id(p)] = torch.nonzero(m > 0, as_tuple=False).reshape(-1)
                if gpu_masks:
                    lengths = [int(m.numel()) for _pid, m in gpu_masks]
                    cat_cpu = torch.cat([m for _pid, m in gpu_masks], dim=0).to(device="cpu")
                    pos = 0
                    for (pid, m_gpu), ln in zip(gpu_masks, lengths, strict=True):
                        m_cpu = cat_cpu[pos : pos + ln]
                        batched_masks[pid] = m_gpu
                        batched_idx_cpu[pid] = torch.nonzero(m_cpu > 0, as_tuple=False).reshape(-1)
                        pos += ln

            for slot_i, (group, local_idx, global_idx, p) in enumerate(moe_items):
                pid = id(p)
                mask = (
                    active_expert_masks.get(pid)
                    if active_expert_masks is not None
                    else batched_masks.get(pid)
                )
                self._step_moe_param_paged(
                    p,
                    group,
                    local_idx,
                    global_idx,
                    lr_scale=lr_sc_t,
                    active_expert_mask=mask,
                    active_idx_cpu=batched_idx_cpu.get(pid),
                    slot_idx=slot_i,
                )
            for group, local_idx, global_idx, p in cpu_items:
                self._step_param_cpu(p, group, local_idx, global_idx, lr_scale=lr_sc_t)
            if dev_items:
                self._step_params_device(dev_items)
            # Commit deferred dual-paged MoE sparse gradients accumulated during backward().
            if self._pending_sparse_grads:
                from .moe_weight_hooks import commit_pending_sparse_grad

                for p_pending in list(self._pending_sparse_grads.keys()):
                    commit_pending_sparse_grad(self, p_pending, lr_scale=lr_sc_t)
            self._ckpt_layers.clear()
            self._fwd_seen_layers.clear()
            self._bwd_weight_pin.clear()
            self._layer_micro_step.clear()
            # Drain all ring-buffered D2H writebacks at step boundary.
            self.flush_async()
        return loss

    def switch_mode(self, mode: str) -> dict[str, Any]:
        """Hot-switch mode on host-paged MoE experts and check host RAM budget on Kahan growth."""
        rep = super().switch_mode(mode)
        if mode == "bf16_int8_kahan" and rep.get("kahan_allocated", 0) > 0:
            self._check_host_ram_budget()
        return rep

    def report_expert_paging_stats(self) -> dict[str, Any]:
        """Return cumulative active-vs-cold expert transfer and PCIe savings statistics."""
        total = max(1, self.experts_total_seen)
        lru_total = self._lru_cache.hits + self._lru_cache.misses
        host_wt_bytes = sum(int(t.numel() * t.element_size()) for t in self.host_weights.values())
        return {
            "page_mode": self.page_mode,
            "lazy_expert_step": self.lazy_expert_step,
            "experts_total_seen": self.experts_total_seen,
            "experts_active_transferred": self.experts_active_transferred,
            "experts_cold_skipped": self.experts_cold_skipped,
            "cold_skip_fraction": float(self.experts_cold_skipped) / float(total)
            if self.experts_total_seen
            else 0.0,
            "bytes_transferred_estimate": self.bytes_transferred_estimate,
            "bytes_skipped_estimate": self.bytes_skipped_estimate,
            "device_slab_bytes": int(self._slab_pool.device_bytes()),
            "host_slab_bytes": int(self._slab_pool.host_bytes()),
            "lru_hits": int(self._lru_cache.hits),
            "lru_misses": int(self._lru_cache.misses),
            "lru_hit_rate": float(self._lru_cache.hits) / float(lru_total) if lru_total else 0.0,
            "weight_bytes_transferred": int(self.weight_bytes_transferred),
            "weight_bytes_skipped": int(self.weight_bytes_skipped),
            "host_weight_bytes": int(host_wt_bytes),
            "device_lru_bytes": int(self._lru_cache.cur_bytes),
            "max_pinned_layers_seen": int(self.max_pinned_layers_seen),
            "bwd_pin_hits": int(self.bwd_pin_hits),
        }


__all__ = [
    "ExpertPagedZipSR",
    "PageMode",
    "estimate_moe_host_ram_bytes",
]
