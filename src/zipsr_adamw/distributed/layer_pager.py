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
"""MegaTrain-orthogonal layer-streaming trainer/optimizer wrapper (`LayerPagedZipSR`).

Replaces MegaTrain's `12.0 B/p` FP32 CPU master + FP32 AdamW host pool with ZipSR's
masterless `2.0 B/p` BF16 weights + `1.0625 B/p` 4-bit NF4/Dyn4 host states (`3.0625 B/p`,
`3.92x` smaller on trunk), while retaining `Emb32`/`LN32` in FP32 and enforcing all
`RT20-01`..`RT20-05` safety invariants:
  - Deferred updates only (`post_accumulate_grad_hook` -> `step()`; never inside `.backward()`
    or `torch.autograd.grad(y.sum(), x)`).
  - Supports `lr_scale=0.0` skip and `lr == 0.0 and weight_decay == 0.0` `NaN` guard.
  - Supports `checkpoint(..., use_reentrant=False)` and `use_reentrant=True`; `torch.no_grad()`
    eval forwards never poison checkpoint/training caches.
  - Full `state_dict()` / `load_state_dict()` lifecycle (`assign=True` rejected fail-closed),
    `zero_grad()`, `detach_layer_hooks()`, and fail-closed `DistributedDataParallel` guard.
"""

from __future__ import annotations

import math
import sys
import types
import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .._device import get_device_module
from .._dtensor import unwrap_local as _unwrap_local
from ..core.plugin import StepContext
from ..core.runtime_meta import (
    clear_host_weight,
    clear_layer_pager,
    clear_logical_shape,
    set_host_weight,
    set_layer_pager,
    set_logical_shape,
)
from ..core.state_subclass import ZipSRState4Bit
from ..grouping import split_zipsr_param_groups
from ..optim import ZipSRAdamW
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL
from ..runtime.host_dma import PinnedSlabArena as _AlignedSlabPool
from ..runtime.host_dma import allocate_aligned_host_tensor as _allocate_aligned_host_tensor
from ..runtime.host_dma import (
    create_device_event,
    create_device_stream,
)
from ..runtime.host_dma import read_proc_mem_available_bytes as _read_proc_mem_available_bytes
from .cpu_offload import (
    _state_dict_to_device,
    _state_dict_to_host,
    _tensor_bytes_and_pinned,
)
from .moe_weight_hooks import _get_param_by_path, _is_inside_checkpoint_forward

_MEGATRAIN_FP32_BPP: float = 12.0  # 4.0 FP32 master + 4.0 m + 4.0 v
_ZIPSR_TRUNK_BPP: float = 3.0625  # 2.0 BF16 SR weight + 1.0625 NF4/Dyn4 state
_HOST_RAM_GUARD_FRACTION: float = 0.85


def estimate_megatrain_vs_zipsr_host_ram(
    num_params_b: float,
    *,
    host_ram_gb: float = 176.0,
    gpu_vram_gb: float = 96.0,
    emb_share: float = 0.02,
    pinned_overhead_gb: float = 6.0,
) -> dict[str, Any]:
    """Compare MegaTrain FP32 CPU master host RAM vs ZipSR masterless host pool.

    Uses decimal GB (`1e9` bytes per billion parameters, so `B/p == GB / B-param`) to match
    server RAM capacities (e.g., `176 GB` host RAM on a `96 GB` single-GPU node).
    Reserves `pinned_overhead_gb` headroom before computing `fits_*` and `max_params_b_*`.

    Model assumptions:
      - MegaTrain baseline: `12.0 B/p` (`4.0` FP32 master + `4.0` `m` + `4.0` `v`).
      - ZipSR host pool: `(1 - emb_share) * 3.0625 + emb_share * 12.0` B/p
        (`2.0` BF16 SR weight + `1.0625` 4-bit NF4/Dyn4 state on trunk; FP32 `Emb32` protected).
    """
    n_b = float(num_params_b)
    h_gb = float(host_ram_gb)
    g_gb = float(gpu_vram_gb)
    e_share = float(emb_share)
    ov_gb = float(pinned_overhead_gb)
    if n_b <= 0.0:
        raise ValueError(f"num_params_b must be > 0, got {num_params_b}")
    if h_gb <= 0.0:
        raise ValueError(f"host_ram_gb must be > 0, got {host_ram_gb}")
    if g_gb < 0.0:
        raise ValueError(f"gpu_vram_gb must be >= 0, got {gpu_vram_gb}")
    if not (0.0 <= e_share <= 1.0):
        raise ValueError(f"emb_share must be in [0.0, 1.0], got {emb_share}")
    if ov_gb < 0.0:
        raise ValueError(f"pinned_overhead_gb must be >= 0, got {pinned_overhead_gb}")

    usable_gb = max(0.0, h_gb - ov_gb)
    zipsr_eff_bpp = (1.0 - e_share) * _ZIPSR_TRUNK_BPP + e_share * _MEGATRAIN_FP32_BPP
    megatrain_fp32_gb = n_b * _MEGATRAIN_FP32_BPP
    zipsr_host_gb = n_b * zipsr_eff_bpp
    compression_ratio = megatrain_fp32_gb / max(zipsr_host_gb, 1e-12)
    max_params_b_megatrain = usable_gb / _MEGATRAIN_FP32_BPP
    max_params_b_zipsr = usable_gb / zipsr_eff_bpp

    return {
        "num_params_b": n_b,
        "host_ram_gb": h_gb,
        "gpu_vram_gb": g_gb,
        "usable_host_ram_gb": usable_gb,
        "megatrain_fp32_gb": megatrain_fp32_gb,
        "zipsr_host_gb": zipsr_host_gb,
        "fits_megatrain": bool(megatrain_fp32_gb <= usable_gb),
        "fits_zipsr": bool(zipsr_host_gb <= usable_gb),
        "compression_ratio": compression_ratio,
        "max_params_b_megatrain": max_params_b_megatrain,
        "max_params_b_zipsr": max_params_b_zipsr,
    }


def _dedup_layers(layers: Sequence[nn.Module]) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()
    for mod in layers:
        mid = id(mod)
        if mid not in seen:
            seen.add(mid)
            out.append(mod)
    return out


def _discover_transformer_layers(model: nn.Module, *, dedup: bool = True) -> list[nn.Module]:
    """Auto-discover sequential transformer blocks via `.layers`, `.model.layers`, or `.transformer.h`."""
    candidates = [
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
    ]
    for cand in candidates:
        if isinstance(cand, (nn.ModuleList, list, tuple)) and len(cand) > 0:
            if all(isinstance(m, nn.Module) for m in cand):
                mod_list: list[nn.Module] = [m for m in cand if isinstance(m, nn.Module)]
                return _dedup_layers(mod_list) if dedup else mod_list
    raise ValueError(
        "LayerPagedZipSR could not auto-discover transformer layers via "
        "'.layers', '.model.layers', or '.transformer.h'; pass layers=<Sequence[nn.Module]>."
    )


def _is_inside_checkpoint_recompute(max_depth: int = 32) -> bool:
    """Return True strictly inside `torch.utils.checkpoint` backward recomputation."""
    try:
        frame: types.FrameType | None = sys._getframe(1)
    except Exception:
        return False
    depth = 0
    while frame is not None and depth < max_depth:
        fn = frame.f_code.co_filename.replace("\\", "/")
        if fn.endswith("torch/utils/checkpoint.py") and frame.f_code.co_name in (
            "recompute_fn",
            "unpack_hook",
            "backward",
        ):
            return True
        frame = frame.f_back
        depth += 1
    return False


def _assert_no_ddp(model: nn.Module) -> None:
    ddp_cls = nn.parallel.DistributedDataParallel
    if isinstance(model, ddp_cls):
        raise RuntimeError(
            "LayerPagedZipSR does not support DistributedDataParallel; "
            "use an un-wrapped single-node model with host paging."
        )
    fsdp_cls: tuple[type[Any], ...] = ()
    try:
        from torch.distributed.fsdp import FSDPModule

        fsdp_cls = (FSDPModule,)
    except ImportError:
        pass
    dtensor_cls: tuple[type[Any], ...] = ()
    try:
        from torch.distributed.tensor import DTensor

        dtensor_cls = (DTensor,)
    except ImportError:
        try:
            from torch.distributed._tensor import DTensor

            dtensor_cls = (DTensor,)
        except ImportError:
            pass

    if fsdp_cls and isinstance(model, fsdp_cls):
        raise RuntimeError(
            "LayerPagedZipSR does not support FSDP2/FSDPModule; "
            "use an un-wrapped single-node model with host paging."
        )
    for m_name, mod in model.named_modules():
        if isinstance(mod, ddp_cls):
            raise RuntimeError(
                f"LayerPagedZipSR detected DistributedDataParallel submodule {m_name!r}; "
                "refusing to replace live DDP parameters with 0-element sentinels."
            )
        if fsdp_cls and isinstance(mod, fsdp_cls):
            raise RuntimeError(
                f"LayerPagedZipSR detected FSDP2/FSDPModule submodule {m_name!r}; "
                "refusing to replace sharded parameters with 0-element sentinels."
            )
    if dtensor_cls:
        for p_name, p in model.named_parameters(remove_duplicate=False):
            if isinstance(p, dtensor_cls):
                raise RuntimeError(
                    f"LayerPagedZipSR detected DTensor parameter {p_name!r}; "
                    "refusing to replace sharded DTensor parameters with 0-element sentinels."
                )


def _first_floating_input_dtype(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.dtype | None:
    for obj in args:
        if isinstance(obj, torch.Tensor) and obj.is_floating_point():
            return obj.dtype
    for obj in kwargs.values():
        if isinstance(obj, torch.Tensor) and obj.is_floating_point():
            return obj.dtype
    return None


def _any_input_requires_grad(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    for obj in args:
        if isinstance(obj, torch.Tensor) and obj.requires_grad:
            return True
    for obj in kwargs.values():
        if isinstance(obj, torch.Tensor) and obj.requires_grad:
            return True
    return False


def _is_autocast_active(device: torch.device) -> bool:
    if device.type in ("cpu", "cuda", "xpu"):
        return bool(torch.is_autocast_enabled(device.type))
    return bool(torch.is_autocast_enabled())


class _FetchPagedParamFn(torch.autograd.Function):
    """Fetch a paged host tensor for forward and stage its gradient without mutating weights."""

    @staticmethod
    def forward(
        ctx: Any,
        sentinel: torch.Tensor,
        pager: LayerPagedZipSR,
        layer_id: int,
        param_ref: nn.Parameter,
        compute_dtype: torch.dtype,
        grad_enabled_outer: bool,
        slot_hint: int,
        is_recompute: bool = False,
    ) -> torch.Tensor:
        w_dev = pager._materialize_param_for_forward(
            layer_id,
            param_ref,
            compute_dtype=compute_dtype,
            grad_enabled_outer=grad_enabled_outer,
            slot_hint=slot_hint,
            is_recompute=is_recompute,
        )
        ctx.pager = pager
        ctx.param_ref = param_ref
        ctx.orig_dtype = sentinel.dtype
        ctx.orig_device = sentinel.device
        return w_dev

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        pager: LayerPagedZipSR = ctx.pager
        p: nn.Parameter = ctx.param_ref
        # Deferred step invariant (`RT20-02`): stage FP32 grad only; NEVER step in backward!
        if grad_out is not None and ctx.needs_input_grad[0]:
            pager._stage_param_grad(p, grad_out)
            # 0-element sentinel grad triggers post_accumulate_grad_hook on `.backward()` only,
            # leaving `torch.autograd.grad(y.sum(), x)` completely side-effect free.
            tok = torch.zeros((0,), dtype=ctx.orig_dtype, device=ctx.orig_device)
            return tok, None, None, None, None, None, None, None
        return None, None, None, None, None, None, None, None


@dataclass
class _PagedParamBinding:
    owner: nn.Module
    attr_name: str
    rel_name: str
    param: nn.Parameter
    orig_device: torch.device
    orig_dtype: torch.dtype
    slab_dtype: torch.dtype


@dataclass
class _PagedLayerRecord:
    layer_id: int
    module: nn.Module
    orig_forward: Callable[..., Any]
    bindings: list[_PagedParamBinding] = field(default_factory=list)
    unique_params: list[nn.Parameter] = field(default_factory=list)
    sd_hook_handle: Any = None
    ld_hook_handle: Any = None
    ld_post_hook_handle: Any = None
    grad_hook_handles: list[Any] = field(default_factory=list)


class LayerPagedZipSR(torch.optim.Optimizer):
    """Stream transformer layers from 4KB-aligned host slabs with ZipSR masterless BF16 + 4-bit state.

    Eligible 2D trunk weights inside managed layers are stored persistently in host RAM as
    masterless BF16 (`2.0 B/p`, or original dtype when `demote_to_bf16=False`) while their
    live `nn.Parameter.data` holds a `0`-element device sentinel. Embeddings (`Emb32`) and
    1D norms (`LN32`) remain resident in FP32.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        layers: Sequence[nn.Module] | None = None,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        mode: str = "bf16_sr_noeco",
        pin_memory: bool = True,
        prefetch_depth: int = 2,
        min_numel: int = ADAMW4BIT_MIN_NUMEL,
        demote_to_bf16: bool = True,
        auto_checkpoint: bool = False,
        emb_state_fp32: bool = True,
        emb_state_mode: str | None = None,
        promote_dtypes: bool = True,
        **optimizer_kwargs: Any,
    ) -> None:
        _assert_no_ddp(model)
        if int(prefetch_depth) < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")
        if layers is not None:
            raw_layers = list(layers)
            if not raw_layers or not all(isinstance(m, nn.Module) for m in raw_layers):
                raise ValueError("layers must be a non-empty sequence of nn.Module objects")
        else:
            raw_layers = _discover_transformer_layers(model, dedup=False)
        layer_list = _dedup_layers(raw_layers)

        self.model = model
        self.use_pin_memory = bool(pin_memory)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.min_numel = int(min_numel)
        self.demote_to_bf16 = bool(demote_to_bf16)
        self.auto_checkpoint = bool(auto_checkpoint)
        self._slab_pool = _AlignedSlabPool(prefetch_depth=max(2, self.prefetch_depth))
        self._copy_streams: dict[tuple[str, int], list[Any]] = {}

        quant_groups, fp32_groups, _emb_ids, _norm_ids = split_zipsr_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            promote_embeddings=True,
            promote_norms=True,
            promote_dtypes=promote_dtypes,
            emb_state_fp32=emb_state_fp32,
            emb_state_mode=emb_state_mode,
        )
        all_groups = [*quant_groups, *fp32_groups]
        if emb_state_mode is not None:
            optimizer_kwargs["emb_state_mode"] = emb_state_mode
        optimizer_kwargs.setdefault("min_numel", self.min_numel)
        optimizer_kwargs.setdefault("use_triton", True)
        self.base_optimizer = ZipSRAdamW(all_groups, mode=mode, **optimizer_kwargs)

        # Initialize PyTorch Optimizer registries without re-running add_param_group().
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._zero_grad_profile_name = f"Optimizer.zero_grad#{self.__class__.__name__}.zero_grad"
        self._step_supports_amp_scaling = False
        if hasattr(self, "_patch_step_function"):
            self._patch_step_function()

        self.host_state: defaultdict[torch.Tensor, Any] = defaultdict(dict)
        self.host_weights: dict[nn.Parameter, torch.Tensor] = {}
        self._host_weight_raws: dict[nn.Parameter, torch.Tensor] = {}
        self._host_weight_pinned: dict[nn.Parameter, bool] = {}
        self._orig_meta: dict[nn.Parameter, tuple[torch.device, torch.dtype, tuple[int, ...]]] = {}
        self._pending_grads: dict[torch.Tensor, torch.Tensor] = {}
        self._staged_grads: dict[torch.Tensor, list[torch.Tensor]] = {}
        self._ckpt_layers: set[int] = set()
        self._fwd_seen_layers: set[int] = set()
        self._active_fwd_tokens: set[int] = set()
        self._next_fwd_tok: int = 0
        self._unckpt_fwd_layers: set[int] = set()
        self._warned_unckpt: bool = False
        self._bwd_weight_pin: dict[int, dict[nn.Parameter, torch.Tensor]] = {}
        self.max_pinned_layers_seen: int = 0
        self.bwd_pin_hits: int = 0
        self.bytes_transferred_h2d: int = 0
        self.bytes_transferred_d2h: int = 0
        self._layer_records: list[_PagedLayerRecord] = []
        self._detached: bool = False

        # Build eligibility lookup from grouped flags (never page Emb32/LN32/exempt/conv).
        total_ref_count: dict[int, int] = {}
        for _n, p in model.named_parameters(remove_duplicate=False):
            total_ref_count[id(p)] = total_ref_count.get(id(p), 0) + 1
        layer_ref_count: dict[int, int] = {}
        for mod in raw_layers:
            for _n, p in mod.named_parameters(remove_duplicate=False):
                layer_ref_count[id(p)] = layer_ref_count.get(id(p), 0) + 1

        eligible_ids: set[int] = set()
        for g in self.base_optimizer.param_groups:
            if (
                g.get("zipsr_emb")
                or g.get("zipsr_norm")
                or g.get("fp32_state")
                or g.get("cautious_exempt")
            ):
                continue
            for p in g["params"]:
                pid = id(p)
                if (
                    p.requires_grad
                    and p.is_floating_point()
                    and p.ndim >= 2
                    and p.numel() >= self.min_numel
                    and p.numel() % ADAMW4BIT_BLOCK_SIZE == 0
                    and total_ref_count.get(pid, 0) == layer_ref_count.get(pid, 0)
                ):
                    eligible_ids.add(pid)

        self._attach_layers(layer_list, eligible_ids)
        self.base_optimizer._rebuild_param_index_cache()
        set_layer_pager(model, self)

    @classmethod
    def for_consumer_gpu(
        cls,
        model: nn.Module,
        *,
        vram_gb: float = 24.0,
        lr: float = 1e-5,
        weight_decay: float = 0.0,
        mode: str = "bf16_int8_kahan",
        emb_state_mode: str = "row_v_int8_m",
        pin_memory: bool = True,
        check_host_ram: bool = True,
        meminfo_path: str = "/proc/meminfo",
        **optimizer_kwargs: Any,
    ) -> LayerPagedZipSR:
        """Configure `LayerPagedZipSR` for a single consumer GPU VRAM budget (`16` / `24` GB).

        Enables non-reentrant gradient checkpointing when supported, sizes `prefetch_depth`
        (`1` for `<= 12 GB`, `2` otherwise), sets `emb_state_mode="row_v_int8_m"` by default,
        and fails closed with `MemoryError` when estimated host pool bytes exceed `85%` of
        `MemAvailable` parsed from `meminfo_path`.
        """
        budget = float(vram_gb)
        if not math.isfinite(budget) or budget <= 0.0:
            raise ValueError(f"vram_gb must be finite and > 0, got {vram_gb}")

        if check_host_ram:
            avail_bytes = _read_proc_mem_available_bytes(meminfo_path)
            if avail_bytes is None:
                raise MemoryError(
                    f"Unable to parse MemAvailable (kB) from {meminfo_path!r} while "
                    "check_host_ram=True. Pass check_host_ram=False to bypass explicitly."
                )
            seen_ids: set[int] = set()
            demote_flag = bool(optimizer_kwargs.get("demote_to_bf16", True))
            emb_is_fp32 = bool(
                optimizer_kwargs.get(
                    "emb_state_fp32", str(emb_state_mode).strip().lower() == "fp32"
                )
            )
            state_bpp = 2.0625 if mode == "bf16_int8_kahan" else 1.0625
            required_bytes = 0
            for p in model.parameters():
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                numel = int(p.numel())
                if mode == "fp32_master":
                    w_bpp = 4.0
                elif not demote_flag:
                    w_bpp = float(p.element_size())
                else:
                    w_bpp = 2.0
                p_s_bpp = 8.0 if (emb_is_fp32 and p.ndim == 2 and p.shape[0] > 0) else state_bpp
                required_bytes += int(
                    math.ceil(numel * (w_bpp + (p_s_bpp if p.ndim >= 2 else 8.0)))
                )
            limit_bytes = int(avail_bytes * _HOST_RAM_GUARD_FRACTION)
            if required_bytes > limit_bytes:
                req_gb = required_bytes / float(1024**3)
                avail_gb = avail_bytes / float(1024**3)
                raise MemoryError(
                    f"Estimated host pool ({req_gb:.2f} GiB) exceeds 85% of available "
                    f"host RAM ({avail_gb:.2f} GiB from {meminfo_path}). Reduce model size, "
                    f"set mode='bf16_sr_noeco', pass pin_memory=False, or free host RAM."
                )

        prefetch_depth = int(optimizer_kwargs.pop("prefetch_depth", 1 if budget <= 12.0 else 2))
        auto_checkpoint = bool(optimizer_kwargs.pop("auto_checkpoint", True))
        demote_to_bf16 = bool(optimizer_kwargs.pop("demote_to_bf16", True))
        enable_hf_ckpt = bool(optimizer_kwargs.pop("enable_hf_checkpointing", auto_checkpoint))
        emb_state_fp32 = bool(
            optimizer_kwargs.pop("emb_state_fp32", str(emb_state_mode).strip().lower() == "fp32")
        )
        layers = optimizer_kwargs.pop("layers", None)

        if auto_checkpoint and enable_hf_ckpt:
            ckpt_fn = getattr(model, "gradient_checkpointing_enable", None)
            if callable(ckpt_fn):
                try:
                    ckpt_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    ckpt_fn()

        return cls(
            model,
            layers=layers,
            lr=lr,
            weight_decay=weight_decay,
            mode=mode,
            pin_memory=pin_memory,
            prefetch_depth=prefetch_depth,
            demote_to_bf16=demote_to_bf16,
            auto_checkpoint=auto_checkpoint,
            emb_state_fp32=emb_state_fp32,
            emb_state_mode=emb_state_mode,
            **optimizer_kwargs,
        )

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value: list[dict[str, Any]]) -> None:
        self.base_optimizer.param_groups = value

    @property
    def defaults(self) -> dict[str, Any]:
        return self.base_optimizer.defaults

    @defaults.setter
    def defaults(self, value: dict[str, Any]) -> None:
        self.base_optimizer.defaults = value

    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        return self.host_state

    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self.host_state = value

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Delegate `add_param_group` to `base_optimizer` while rejecting `capturable=True` (`RT021-05`)."""
        if bool(param_group.get("capturable", False)):
            raise ValueError("LayerPagedZipSR does not support capturable=True param groups.")
        self.base_optimizer.add_param_group(param_group)

    def _get_copy_streams(self, device: torch.device) -> list[Any]:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        streams = self._copy_streams.get(key)
        if streams is None:
            streams = [create_device_stream(device) for _ in range(max(2, self.prefetch_depth))]
            self._copy_streams[key] = streams
        return streams

    def _sync_host_weight_pin(self, p: nn.Parameter, target_device: torch.device) -> torch.Tensor:
        hw = self.host_weights[p]
        is_accel = target_device.type in ("cuda", "xpu")
        need_dtype_sync = (
            (not self.demote_to_bf16) and p.is_floating_point() and hw.dtype != p.dtype
        )
        need_pin = (
            self.use_pin_memory
            and is_accel
            and not self._host_weight_pinned.get(p, False)
            and not hw.is_pinned()
        )
        if need_dtype_sync or need_pin:
            want_dt = p.dtype if need_dtype_sync else hw.dtype
            new_hw, new_raw = _allocate_aligned_host_tensor(
                hw,
                dtype=want_dt,
                pin_memory=(self.use_pin_memory and is_accel),
                target_device=(target_device if is_accel else None),
            )
            self.host_weights[p] = new_hw
            self._host_weight_raws[p] = new_raw
            self._host_weight_pinned[p] = bool(new_hw.is_pinned())
            set_host_weight(p, new_hw)
            if need_dtype_sync:
                self._bwd_weight_pin.clear()
            return new_hw
        return hw

    def _materialize_param_for_forward(
        self,
        layer_id: int,
        param: nn.Parameter,
        *,
        compute_dtype: torch.dtype,
        grad_enabled_outer: bool,
        slot_hint: int,
        is_recompute: bool = False,
    ) -> torch.Tensor:
        if is_recompute:
            pin_map = self._bwd_weight_pin.get(layer_id)
            if pin_map is not None and param in pin_map:
                cached_w = pin_map[param]
                if cached_w.dtype == compute_dtype:
                    return cached_w
        orig_dev, _orig_dt, _orig_shape = self._orig_meta[param]
        target_dev = param.device if param.device.type != "cpu" else orig_dev
        hw = self._sync_host_weight_pin(param, target_dev)
        nbytes = int(hw.numel() * hw.element_size())
        self.bytes_transferred_h2d += nbytes
        if target_dev.type not in ("cuda", "xpu"):
            w_out = hw.to(dtype=compute_dtype).clone() if compute_dtype != hw.dtype else hw.clone()
        else:
            need_bytes = self._slab_pool.estimate_packed_bytes([(hw.dtype, hw.shape)])
            s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
                target_dev,
                need_bytes,
                slot_idx=slot_hint,
                need_device=True,
                use_pin_memory=self.use_pin_memory,
            )
            assert d_slot is not None
            h_v = h_slot.view(hw.dtype, hw.shape)
            d_v = d_slot.view(hw.dtype, hw.shape)
            h_v.copy_(hw)
            mod = get_device_module(target_dev)
            st_stream = self._get_copy_streams(target_dev)[
                s_idx % len(self._get_copy_streams(target_dev))
            ]
            cur_stream = mod.current_stream(target_dev)
            with mod.stream(st_stream):
                d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
                ev = create_device_event(target_dev, device_mod=mod)
                ev.record(st_stream)
            # Track H2D event on host slab slot so acquire_slot waits before reuse (P0-8/RT2-05).
            h_slot.event = ev
            cur_stream.wait_event(ev)
            # Clone out of the ring slot so subsequent layer prefetches never corrupt saved weights.
            w_out = (
                d_v.to(dtype=compute_dtype).clone() if compute_dtype != hw.dtype else d_v.clone()
            )
            ev_use = create_device_event(target_dev, device_mod=mod)
            ev_use.record(cur_stream)
            d_slot.event = ev_use
        if grad_enabled_outer and is_recompute:
            pin_map = self._bwd_weight_pin.setdefault(layer_id, {})
            pin_map[param] = w_out
            if len(self._bwd_weight_pin) > self.max_pinned_layers_seen:
                self.max_pinned_layers_seen = len(self._bwd_weight_pin)
        return w_out

    def _stage_param_grad(self, param: nn.Parameter, grad: torch.Tensor) -> None:
        self._staged_grads.setdefault(param, []).append(
            grad.detach().to(device="cpu", dtype=torch.float32)
        )

    def _attach_layers(self, layer_list: list[nn.Module], eligible_ids: set[int]) -> None:
        paged_seen: set[int] = set()
        for lid, mod in enumerate(layer_list):
            bindings: list[_PagedParamBinding] = []
            unique_params: list[nn.Parameter] = []
            layer_seen: set[int] = set()
            for rel_name, p in mod.named_parameters(remove_duplicate=False):
                pid = id(p)
                if pid not in eligible_ids:
                    continue
                if "." in rel_name:
                    owner_path, attr_name = rel_name.rsplit(".", 1)
                    owner = mod.get_submodule(owner_path)
                else:
                    owner = mod
                    attr_name = rel_name
                if pid not in paged_seen:
                    paged_seen.add(pid)
                    orig_dev = p.device
                    orig_dt = p.dtype
                    orig_shape = tuple(int(s) for s in p.shape)
                    slab_dt = (
                        torch.bfloat16
                        if (self.demote_to_bf16 and orig_dt == torch.float32)
                        else orig_dt
                    )
                    hw, raw = _allocate_aligned_host_tensor(
                        p,
                        dtype=slab_dt,
                        pin_memory=self.use_pin_memory,
                        target_device=(orig_dev if orig_dev.type != "cpu" else None),
                    )
                    self.host_weights[p] = hw
                    self._host_weight_raws[p] = raw
                    self._host_weight_pinned[p] = bool(hw.is_pinned())
                    self._orig_meta[p] = (orig_dev, orig_dt, orig_shape)
                    set_logical_shape(p, orig_shape)
                    set_host_weight(p, hw)
                    p.data = torch.empty((0,), dtype=slab_dt, device=orig_dev)
                orig_dev, orig_dt, _orig_shape = self._orig_meta[p]
                slab_dt = self.host_weights[p].dtype
                bindings.append(
                    _PagedParamBinding(
                        owner=owner,
                        attr_name=attr_name,
                        rel_name=rel_name,
                        param=p,
                        orig_device=orig_dev,
                        orig_dtype=orig_dt,
                        slab_dtype=slab_dt,
                    )
                )
                if pid not in layer_seen:
                    layer_seen.add(pid)
                    unique_params.append(p)

            if not bindings:
                continue

            orig_fwd = mod.forward
            rec = _PagedLayerRecord(
                layer_id=lid,
                module=mod,
                orig_forward=orig_fwd,
                bindings=bindings,
                unique_params=unique_params,
            )

            def _make_fwd(_rec: _PagedLayerRecord) -> Callable[..., Any]:
                def _run_layer_inner(*args: Any, **kwargs: Any) -> Any:
                    grad_enabled = bool(torch.is_grad_enabled())
                    in_ckpt_reentrant = (
                        (not grad_enabled)
                        and _is_inside_checkpoint_forward()
                        and _any_input_requires_grad(args, kwargs)
                    )
                    is_recompute = grad_enabled and _is_inside_checkpoint_recompute()
                    tok: int | None = None
                    if in_ckpt_reentrant:
                        self._ckpt_layers.add(_rec.layer_id)
                    elif is_recompute:
                        self._ckpt_layers.add(_rec.layer_id)
                        self.bwd_pin_hits += 1
                    elif grad_enabled:
                        self._next_fwd_tok += 1
                        tok = self._next_fwd_tok
                        self._active_fwd_tokens.add(tok)
                        self._fwd_seen_layers.add(_rec.layer_id)

                    inp_dt = _first_floating_input_dtype(args, kwargs)
                    dev0 = _rec.bindings[0].param.device
                    autocast_on = _is_autocast_active(dev0)
                    slot_hint = _rec.layer_id % max(2, self.prefetch_depth)
                    layer_has_fp32_resident = any(
                        q.is_floating_point()
                        and q.dtype == torch.float32
                        and q not in self.host_weights
                        for q in _rec.module.parameters(recurse=True)
                    )

                    w_map: dict[int, torch.Tensor] = {}
                    for p in _rec.unique_params:
                        hw_now = self._sync_host_weight_pin(
                            p, p.device if p.device.type != "cpu" else self._orig_meta[p][0]
                        )
                        hw_dt = hw_now.dtype
                        compute_dt = (
                            inp_dt
                            if (
                                inp_dt is not None
                                and not autocast_on
                                and inp_dt != hw_dt
                                and layer_has_fp32_resident
                            )
                            else hw_dt
                        )
                        if grad_enabled:
                            w_map[id(p)] = _FetchPagedParamFn.apply(
                                p,
                                self,
                                _rec.layer_id,
                                p,
                                compute_dt,
                                True,
                                slot_hint,
                                is_recompute,
                            )
                        else:
                            w_map[id(p)] = self._materialize_param_for_forward(
                                _rec.layer_id,
                                p,
                                compute_dtype=compute_dt,
                                grad_enabled_outer=False,
                                slot_hint=slot_hint,
                                is_recompute=False,
                            )

                    saved_entries: list[tuple[nn.Module, str, nn.Parameter]] = []
                    try:
                        for b in _rec.bindings:
                            saved_entries.append((b.owner, b.attr_name, b.param))
                            b.owner._parameters[b.attr_name] = w_map[id(b.param)]  # type: ignore[assignment]
                        return _rec.orig_forward(*args, **kwargs)
                    finally:
                        for owner, attr_name, orig_p in saved_entries:
                            owner._parameters[attr_name] = orig_p
                        if tok is not None:
                            self._active_fwd_tokens.discard(tok)
                        if _rec.layer_id in self._bwd_weight_pin:
                            self._bwd_weight_pin.pop(_rec.layer_id, None)

                def _paged_forward(*args: Any, **kwargs: Any) -> Any:
                    if self._detached:
                        return _rec.orig_forward(*args, **kwargs)
                    grad_enabled = bool(torch.is_grad_enabled())
                    in_ckpt_outer = _is_inside_checkpoint_forward()
                    in_ckpt_recompute = _is_inside_checkpoint_recompute()
                    if (
                        self.auto_checkpoint
                        and grad_enabled
                        and not in_ckpt_outer
                        and not in_ckpt_recompute
                    ):
                        return _torch_checkpoint(
                            _run_layer_inner, *args, use_reentrant=False, **kwargs
                        )
                    if (
                        not self.auto_checkpoint
                        and grad_enabled
                        and not in_ckpt_outer
                        and not in_ckpt_recompute
                    ):
                        self._unckpt_fwd_layers.add(_rec.layer_id)
                        if len(self._unckpt_fwd_layers) >= 2 and not self._warned_unckpt:
                            self._warned_unckpt = True
                            warnings.warn(
                                "LayerPagedZipSR forward is running multiple layers without activation "
                                "checkpointing; autograd will retain materialized weights across layers. "
                                "Pass auto_checkpoint=True or wrap layers in torch.utils.checkpoint.",
                                UserWarning,
                                stacklevel=2,
                            )
                    return _run_layer_inner(*args, **kwargs)

                return _paged_forward

            mod.forward = _make_fwd(rec)

            def _sd_hook(
                _module: nn.Module,
                state_dict: dict[str, Any],
                prefix: str,
                _local_metadata: dict[str, Any],
                _rec: _PagedLayerRecord = rec,
            ) -> dict[str, Any]:
                self.flush_async()
                for b in _rec.bindings:
                    key = f"{prefix}{b.rel_name}"
                    if key in state_dict and b.param in self.host_weights:
                        state_dict[key] = self.host_weights[b.param]
                return state_dict

            def _ld_pre_hook(
                state_dict: dict[str, Any],
                prefix: str,
                _local_metadata: dict[str, Any],
                _strict: bool,
                _missing: list[str],
                _unexpected: list[str],
                _error_msgs: list[str],
                _rec: _PagedLayerRecord = rec,
            ) -> None:
                # Invalidate ALL cached/pending state before loading checkpoint weights (`RT20-01`).
                self._clear_transient_state(clear_pending=True)
                for b in _rec.bindings:
                    key = f"{prefix}{b.rel_name}"
                    if key in state_dict and b.param in self.host_weights:
                        incoming = state_dict[key]
                        hw = self.host_weights[b.param]
                        if incoming.shape == hw.shape:
                            hw.copy_(incoming.detach().to(device="cpu", dtype=hw.dtype))
                            state_dict[key] = b.param.data

            def _ld_post_hook(
                module: nn.Module,
                _incompatible_keys: Any,
                _rec: _PagedLayerRecord = rec,
            ) -> None:
                for b in _rec.bindings:
                    cur = _get_param_by_path(module, b.rel_name)
                    if cur is not b.param:
                        raise RuntimeError(
                            "load_state_dict(assign=True) replaced a LayerPagedZipSR Parameter "
                            f"({b.rel_name!r}) and would orphan host_weights / optimizer state. "
                            "Call detach_layer_hooks() first or pass assign=False."
                        )

            rec.sd_hook_handle = mod._register_state_dict_hook(_sd_hook)
            rec.ld_hook_handle = mod._register_load_state_dict_pre_hook(_ld_pre_hook)
            rec.ld_post_hook_handle = mod.register_load_state_dict_post_hook(_ld_post_hook)

            def _commit_staged(p_sent: torch.Tensor) -> None:
                staged = self._staged_grads.pop(p_sent, None)
                if staged:
                    acc = self._pending_grads.get(p_sent)
                    for g_part in staged:
                        if acc is None:
                            acc = g_part.clone()
                        else:
                            acc.add_(g_part)
                    assert acc is not None
                    self._pending_grads[p_sent] = acc
                p_sent.grad = None

            for p in unique_params:
                rec.grad_hook_handles.append(p.register_post_accumulate_grad_hook(_commit_staged))
            self._layer_records.append(rec)

    def _clear_transient_state(self, *, clear_pending: bool) -> None:
        self._ckpt_layers.clear()
        self._fwd_seen_layers.clear()
        self._active_fwd_tokens.clear()
        self._unckpt_fwd_layers.clear()
        self._bwd_weight_pin.clear()
        self._staged_grads.clear()
        if clear_pending:
            self._pending_grads.clear()

    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Compute global L2 norm across live `p.grad` and staged host `_pending_grads`, clipping in-place."""
        mn = float(max_norm)
        grads: list[torch.Tensor] = []
        seen_ids: set[int] = set()
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                if p in self._pending_grads:
                    grads.append(self._pending_grads[p])
                elif p.grad is not None:
                    grads.append(p.grad)
        if not grads:
            return torch.tensor(0.0, dtype=torch.float32)
        sq_sums = torch.stack([(t.detach().float().norm(2) ** 2).to(device="cpu") for t in grads])
        total_norm = torch.sqrt(sq_sums.sum())
        if bool(torch.isfinite(total_norm).item()) and float(total_norm.item()) > mn:
            coef = mn / (float(total_norm.item()) + 1e-6)
            for t in grads:
                t.mul_(coef)
        return total_norm

    def flush_async(self) -> None:
        self._slab_pool.flush_async()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)
        self._clear_transient_state(clear_pending=True)

    def _ensure_host_state(
        self,
        param_key: nn.Parameter,
        shape_ref: torch.Tensor,
        group: dict[str, Any],
    ) -> dict[str, Any]:
        host_st = self.host_state.get(param_key)
        if host_st is not None and (
            "step" in host_st
            or "exp_avg" in host_st
            or "m_q" in host_st
            or "expert_steps" in host_st
        ):
            return host_st
        p_local = _unwrap_local(shape_ref)
        use_fp32 = self.base_optimizer._should_use_fp32_state(p_local, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        p_cpu_ref = (
            p_local if p_local.device.type == "cpu" else torch.empty_like(p_local, device="cpu")
        )
        raw_st = self.base_optimizer._init_param_state(
            p_cpu_ref, group, use_fp32_state=use_fp32, capturable=capturable
        )
        new_host = _state_dict_to_host(
            raw_st,
            use_pin_memory=self.use_pin_memory,
            target_device=param_key.device if param_key.device.type != "cpu" else None,
        )
        self.host_state[param_key] = new_host
        return new_host

    def _step_paged_param(
        self,
        p: nn.Parameter,
        g_host: torch.Tensor,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        lr_scale: torch.Tensor | None,
        scale_val: float,
    ) -> None:
        orig_dev, _orig_dt, _orig_shape = self._orig_meta[p]
        target_dev = p.device if p.device.type != "cpu" else orig_dev
        hw = self._sync_host_weight_pin(p, target_dev)
        host_st = self._ensure_host_state(p, hw, group)
        lr_raw = group["lr"]
        lr_eff = float(lr_raw.item() if isinstance(lr_raw, torch.Tensor) else lr_raw) * scale_val
        wd_f = float(group["weight_decay"])
        if scale_val == 0.0 or (lr_eff == 0.0 and wd_f == 0.0):
            return

        if target_dev.type not in ("cuda", "xpu"):
            self.base_optimizer.state[hw] = host_st
            try:
                self.base_optimizer._step_one_param(
                    hw,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=g_host.to(dtype=torch.float32),
                    lr_scale=lr_scale,
                )
                self.host_state[p] = self.base_optimizer.state.pop(hw)
            finally:
                self.base_optimizer.state.pop(hw, None)
            return

        # Accelerator path: stage weight + gradient + state into 4KB-aligned slab slot, step, write back.
        has_subclass_state = False
        state_items: list[tuple[str, torch.Tensor]] = []
        for k, v in host_st.items():
            if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                continue
            if isinstance(v, torch.Tensor):
                v_loc = _unwrap_local(v)
                if isinstance(v_loc, ZipSRState4Bit):
                    has_subclass_state = True
                    break
                state_items.append((k, v_loc))
        lr_sc_dev = (
            lr_scale.to(device=target_dev) if isinstance(lr_scale, torch.Tensor) else lr_scale
        )
        if has_subclass_state:
            capturable = bool(group.get("capturable", self.base_optimizer.capturable))
            mod = get_device_module(target_dev)
            s0 = self._get_copy_streams(target_dev)[0]
            cur_stream = mod.current_stream(target_dev)
            with mod.stream(s0):
                dev_st = _state_dict_to_device(host_st, target_dev, capturable=capturable)
                d_w = hw.to(device=target_dev, non_blocking=True)
                d_g = g_host.to(device=target_dev, non_blocking=True)
                ev_h2d = create_device_event(target_dev, device_mod=mod)
                ev_h2d.record(s0)
            cur_stream.wait_event(ev_h2d)
            self.base_optimizer.state[d_w] = dev_st
            try:
                self.base_optimizer._step_one_param(
                    d_w, group, local_idx, global_idx, grad_override=d_g, lr_scale=lr_sc_dev
                )
                ev_cmp = create_device_event(target_dev, device_mod=mod)
                ev_cmp.record(cur_stream)
                s0.wait_event(ev_cmp)
                with mod.stream(s0):
                    updated_host = _state_dict_to_host(
                        dev_st,
                        use_pin_memory=self.use_pin_memory,
                        target_device=target_dev,
                    )
                    hw_tmp = d_w.detach().to(device="cpu").clone()
                    ev_d2h = create_device_event(target_dev, device_mod=mod)
                    ev_d2h.record(s0)
                ev_d2h.synchronize()
                hw.copy_(hw_tmp)
                self.host_state[p] = updated_host
            finally:
                self.base_optimizer.state.pop(d_w, None)
                self.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
                self.base_optimizer._mt_cache.clear()
            return
        specs: list[tuple[torch.dtype, torch.Size]] = [
            (hw.dtype, hw.shape),
            (torch.float32, g_host.shape),
        ]
        specs.extend((t.dtype, t.shape) for _k, t in state_items)
        need_bytes = self._slab_pool.estimate_packed_bytes(specs)
        s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
            target_dev,
            need_bytes,
            need_device=True,
            use_pin_memory=self.use_pin_memory,
        )
        assert d_slot is not None
        h_w = h_slot.view(hw.dtype, hw.shape)
        d_w = d_slot.view(hw.dtype, hw.shape)
        h_w.copy_(hw)
        h_g = h_slot.view(torch.float32, g_host.shape)
        d_g = d_slot.view(torch.float32, g_host.shape)
        h_g.copy_(g_host)
        dev_st = {}
        transfers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for k, t_host in state_items:
            h_v = h_slot.view(t_host.dtype, t_host.shape)
            h_v.copy_(t_host)
            d_v = d_slot.view(t_host.dtype, t_host.shape)
            dev_st[k] = d_v
            transfers.append((k, t_host, h_v, d_v))
        for k, v in host_st.items():
            if k not in dev_st:
                if k == "step" and isinstance(v, torch.Tensor):
                    dev_st[k] = v.to(device=target_dev, dtype=torch.float32).reshape(())
                else:
                    dev_st[k] = v

        mod = get_device_module(target_dev)
        st_stream = self._get_copy_streams(target_dev)[
            s_idx % len(self._get_copy_streams(target_dev))
        ]
        cur_stream = mod.current_stream(target_dev)
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_h2d = create_device_event(target_dev, device_mod=mod)
            ev_h2d.record(st_stream)
        cur_stream.wait_event(ev_h2d)

        self.bytes_transferred_h2d += int(h_slot.cursor)
        self.base_optimizer.state[d_w] = dev_st
        try:
            lr_sc_dev = (
                lr_scale.to(device=target_dev) if isinstance(lr_scale, torch.Tensor) else lr_scale
            )
            self.base_optimizer._step_one_param(
                d_w,
                group,
                local_idx,
                global_idx,
                grad_override=d_g,
                lr_scale=lr_sc_dev,
            )
            ev_cmp = create_device_event(target_dev, device_mod=mod)
            ev_cmp.record(cur_stream)
            st_stream.wait_event(ev_cmp)
            with mod.stream(st_stream):
                h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
                ev_d2h = create_device_event(target_dev, device_mod=mod)
                ev_d2h.record(st_stream)
            ev_d2h.synchronize()
            self.bytes_transferred_d2h += int(h_slot.cursor)
            hw.copy_(h_w)
            for _k, t_host, h_v, _d_v in transfers:
                t_host.copy_(h_v)
            if "step" in dev_st:
                st_val = dev_st["step"]
                host_st["step"] = (
                    st_val.detach().to(device="cpu").clone()
                    if isinstance(st_val, torch.Tensor)
                    else int(st_val)
                )
            for k, v in dev_st.items():
                if k not in ("step",) and k not in {tk for tk, *_ in transfers}:
                    host_st[k] = (
                        v.detach().to(device="cpu").clone() if isinstance(v, torch.Tensor) else v
                    )
        finally:
            self.base_optimizer.state.pop(d_w, None)
            self.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
            self.base_optimizer._mt_cache.clear()

    def _step_resident_param(
        self,
        p: nn.Parameter,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        lr_scale: torch.Tensor | None,
    ) -> None:
        """Step a non-paged resident param, staging CPU host state onto `p.device` when non-CPU."""
        host_st = self._ensure_host_state(p, p, group)
        if p.device.type == "cpu":
            self.base_optimizer.state[p] = host_st
            try:
                self.base_optimizer._step_one_param(
                    p,
                    group,
                    local_idx,
                    global_idx,
                    lr_scale=lr_scale,
                )
                self.host_state[p] = self.base_optimizer.state.pop(p)
            finally:
                self.base_optimizer.state.pop(p, None)
            return

        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        dev_st = _state_dict_to_device(host_st, p.device, capturable=capturable)
        lr_sc_dev = lr_scale.to(device=p.device) if isinstance(lr_scale, torch.Tensor) else lr_scale
        self.base_optimizer.state[p] = dev_st
        try:
            self.base_optimizer._step_one_param(
                p,
                group,
                local_idx,
                global_idx,
                lr_scale=lr_sc_dev,
            )
            updated_st = self.base_optimizer.state.get(p, dev_st)
            self.host_state[p] = _state_dict_to_host(
                updated_st,
                use_pin_memory=self.use_pin_memory,
                target_device=p.device,
            )
        finally:
            self.base_optimizer.state.pop(p, None)
            self.base_optimizer._mt_cache.clear()

    def step(
        self,
        closure: Callable[[], Any] | None = None,
        *,
        lr_scale: torch.Tensor | float | None = None,
    ) -> Any:
        """Apply deferred ZipSR updates on paged host slabs and resident parameters."""
        if self._detached:
            raise RuntimeError("LayerPagedZipSR has been closed/detached.")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if lr_scale is not None:
            if isinstance(lr_scale, torch.Tensor):
                scale_val = float(lr_scale.item())
                lr_sc_t: torch.Tensor | None = lr_scale
            else:
                scale_val = float(lr_scale)
                lr_sc_t = torch.tensor(scale_val, dtype=torch.float32)
        else:
            scale_val = 1.0
            lr_sc_t = None

        with torch.no_grad():
            global_idx = 0
            for group in self.base_optimizer.param_groups:
                lr_raw = group["lr"]
                lr_f = (
                    float(lr_raw.item() if isinstance(lr_raw, torch.Tensor) else lr_raw) * scale_val
                )
                wd_f = float(group["weight_decay"])
                for local_idx, p in enumerate(group["params"]):
                    if p in self.host_weights:
                        g_host = self._pending_grads.pop(p, None)
                        self._staged_grads.pop(p, None)
                        if (
                            g_host is not None
                            and scale_val != 0.0
                            and not (lr_f == 0.0 and wd_f == 0.0)
                        ):
                            self._step_paged_param(
                                p,
                                g_host,
                                group,
                                local_idx,
                                global_idx,
                                lr_scale=lr_sc_t,
                                scale_val=scale_val,
                            )
                    else:
                        if (
                            p.grad is not None
                            and scale_val != 0.0
                            and not (lr_f == 0.0 and wd_f == 0.0)
                        ):
                            self._step_resident_param(
                                p,
                                group,
                                local_idx,
                                global_idx,
                                lr_scale=lr_sc_t,
                            )
                    global_idx += 1

        # Drop any leftover staged grads (e.g. from an earlier `torch.autograd.grad(y.sum(), x)`).
        self._clear_transient_state(clear_pending=True)
        plugins = getattr(self.base_optimizer, "_plugins", None)
        if plugins:
            self.base_optimizer._global_step = (
                int(getattr(self.base_optimizer, "_global_step", 0)) + 1
            )
            step_ctx = StepContext(
                step=int(self.base_optimizer._global_step),
                loss=float(loss) if isinstance(loss, (int, float)) else None,
            )
            for _plugin in list(plugins.values()):
                _plugin.on_step_post(self, step_ctx)
        return loss

    def state_dict(self) -> dict[str, Any]:
        """Return full optimizer state dict sourced from `self.host_state`."""
        self.flush_async()
        saved = self.base_optimizer.state
        self.base_optimizer.state = self.host_state
        try:
            sd = self.base_optimizer.state_dict()
        finally:
            self.base_optimizer.state = saved
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state dict back into host memory (clearing transient caches)."""
        self.flush_async()
        self._clear_transient_state(clear_pending=True)
        self.base_optimizer.load_state_dict(state_dict, _map_device=torch.device("cpu"))
        self.host_state.clear()
        for p, st in list(self.base_optimizer.state.items()):
            dev = p.device
            self.host_state[p] = _state_dict_to_host(
                st,
                use_pin_memory=self.use_pin_memory,
                target_device=(dev if dev.type != "cpu" else None),
            )
        self.base_optimizer.state.clear()
        self.base_optimizer._mt_cache.clear()

    def detach_layer_hooks(self) -> None:
        """Restore live full-shape tensors safely (CPU fallback on VRAM pressure) and unwrap hooks."""
        if self._detached:
            return
        self._detached = True
        try:
            self.flush_async()
        finally:
            try:
                for rec in reversed(self._layer_records):
                    rec.module.forward = rec.orig_forward
                    for h in (rec.sd_hook_handle, rec.ld_hook_handle, rec.ld_post_hook_handle):
                        if h is not None:
                            h.remove()
                    for gh in rec.grad_hook_handles:
                        gh.remove()
                for p, hw in list(self.host_weights.items()):
                    tgt = p.device
                    if tgt.type == "cuda" and torch.cuda.is_available():
                        try:
                            free_b, _tot_b = torch.cuda.mem_get_info(tgt)
                            if int(hw.numel() * hw.element_size()) + 256 * 1024 * 1024 > int(
                                free_b
                            ):
                                tgt = torch.device("cpu")
                        except Exception:
                            tgt = torch.device("cpu")
                    try:
                        p.data = hw.detach().to(device=tgt, dtype=hw.dtype).contiguous()
                    except RuntimeError:
                        p.data = hw.detach().cpu().contiguous()
                    clear_logical_shape(p)
                    clear_host_weight(p)
            finally:
                self._layer_records.clear()
                self.host_weights.clear()
                self._host_weight_raws.clear()
                self._host_weight_pinned.clear()
                self._clear_transient_state(clear_pending=True)
                self._slab_pool.close()
                self.base_optimizer._mt_cache.clear()
                clear_layer_pager(self.model, expected=self)

    def close(self) -> None:
        """Idempotently detach hooks, restore weights, and release pinned/device slab pools."""
        self.detach_layer_hooks()

    def __enter__(self) -> LayerPagedZipSR:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def report_host_vs_device_bytes(self) -> dict[str, Any]:
        """Return honest host vs device memory accounting across all paged and resident parameters."""
        host_weight_bytes = sum(
            int(hw.numel() * hw.element_size()) for hw in self.host_weights.values()
        )
        num_paged_params = sum(int(hw.numel()) for hw in self.host_weights.values())
        host_state_bytes = 0
        paged_host_state_bytes = 0
        for p, st in self.host_state.items():
            p_bytes = 0
            for k, v in st.items():
                if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                    continue
                nb, _pin = _tensor_bytes_and_pinned(v)
                p_bytes += nb
            host_state_bytes += p_bytes
            if p in self.host_weights:
                paged_host_state_bytes += p_bytes
        slab_host_bytes = int(self._slab_pool.host_bytes())
        host_total_bytes = host_weight_bytes + host_state_bytes + slab_host_bytes

        cpu_resident_param_bytes = 0
        device_resident_bytes = int(self._slab_pool.device_bytes())
        seen_res: set[int] = set()
        for _n, p in self.model.named_parameters(remove_duplicate=False):
            pid = id(p)
            if pid in seen_res:
                continue
            seen_res.add(pid)
            p_nb = int(p.numel() * p.element_size())
            if p.device.type == "cpu":
                cpu_resident_param_bytes += p_nb
            else:
                device_resident_bytes += p_nb

        megatrain_fp32_equiv_bytes = num_paged_params * 12
        paged_total_bytes = host_weight_bytes + paged_host_state_bytes
        total_host_bpp = float(paged_total_bytes) / float(max(num_paged_params, 1))
        host_compression_ratio = float(megatrain_fp32_equiv_bytes) / float(
            max(paged_total_bytes, 1)
        )
        return {
            "host_weight_bytes": int(host_weight_bytes),
            "host_state_bytes": int(host_state_bytes),
            "slab_host_bytes": int(slab_host_bytes),
            "host_total_bytes": int(host_total_bytes),
            "cpu_resident_param_bytes": int(cpu_resident_param_bytes),
            "device_resident_bytes": int(device_resident_bytes),
            "total_host_bpp": total_host_bpp,
            "megatrain_fp32_equiv_bytes": int(megatrain_fp32_equiv_bytes),
            "host_compression_ratio": host_compression_ratio,
            "num_paged_layers": len(self._layer_records),
            "num_paged_params": int(num_paged_params),
            "states_initialized": bool(len(self.host_state) > 0),
        }
