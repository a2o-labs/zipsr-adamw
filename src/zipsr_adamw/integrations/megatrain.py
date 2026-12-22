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
"""Duck-typed MegaTrain (`DLYuanGod/MegaTrain`) host-optimizer integration (`ZipSRHostOptimizer`).

Zero eager dependency on `infinity` or `megatrain`. Targets MegaTrain's CPU-master seams:
  - `infinity/model/cpu_master.py`: `CPUMasterModel.get_parameters()`, `cpu_layers`,
    and `_sync_params_to_gpu()`.
  - `infinity/optimizer.py`: drop-in replacement for `DeepSpeedCPUAdam` / `torch.optim.AdamW`
    operating directly on CPU master parameter tensors.

Replaces `12.0 B/p` FP32 host master + states with masterless `2.0 B/p` BF16 weights +
`1.0625 B/p` 4-bit NF4/Dyn4 states (`3.0625 B/p`, `3.92x` smaller on trunk) while keeping
`Emb32` / `LN32` / Cautious-exempt parameters (`lm_head`, `router`, norms, embeddings) in FP32.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn

from .._device import (
    get_device_module,
    is_accelerator_available,
    safe_pin_memory,
)
from .._dtensor import unwrap_local as _unwrap_local
from ..core.runtime_meta import get_param_name
from ..core.state_subclass import ZipSRState4Bit
from ..distributed.cpu_offload import (
    SLAB_ALIGNMENT_BYTES,
    _AlignedSlabPool,
    _state_dict_to_device,
    _state_dict_to_host,
    _tensor_bytes_and_pinned,
)
from ..grouping import split_zipsr_named_params, split_zipsr_param_groups
from ..optim import ZipSRAdamW
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL


def _allocate_aligned_slab_bf16(
    param: torch.Tensor,
    *,
    pin_memory: bool,
    target_device: torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy `param` into a 4096-byte aligned BF16 host tensor (pinned when accelerator active)."""
    src = _unwrap_local(param).detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    nbytes = int(src.numel() * src.element_size())
    alloc_bytes = max(nbytes, 1) + SLAB_ALIGNMENT_BYTES
    raw = torch.empty(alloc_bytes, dtype=torch.uint8, device="cpu")
    is_accel = target_device is not None and target_device.type in ("cuda", "xpu")
    if pin_memory and is_accel:
        raw = safe_pin_memory(raw, device=target_device, enabled=True)
    off = (
        SLAB_ALIGNMENT_BYTES - (int(raw.data_ptr()) % SLAB_ALIGNMENT_BYTES)
    ) % SLAB_ALIGNMENT_BYTES
    aligned = raw[off : off + nbytes].view(torch.bfloat16).view(src.shape)
    aligned.copy_(src)
    return aligned, raw


def _default_exec_device(device: str | torch.device | None, use_triton: bool) -> torch.device:
    if device is not None:
        return torch.device(device)
    if use_triton and is_accelerator_available():
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and xpu_mod.is_available():
            return torch.device("xpu", xpu_mod.current_device())
    return torch.device("cpu")


def _build_name_lookup(model: Any = None, cpu_master: Any = None) -> dict[int, str]:
    name_by_id: dict[int, str] = {}
    for obj in (model, cpu_master):
        if obj is None:
            continue
        named_fn = getattr(obj, "named_parameters", None)
        if callable(named_fn):
            try:
                for nm, p in named_fn():
                    name_by_id.setdefault(id(p), str(nm))
            except Exception:
                pass
        cpu_layers = getattr(obj, "cpu_layers", None)
        if isinstance(cpu_layers, (nn.ModuleList, list, tuple)):
            for l_idx, layer in enumerate(cpu_layers):
                if isinstance(layer, nn.Module):
                    for nm, p in layer.named_parameters():
                        name_by_id.setdefault(id(p), f"layers.{l_idx}.{nm}")
    return name_by_id


def _is_exempt_group(g: dict[str, Any]) -> bool:
    return bool(
        g.get("zipsr_emb") or g.get("zipsr_norm") or g.get("fp32_state") or g.get("cautious_exempt")
    )


def _tag_protected_group_flags(g: dict[str, Any]) -> None:
    if _is_exempt_group(g):
        g["fp32_master"] = True
        g["disable_cautious_mask"] = True
        if g.get("cautious_exempt") or g.get("zipsr_emb") or g.get("zipsr_norm"):
            g["fp32_state"] = True


def _is_shared_flat_storage(p: torch.Tensor) -> bool:
    """Detect views into a shared flat CPU master buffer (detaching `p.data` would break aliasing)."""
    try:
        untyped = p.untyped_storage()
        return int(untyped.nbytes()) > int(p.numel() * p.element_size())
    except Exception:
        return False


class ZipSRHostOptimizer(torch.optim.Optimizer):
    """Drop-in MegaTrain CPU-master optimizer demoting eligible 2D trunk weights to BF16 + 4-bit state.

    Accepts `nn.Module`, `(name, param)` pairs, `Iterable[nn.Parameter]`, or `Iterable[dict]` param
    groups. Eligible parameters (`ndim >= 2`, `numel >= min_numel`, `numel % 128 == 0`, not
    `Emb32`/`LN32`/exempt, unshared storage) are stored in-place as 4KB-aligned masterless BF16
    slabs (`2.0 B/p`) with block-128 NF4/Dyn4 states (`1.0625 B/p`), while exempt/norm/embedding
    parameters (`embed_tokens`, `lm_head`, `router`, norms) remain in FP32 with
    `fp32_master=True` and `disable_cautious_mask=True`.
    """

    def __init__(
        self,
        params: (
            nn.Module
            | Iterable[torch.Tensor]
            | Iterable[tuple[str, torch.Tensor]]
            | Iterable[dict[str, Any]]
        ),
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        mode: str = "bf16_sr_noeco",
        min_numel: int = ADAMW4BIT_MIN_NUMEL,
        pin_memory: bool = True,
        prefetch_depth: int = 2,
        sync_on_step: bool = True,
        cpu_master: Any = None,
        model: nn.Module | None = None,
        demote_to_bf16: bool = True,
        device: str | torch.device | None = None,
        use_triton: bool = True,
        emb_state_fp32: bool = True,
        **optimizer_kwargs: Any,
    ) -> None:
        self.cpu_master = cpu_master
        self.model = model
        self.demote_to_bf16 = bool(demote_to_bf16)
        self.sync_on_step = bool(sync_on_step)
        self.use_pin_memory = bool(pin_memory)
        self.min_numel = int(min_numel)
        self.emb_state_fp32 = bool(emb_state_fp32)
        self.exec_device = _default_exec_device(device, use_triton=use_triton)
        self._slab_pool = _AlignedSlabPool(prefetch_depth=max(2, int(prefetch_depth)))
        self._copy_streams: dict[tuple[str, int], list[Any]] = {}
        self._slab_raws: dict[torch.Tensor, torch.Tensor] = {}
        self._demoted_ids: set[int] = set()
        self._retained_fp32_ids: set[int] = set()
        self._orig_dtypes: dict[int, torch.dtype] = {}
        self._name_by_id: dict[int, str] = _build_name_lookup(
            model if model is not None else (params if isinstance(params, nn.Module) else None),
            cpu_master,
        )

        resolved_groups, group_demote_flags = self._resolve_input_groups(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            emb_state_fp32=self.emb_state_fp32,
        )
        for g, allow_demote in zip(resolved_groups, group_demote_flags, strict=True):
            _tag_protected_group_flags(g)
            self._demote_eligible_params([g], allow_demote=allow_demote and self.demote_to_bf16)

        optimizer_kwargs.setdefault("min_numel", self.min_numel)
        optimizer_kwargs.setdefault("use_triton", bool(use_triton))
        self.base_optimizer = ZipSRAdamW(
            resolved_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            mode=mode,
            **optimizer_kwargs,
        )

        # Initialize Optimizer hook registries directly without re-running add_param_group().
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

    def _split_one_raw_group(
        self,
        raw_g: dict[str, Any],
        *,
        default_lr: float,
        default_wd: float,
        default_betas: tuple[float, float],
        default_eps: float,
        emb_state_fp32: bool,
    ) -> tuple[list[dict[str, Any]], list[bool]]:
        g_lr = raw_g.get("lr", default_lr)
        g_wd = float(raw_g.get("weight_decay", default_wd))
        g_betas = tuple(raw_g.get("betas", default_betas))
        g_eps = float(raw_g.get("eps", default_eps))
        extra_meta = {
            k: v
            for k, v in raw_g.items()
            if k not in ("params", "lr", "weight_decay", "betas", "eps")
        }

        if raw_g.get("_zipsr_grouped") or ("param_names" in raw_g):
            out_g = dict(raw_g)
            out_g.setdefault("lr", g_lr)
            out_g.setdefault("weight_decay", g_wd)
            out_g.setdefault("betas", g_betas)
            out_g.setdefault("eps", g_eps)
            out_g["_zipsr_grouped"] = True
            _tag_protected_group_flags(out_g)
            return [out_g], [True]

        g_params = list(raw_g["params"])
        named_items: list[tuple[str, torch.Tensor]] = []
        missing_names = False
        for idx, p in enumerate(g_params):
            nm = self._name_by_id.get(id(p)) or get_param_name(p, raw_g) or None
            if nm is None:
                missing_names = True
                named_items.append((f"param_{idx}", p))
            else:
                named_items.append((str(nm), p))

        if missing_names:
            warnings.warn(
                "ZipSRHostOptimizer received unnamed param_groups without model=/param_names; "
                "refusing in-place BF16 demotion to protect Emb32/LN32/lm_head/router parameters. "
                "Pass model=<nn.Module>, (name, param) pairs, or use attach_zipsr_to_megatrain().",
                UserWarning,
                stacklevel=3,
            )
            out_g = dict(raw_g)
            out_g["params"] = g_params
            out_g.setdefault("lr", g_lr)
            out_g.setdefault("weight_decay", g_wd)
            out_g.setdefault("betas", g_betas)
            out_g.setdefault("eps", g_eps)
            return [out_g], [False]

        q_grps, f_grps, _emb_ids, _norm_ids = split_zipsr_named_params(
            named_items,
            lr=g_lr,
            weight_decay=g_wd,
            betas=(float(g_betas[0]), float(g_betas[1])),
            eps=g_eps,
            promote_embeddings=True,
            promote_norms=True,
            emb_state_fp32=emb_state_fp32,
        )
        split_out: list[dict[str, Any]] = []
        for sg in [*q_grps, *f_grps]:
            for mk, mv in extra_meta.items():
                sg.setdefault(mk, mv)
            sg["_zipsr_grouped"] = True
            _tag_protected_group_flags(sg)
            split_out.append(sg)
        return split_out, [True] * len(split_out)

    def _resolve_input_groups(
        self,
        params: (
            nn.Module
            | Iterable[torch.Tensor]
            | Iterable[tuple[str, torch.Tensor]]
            | Iterable[dict[str, Any]]
        ),
        *,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float],
        eps: float,
        emb_state_fp32: bool,
    ) -> tuple[list[dict[str, Any]], list[bool]]:
        if isinstance(params, nn.Module):
            q_grps, f_grps, _emb_ids, _norm_ids = split_zipsr_param_groups(
                params,
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
                eps=eps,
                promote_embeddings=True,
                promote_norms=True,
                promote_dtypes=True,
                emb_state_fp32=emb_state_fp32,
            )
            out = [*q_grps, *f_grps]
            for g in out:
                g["_zipsr_grouped"] = True
                _tag_protected_group_flags(g)
            return out, [True] * len(out)

        raw_list = list(params)
        if not raw_list:
            return [], []

        if isinstance(raw_list[0], dict):
            all_grps: list[dict[str, Any]] = []
            all_flags: list[bool] = []
            for raw_g in raw_list:
                assert isinstance(raw_g, dict)
                sub_grps, sub_flags = self._split_one_raw_group(
                    raw_g,
                    default_lr=lr,
                    default_wd=weight_decay,
                    default_betas=betas,
                    default_eps=eps,
                    emb_state_fp32=emb_state_fp32,
                )
                all_grps.extend(sub_grps)
                all_flags.extend(sub_flags)
            return all_grps, all_flags

        if (
            isinstance(raw_list[0], tuple)
            and len(raw_list[0]) == 2
            and isinstance(raw_list[0][0], str)
            and isinstance(raw_list[0][1], torch.Tensor)
        ):
            named_pairs: list[tuple[str, torch.Tensor]] = []
            for entry in raw_list:
                assert isinstance(entry, tuple) and len(entry) == 2
                named_pairs.append((str(entry[0]), entry[1]))
            q_grps, f_grps, _emb_ids, _norm_ids = split_zipsr_named_params(
                named_pairs,
                lr=lr,
                weight_decay=weight_decay,
                betas=betas,
                eps=eps,
                promote_embeddings=True,
                promote_norms=True,
                emb_state_fp32=emb_state_fp32,
            )
            out = [*q_grps, *f_grps]
            for g in out:
                g["_zipsr_grouped"] = True
                _tag_protected_group_flags(g)
            return out, [True] * len(out)

        # Bare parameter iterable: require model= lookup or canonical param metadata before BF16 demotion.
        named_items: list[tuple[str, torch.Tensor]] = []
        missing_names = False
        for idx, p in enumerate(raw_list):
            assert isinstance(p, torch.Tensor)
            nm = self._name_by_id.get(id(p)) or get_param_name(p) or None
            if nm is None:
                missing_names = True
                named_items.append((f"param_{idx}", p))
            else:
                named_items.append((str(nm), p))
        if missing_names:
            warnings.warn(
                "ZipSRHostOptimizer received unnamed parameters without model=; "
                "refusing in-place BF16 demotion to protect Emb32/LN32/lm_head/router parameters. "
                "Pass model=<nn.Module> or (name, param) pairs.",
                UserWarning,
                stacklevel=3,
            )
            return [
                {
                    "params": [p for _n, p in named_items],
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "betas": betas,
                    "eps": eps,
                }
            ], [False]

        q_grps, f_grps, _emb_ids, _norm_ids = split_zipsr_named_params(
            named_items,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            promote_embeddings=True,
            promote_norms=True,
            emb_state_fp32=emb_state_fp32,
        )
        out = [*q_grps, *f_grps]
        for g in out:
            g["_zipsr_grouped"] = True
            _tag_protected_group_flags(g)
        return out, [True] * len(out)

    def _demote_eligible_params(
        self,
        groups: list[dict[str, Any]],
        *,
        allow_demote: bool = True,
    ) -> None:
        pin_target = self.exec_device if self.exec_device.type in ("cuda", "xpu") else None
        seen: set[int] = set()
        for g in groups:
            is_exempt_grp = _is_exempt_group(g)
            _tag_protected_group_flags(g)
            for p in g["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                self._orig_dtypes[pid] = p.dtype
                eligible = (
                    allow_demote
                    and (not is_exempt_grp)
                    and p.requires_grad
                    and p.is_floating_point()
                    and p.ndim >= 2
                    and p.numel() >= self.min_numel
                    and (p.numel() % ADAMW4BIT_BLOCK_SIZE == 0)
                    and p.device.type == "cpu"
                )
                if eligible and p.dtype in (torch.float32, torch.bfloat16):
                    if _is_shared_flat_storage(p):
                        p_lbl = get_param_name(p, g) or str(pid)
                        warnings.warn(
                            f"ZipSRHostOptimizer skipped BF16 slab demotion for parameter {p_lbl!r} "
                            "because it shares a larger underlying storage buffer (e.g. flat CPU master buffer).",
                            UserWarning,
                            stacklevel=3,
                        )
                        self._retained_fp32_ids.add(pid)
                        continue
                    slab_bf16, raw_back = _allocate_aligned_slab_bf16(
                        p,
                        pin_memory=self.use_pin_memory,
                        target_device=pin_target,
                    )
                    p.data = slab_bf16
                    self._slab_raws[p] = raw_back
                    self._demoted_ids.add(pid)
                else:
                    if (
                        p.is_floating_point()
                        and (g.get("zipsr_emb") or g.get("zipsr_norm") or g.get("cautious_exempt"))
                        and p.dtype != torch.float32
                    ):
                        # Keep Emb32 / LN32 / lm_head / router strictly in FP32.
                        if _is_shared_flat_storage(p):
                            p_lbl = get_param_name(p, g) or str(pid)
                            warnings.warn(
                                f"ZipSRHostOptimizer skipped FP32 promotion replacement for shared-storage "
                                f"parameter {p_lbl!r}.",
                                UserWarning,
                                stacklevel=3,
                            )
                        else:
                            p.data = (
                                p.data.detach().to(device="cpu", dtype=torch.float32).contiguous()
                            )
                    self._retained_fp32_ids.add(pid)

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
        return self.base_optimizer.state

    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self.base_optimizer.state = value

    def _get_copy_streams(self, device: torch.device) -> list[Any]:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        streams = self._copy_streams.get(key)
        if streams is None:
            streams = [mod.Stream(device=device) for _ in range(max(2, self._slab_pool.n_slots))]
            self._copy_streams[key] = streams
        return streams

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        sub_grps, sub_flags = self._split_one_raw_group(
            param_group,
            default_lr=float(self.base_optimizer.defaults.get("lr", 1e-4)),
            default_wd=float(self.base_optimizer.defaults.get("weight_decay", 0.1)),
            default_betas=tuple(self.base_optimizer.defaults.get("betas", (0.9, 0.95))),
            default_eps=float(self.base_optimizer.defaults.get("eps", 1e-8)),
            emb_state_fp32=self.emb_state_fp32,
        )
        for g, allow_demote in zip(sub_grps, sub_flags, strict=True):
            _tag_protected_group_flags(g)
            self._demote_eligible_params([g], allow_demote=allow_demote and self.demote_to_bf16)
            self.base_optimizer.add_param_group(g)

    def _step_param_on_accelerator(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        dev = self.exec_device
        st = self.base_optimizer.state.get(p)
        if st is None or "step" not in st:
            use_fp32 = self.base_optimizer._should_use_fp32_state(p, group)
            capturable = bool(group.get("capturable", self.base_optimizer.capturable))
            st = self.base_optimizer._init_param_state(
                p, group, use_fp32_state=use_fp32, capturable=capturable
            )
            self.base_optimizer.state[p] = st

        has_subclass_state = False
        state_items: list[tuple[str, torch.Tensor]] = []
        for k, v in st.items():
            if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                continue
            if isinstance(v, torch.Tensor):
                v_loc = _unwrap_local(v)
                if isinstance(v_loc, ZipSRState4Bit):
                    has_subclass_state = True
                    break
                state_items.append((k, v_loc))

        lr_sc_dev = lr_scale.to(device=dev) if isinstance(lr_scale, torch.Tensor) else lr_scale
        mod = get_device_module(dev)
        cur_stream = mod.current_stream(dev)

        if has_subclass_state:
            # Subclass ZipSRState4Bit fallback (mirrors cpu_offload.py).
            capturable = bool(group.get("capturable", self.base_optimizer.capturable))
            s0 = self._get_copy_streams(dev)[0]
            with mod.stream(s0):
                dev_st = _state_dict_to_device(st, dev, capturable=capturable)
                d_w = p.to(device=dev, non_blocking=True)
                d_g = g.to(device=dev, non_blocking=True)
                ev_h2d = mod.Event()
                ev_h2d.record(s0)
            cur_stream.wait_event(ev_h2d)
            self.base_optimizer.state[d_w] = dev_st
            try:
                self.base_optimizer._step_one_param(
                    d_w, group, local_idx, global_idx, grad_override=d_g, lr_scale=lr_sc_dev
                )
                ev_cmp = mod.Event()
                ev_cmp.record(cur_stream)
                s0.wait_event(ev_cmp)
                with mod.stream(s0):
                    updated_host = _state_dict_to_host(
                        dev_st,
                        use_pin_memory=self.use_pin_memory,
                        target_device=dev,
                    )
                    p_cpu_tmp = d_w.detach().to(device="cpu").clone()
                    ev_d2h = mod.Event()
                    ev_d2h.record(s0)
                ev_d2h.synchronize()
                p.copy_(p_cpu_tmp)
                self.base_optimizer.state[p] = updated_host
            finally:
                self.base_optimizer.state.pop(d_w, None)
                self.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
                self.base_optimizer._mt_cache.clear()
            return

        specs: list[tuple[torch.dtype, torch.Size]] = [(p.dtype, p.shape), (g.dtype, g.shape)]
        specs.extend((t.dtype, t.shape) for _k, t in state_items)
        need_bytes = self._slab_pool.estimate_packed_bytes(specs)
        s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
            dev,
            need_bytes,
            need_device=True,
            use_pin_memory=self.use_pin_memory,
        )
        assert d_slot is not None
        h_w = h_slot.view(p.dtype, p.shape)
        d_w = d_slot.view(p.dtype, p.shape)
        h_w.copy_(p)
        h_g = h_slot.view(g.dtype, g.shape)
        d_g = d_slot.view(g.dtype, g.shape)
        h_g.copy_(g)
        dev_st = {}
        transfers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for k, t_host in state_items:
            h_v = h_slot.view(t_host.dtype, t_host.shape)
            h_v.copy_(t_host)
            d_v = d_slot.view(t_host.dtype, t_host.shape)
            dev_st[k] = d_v
            transfers.append((k, t_host, h_v, d_v))
        for k, v in st.items():
            if k not in dev_st:
                if k == "step" and isinstance(v, torch.Tensor):
                    dev_st[k] = v.to(device=dev, dtype=torch.float32).reshape(())
                else:
                    dev_st[k] = v

        st_stream = self._get_copy_streams(dev)[s_idx % len(self._get_copy_streams(dev))]
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_h2d = mod.Event()
            ev_h2d.record(st_stream)
        cur_stream.wait_event(ev_h2d)

        self.base_optimizer.state[d_w] = dev_st
        try:
            self.base_optimizer._step_one_param(
                d_w, group, local_idx, global_idx, grad_override=d_g, lr_scale=lr_sc_dev
            )
            ev_cmp = mod.Event()
            ev_cmp.record(cur_stream)
            st_stream.wait_event(ev_cmp)
            with mod.stream(st_stream):
                h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
                ev_d2h = mod.Event()
                ev_d2h.record(st_stream)
            ev_d2h.synchronize()
            p.copy_(h_w)
            transferred_keys: set[str] = set()
            for tk, t_host, h_v, _d_v in transfers:
                t_host.copy_(h_v)
                transferred_keys.add(tk)
            if "step" in dev_st:
                st_val = dev_st["step"]
                st["step"] = (
                    st_val.detach().to(device="cpu").clone()
                    if isinstance(st_val, torch.Tensor)
                    else int(st_val)
                )
            # Write back any newly created state entries (e.g. lazily allocated `kahan_i8`).
            for k, v in dev_st.items():
                if k != "step" and k not in transferred_keys:
                    st[k] = (
                        v.detach().to(device="cpu").clone() if isinstance(v, torch.Tensor) else v
                    )
        finally:
            self.base_optimizer.state.pop(d_w, None)
            self.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
            self.base_optimizer._mt_cache.clear()

    def step(
        self,
        closure: Callable[[], Any] | None = None,
        *,
        lr_scale: torch.Tensor | float | None = 1.0,
    ) -> Any:
        """Step all host parameters and auto-invoke `cpu_master._sync_params_to_gpu()` if bound."""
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

        use_accel = self.exec_device.type in ("cuda", "xpu")
        with torch.no_grad():
            global_idx = 0
            for group in self.base_optimizer.param_groups:
                lr_raw = group["lr"]
                lr_f = (
                    float(lr_raw.item() if isinstance(lr_raw, torch.Tensor) else lr_raw) * scale_val
                )
                wd_f = float(group["weight_decay"])
                is_zero_noop = scale_val == 0.0 or (lr_f == 0.0 and wd_f == 0.0)
                for local_idx, p in enumerate(group["params"]):
                    g = p.grad
                    if g is not None and not is_zero_noop:
                        if use_accel and p.device.type == "cpu":
                            self._step_param_on_accelerator(
                                p, g, group, local_idx, global_idx, lr_scale=lr_sc_t
                            )
                        else:
                            lr_sc_p = (
                                lr_sc_t.to(device=p.device)
                                if isinstance(lr_sc_t, torch.Tensor)
                                else lr_sc_t
                            )
                            self.base_optimizer._step_one_param(
                                p,
                                group,
                                local_idx,
                                global_idx,
                                grad_override=g,
                                lr_scale=lr_sc_p,
                            )
                    global_idx += 1

        if self.cpu_master is not None and self.sync_on_step:
            sync_fn = getattr(self.cpu_master, "_sync_params_to_gpu", None)
            if callable(sync_fn):
                sync_fn()
        return loss

    def state_dict(self) -> dict[str, Any]:
        self._slab_pool.flush_async()
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._slab_pool.flush_async()
        self.base_optimizer.load_state_dict(state_dict)

    def report_host_memory_bytes(self) -> dict[str, Any]:
        """Return exact host RAM breakdown vs FP32 AdamW (`12.0 B/p`) equivalent."""
        host_weight_bytes = 0
        host_state_bytes = 0
        total_numel = 0
        demoted_count = 0
        retained_count = 0
        seen: set[int] = set()
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                total_numel += int(p.numel())
                host_weight_bytes += int(p.numel() * p.element_size())
                if pid in self._demoted_ids:
                    demoted_count += 1
                else:
                    retained_count += 1
                st = self.base_optimizer.state.get(p)
                if st is not None:
                    for k, v in st.items():
                        if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                            continue
                        nb, _pin = _tensor_bytes_and_pinned(v)
                        host_state_bytes += nb

        host_total_bytes = host_weight_bytes + host_state_bytes
        fp32_adamw_equiv_bytes = total_numel * 12
        total_host_bpp = float(host_total_bytes) / float(max(total_numel, 1))
        host_compression_ratio = float(fp32_adamw_equiv_bytes) / float(max(host_total_bytes, 1))
        return {
            "host_weight_bytes": int(host_weight_bytes),
            "host_state_bytes": int(host_state_bytes),
            "host_total_bytes": int(host_total_bytes),
            "total_host_bpp": total_host_bpp,
            "fp32_adamw_equiv_bytes": int(fp32_adamw_equiv_bytes),
            "host_compression_ratio": host_compression_ratio,
            "demoted_bf16_params": int(demoted_count),
            "retained_fp32_params": int(retained_count),
        }


def _extract_named_params_from_cpu_master(cpu_master: Any) -> list[tuple[str, torch.Tensor]]:
    """Duck-type MegaTrain's `CPUMasterModel.get_parameters()` (or fallback `.parameters()`)."""
    get_params = getattr(cpu_master, "get_parameters", None)
    raw = get_params() if callable(get_params) else cpu_master.parameters()

    name_by_id = _build_name_lookup(cpu_master)

    if isinstance(raw, dict):
        return [(str(k), v) for k, v in raw.items() if isinstance(v, torch.Tensor)]

    out: list[tuple[str, torch.Tensor]] = []
    for idx, item in enumerate(raw):
        if (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], torch.Tensor)
        ):
            out.append((item[0], item[1]))
        elif isinstance(item, torch.Tensor):
            nm = name_by_id.get(id(item)) or get_param_name(item) or f"param_{idx}"
            out.append((nm, item))
    return out


def attach_zipsr_to_megatrain(
    cpu_master: Any,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    sync_on_step: bool = True,
    pin_memory: bool = True,
    **kwargs: Any,
) -> ZipSRHostOptimizer:
    """Attach `ZipSRHostOptimizer` to a duck-typed MegaTrain `CPUMasterModel` instance."""
    named_params = _extract_named_params_from_cpu_master(cpu_master)
    if not named_params:
        raise ValueError("attach_zipsr_to_megatrain found 0 parameters on cpu_master")
    emb_state_fp32 = bool(kwargs.pop("emb_state_fp32", True))
    demote_to_bf16 = bool(kwargs.pop("demote_to_bf16", True))
    q_grps, f_grps, _emb_ids, _norm_ids = split_zipsr_named_params(
        named_params,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        promote_embeddings=True,
        promote_norms=True,
        emb_state_fp32=emb_state_fp32,
    )
    groups = [*q_grps, *f_grps]
    for g in groups:
        g["_zipsr_grouped"] = True
        _tag_protected_group_flags(g)
    return ZipSRHostOptimizer(
        groups,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        cpu_master=cpu_master,
        model=(cpu_master if isinstance(cpu_master, nn.Module) else None),
        demote_to_bf16=demote_to_bf16,
        sync_on_step=sync_on_step,
        pin_memory=pin_memory,
        emb_state_fp32=emb_state_fp32,
        **kwargs,
    )
