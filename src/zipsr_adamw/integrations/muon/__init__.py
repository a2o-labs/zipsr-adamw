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
"""Drop-in Muon + `ZipSRAdamW` auxiliary optimizer wrapper.

Reuses `zipsr_adamw.grouping` dot-separated segment matching:
  - Hidden 2D weight matrices (excluding embeddings, `lm_head`, routers / `mlp.gate`,
    LoRA adapters `lora_a`/`lora_b`, SSM `a_log`/`dt_bias`, 1D norms/biases/scalars,
    and 3D+ tensors) route to the primary Muon update (user-supplied `muon_optimizer`
    OR built-in zero-dependency 5-step Newton-Schulz orthogonalization reference).
  - Dense SwiGLU `mlp.gate_proj` stays on the primary Muon path while `mlp.gate` / `router`
    route to `ZipSRAdamW`.
  - All auxiliary parameters route to `ZipSRAdamW` (default `emb_state_fp32=False`,
    `cautious_2d_only=True`). Supports pure-2D / LoRA-only models (`aux_optimizer=None`).
"""

from __future__ import annotations

import copy
import math
import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.optim import Optimizer

from ..._dtensor import unwrap_local as _unwrap_local
from ...core.runtime_meta import get_param_name
from ...grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _name_matches_exempt_cautious,
    _name_matches_patterns,
    promote_embeddings_and_norms_to_fp32,
    split_zipsr_param_groups,
)
from ...optim import ZipSRAdamW
from ...quant import DEFAULT_PHILOX_ROUNDS
from ...seed import derive_hsdp_sr_seed, extract_dtensor_shard_coord
from .triton_muon_int8 import (
    MUON_INT8_BLOCK_SIZE,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8_prepare,
)

_VALID_MUON_MOMENTUM_MODES: tuple[str, ...] = ("fp32", "int8_block128")
_VALID_MUON_WEIGHT_MODES: tuple[str, ...] = ("fp32", "bf16_sr")
_VALID_MUON_SCALE_DTYPES: tuple[str, ...] = ("fp32", "e8m0")
_VALID_MUON_ADJUST_LR_MODES: tuple[str, ...] = ("match_shape", "moonlight", "none")


def _wrap_row_state_dtensor(
    local_t: torch.Tensor,
    p: torch.Tensor,
    *,
    is_scale: bool = False,
) -> torch.Tensor:
    if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
        return local_t
    from torch.distributed.tensor import DTensor

    placements = p.placements
    shard_dims = [int(pl.dim) for pl in placements if type(pl).__name__ == "Shard"]
    if is_scale and any(d != 0 for d in shard_dims):
        # Block-128 column scale tensors cannot always divide evenly across Shard(1) ranks;
        # keep m_scale rank-local while m_q/momentum_buffer remain wrapped DTensors.
        return local_t
    if is_scale:
        g_shape = torch.Size((int(p.shape[0]), int(local_t.shape[1])))
        g_stride: tuple[int, ...] = (int(local_t.shape[1]), 1)
    elif tuple(local_t.shape) == tuple(_unwrap_local(p).shape):
        g_shape = torch.Size(tuple(int(d) for d in p.shape))
        strides: list[int] = [1] * len(g_shape)
        for i in range(len(g_shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * max(1, g_shape[i + 1])
        g_stride = tuple(strides)
    else:
        g_shape = torch.Size(tuple(int(d) for d in local_t.shape))
        strides = [1] * len(g_shape)
        for i in range(len(g_shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * max(1, g_shape[i + 1])
        g_stride = tuple(strides)
    return DTensor.from_local(
        local_t.contiguous(),
        device_mesh=p.device_mesh,
        placements=placements,
        run_check=False,
        shape=g_shape,
        stride=g_stride,
    ).to(p.device)


def _all_gather_and_ortho(
    upd_local: torch.Tensor,
    p: torch.Tensor,
    ns_steps: int,
    *,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute global Newton-Schulz orthogonalization for plain or sharded `DTensor` params."""
    if hasattr(p, "device_mesh") and hasattr(p, "placements"):
        placements = p.placements
        if any(type(pl).__name__ == "Shard" for pl in placements):
            from torch.distributed.tensor import DTensor, Replicate

            mesh = p.device_mesh
            g_shape = torch.Size(tuple(int(d) for d in p.shape))
            g_stride = (max(1, int(g_shape[1])), 1)
            upd_dt = DTensor.from_local(
                upd_local.contiguous(),
                device_mesh=mesh,
                placements=placements,
                run_check=False,
                shape=g_shape,
                stride=g_stride,
            )
            full_upd = upd_dt.full_tensor()
            full_ortho = newton_schulz_5(full_upd, steps=ns_steps, compute_dtype=compute_dtype)
            rep = [Replicate() for _ in placements]
            ortho_dt = DTensor.from_local(
                full_ortho.contiguous(),
                device_mesh=mesh,
                placements=rep,
                run_check=False,
                shape=g_shape,
                stride=g_stride,
            ).redistribute(mesh, placements)
            return ortho_dt.to_local().contiguous()
    return newton_schulz_5(upd_local, steps=ns_steps, compute_dtype=compute_dtype)


class _MuonLiveStateDict(defaultdict[torch.Tensor, Any]):
    """Persistent `defaultdict` backing `MuonWithZipSRAux.state` so external writes survive."""

    def __init__(self, owner: MuonWithZipSRAux) -> None:
        super().__init__(dict)
        self._owner = owner

    def _sources(self) -> list[dict[torch.Tensor, dict[str, Any]]]:
        srcs: list[dict[torch.Tensor, dict[str, Any]]] = []
        ext = self._owner.external_muon
        if ext is not None:
            ext_st = getattr(ext, "state", None)
            if isinstance(ext_st, dict):
                srcs.append(ext_st)
        else:
            srcs.append(self._owner.muon_state)
        aux = self._owner.aux_optimizer
        if aux is not None:
            srcs.append(aux.state)
        return srcs

    def _muon_target(self) -> dict[torch.Tensor, dict[str, Any]] | None:
        ext = self._owner.external_muon
        if ext is not None:
            ext_st = getattr(ext, "state", None)
            return ext_st if isinstance(ext_st, dict) else None
        return self._owner.muon_state

    def _merged_keys(self) -> dict[torch.Tensor, dict[str, Any]]:
        out: dict[torch.Tensor, dict[str, Any]] = {}
        for s in self._sources():
            out.update(s)
        for k, v in dict.items(self):
            out[k] = v
        return out

    def __contains__(self, key: object) -> bool:
        if dict.__contains__(self, key):
            return True
        return any(key in s for s in self._sources())

    def __getitem__(self, key: Any) -> Any:
        for s in self._sources():
            if key in s:
                return s[key]
        return dict.__getitem__(self, key)

    def get(self, key: Any, default: Any = None) -> Any:
        for s in self._sources():
            if key in s:
                return s[key]
        return dict.get(self, key, default)

    def __setitem__(self, key: Any, value: Any) -> None:
        muon_pids = {id(p) for g in self._owner._muon_groups for p in g["params"]}
        if id(key) in muon_pids:
            tgt = self._muon_target()
            if tgt is not None:
                tgt[key] = value
                return
        aux = self._owner.aux_optimizer
        if aux is not None:
            aux_pids = {id(p) for g in aux.param_groups for p in g["params"]}
            if id(key) in aux_pids:
                aux.state[key] = value
                return
        dict.__setitem__(self, key, value)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key in self:
            return self[key]
        self[key] = default
        return self[key]

    def items(self) -> Any:
        return self._merged_keys().items()

    def values(self) -> Any:
        return self._merged_keys().values()

    def keys(self) -> Any:
        return self._merged_keys().keys()

    def __iter__(self) -> Any:
        return iter(self._merged_keys())

    def __len__(self) -> int:
        return len(self._merged_keys())


_MUON_EXCLUDED_EXTRA_PATTERNS: tuple[str, ...] = (
    "lora_a",
    "lora_b",
    "a_log",
    "dt_bias",
)


def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-dependency quintic Newton-Schulz orthogonalization (`G -> ~U V^T`).

    Runs polynomial GEMMs in `bfloat16` when `grad.dtype == torch.bfloat16` (or explicit
    `compute_dtype`) after FP32 Frobenius norm scaling for numerical stability.
    """
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = grad.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32)
    )
    x_f32 = grad.to(dtype=torch.float32)
    transposed = x_f32.shape[0] > x_f32.shape[1]
    if transposed:
        x_f32 = x_f32.t()
    x = (x_f32 / (x_f32.norm() + float(eps))).to(dtype=work_dtype)
    for _ in range(max(1, int(steps))):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.t()
    return x.to(dtype=orig_dtype).contiguous()


def _is_muon_excluded_name(name: str, pats: Sequence[str]) -> bool:
    if _name_matches_exempt_cautious(name, pats):
        return True
    return _name_matches_patterns(name, _MUON_EXCLUDED_EXTRA_PATTERNS)


def split_muon_and_zipsr_param_groups(
    model: nn.Module,
    *,
    muon_lr: float = 0.02,
    aux_lr: float = 3e-4,
    weight_decay: float = 0.1,
    aux_weight_decay: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Partition `model` into `(muon_groups, zipsr_aux_groups, emb_ids, norm_ids)`.

    Excludes embeddings, norms, `router`/`mlp.gate`, LoRA (`lora_a`/`lora_b`), and SSM
    `a_log`/`dt_bias` from Muon routing while keeping dense SwiGLU `mlp.gate_proj` in Muon.
    """
    eff_aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
    before_dtypes = {
        id(p): p.dtype for p in model.parameters() if p.requires_grad and p.is_floating_point()
    }
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        promote_dtypes=promote_dtypes,
    )
    if promote_dtypes:
        promoted_any = any(
            (
                id(p) in before_dtypes
                and p.dtype == torch.float32
                and before_dtypes[id(p)] != torch.float32
            )
            for p in model.parameters()
            if p.requires_grad and p.is_floating_point()
        )
        has_non_fp32 = any(
            p.dtype != torch.float32
            for p in model.parameters()
            if p.requires_grad and p.is_floating_point()
        )
        if promoted_any and has_non_fp32:
            warnings.warn(
                "MuonWithZipSRAux promoted embedding/norm parameters to FP32 while leaving "
                "other trainable weights in non-FP32 (e.g. BF16). Run forward passes under "
                "torch.amp.autocast(..., dtype=torch.bfloat16) or pass promote_dtypes=False.",
                UserWarning,
                stacklevel=2,
            )

    pats = tuple(exempt_patterns)
    muon_params: list[nn.Parameter] = []
    muon_names: list[str] = []
    muon_ids: set[int] = set()
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        if (
            p.is_floating_point()
            and p.ndim == 2
            and pid not in emb_ids
            and pid not in norm_ids
            and not _is_muon_excluded_name(name, pats)
        ):
            muon_params.append(p)
            muon_names.append(name)
            muon_ids.add(pid)

    q_groups, f_groups, _, _ = split_zipsr_param_groups(
        model,
        lr=float(aux_lr),
        weight_decay=eff_aux_wd,
        betas=betas,
        eps=float(eps),
        promote_embeddings=False,
        promote_norms=False,
        promote_dtypes=False,
        exempt_cautious_patterns=pats,
    )
    aux_groups: list[dict[str, Any]] = []
    for grp in q_groups + f_groups:
        kept_p: list[nn.Parameter] = []
        kept_n: list[str] = []
        for p, name in zip(grp["params"], grp["param_names"], strict=True):
            if id(p) not in muon_ids:
                kept_p.append(p)
                kept_n.append(name)
        if kept_p:
            g_out = dict(grp)
            g_out["params"] = kept_p
            g_out["param_names"] = kept_n
            g_out["is_muon"] = False
            aux_groups.append(g_out)

    muon_groups: list[dict[str, Any]] = []
    if muon_params:
        muon_groups.append(
            {
                "params": muon_params,
                "param_names": muon_names,
                "lr": float(muon_lr),
                "weight_decay": float(weight_decay),
                "momentum": float(momentum),
                "nesterov": bool(nesterov),
                "ns_steps": int(ns_steps),
                "is_muon": True,
            }
        )
    return muon_groups, aux_groups, emb_ids, norm_ids


class MuonWithZipSRAux(Optimizer):
    """Unified optimizer routing hidden 2D matrices to Muon and auxiliary params to `ZipSRAdamW`.

    Supports either an external `muon_optimizer` or the built-in zero-dependency 5-step
    Newton-Schulz orthogonalized momentum update. Allows `aux_optimizer=None` on pure-2D /
    LoRA-only configurations, exposes standard PyTorch `{"state", "param_groups"}` in
    `state_dict()` (plus `"muon"`/`"aux"` backward-compat keys), and routes `add_param_group()`
    cleanly to Muon or `aux_optimizer`.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        muon_lr: float = 0.02,
        aux_lr: float = 3e-4,
        weight_decay: float = 0.1,
        aux_weight_decay: float | None = None,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr: bool = True,
        muon_momentum_mode: Literal["fp32", "int8_block128"] = "fp32",
        muon_weight_mode: Literal["fp32", "bf16_sr"] = "fp32",
        muon_scale_dtype: Literal["fp32", "e8m0"] = "fp32",
        muon_adjust_lr_mode: Literal["match_shape", "moonlight", "none"] | None = None,
        global_seed: int = 0,
        philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
        promote_embeddings: bool = True,
        promote_norms: bool = True,
        promote_dtypes: bool = True,
        exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        emb_state_fp32: bool = False,
        cautious_2d_only: bool = True,
        mode: str = "bf16_sr_noeco",
        use_triton: bool = True,
        use_cautious: bool = True,
        muon_optimizer: Any | None = None,
        muon_optimizer_factory: Callable[[list[dict[str, Any]]], Any] | None = None,
        aux_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if muon_momentum_mode not in _VALID_MUON_MOMENTUM_MODES:
            raise ValueError(
                f"Unsupported muon_momentum_mode={muon_momentum_mode!r}; expected one of "
                f"{_VALID_MUON_MOMENTUM_MODES} (4-bit Muon momentum is forbidden by NEG-MM-01)."
            )
        if muon_weight_mode not in _VALID_MUON_WEIGHT_MODES:
            raise ValueError(
                f"Unsupported muon_weight_mode={muon_weight_mode!r}; expected one of {_VALID_MUON_WEIGHT_MODES}"
            )
        if muon_scale_dtype not in _VALID_MUON_SCALE_DTYPES:
            raise ValueError(
                f"Unsupported muon_scale_dtype={muon_scale_dtype!r}; expected one of {_VALID_MUON_SCALE_DTYPES}"
            )
        eff_adjust_mode = (
            ("match_shape" if adjust_lr else "none")
            if muon_adjust_lr_mode is None
            else str(muon_adjust_lr_mode)
        )
        if eff_adjust_mode not in _VALID_MUON_ADJUST_LR_MODES:
            raise ValueError(
                f"Unsupported muon_adjust_lr_mode={eff_adjust_mode!r}; expected one of {_VALID_MUON_ADJUST_LR_MODES}"
            )

        muon_groups, aux_groups, emb_ids, norm_ids = split_muon_and_zipsr_param_groups(
            model,
            muon_lr=muon_lr,
            aux_lr=aux_lr,
            weight_decay=weight_decay,
            aux_weight_decay=aux_weight_decay,
            betas=betas,
            eps=eps,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            promote_embeddings=promote_embeddings,
            promote_norms=promote_norms,
            promote_dtypes=promote_dtypes,
            exempt_patterns=exempt_patterns,
        )
        if muon_weight_mode == "bf16_sr" and promote_dtypes:
            for mg in muon_groups:
                for p in mg["params"]:
                    if p.is_floating_point() and p.dtype != torch.bfloat16:
                        p.data = p.data.to(dtype=torch.bfloat16)

        self.emb_param_ids = emb_ids
        self.norm_param_ids = norm_ids
        self.adjust_lr = eff_adjust_mode != "none"
        self.muon_momentum_mode = str(muon_momentum_mode)
        self.muon_weight_mode = str(muon_weight_mode)
        self.muon_scale_dtype = str(muon_scale_dtype)
        self.muon_adjust_lr_mode = eff_adjust_mode
        self._global_seed = int(global_seed)
        self._philox_rounds = int(philox_rounds)
        self._aux_lr = float(aux_lr)
        self._aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
        self._betas = (float(betas[0]), float(betas[1]))
        self._eps = float(eps)
        self._mode = mode
        self._use_cautious = bool(use_cautious)
        self._cautious_2d_only = bool(cautious_2d_only)
        self._emb_state_fp32 = bool(emb_state_fp32)
        self._use_triton = bool(use_triton)
        self._promote_dtypes = bool(promote_dtypes)
        self._exempt_patterns = tuple(exempt_patterns)
        self._extra_aux_kwargs = dict(aux_kwargs or {})

        self.muon_state: dict[torch.Tensor, dict[str, Any]] = {}
        self.external_muon: Any | None = None
        self._state_override: defaultdict[torch.Tensor, Any] | None = None
        self._live_state: _MuonLiveStateDict = _MuonLiveStateDict(self)

        if muon_optimizer is not None:
            self.external_muon = muon_optimizer
            self._muon_groups: list[dict[str, Any]] = list(
                getattr(muon_optimizer, "param_groups", [])
            )
            for g in self._muon_groups:
                g.setdefault("is_muon", True)
        elif muon_optimizer_factory is not None:
            self.external_muon = muon_optimizer_factory(muon_groups)
            self._muon_groups = list(getattr(self.external_muon, "param_groups", []))
            for g in self._muon_groups:
                g.setdefault("is_muon", True)
        else:
            self._muon_groups = muon_groups

        if aux_groups:
            self.aux_optimizer: ZipSRAdamW | None = ZipSRAdamW(
                aux_groups,
                lr=self._aux_lr,
                betas=self._betas,
                eps=self._eps,
                weight_decay=self._aux_wd,
                mode=self._mode,
                use_cautious=self._use_cautious,
                cautious_2d_only=self._cautious_2d_only,
                emb_state_fp32=self._emb_state_fp32,
                use_triton=self._use_triton,
                **dict(self._extra_aux_kwargs),
            )
            for g in self.aux_optimizer.param_groups:
                g["is_muon"] = False
        else:
            self.aux_optimizer = None

        self.defaults: dict[str, Any] = {
            "lr": float(muon_lr),
            "aux_lr": self._aux_lr,
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
        }
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        self.param_groups = self._muon_groups + aux_pgs
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._hook_for_profile = None
        self._patch_step_function()

    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        if self._state_override is not None:
            return self._state_override
        return self._live_state

    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self._state_override = value

    def _sync_param_groups(self) -> None:
        if self.external_muon is not None:
            self._muon_groups = list(getattr(self.external_muon, "param_groups", self._muon_groups))
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        self.param_groups = self._muon_groups + aux_pgs

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        pg = dict(param_group)
        raw_ps = pg.get("params", ())
        ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
        if not ps_list:
            raise ValueError("add_param_group received empty 'params'.")
        pg["params"] = ps_list
        has_named = any("param_names" in g for g in self.param_groups)
        if pg.get("param_names") is None and has_named:
            pg["param_names"] = [get_param_name(p, pg) for p in ps_list]

        explicit_muon = pg.get("is_muon")
        if explicit_muon is None:
            # Auto-route: 2D non-excluded params -> Muon, else -> aux ZipSRAdamW.
            names = pg.get("param_names") or [get_param_name(p, pg) for p in ps_list]
            route_muon = all(
                p.is_floating_point()
                and p.ndim == 2
                and not _is_muon_excluded_name(str(n), self._exempt_patterns)
                for p, n in zip(ps_list, names, strict=True)
            )
        else:
            route_muon = bool(explicit_muon)

        if route_muon:
            if self.muon_weight_mode == "bf16_sr" and self._promote_dtypes:
                for p in ps_list:
                    if p.is_floating_point() and p.dtype != torch.bfloat16:
                        p.data = p.data.to(dtype=torch.bfloat16)
            pg["is_muon"] = True
            pg.setdefault("lr", float(self.defaults["lr"]))
            pg.setdefault("weight_decay", float(self.defaults["weight_decay"]))
            pg.setdefault("momentum", float(self.defaults["momentum"]))
            pg.setdefault("nesterov", bool(self.defaults["nesterov"]))
            pg.setdefault("ns_steps", int(self.defaults["ns_steps"]))
            if self.external_muon is not None:
                self.external_muon.add_param_group(pg)
            else:
                self._muon_groups.append(pg)
        else:
            pg["is_muon"] = False
            pg.setdefault("lr", self._aux_lr)
            pg.setdefault("betas", self._betas)
            pg.setdefault("eps", self._eps)
            pg.setdefault("weight_decay", self._aux_wd)
            if self.aux_optimizer is None:
                self.aux_optimizer = ZipSRAdamW(
                    [pg],
                    lr=float(pg["lr"]),
                    betas=tuple(pg["betas"]),
                    eps=float(pg["eps"]),
                    weight_decay=float(pg["weight_decay"]),
                    mode=self._mode,
                    use_cautious=self._use_cautious,
                    cautious_2d_only=self._cautious_2d_only,
                    emb_state_fp32=self._emb_state_fp32,
                    use_triton=self._use_triton,
                    **dict(self._extra_aux_kwargs),
                )
            else:
                self.aux_optimizer.add_param_group(pg)
        self._sync_param_groups()

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.external_muon is not None:
            self.external_muon.zero_grad(set_to_none=set_to_none)
        else:
            for g in self._muon_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        if set_to_none:
                            p.grad = None
                        else:
                            p.grad.zero_()
        if self.aux_optimizer is not None:
            self.aux_optimizer.zero_grad(set_to_none=set_to_none)

    def _compute_eff_lr(self, lr: float, rows: int, cols: int) -> float:
        if self.muon_adjust_lr_mode == "match_shape":
            return lr * math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
        if self.muon_adjust_lr_mode == "moonlight":
            return lr * 0.2 * math.sqrt(float(max(rows, cols)))
        return lr

    def _build_muon_meta(self) -> dict[str, Any]:
        return {
            "muon_momentum_mode": self.muon_momentum_mode,
            "muon_weight_mode": self.muon_weight_mode,
            "muon_scale_dtype": self.muon_scale_dtype,
            "muon_block_size": MUON_INT8_BLOCK_SIZE,
        }

    def _validate_muon_meta(self, meta: Any) -> None:
        if not isinstance(meta, dict):
            raise ValueError(f"zipsr_muon_meta must be a dict, got {type(meta).__name__}")
        expected = self._build_muon_meta()
        for k, exp_v in expected.items():
            if k not in meta or meta[k] != exp_v:
                raise ValueError(
                    f"Checkpoint zipsr_muon_meta mismatch on {k!r}: "
                    f"checkpoint={meta.get(k)!r} vs optimizer={exp_v!r}"
                )

    def _step_builtin_muon(self) -> None:
        for g in self._muon_groups:
            lr = float(g["lr"])
            wd = float(g.get("weight_decay", 0.0))
            mom = float(g.get("momentum", 0.95))
            nesterov = bool(g.get("nesterov", True))
            ns_steps = int(g.get("ns_steps", 5))
            names = g.get("param_names")
            for idx, p in enumerate(g["params"]):
                if p.grad is None:
                    continue
                if lr == 0.0 and wd == 0.0:
                    continue
                grad = p.grad.detach()
                p_loc = _unwrap_local(p)
                g_loc = _unwrap_local(grad)
                g_rows, g_cols = int(p.shape[0]), int(p.shape[1])
                st = self.muon_state.get(p)

                if self.muon_momentum_mode == "int8_block128":
                    rows, cols = g_loc.shape
                    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
                    if st is None:
                        s_dtype = torch.uint8 if self.muon_scale_dtype == "e8m0" else torch.float32
                        s_fill = 127 if self.muon_scale_dtype == "e8m0" else 1.0
                        mq_loc = torch.zeros((rows, cols), dtype=torch.int8, device=g_loc.device)
                        ms_loc = torch.full(
                            (rows, n_blk), s_fill, dtype=s_dtype, device=g_loc.device
                        )
                        st = {
                            "step": 0,
                            "m_q": _wrap_row_state_dtensor(mq_loc, p, is_scale=False),
                            "m_scale": _wrap_row_state_dtensor(ms_loc, p, is_scale=True),
                        }
                        self.muon_state[p] = st
                    step_num = int(st["step"]) + 1
                    st["step"] = step_num
                    mq_loc = _unwrap_local(st["m_q"])
                    ms_loc = _unwrap_local(st["m_scale"])
                    upd_bf16 = torch.empty((rows, cols), dtype=torch.bfloat16, device=g_loc.device)
                    launch_muon_int8_prepare(
                        g_loc,
                        mq_loc,
                        ms_loc,
                        upd_bf16,
                        beta=mom,
                        nesterov=nesterov,
                        is_first=(step_num == 1),
                        scale_dtype=self.muon_scale_dtype,
                        use_triton=self._use_triton,
                    )
                    ortho = _all_gather_and_ortho(upd_bf16, p, ns_steps)
                    eff_lr = self._compute_eff_lr(lr, g_rows, g_cols)
                    if self.muon_weight_mode == "bf16_sr":
                        p_name = (
                            str(names[idx])
                            if isinstance(names, list) and idx < len(names)
                            else (get_param_name(p, g) or f"muon_{idx}")
                        )
                        coords = extract_dtensor_shard_coord(p)
                        base_seed = derive_hsdp_sr_seed(self._global_seed, step_num, p_name, coords)
                        launch_muon_bf16_sr_writeback(
                            p_loc,
                            ortho,
                            lr=lr,
                            eff_lr=eff_lr,
                            weight_decay=wd,
                            base_seed=base_seed,
                            step_counter=step_num,
                            philox_rounds=self._philox_rounds,
                            use_triton=self._use_triton,
                        )
                    else:
                        if wd != 0.0:
                            p_loc.mul_(1.0 - lr * wd)
                        if eff_lr != 0.0:
                            p_loc.add_(ortho.to(dtype=p_loc.dtype), alpha=-eff_lr)
                    continue

                if st is None:
                    buf_init = torch.zeros_like(g_loc, dtype=torch.float32)
                    st = {"momentum_buffer": _wrap_row_state_dtensor(buf_init, p, is_scale=False)}
                    self.muon_state[p] = st
                buf = _unwrap_local(st["momentum_buffer"])
                g_f32 = g_loc.to(dtype=torch.float32)
                buf.lerp_(g_f32, 1.0 - mom)
                upd_in = g_f32.lerp(buf, mom) if nesterov else buf
                ortho = _all_gather_and_ortho(upd_in, p, ns_steps)
                eff_lr = self._compute_eff_lr(lr, g_rows, g_cols)
                if self.muon_weight_mode == "bf16_sr":
                    step_num = int(st.get("step", 0)) + 1
                    st["step"] = step_num
                    p_name = (
                        str(names[idx])
                        if isinstance(names, list) and idx < len(names)
                        else (get_param_name(p, g) or f"muon_{idx}")
                    )
                    coords = extract_dtensor_shard_coord(p)
                    base_seed = derive_hsdp_sr_seed(self._global_seed, step_num, p_name, coords)
                    launch_muon_bf16_sr_writeback(
                        p_loc,
                        ortho,
                        lr=lr,
                        eff_lr=eff_lr,
                        weight_decay=wd,
                        base_seed=base_seed,
                        step_counter=step_num,
                        philox_rounds=self._philox_rounds,
                        use_triton=self._use_triton,
                    )
                else:
                    if wd != 0.0:
                        p_loc.mul_(1.0 - lr * wd)
                    if eff_lr != 0.0:
                        p_loc.add_(ortho.to(dtype=p_loc.dtype), alpha=-eff_lr)

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            if self.external_muon is not None:
                self.external_muon.step()
            else:
                self._step_builtin_muon()
        if self.aux_optimizer is not None:
            self.aux_optimizer.step()
        return loss

    def _convert_loaded_muon_entry(
        self,
        p_live: nn.Parameter,
        st_saved: dict[str, Any],
    ) -> dict[str, Any]:
        """Convert legacy `v0.1.3` / mismatched Muon state entries & re-wrap `DTensor`s."""
        from .triton_muon_int8 import decode_e8m0_to_f32, encode_f32_to_e8m0

        def _place(t: torch.Tensor, *, is_scale: bool = False) -> torch.Tensor:
            if hasattr(t, "device_mesh"):
                return t.to(device=p_live.device).clone()
            cloned = t.to(device=p_live.device).clone()
            return _wrap_row_state_dtensor(cloned, p_live, is_scale=is_scale)

        if (
            self.muon_momentum_mode == "int8_block128"
            and "momentum_buffer" in st_saved
            and "m_q" not in st_saved
        ):
            buf_f32 = _unwrap_local(st_saved["momentum_buffer"]).to(
                device=p_live.device, dtype=torch.float32
            )
            if buf_f32.ndim != 2:
                raise ValueError(
                    f"Cannot convert non-2D momentum_buffer shape {tuple(buf_f32.shape)} to int8_block128"
                )
            rows, cols = buf_f32.shape
            n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
            pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
            m_pad = torch.nn.functional.pad(buf_f32, (0, pad)) if pad else buf_f32
            m_blk = m_pad.view(rows, n_blk, MUON_INT8_BLOCK_SIZE)
            amax = m_blk.abs().amax(dim=-1)
            is_zero = amax == 0.0
            if self.muon_scale_dtype == "e8m0":
                s_for_e8 = torch.where(is_zero, torch.ones_like(amax), amax / 127.0)
                e8_u8, s_eff = encode_f32_to_e8m0(s_for_e8)
                s_store = torch.where(is_zero, torch.full_like(e8_u8, 127), e8_u8)
                s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
            else:
                s_eff = torch.where(
                    is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30)
                )
                s_store = s_eff
            scaled = torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)
            q_blk = torch.clamp(torch.round(scaled), -127.0, 127.0).to(dtype=torch.int8)
            mq_loc = q_blk.reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols].contiguous()
            return {
                "step": int(st_saved.get("step", 0)),
                "m_q": _place(mq_loc, is_scale=False),
                "m_scale": _place(s_store.contiguous(), is_scale=True),
            }

        if (
            self.muon_momentum_mode == "fp32"
            and "m_q" in st_saved
            and "momentum_buffer" not in st_saved
        ):
            mq_loc = _unwrap_local(st_saved["m_q"]).to(device=p_live.device, dtype=torch.float32)
            ms_raw = _unwrap_local(st_saved["m_scale"]).to(device=p_live.device)
            s_f32 = (
                decode_e8m0_to_f32(ms_raw)
                if ms_raw.dtype == torch.uint8
                else ms_raw.to(dtype=torch.float32)
            )
            rows, cols = mq_loc.shape
            n_blk = ms_raw.shape[1]
            pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
            mq_pad = torch.nn.functional.pad(mq_loc, (0, pad)) if pad else mq_loc
            buf_f32 = (
                (mq_pad.view(rows, n_blk, MUON_INT8_BLOCK_SIZE) * s_f32.view(rows, n_blk, 1))
                .reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols]
                .contiguous()
            )
            out_entry: dict[str, Any] = {"momentum_buffer": _place(buf_f32, is_scale=False)}
            if "step" in st_saved:
                out_entry["step"] = int(st_saved["step"])
            return out_entry

        if (
            self.muon_momentum_mode == "int8_block128"
            and "m_q" in st_saved
            and "m_scale" in st_saved
        ):
            ms_src = _unwrap_local(st_saved["m_scale"])
            want_u8 = self.muon_scale_dtype == "e8m0"
            if want_u8 and ms_src.dtype != torch.uint8:
                mq_loc = _unwrap_local(st_saved["m_q"]).to(
                    device=p_live.device, dtype=torch.float32
                )
                ms_f32 = ms_src.to(device=p_live.device, dtype=torch.float32)
                rows, cols = mq_loc.shape
                n_blk = ms_f32.shape[1]
                pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
                mq_pad = torch.nn.functional.pad(mq_loc, (0, pad)) if pad else mq_loc
                m_blk = mq_pad.view(rows, n_blk, MUON_INT8_BLOCK_SIZE) * ms_f32.view(rows, n_blk, 1)
                amax = m_blk.abs().amax(dim=-1)
                is_zero = amax == 0.0
                s_for_e8 = torch.where(is_zero, torch.ones_like(amax), amax / 127.0)
                e8_u8, s_eff = encode_f32_to_e8m0(s_for_e8)
                s_store = torch.where(is_zero, torch.full_like(e8_u8, 127), e8_u8)
                s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
                scaled = torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)
                q_blk = torch.clamp(torch.round(scaled), -127.0, 127.0).to(dtype=torch.int8)
                mq_out = q_blk.reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols].contiguous()
                out_conv: dict[str, Any] = {
                    "m_q": _place(mq_out, is_scale=False),
                    "m_scale": _place(s_store.contiguous(), is_scale=True),
                }
                if "step" in st_saved:
                    out_conv["step"] = int(st_saved["step"])
                return out_conv
            if (not want_u8) and ms_src.dtype == torch.uint8:
                s_dec = decode_e8m0_to_f32(ms_src.to(device=p_live.device))
                out_dec: dict[str, Any] = {}
                for k, v in st_saved.items():
                    if k == "m_scale":
                        out_dec[k] = _place(s_dec.contiguous(), is_scale=True)
                    elif isinstance(v, torch.Tensor):
                        out_dec[k] = _place(v, is_scale=False)
                    else:
                        out_dec[k] = copy.deepcopy(v)
                return out_dec

        out: dict[str, Any] = {}
        for k, v in st_saved.items():
            if isinstance(v, torch.Tensor):
                out[k] = _place(v, is_scale=(k == "m_scale"))
            else:
                out[k] = copy.deepcopy(v)
        return out

    def state_dict(self) -> dict[str, Any]:
        """Return unified PyTorch `{"state", "param_groups"}` schema plus shared `"muon"`/`"aux"` views.

        Clones each state tensor ONCE into `"state"` and reuses those exact tensor objects
        inside `"muon"` / `"aux"` to avoid `2.0x` memory and checkpoint storage duplication.
        """
        unified_groups: list[dict[str, Any]] = []
        unified_state: dict[int, dict[str, Any]] = {}
        next_uid = 0
        param_to_uid: dict[int, int] = {}
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        for g in self._muon_groups + aux_pgs:
            g_uids: list[int] = []
            for p in g["params"]:
                pid = id(p)
                if pid not in param_to_uid:
                    param_to_uid[pid] = next_uid
                    next_uid += 1
                g_uids.append(param_to_uid[pid])
            g_copy = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
            g_copy["params"] = g_uids
            unified_groups.append(g_copy)

        if self.external_muon is not None:
            muon_kind = "external"
            muon_sd = self.external_muon.state_dict()
            ext_st = getattr(self.external_muon, "state", {})
            for p, st in ext_st.items() if isinstance(ext_st, dict) else ():
                uid = param_to_uid.get(id(p))
                if uid is not None:
                    unified_state[uid] = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                        for k, v in st.items()
                    }
        else:
            muon_kind = "builtin"
            m_id_map: dict[int, int] = {}
            m_groups: list[dict[str, Any]] = []
            m_next = 0
            for g in self._muon_groups:
                g_ids: list[int] = []
                for p in g["params"]:
                    pid = id(p)
                    if pid not in m_id_map:
                        m_id_map[pid] = m_next
                        m_next += 1
                    g_ids.append(m_id_map[pid])
                g_copy = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
                g_copy["params"] = g_ids
                m_groups.append(g_copy)
            m_state: dict[int, dict[str, Any]] = {}
            for p, st in self.muon_state.items():
                uid = param_to_uid.get(id(p))
                sid = m_id_map.get(id(p))
                cloned = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }
                if uid is not None:
                    unified_state[uid] = cloned
                if sid is not None:
                    m_state[sid] = cloned
            muon_sd = {"state": m_state, "param_groups": m_groups}

        if self.aux_optimizer is not None:
            aux_sd = self.aux_optimizer.state_dict()
            # Reuse the single cloned tensor dicts in unified_state (zero duplicate clones).
            aux_pid_to_param: dict[int, nn.Parameter] = {}
            a_idx = 0
            for g in self.aux_optimizer.param_groups:
                for p in g["params"]:
                    if id(p) not in {id(x) for x in aux_pid_to_param.values()}:
                        aux_pid_to_param[a_idx] = p
                        a_idx += 1
            for a_pid, a_st in aux_sd.get("state", {}).items():
                p_obj = aux_pid_to_param.get(int(a_pid)) if str(a_pid).isdigit() else None
                uid = param_to_uid.get(id(p_obj)) if p_obj is not None else None
                if uid is not None:
                    unified_state[uid] = a_st
        else:
            aux_sd = {"state": {}, "param_groups": []}

        # Include any extra custom keys stored directly in opt.state.
        for p, st in dict.items(self._live_state):
            uid = param_to_uid.get(id(p))
            if uid is not None and uid not in unified_state:
                unified_state[uid] = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }

        return {
            "state": unified_state,
            "param_groups": unified_groups,
            "muon_kind": muon_kind,
            "muon": muon_sd,
            "aux": aux_sd,
            "zipsr_muon_meta": self._build_muon_meta(),
        }

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
    ) -> None:
        if strict_meta and "zipsr_muon_meta" in state_dict:
            self._validate_muon_meta(state_dict["zipsr_muon_meta"])
        if "muon" not in state_dict or "aux" not in state_dict:
            if "state" in state_dict and "param_groups" in state_dict:
                # Support unified PyTorch state_dict loaded directly (e.g. from DCP).
                saved_groups = state_dict["param_groups"]
                if len(saved_groups) != len(self.param_groups):
                    raise ValueError(
                        f"Loaded MuonWithZipSRAux state_dict has {len(saved_groups)} groups, "
                        f"expected {len(self.param_groups)}"
                    )
                id_map: dict[Any, nn.Parameter] = {}
                for g_live, g_saved in zip(self.param_groups, saved_groups, strict=True):
                    if len(g_live["params"]) != len(g_saved["params"]):
                        raise ValueError("param_group size mismatch during load_state_dict.")
                    for p_live, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
                        id_map[pid_saved] = p_live
                    if load_hparams:
                        for k, v in g_saved.items():
                            if k != "params":
                                g_live[k] = copy.deepcopy(v)
                muon_pids = {id(p) for g in self._muon_groups for p in g["params"]}
                new_muon_st: dict[torch.Tensor, dict[str, Any]] = {}
                aux_saved_st: dict[Any, dict[str, Any]] = {}
                for pid_saved, st_saved in state_dict["state"].items():
                    p_live = id_map.get(pid_saved)
                    if p_live is None:
                        continue
                    if id(p_live) in muon_pids:
                        new_muon_st[p_live] = self._convert_loaded_muon_entry(p_live, st_saved)
                    else:
                        aux_saved_st[pid_saved] = st_saved
                if self.external_muon is None:
                    self.muon_state = new_muon_st
                if self.aux_optimizer is not None:
                    n_muon = len(self._muon_groups)
                    aux_sd_in = {
                        "state": aux_saved_st,
                        "param_groups": saved_groups[n_muon:],
                    }
                    self.aux_optimizer.load_state_dict(
                        aux_sd_in, load_hparams=load_hparams, strict_meta=strict_meta
                    )
                self._sync_param_groups()
                return
            raise ValueError(
                "Invalid MuonWithZipSRAux state_dict: expected 'muon'/'aux' or 'state'/'param_groups'."
            )

        expected_kind = "external" if self.external_muon is not None else "builtin"
        got_kind = state_dict.get("muon_kind")
        if got_kind is not None and str(got_kind) != expected_kind:
            raise ValueError(
                f"MuonWithZipSRAux muon_kind mismatch: checkpoint={got_kind!r} vs optimizer={expected_kind!r}"
            )

        if self.external_muon is not None:
            saved_ext_hparams = [
                {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
                for g in getattr(self.external_muon, "param_groups", [])
            ]
            self.external_muon.load_state_dict(state_dict["muon"])
            if not load_hparams:
                for g_live, g_hp in zip(
                    getattr(self.external_muon, "param_groups", []),
                    saved_ext_hparams,
                    strict=True,
                ):
                    for k, v in g_hp.items():
                        g_live[k] = v
        else:
            muon_sd = state_dict["muon"]
            saved_groups = muon_sd["param_groups"]
            if len(saved_groups) != len(self._muon_groups):
                raise ValueError(
                    f"Loaded Muon state_dict has {len(saved_groups)} groups, expected {len(self._muon_groups)}"
                )
            id_to_param: dict[int, nn.Parameter] = {}
            for g_live, g_saved in zip(self._muon_groups, saved_groups, strict=True):
                if len(g_live["params"]) != len(g_saved["params"]):
                    raise ValueError("Muon param_group size mismatch during load_state_dict.")
                for p_live, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
                    id_to_param[int(pid_saved)] = p_live
                if load_hparams:
                    for k, v in g_saved.items():
                        if k != "params":
                            g_live[k] = copy.deepcopy(v)
            new_state: dict[torch.Tensor, dict[str, Any]] = {}
            for pid_saved, st_saved in muon_sd["state"].items():
                p_live = id_to_param.get(int(pid_saved))
                if p_live is None:
                    continue
                new_state[p_live] = self._convert_loaded_muon_entry(p_live, st_saved)
            self.muon_state = new_state

        if self.aux_optimizer is not None:
            self.aux_optimizer.load_state_dict(
                state_dict["aux"],
                load_hparams=load_hparams,
                strict_meta=strict_meta,
            )
        self._sync_param_groups()
