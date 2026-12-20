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
"""Drop-in Muon + `ZipSRAdamW` auxiliary optimizer wrapper (v0.2 preview).

Reuses `zipsr_adamw.grouping` dot-separated segment matching:
  - Hidden 2D weight matrices (excluding embeddings, `lm_head`, routers / `mlp.gate`,
    1D norms/biases/scalars, and 3D+ tensors) route to the primary Muon update
    (user-supplied `muon_optimizer` OR built-in zero-dependency 5-step Newton-Schulz
    orthogonalization reference).
  - Dense SwiGLU `mlp.gate_proj` stays on the primary Muon path while `mlp.gate` / `router`
    route to `ZipSRAdamW`.
  - All auxiliary parameters route to `ZipSRAdamW` (default `emb_state_fp32=False`,
    `cautious_2d_only=True`).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _name_matches_patterns,
    promote_embeddings_and_norms_to_fp32,
    split_zipsr_param_groups,
)
from ..optim import ZipSRAdamW


def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Zero-dependency quintic Newton-Schulz orthogonalization (`G -> ~U V^T`)."""
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = grad.dtype
    x = grad.to(dtype=torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.t()
    x = x / (x.norm() + float(eps))
    for _ in range(max(1, int(steps))):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.t()
    return x.to(dtype=orig_dtype)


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
    exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Partition `model` into `(muon_groups, zipsr_aux_groups, emb_ids, norm_ids)`.

    Uses dot-separated segment matching so `mlp.gate` and `router` go to `ZipSRAdamW`
    while dense SwiGLU `mlp.gate_proj` remains in the primary Muon 2D matrix group.
    """
    eff_aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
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
            and not _name_matches_patterns(name, pats)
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
    Newton-Schulz orthogonalized momentum update. `self.param_groups` references the live
    group dicts of both sub-optimizers directly so PyTorch `LRScheduler` scaling passes through
    with zero copy lag.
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
        promote_embeddings: bool = True,
        promote_norms: bool = True,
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
            exempt_patterns=exempt_patterns,
        )
        self.emb_param_ids = emb_ids
        self.norm_param_ids = norm_ids
        self.adjust_lr = bool(adjust_lr)
        self.muon_state: dict[torch.Tensor, dict[str, Any]] = {}
        self.external_muon: Any | None = None

        if muon_optimizer is not None:
            self.external_muon = muon_optimizer
            self._muon_groups: list[dict[str, Any]] = list(getattr(muon_optimizer, "param_groups", []))
            for g in self._muon_groups:
                g.setdefault("is_muon", True)
        elif muon_optimizer_factory is not None:
            self.external_muon = muon_optimizer_factory(muon_groups)
            self._muon_groups = list(getattr(self.external_muon, "param_groups", []))
            for g in self._muon_groups:
                g.setdefault("is_muon", True)
        else:
            self._muon_groups = muon_groups

        extra_aux = dict(aux_kwargs or {})
        self.aux_optimizer = ZipSRAdamW(
            aux_groups,
            lr=float(aux_lr),
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay if aux_weight_decay is None else aux_weight_decay),
            mode=mode,
            use_cautious=use_cautious,
            cautious_2d_only=cautious_2d_only,
            emb_state_fp32=emb_state_fp32,
            use_triton=use_triton,
            **extra_aux,
        )
        for g in self.aux_optimizer.param_groups:
            g["is_muon"] = False

        # Initialize Optimizer attributes without duplicating params across nested group dicts.
        self.defaults: dict[str, Any] = {
            "lr": float(muon_lr),
            "aux_lr": float(aux_lr),
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
        }
        self.state = self.aux_optimizer.state  # type: ignore[assignment]
        self.param_groups = self._muon_groups + self.aux_optimizer.param_groups
        self._optimizer_step_pre_hooks = {}
        self._optimizer_step_post_hooks = {}
        self._optimizer_state_dict_pre_hooks = {}
        self._optimizer_state_dict_post_hooks = {}
        self._optimizer_load_state_dict_pre_hooks = {}
        self._optimizer_load_state_dict_post_hooks = {}
        self._hook_for_profile = None  # type: ignore[assignment]
        self._patch_step_function()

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
        self.aux_optimizer.zero_grad(set_to_none=set_to_none)

    def _step_builtin_muon(self) -> None:
        for g in self._muon_groups:
            lr = float(g["lr"])
            wd = float(g.get("weight_decay", 0.0))
            mom = float(g.get("momentum", 0.95))
            nesterov = bool(g.get("nesterov", True))
            ns_steps = int(g.get("ns_steps", 5))
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                st = self.muon_state.get(p)
                if st is None:
                    st = {"momentum_buffer": torch.zeros_like(grad, dtype=torch.float32)}
                    self.muon_state[p] = st
                buf = st["momentum_buffer"]
                g_f32 = grad.to(dtype=torch.float32)
                buf.lerp_(g_f32, 1.0 - mom)
                upd_in = g_f32.lerp(buf, mom) if nesterov else buf
                ortho = newton_schulz_5(upd_in, steps=ns_steps)
                eff_lr = lr
                if self.adjust_lr:
                    rows, cols = ortho.shape
                    eff_lr = lr * math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho.to(dtype=p.dtype), alpha=-eff_lr)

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
        self.aux_optimizer.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        if self.external_muon is not None:
            muon_sd: dict[str, Any] = self.external_muon.state_dict()
            muon_kind = "external"
        else:
            id_map: dict[int, int] = {}
            saved_groups: list[dict[str, Any]] = []
            next_id = 0
            for g in self._muon_groups:
                g_ids: list[int] = []
                for p in g["params"]:
                    pid = id(p)
                    if pid not in id_map:
                        id_map[pid] = next_id
                        next_id += 1
                    g_ids.append(id_map[pid])
                g_copy = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
                g_copy["params"] = g_ids
                saved_groups.append(g_copy)
            saved_state: dict[int, dict[str, Any]] = {}
            for p, st in self.muon_state.items():
                sid = id_map.get(id(p))
                if sid is None:
                    continue
                saved_state[sid] = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }
            muon_sd = {"state": saved_state, "param_groups": saved_groups}
            muon_kind = "builtin"
        return {
            "muon_kind": muon_kind,
            "muon": muon_sd,
            "aux": self.aux_optimizer.state_dict(),
        }

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
    ) -> None:
        if "muon" not in state_dict or "aux" not in state_dict:
            raise ValueError("Invalid MuonWithZipSRAux state_dict: expected 'muon' and 'aux' keys.")
        if self.external_muon is not None:
            self.external_muon.load_state_dict(state_dict["muon"])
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
                new_state[p_live] = {
                    k: (
                        v.to(device=p_live.device).clone()
                        if isinstance(v, torch.Tensor)
                        else copy.deepcopy(v)
                    )
                    for k, v in st_saved.items()
                }
            self.muon_state = new_state

        self.aux_optimizer.load_state_dict(
            state_dict["aux"],
            load_hparams=load_hparams,
            strict_meta=strict_meta,
        )
        # Keep `self.param_groups` referencing the live sub-optimizer group dicts.
        self._muon_groups = (
            list(getattr(self.external_muon, "param_groups", self._muon_groups))
            if self.external_muon is not None
            else self._muon_groups
        )
        self.param_groups = self._muon_groups + self.aux_optimizer.param_groups
