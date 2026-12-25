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
"""Zero-fork fused Target-Encoder EMA epilogue registration (`V-JEPA` / `DINO-WM` / `TD-MPC2`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from .._dtensor import unwrap_local
from ..core.plugin import ParamStepStats, StepContext
from .kernels.triton_target_ema_epilogue import (
    SUPPORTED_TARGET_EMA_MODES,
    validate_target_ema_mode,
)

TargetEMAMode = Literal["bf16_sr", "bf16_kahan_sr"]


def _canonical_fqn(name: str) -> str:
    """Strip optional DDP / `torch.compile` wrapper prefixes (`module.`, `_orig_mod.`)."""
    cur = name
    while True:
        if cur.startswith("module."):
            cur = cur[len("module.") :]
        elif cur.startswith("_orig_mod."):
            cur = cur[len("_orig_mod.") :]
        else:
            return cur


def _validate_tau_scalar(val: float) -> float:
    f = float(val)
    if not (math.isfinite(f) and 0.0 <= f <= 1.0):
        raise ValueError(f"Target EMA tau must be finite and in [0.0, 1.0], got {val!r}")
    return f


@dataclass
class TargetEMAEpilogueTarget:
    """Registered Student -> Target-Encoder EMA pair bound into `optimizer._target_ema_targets`."""

    student_param: torch.Tensor
    target_param: torch.Tensor
    tau_buf: torch.Tensor
    target_mode: TargetEMAMode = "bf16_sr"
    tgt_kahan: torch.Tensor | None = None
    name: str = ""
    fresh_step: int = -1

    def ensure_tgt_kahan(self) -> torch.Tensor | None:
        if self.target_mode != "bf16_kahan_sr":
            return None
        t_loc = unwrap_local(self.target_param)
        if (
            self.tgt_kahan is None
            or self.tgt_kahan.shape != t_loc.shape
            or self.tgt_kahan.device != t_loc.device
        ):
            self.tgt_kahan = torch.zeros_like(t_loc, dtype=torch.int8)
        return self.tgt_kahan


class TargetEMAEpilogueHandle:
    """Lifecycle handle returned by `attach_target_encoder_ema_epilogue`."""

    def __init__(
        self,
        optimizer: Any,
        student_encoder: nn.Module,
        target_encoder: nn.Module,
        targets: list[TargetEMAEpilogueTarget],
        tau_bufs: dict[torch.device, torch.Tensor],
        *,
        primary_tau: torch.Tensor,
        unmatched_student_names: tuple[str, ...] = (),
    ) -> None:
        self._optimizer = optimizer
        self._student_encoder = student_encoder
        self._target_encoder = target_encoder
        self.targets: list[TargetEMAEpilogueTarget] = list(targets)
        self._tau_bufs: dict[torch.device, torch.Tensor] = dict(tau_bufs)
        self.tau_tensor: torch.Tensor = primary_tau
        self.unmatched_student_names: tuple[str, ...] = unmatched_student_names
        self._detached: bool = False

    @property
    def paired_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.targets)

    def set_tau(self, val: float) -> None:
        """Update momentum `tau` in-place on 0-D device tensor(s) (CUDAGraph/HIPGraph-safe)."""
        tau_f = _validate_tau_scalar(val)
        with torch.no_grad():
            for buf in self._tau_bufs.values():
                buf.fill_(tau_f)

    def get_tau(self) -> float:
        """Return current scalar `tau` from the primary 0-D tensor."""
        return float(self.tau_tensor.item())

    def sync_frozen_buffers(self) -> int:
        """Copy canonically matched non-parameter buffers from student to target encoder."""
        stu_bufs = {_canonical_fqn(n): b for n, b in self._student_encoder.named_buffers()}
        copied = 0
        with torch.no_grad():
            for name, t_buf in self._target_encoder.named_buffers():
                s_buf = stu_bufs.get(_canonical_fqn(name))
                if s_buf is None:
                    continue
                s_loc = unwrap_local(s_buf)
                t_loc = unwrap_local(t_buf)
                if s_loc.shape != t_loc.shape or s_loc.dtype != t_loc.dtype:
                    continue
                t_loc.copy_(s_loc.detach().to(device=t_loc.device, dtype=t_loc.dtype))
                copied += 1
        return copied

    name: str = "target_ema_epilogue"

    def on_attach(self, optimizer: Any) -> None:
        self._optimizer = optimizer
        reg = _bind_optimizer_target_ema_registry(optimizer)
        for t in self.targets:
            reg[id(t.student_param)] = t
        self._detached = False

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx

    def state_dict(self) -> dict[str, Any]:
        return {
            "tau": self.get_tau(),
            "paired_names": list(self.paired_names),
            "detached": self._detached,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "tau" in state:
            self.set_tau(float(state["tau"]))

    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        self.detach()

    def detach(self) -> None:
        """Idempotently unregister all target-EMA hooks owned by this handle."""
        if self._detached:
            return
        self._detached = True
        reg = getattr(self._optimizer, "_target_ema_targets", None)
        if isinstance(reg, dict):
            for t in self.targets:
                if reg.get(id(t.student_param)) is t:
                    reg.pop(id(t.student_param), None)


def _bind_optimizer_target_ema_registry(optimizer: Any) -> dict[int, TargetEMAEpilogueTarget]:
    reg = getattr(optimizer, "_target_ema_targets", None)
    if reg is None or not isinstance(reg, dict):
        reg = {}
        optimizer._target_ema_targets = reg
    return reg


def attach_target_encoder_ema_epilogue(
    student_encoder: nn.Module,
    target_encoder: nn.Module,
    optimizer: Any,
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: TargetEMAMode = "bf16_sr",
    strict_pairs: bool = False,
) -> TargetEMAEpilogueHandle:
    """Pair `student_encoder` and `target_encoder` params for fused single-pass Target-EMA updates.

    Unmatched parameters (e.g., V-JEPA predictor weights absent from `target_encoder`) remain
    unregistered and execute on the fast multi-tensor `triton_v3` path untouched.
    All validation executes fail-closed before mutating `optimizer._target_ema_targets`.
    """
    from ..core.config import validate_config_matrix

    validate_config_matrix(
        m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), target_ema=True
    )
    validate_target_ema_mode(target_mode)
    if isinstance(tau, torch.Tensor):
        if tau.ndim != 0 or not tau.is_floating_point():
            raise ValueError(
                f"Tensor tau must be a 0-D floating-point tensor, got shape={tuple(tau.shape)}, dtype={tau.dtype}"
            )
        init_tau_val = float(tau.item()) if tau.device.type == "cpu" else None
        if init_tau_val is not None:
            _validate_tau_scalar(init_tau_val)
    else:
        init_tau_val = _validate_tau_scalar(tau)

    opt_param_ids: set[int] = set()
    for group in getattr(optimizer, "param_groups", ()):
        for p in group.get("params", ()):
            opt_param_ids.add(id(p))

    stu_map = {_canonical_fqn(n): p for n, p in student_encoder.named_parameters()}
    tgt_map = {_canonical_fqn(n): p for n, p in target_encoder.named_parameters()}

    unmatched_stu = tuple(sorted(set(stu_map.keys()) - set(tgt_map.keys())))
    unmatched_tgt = tuple(sorted(set(tgt_map.keys()) - set(stu_map.keys())))
    if strict_pairs and (unmatched_stu or unmatched_tgt):
        raise ValueError(
            "strict_pairs=True detected mismatched student/target parameter names: "
            f"student_only={list(unmatched_stu)}, target_only={list(unmatched_tgt)}"
        )

    validated: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    for name in sorted(set(stu_map.keys()) & set(tgt_map.keys())):
        p_stu = stu_map[name]
        p_tgt = tgt_map[name]
        if id(p_stu) not in opt_param_ids:
            if strict_pairs:
                raise ValueError(
                    f"strict_pairs=True: student parameter {name!r} is not managed by optimizer."
                )
            continue
        if p_tgt.requires_grad:
            raise ValueError(
                f"Target encoder parameter {name!r} must have requires_grad=False "
                "(freeze target_encoder before calling attach_target_encoder_ema_epilogue)."
            )
        s_loc = unwrap_local(p_stu)
        t_loc = unwrap_local(p_tgt)
        if s_loc.shape != t_loc.shape:
            raise ValueError(
                f"Shape mismatch for {name!r}: student={tuple(s_loc.shape)}, target={tuple(t_loc.shape)}"
            )
        if s_loc.device != t_loc.device:
            raise ValueError(
                f"Device mismatch for {name!r}: student={s_loc.device}, target={t_loc.device}"
            )
        if s_loc.dtype != t_loc.dtype:
            raise ValueError(
                f"Dtype mismatch for {name!r}: student={s_loc.dtype}, target={t_loc.dtype}"
            )
        if s_loc.numel() > 0 and s_loc.data_ptr() == t_loc.data_ptr():
            raise ValueError(
                f"Student and Target parameter {name!r} share the same storage (data_ptr aliasing)."
            )
        validated.append((name, p_stu, p_tgt))

    tau_bufs: dict[torch.device, torch.Tensor] = {}
    primary_tau: torch.Tensor | None = None
    if isinstance(tau, torch.Tensor):
        tau_dev = tau.device
        tau_bufs[tau_dev] = tau if tau.dtype == torch.float32 else tau.to(dtype=torch.float32)
        primary_tau = tau_bufs[tau_dev]
        init_ref = primary_tau
    else:
        init_ref = None

    def _get_tau_buf(dev: torch.device) -> torch.Tensor:
        nonlocal primary_tau
        buf = tau_bufs.get(dev)
        if buf is None:
            if init_ref is not None:
                buf = init_ref.detach().to(device=dev, dtype=torch.float32).clone().reshape(())
            else:
                assert init_tau_val is not None
                buf = torch.tensor(init_tau_val, dtype=torch.float32, device=dev)
            tau_bufs[dev] = buf
        if primary_tau is None:
            primary_tau = buf
        return buf

    reg = _bind_optimizer_target_ema_registry(optimizer)
    targets: list[TargetEMAEpilogueTarget] = []
    for name, p_stu, p_tgt in validated:
        t_loc = unwrap_local(p_tgt)
        tau_buf = _get_tau_buf(t_loc.device)
        tk_buf = (
            torch.zeros_like(t_loc, dtype=torch.int8)
            if (target_mode == "bf16_kahan_sr" and t_loc.dtype == torch.bfloat16)
            else None
        )
        tgt = TargetEMAEpilogueTarget(
            student_param=p_stu,
            target_param=p_tgt,
            tau_buf=tau_buf,
            target_mode=target_mode,
            tgt_kahan=tk_buf,
            name=name,
        )
        reg[id(p_stu)] = tgt
        targets.append(tgt)

    if primary_tau is None:
        primary_tau = (
            tau
            if isinstance(tau, torch.Tensor)
            else torch.tensor(float(init_tau_val or 0.996), dtype=torch.float32)
        )
        tau_bufs[primary_tau.device] = primary_tau

    return TargetEMAEpilogueHandle(
        optimizer,
        student_encoder,
        target_encoder,
        targets,
        tau_bufs,
        primary_tau=primary_tau,
        unmatched_student_names=unmatched_stu,
    )


__all__ = [
    "SUPPORTED_TARGET_EMA_MODES",
    "TargetEMAEpilogueHandle",
    "TargetEMAEpilogueTarget",
    "TargetEMAMode",
    "attach_target_encoder_ema_epilogue",
]
