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
"""Turnkey `ZipSRBundle` and `build_zipsr_adamw` factory."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from .._dtensor import unwrap_local
from ..controller import DEFAULT_TRANSIENT_FP32_MIN_GA, ZipsrEmb32StepController
from ..distributed.ddp_controller import DDPTransientFP32GradController
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _name_matches_patterns,
    match_exempt_cautious_param_ids,
    split_zipsr_param_groups,
)

if TYPE_CHECKING:
    from ..optim import ZipSRAdamW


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
    mode: str | None = None,
    use_cautious: bool | None = None,
    cautious_2d_only: bool = True,
    exempt_cautious_patterns: Sequence[str] | None = None,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    cast_2d_to_bf16: bool = True,
    m_nf4_sr: bool = False,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    preset: str | None = None,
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
    monitor: Any | None = None,
) -> ZipSRBundle:
    """Build a configured `ZipSRAdamW` optimizer plus optional step/DDP controllers."""
    if use_ddp_transient_hook and step_in_backward:
        raise ValueError(
            "use_ddp_transient_hook=True cannot be combined with step_in_backward=True."
        )

    from ..kernels.triton_emb_rowv import normalize_emb_state_mode, resolve_preset
    from ..optim import ZipSRAdamW as _ZipSRAdamWCls

    mode_res, use_cautious_res, emb_mode_raw = resolve_preset(
        preset,
        mode=mode,
        use_cautious=use_cautious,
        emb_state_mode=emb_state_mode,
    )
    canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
        emb_mode_raw, emb_state_fp32=emb_state_fp32
    )
    mode = mode_res
    use_cautious = use_cautious_res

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
        emb_state_fp32=eff_emb_fp32,
        emb_state_mode=canon_emb_mode,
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
                p_loc = unwrap_local(p)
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
                    p_loc.is_floating_point() and p_loc.dtype == torch.bfloat16 and p_loc.ndim >= 2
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

    optimizer = _ZipSRAdamWCls(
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
        emb_state_fp32=eff_emb_fp32,
        emb_state_mode=canon_emb_mode,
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
        monitor=monitor,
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
            else (
                grad_accum >= transient_fp32_min_grad_accum
                if use_transient_fp32_grad == "auto"
                else False
            ),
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
            monitor=monitor,
        )
        optimizer._step_controller = step_ctl

    return ZipSRBundle(
        optimizer=optimizer,
        controller=step_ctl,
        ddp_controller=ddp_ctl,
        emb_param_ids=emb_ids,
        norm_param_ids=norm_ids,
    )
