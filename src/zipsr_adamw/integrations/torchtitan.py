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
"""TorchTitan `BaseOptimizer` duck-typed adapter for `ZipSRAdamW`.

Aligns with TorchTitan contracts without hard-requiring `torchtitan` at import time:
  - Nested `Config(pattern=...)` dataclass (`kw_only=True, slots=True`) with `.build(...)`.
  - `state_format="auto"` selects `ZipSRState4Bit` subclass automatically when `DTensor`
    parameters are detected (`P1-04`).
  - `match_titan_param_group` splits matched parameters via `split_zipsr_param_groups` so
    embeddings, 1D norms (`weight_decay=0.0`), routers, and untied `lm_head` receive exact
    ZipSR protection tags (`P0-06`).
  - Zero-step `init_optim_state` materializes state directly via `_init_param_state` without
    bumping `step` even when `capturable=True` (`P2-03`).
  - `#6663` resume contract (`load_hparams=False`, `strict_meta=False`).
  - `#6856` accelerator check (`torch.accelerator.current_accelerator()` accepts ROCm as `"cuda"`).
  - Auto-injected HSDP deterministic SR seed (`global_seed` + `extract_dtensor_shard_coord`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_param_groups
from ..optim import ZipSRAdamW
from ..quant import ADAMW4BIT_BLOCK_SIZE


def _check_supported_accelerator() -> None:
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "current_accelerator"):
        acc = torch.accelerator.current_accelerator()
        if acc is not None and acc.type not in ("cuda", "xpu", "cpu"):
            raise RuntimeError(
                f"ZipSRTitanOptimizer currently supports 'cuda' (incl. ROCm), 'xpu', and 'cpu', got {acc.type!r}"
            )


@dataclass(kw_only=True, slots=True)
class ZipSRTitanConfig:
    """Configuration mirroring TorchTitan `BaseOptimizer.Config`."""

    pattern: str = ".*"
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    mode: str = "bf16_sr_noeco"
    use_cautious: bool = True
    cautious_2d_only: bool = True
    exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
    promote_embeddings: bool = True
    promote_norms: bool = True
    m_nf4_sr: bool = False
    emb_state_fp32: bool = False
    eco_ef_gain: float | None = None
    eco_ef_cap: float = 0.15
    use_l1_lut: bool = True
    use_triton: bool = True
    capturable: bool = False
    global_seed: int = 0
    state_format: str = "auto"
    block_size: int = ADAMW4BIT_BLOCK_SIZE
    expert_chunked_3d: bool = False
    lazy_expert_step: bool = True

    def build(
        self,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
        parallelism_context: Any | None = None,
    ) -> ZipSRTitanOptimizer:
        return ZipSRTitanOptimizer(
            self,
            params=params,
            parallelism_context=parallelism_context,
        )


class ZipSRTitanOptimizer(ZipSRAdamW):
    """`ZipSRAdamW` subclass conforming to TorchTitan's `BaseOptimizer` duck-type protocol."""

    Config = ZipSRTitanConfig

    def __init__(
        self,
        config: ZipSRTitanConfig,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
        parallelism_context: Any | None = None,
    ) -> None:
        _check_supported_accelerator()
        self.config = config
        self.parallelism_context = parallelism_context
        rank = 0
        sharded = False
        if parallelism_context is not None:
            rank = int(getattr(parallelism_context, "global_rank", 0) or 0)
            sharded = bool(getattr(parallelism_context, "is_sharded", False))

        super().__init__(
            params,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            mode=config.mode,
            block_size=config.block_size,
            use_cautious=config.use_cautious,
            cautious_2d_only=config.cautious_2d_only,
            m_nf4_sr=config.m_nf4_sr,
            emb_state_fp32=config.emb_state_fp32,
            eco_ef_gain=config.eco_ef_gain,
            eco_ef_cap=config.eco_ef_cap,
            use_triton=config.use_triton,
            use_l1_lut=config.use_l1_lut,
            capturable=config.capturable,
            global_seed=config.global_seed,
            sharded_optimizer=sharded,
            rank=rank,
            state_format=config.state_format,
            expert_chunked_3d=config.expert_chunked_3d,
            lazy_expert_step=config.lazy_expert_step,
        )

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = False,
        strict_meta: bool = False,
        allow_dcp_stripped: bool = True,
        _map_device: torch.device | None = None,
    ) -> None:
        """Default to TorchTitan `#6663` semantics (`load_hparams=False`, `strict_meta=False`)."""
        super().load_state_dict(
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=_map_device,
        )

    def init_optim_state(self) -> None:
        """Zero-step state materialization without bumping `step` (safe under `capturable=True`)."""
        for g in self.param_groups:
            cap = bool(g.get("capturable", self.capturable))
            for p in g["params"]:
                if p not in self.state or len(self.state[p]) == 0:
                    use_fp32 = self._should_use_fp32_state(p, g)
                    self.state[p] = self._init_param_state(
                        p, g, use_fp32_state=use_fp32, capturable=cap
                    )

    def clip_grad_norm_4d(
        self,
        max_norm: float,
        *,
        norm_type: float = 2.0,
        pp_mesh: Any | None = None,
        foreach: bool | None = True,
        error_if_nonfinite: bool = False,
    ) -> torch.Tensor:
        """Clip gradients across `HSDP + TP + EP + PP` meshes without replica double-counting."""
        from ..distributed.mesh4d import clip_grad_norm_4d_mesh

        params = [p for g in self.param_groups for p in g["params"]]
        return clip_grad_norm_4d_mesh(
            params,
            max_norm,
            norm_type=norm_type,
            pp_mesh=pp_mesh,
            foreach=foreach,
            error_if_nonfinite=error_if_nonfinite,
        )


def clip_grad_norm_4d_mesh(*args: Any, **kwargs: Any) -> torch.Tensor:
    """Lazy forwarding helper exposing `distributed.mesh4d.clip_grad_norm_4d_mesh`."""
    from ..distributed.mesh4d import clip_grad_norm_4d_mesh as _impl

    return _impl(*args, **kwargs)


def match_titan_param_group(
    model: torch.nn.Module,
    config: ZipSRTitanConfig,
) -> list[dict[str, Any]]:
    """Split parameters matching `config.pattern` via `split_zipsr_param_groups`.

    Returns a list of tagged parameter groups (`zipsr_emb`, `zipsr_norm`, `fp32_state`,
    `cautious_exempt`, `param_names`, and `weight_decay=0.0` on 1D/norms/biases).
    """
    regex = re.compile(config.pattern)
    matched_ids = {
        id(p) for name, p in model.named_parameters() if p.requires_grad and regex.search(name)
    }
    if not matched_ids:
        raise ValueError(f"ZipSRTitanConfig pattern {config.pattern!r} matched 0 parameters.")

    quant_groups, fp32_groups, _emb_ids, _norm_ids = split_zipsr_param_groups(
        model,
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
        promote_embeddings=config.promote_embeddings,
        promote_norms=config.promote_norms,
        promote_dtypes=False,
        emb_state_fp32=config.emb_state_fp32,
        exempt_cautious_patterns=config.exempt_cautious_patterns,
        block_size=config.block_size,
    )
    out: list[dict[str, Any]] = []
    for grp in quant_groups + fp32_groups:
        kept_params: list[torch.nn.Parameter] = []
        kept_names: list[str] = []
        for p, name in zip(grp["params"], grp["param_names"], strict=True):
            if id(p) in matched_ids:
                kept_params.append(p)
                kept_names.append(name)
        if kept_params:
            g_copy = dict(grp)
            g_copy["params"] = kept_params
            g_copy["param_names"] = kept_names
            out.append(g_copy)
    return out
