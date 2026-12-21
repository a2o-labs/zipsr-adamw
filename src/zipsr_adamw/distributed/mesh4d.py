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
"""4D mesh (`HSDP + TP + EP + PP`) deduplicated gradient clipping and MP policy helpers (`M3.3`).

Zero-`torchtitan`-dependency implementation aligned with `pytorch/torchtitan`
`FSDPStorageSharding.clip_grad_norm_` and `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from .._dtensor import is_dtensor, unwrap_local
from ..grouping import (
    _DIRECT_EMBED_PARAM_TOKENS,
    _SSM_FP32_TOKENS,
    _is_conv_param_name,
    _is_norm_param_name,
    _name_matches_patterns,
)

_ROUTER_TOKENS: tuple[str, ...] = ("router", "mlp.gate", "shared_expert_gate")


def deduplicated_mesh_axes(placements: Iterable[Any]) -> list[int]:
    """Return mesh axis indices carrying `Shard(...)` placements (never `Replicate()`).

    Reducing a local shard norm strictly over these axes prevents double-counting
    `dp_replicate` and TP-replicated norms/routers in 4D meshes.
    """
    axes: list[int] = []
    for axis, pl in enumerate(placements):
        if type(pl).__name__ == "Shard":
            axes.append(axis)
    return axes


def _get_group_safe(mesh: Any, axis: int | None = None) -> Any:
    if mesh is None:
        return None
    if hasattr(mesh, "get_group"):
        try:
            return mesh.get_group(axis) if axis is not None else mesh.get_group()
        except Exception:
            return None
    return mesh if axis is None else None


def _reduce_scalar_over_group(
    val: torch.Tensor,
    group: Any,
    norm_type: float,
) -> torch.Tensor:
    if group is None or not (dist.is_available() and dist.is_initialized()):
        return val
    try:
        ws = dist.get_world_size(group)
    except Exception:
        return val
    if ws <= 1:
        return val
    out = val.clone()
    op = dist.ReduceOp.MAX if math.isinf(norm_type) else dist.ReduceOp.SUM
    dist.all_reduce(out, op=op, group=group)
    return out


def _compute_bucket_dedup_norm(
    bucket_grads: list[torch.Tensor],
    mesh: Any,
    placements: tuple[Any, ...],
    *,
    norm_type: float,
    foreach: bool,
    error_if_nonfinite: bool,
) -> torch.Tensor:
    """Compute a single `(mesh, placements)` bucket's deduplicated global norm."""
    del error_if_nonfinite  # RT030-06: defer non-finite raise until after global all_reduce.
    has_partial = any("Partial" in type(pl).__name__ for pl in placements)
    if has_partial:
        n_m = torch.nn.utils.get_total_norm(
            bucket_grads,
            norm_type=norm_type,
            error_if_nonfinite=False,
            foreach=foreach,
        )
        if is_dtensor(n_m):
            n_m = n_m.full_tensor()  # type: ignore[attr-defined]
        return n_m.detach().to(dtype=torch.float64)

    local_grads = [unwrap_local(g) for g in bucket_grads]
    n_loc = torch.nn.utils.get_total_norm(
        local_grads,
        norm_type=norm_type,
        error_if_nonfinite=False,
        foreach=foreach,
    ).detach()
    shard_axes = deduplicated_mesh_axes(placements)
    if not shard_axes or mesh is None:
        return n_loc.to(dtype=torch.float64)

    if math.isinf(norm_type):
        acc = n_loc.to(dtype=torch.float64)
        for ax in shard_axes:
            acc = _reduce_scalar_over_group(acc, _get_group_safe(mesh, ax), norm_type)
        return acc
    if norm_type == 0.0:
        acc = n_loc.to(dtype=torch.float64)
        for ax in shard_axes:
            acc = _reduce_scalar_over_group(acc, _get_group_safe(mesh, ax), norm_type)
        return acc

    acc = n_loc.to(dtype=torch.float64).pow(norm_type)
    for ax in shard_axes:
        acc = _reduce_scalar_over_group(acc, _get_group_safe(mesh, ax), norm_type)
    return acc.pow(1.0 / norm_type)


def _combine_norms(norms: list[torch.Tensor], norm_type: float) -> torch.Tensor:
    if not norms:
        return torch.tensor(0.0, dtype=torch.float64)
    target_dev = norms[0].device
    stacked = torch.stack([n.to(device=target_dev, dtype=torch.float64) for n in norms])
    if math.isinf(norm_type):
        return stacked.max()
    if norm_type == 0.0:
        return stacked.sum()
    return torch.linalg.vector_norm(stacked, ord=norm_type)


def clip_grad_norm_4d_mesh(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    *,
    norm_type: float = 2.0,
    pp_mesh: Any | None = None,
    foreach: bool | None = True,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Clip gradients across `HSDP + TP + EP + PP` meshes without double-counting replicas.

    Mirrors `torchtitan/distributed/storage_sharding/fsdp.py` (`FSDPStorageSharding.clip_grad_norm_`)
    with zero `torchtitan` dependency:
      - Groups parameters with `p.grad is not None` by `(device_mesh, placements)`.
      - Reduces local norms strictly over `Shard` axes (never over `Replicate()` axes such as
        `dp_replicate` or TP-replicated norms/routers).
      - Combines across homogeneous buckets and optional `pp_mesh`.
      - Preserves `NaN`/`Inf` propagation when `error_if_nonfinite=False` (raises `RuntimeError`
        when `error_if_nonfinite=True`).
    """
    params = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    grads = [p.grad for p in params if p.grad is not None]
    eff_norm_type = float(norm_type)
    eff_foreach = bool(foreach) if foreach is not None else True

    if not grads:
        total_f64 = torch.tensor(0.0, dtype=torch.float64)
        if pp_mesh is not None:
            pp_grp = _get_group_safe(pp_mesh, None)
            if math.isinf(eff_norm_type) or eff_norm_type == 0.0:
                total_f64 = _reduce_scalar_over_group(total_f64, pp_grp, eff_norm_type)
            else:
                total_f64 = _reduce_scalar_over_group(total_f64, pp_grp, eff_norm_type).pow(
                    1.0 / eff_norm_type
                )
        return total_f64.to(dtype=torch.float32)

    # Key buckets by (mesh identity, placement signature) so Shard vs Replicate never mix.
    buckets: dict[tuple[int, tuple[str, ...]], tuple[Any, tuple[Any, ...], list[torch.Tensor]]] = {}
    for g in grads:
        if is_dtensor(g):
            mesh = getattr(g, "device_mesh", None)
            pls = tuple(getattr(g, "placements", ()))
            bkey = (id(mesh) if mesh is not None else 0, tuple(repr(pl) for pl in pls))
            if bkey not in buckets:
                buckets[bkey] = (mesh, pls, [])
            buckets[bkey][2].append(g)
        else:
            bkey = (0, ())
            if bkey not in buckets:
                buckets[bkey] = (None, (), [])
            buckets[bkey][2].append(g)

    mesh_norms = [
        _compute_bucket_dedup_norm(
            b_grads,
            mesh,
            pls,
            norm_type=eff_norm_type,
            foreach=eff_foreach,
            error_if_nonfinite=error_if_nonfinite,
        )
        for mesh, pls, b_grads in buckets.values()
    ]
    total_f64 = _combine_norms(mesh_norms, eff_norm_type)

    if pp_mesh is not None:
        pp_grp = _get_group_safe(pp_mesh, None)
        if math.isinf(eff_norm_type) or eff_norm_type == 0.0:
            total_f64 = _reduce_scalar_over_group(total_f64, pp_grp, eff_norm_type)
        else:
            total_f64 = _reduce_scalar_over_group(
                total_f64.pow(eff_norm_type), pp_grp, eff_norm_type
            ).pow(1.0 / eff_norm_type)

    total_norm = total_f64.to(dtype=torch.float32)
    if error_if_nonfinite and not bool(torch.isfinite(total_norm).item()):
        raise RuntimeError(
            f"The total norm of order {eff_norm_type} for gradients from `parameters` "
            "is non-finite, so it cannot be clipped."
        )

    clip_coef = float(max_norm) / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

    # Apply uniform scaling in-place on local shards (preserves NaN/Inf propagation).
    by_dev_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for g in grads:
        g_loc = unwrap_local(g)
        by_dev_dtype.setdefault((g_loc.device, g_loc.dtype), []).append(g_loc)

    for (dev, dt), g_list in by_dev_dtype.items():
        scale_t = clip_coef_clamped.to(device=dev, dtype=dt)
        if eff_foreach and len(g_list) > 1 and hasattr(torch, "_foreach_mul_"):
            try:
                torch._foreach_mul_(g_list, scale_t)
                continue
            except RuntimeError:
                pass
        for g_loc in g_list:
            g_loc.mul_(scale_t)

    return total_norm


def _should_preserve_fp32_param(
    name: str,
    param: torch.Tensor | None,
    explicit_names: frozenset[str],
) -> bool:
    if name in explicit_names:
        return True
    if _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):
        return True
    if _name_matches_patterns(name, _ROUTER_TOKENS):
        return True
    if _name_matches_patterns(name, _SSM_FP32_TOKENS):
        return True
    if param is not None and _is_conv_param_name(name, param):
        return True
    if param is None and _name_matches_patterns(
        name, ("conv", "conv1d", "short_conv", "dconv", "causal_conv")
    ):
        return True
    if _is_norm_param_name(name) and (param is None or unwrap_local(param).ndim <= 1):
        return True
    return False


def build_zipsr_mp_policy_kwargs(
    preserve_dtype_params: nn.Module | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build ZipSR `MixedPrecisionPolicy` kwargs (`bf16` compute/params, `fp32` reduce-scatter).

    Protects `Emb32`, `LN32`, `router`, `conv1d`, and SSM `A_log`/`dt_bias` in FP32 while never
    promoting 2D/3D/4D BF16 trunk or MoE shards (`w13.weight`, `w2.weight`, etc.) to FP32.
    For `grad_accum >= 2`, pair with `ZipsrEmb32StepController(..., use_transient_fp32_grad=True)`
    to maintain persistent VRAM at `3.0625 B/p` with full FP32 reduction & accumulation precision.
    """
    explicit_names: set[str] = set()
    if isinstance(preserve_dtype_params, nn.Module):
        for name, p in preserve_dtype_params.named_parameters(remove_duplicate=False):
            if _should_preserve_fp32_param(name, p, frozenset()):
                explicit_names.add(name)
    elif preserve_dtype_params is not None:
        explicit_names.update(str(n) for n in preserve_dtype_params)

    frozen_names = frozenset(explicit_names)

    def _override_fn(name: str, param: torch.Tensor | None = None) -> torch.dtype | None:
        if _should_preserve_fp32_param(str(name), param, frozen_names):
            return torch.float32
        return None

    return {
        "param_dtype": torch.bfloat16,
        "reduce_dtype": torch.float32,
        "output_dtype": None,
        "cast_forward_inputs": True,
        "preserve_dtype_params": frozen_names,
        "param_dtype_override_fn": _override_fn,
    }


def make_zipsr_fsdp2_mp_policy(
    preserve_dtype_params: nn.Module | Iterable[str] | None = None,
) -> tuple[Any, Callable[..., torch.dtype | None]]:
    """Construct a PyTorch FSDP2 `MixedPrecisionPolicy` lazily with ZipSR's override callback."""
    from torch.distributed.fsdp import MixedPrecisionPolicy  # lazy import

    kw = build_zipsr_mp_policy_kwargs(preserve_dtype_params)
    override_fn = kw["param_dtype_override_fn"]
    sig_params = set(inspect.signature(MixedPrecisionPolicy).parameters.keys())
    policy_kw = {k: v for k, v in kw.items() if k in sig_params}
    return MixedPrecisionPolicy(**policy_kw), override_fn


__all__ = [
    "build_zipsr_mp_policy_kwargs",
    "clip_grad_norm_4d_mesh",
    "deduplicated_mesh_axes",
    "make_zipsr_fsdp2_mp_policy",
]
