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
"""Zero-fork sparse delta ring protocol and vLLM/SGLang bridges (`formal/AsyncDeltaSync.tla`).

Zero hard dependencies on `vllm`, `sglang`, or `zstandard`. Enforces:
  - Contiguous version application (`d.from_ver == worker_ver`).
  - Automatic `AnchorFullSync` fallback on ring eviction or emitter `overflow_flag != 0`.
  - Fail-closed layout guard forcing `AnchorFullSync` on repacked/unverified MoE backends
    (`FLASHINFER_CUTEDSL`, `FLASHINFER_TRTLLM`, `FLASHINFER_CUTLASS`, etc.; cf. `NVIDIA-NeMo/RL#5846`).
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
)

CHECKPOINT_LAYOUT: str = "checkpoint_layout"
REPACKED_MOE_LAYOUT: str = "repacked_moe"
SGLANG_SPARSE_IDX_SUFFIX: str = "__zipsr_idx"
SGLANG_SPARSE_VAL_XOR_SUFFIX: str = "__zipsr_val_xor"
SGLANG_SPARSE_VAL_OW_SUFFIX: str = "__zipsr_val_ow"
_ALLOWED_MOE_BACKENDS: frozenset[str] = frozenset(
    {"TRITON", "BATCHED_TRITON", "CHECKPOINT_LAYOUT", "UNFUSED"}
)
_BLOCKED_BACKEND_SUBSTRS: tuple[str, ...] = (
    "CUTEDSL",
    "TRTLLM",
    "CUTLASS",
    "MARLIN",
    "DEEPGEMM",
    "DEEP_GEMM",
    "FLASHINFER",
    "REPACK",
    "AITER",
    "EPLB",
    "ONLINE_QUANT",
    "HUMMING",
    "FLYDSL",
    "MOONEP",
    "VLLM_CUTLASS",
    "ROCM_AITER",
)
_BLOCKED_BACKEND_EXACT_TOKENS: frozenset[str] = frozenset({"CPU", "XPU", "OOT", "HPC", "MONE"})
REPACKED_MOE_BACKENDS: frozenset[str] = frozenset(
    {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_MOE_EP_CUTEDSL",
        "FLASHINFER_TRTLLM",
        "FLASHINFER_CUTLASS",
        "CUTLASS_REPACKED",
        "VLLM_CUTLASS",
        "MARLIN",
        "MARLIN_FP8",
        "DEEPGEMM",
        "DEEPGEMM_FP8",
        "DEEP_GEMM",
        "HOPPER_CUTEDSL",
        "HUMMING",
        "FLYDSL",
        "MOONEP",
        "HPC",
        "MONE",
        "ROCM_AITER",
        "AITER_FLYDSL_MXFP4_BF16",
        "CPU",
        "XPU",
        "OOT",
    }
)
_UNSAFE_REPACKED_MOE_BACKENDS: frozenset[str] = frozenset(
    {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_CUTLASS",
        "FLASHINFER_TRTLLM",
        "AITER",
    }
)


def _norm_moe_backend(val: Any) -> str:
    """Normalize MoE backend names (strip, upper, collapse spaces/hyphens to underscores)."""
    if val is None:
        return ""
    s = str(val).strip().upper()
    if not s:
        return ""
    return re.sub(r"[\s-]+", "_", s)


def _is_blocked_moe_backend(norm: str) -> bool:
    """Return True if a normalized MoE backend is repacked or unsafe for sparse delta sync."""
    if not norm:
        return False
    return (
        norm in _UNSAFE_REPACKED_MOE_BACKENDS
        or norm in REPACKED_MOE_BACKENDS
        or any(tok in norm for tok in _BLOCKED_BACKEND_SUBSTRS)
        or bool(set(norm.split("_")) & _BLOCKED_BACKEND_EXACT_TOKENS)
    )


_VALID_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})


def _fnv1a64_hex(items: Iterable[str]) -> str:
    """Pure-Python deterministic FNV-1a-64 hex digest over sorted unique layer names."""
    h = 0xCBF29CE484222325
    payload = "\n".join(sorted({str(x) for x in items})).encode("utf-8")
    for b in payload:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def compute_layout_signature(
    layer_names: Iterable[str],
    *,
    moe_backend: str | None = None,
    w13_layout_tag: str = "canonical_gate_up",
    process_weights_applied: bool = False,
) -> dict[str, Any]:
    """Compute a JSON-safe MoE weight-layout signature for sparse delta headers (F1)."""
    norm_be = _norm_moe_backend(moe_backend) or None
    norm_tag = str(w13_layout_tag).strip() or "canonical_gate_up"
    return {
        "layer_set_hash": _fnv1a64_hex(layer_names),
        "moe_backend": norm_be,
        "w13_layout_tag": norm_tag,
        "process_weights_applied": bool(process_weights_applied),
    }


def validate_sparse_delta_layout(
    header_sig: Mapping[str, Any] | None,
    *,
    target_moe_backend: str | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
    expected_layer_set_hash: str | None = None,
    target_layer_names: Iterable[str] | None = None,
) -> bool:
    """Fail-closed MoE expert layout guard against silent `w13` corruption (NeMo-RL #5846/#5885).

    Rejects unsafe repacked backends (`_UNSAFE_REPACKED_MOE_BACKENDS`) unless
    `allow_repack_reload=True`, and rejects `layer_set_hash` / `w13_layout_tag` mismatches.
    Legacy payloads with `header_sig=None` remain accepted when the target backend is safe.
    """
    tgt_be = _norm_moe_backend(target_moe_backend)
    if _is_blocked_moe_backend(tgt_be) and not allow_repack_reload:
        raise ValueError(
            f"Unsafe repacked MoE backend {tgt_be!r} for sparse delta sync "
            "(NeMo-RL #5846/#5885: ~4.6% silent w13 expert layout corruption risk). "
            "Use 'TRITON'/'BATCHED_TRITON' or enable canonical reload (allow_repack_reload=True)."
        )
    if header_sig is None:
        return True
    if not isinstance(header_sig, Mapping):
        raise ValueError(
            f"Invalid sparse delta layout header_sig type: {type(header_sig).__name__}; expected Mapping or None."
        )
    hdr_be_raw = header_sig.get("moe_backend")
    hdr_be = _norm_moe_backend(hdr_be_raw)
    if _is_blocked_moe_backend(hdr_be) and not allow_repack_reload:
        raise ValueError(
            f"Sparse delta header references unsafe repacked MoE backend {hdr_be!r} "
            "(NeMo-RL #5846/#5885: ~4.6% silent w13 expert layout corruption risk). "
            "Use 'TRITON'/'BATCHED_TRITON' or enable canonical reload (allow_repack_reload=True)."
        )
    exp_hash = expected_layer_set_hash
    if exp_hash is None and target_layer_names is not None:
        exp_hash = _fnv1a64_hex(target_layer_names)
    if exp_hash is not None:
        hdr_hash = header_sig.get("layer_set_hash")
        if hdr_hash != exp_hash:
            raise ValueError(
                f"Sparse delta layer_set_hash mismatch: header={hdr_hash!r} vs target={exp_hash!r} "
                "(NeMo-RL #5846/#5885: refusing misaligned update)."
            )
    tgt_tag = str(target_w13_layout_tag).strip() or "canonical_gate_up"
    hdr_tag = header_sig.get("w13_layout_tag")
    if hdr_tag is not None and str(hdr_tag) != tgt_tag:
        raise ValueError(
            f"Sparse delta w13_layout_tag mismatch: header={hdr_tag!r} vs target={tgt_tag!r} "
            "(NeMo-RL #5846/#5885: use 'TRITON'/'BATCHED_TRITON' or canonical reload)."
        )
    return True


class AnchorFullSyncRequired(RuntimeError):
    """Raised when sparse delta sync must fall back to a full checkpoint anchor."""

    def __init__(self, reason: str, *, worker_ver: int = 0, target_ver: int = 0) -> None:
        super().__init__(
            f"AnchorFullSync required ({reason}; worker_ver={worker_ver}, target_ver={target_ver})"
        )
        self.reason = reason
        self.worker_ver = int(worker_ver)
        self.target_ver = int(target_ver)


@dataclass(frozen=True)
class SparseTensorDelta:
    """Sparse BF16 parameter patch emitted by `EPILOGUE_DIRTY_XOR_DELTA = 4`."""

    name: str
    indices_i32: torch.Tensor
    values_u16: torch.Tensor
    delta_mode: int = DELTA_MODE_OVERWRITE_U16


@dataclass(frozen=True)
class DeltaRecord:
    """Versioned trainer step delta `[from_ver -> to_ver]` in `VersionedDeltaRing`."""

    from_ver: int
    to_ver: int
    patches: tuple[SparseTensorDelta, ...]
    overflow: bool = False
    layout_signature: dict[str, Any] | None = None
    dirty_names: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dirty_names", frozenset(p.name for p in self.patches))


@dataclass(frozen=True)
class ZipSRSparseWeightPatch:
    """Duck-typed mirror of vLLM `SparseWeightPatch(name, indices, values, full_shape)`."""

    name: str
    indices: torch.Tensor
    values: torch.Tensor
    full_shape: tuple[int, ...]


def check_sparse_plannable(
    moe_backend: str | None = None,
    *,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
) -> tuple[bool, str]:
    """Fail-closed vLLM/SGLang `SparsePlan` layout guard matching `formal/AsyncDeltaSync.tla`."""
    if layout != CHECKPOINT_LAYOUT:
        return False, f"unsupported_layout:{layout}"
    norm = _norm_moe_backend(moe_backend)
    if _is_blocked_moe_backend(norm):
        return False, f"repacked_moe_backend:{norm}"
    if is_moe and not use_load_plan:
        return False, "use_load_plan_required_for_moe"
    if is_moe and norm not in _ALLOWED_MOE_BACKENDS:
        return False, f"unverified_moe_backend:{norm or 'NONE'}"
    if model is not None:
        if bool(getattr(model, "enable_eplb", False)):
            return False, "model_enable_eplb"
        if bool(getattr(model, "quantizes_on_load", False)):
            return False, "model_quantizes_on_load"
        if bool(getattr(model, "allow_rocm_bf16x3_router_gemm", False)):
            return False, "model_allow_rocm_bf16x3_router_gemm"
        try:
            from vllm.model_executor.model_loader.reload.plan import (
                check_sparse_plannable as _vllm_check_sparse_plannable,
            )
        except ImportError:
            _vllm_check_sparse_plannable = None
        if callable(_vllm_check_sparse_plannable):
            try:
                res = _vllm_check_sparse_plannable(model)
            except Exception as exc:
                return False, f"vllm_check_sparse_plannable_error:{type(exc).__name__}"
            if isinstance(res, tuple) and len(res) == 2:
                if not bool(res[0]):
                    return False, f"vllm_check_sparse_plannable:{res[1]}"
            elif res is not None and not bool(res):
                return False, "vllm_check_sparse_plannable:false"
    return True, "ok"


def _validate_target_bf16_contig(target: torch.Tensor, name: str) -> None:
    if target.dtype != torch.bfloat16:
        raise TypeError(f"Expected bfloat16 target {name!r}, got {target.dtype}.")
    if not target.is_contiguous():
        raise ValueError(f"Target tensor {name!r} must be contiguous for flat sparse indexing.")


def _validate_sparse_pair(
    idx: torch.Tensor,
    vals: torch.Tensor,
    *,
    name: str,
    expected_val_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if idx.dtype != torch.int32:
        raise TypeError(f"Patch {name!r} indices must be int32, got {idx.dtype}.")
    if vals.dtype != expected_val_dtype:
        raise TypeError(f"Patch {name!r} values must be {expected_val_dtype}, got {vals.dtype}.")
    if idx.ndim != 1 or vals.ndim != 1:
        raise ValueError(
            f"Patch {name!r} indices/values must be 1D, got {tuple(idx.shape)} / {tuple(vals.shape)}."
        )
    if idx.numel() != vals.numel():
        raise ValueError(f"Patch {name!r} length mismatch: idx={idx.numel()} vs val={vals.numel()}")
    return idx, vals


class VersionedDeltaRing:
    """Bounded FIFO delta ring enforcing `AsyncDeltaSync.tla` contiguity and anchor fallback."""

    def __init__(self, capacity: int) -> None:
        cap = int(capacity)
        if cap <= 0:
            raise ValueError(f"ring capacity must be >= 1, got {capacity}")
        self.capacity = cap
        self.train_ver: int = 0
        self._ring: deque[DeltaRecord] = deque()

    def push(
        self,
        patches: Iterable[SparseTensorDelta],
        *,
        overflow: bool = False,
        from_ver: int | None = None,
        to_ver: int | None = None,
        clone: bool = True,
        layout_signature: Mapping[str, Any] | None = None,
    ) -> DeltaRecord:
        """Append `[train_ver -> train_ver + 1]` and evict records outside `capacity`."""
        fv = self.train_ver if from_ver is None else int(from_ver)
        tv = (fv + 1) if to_ver is None else int(to_ver)
        if fv != self.train_ver or tv != fv + 1:
            raise ValueError(
                f"Non-contiguous trainer delta push [{fv} -> {tv}] at train_ver={self.train_ver}."
            )
        stored: list[SparseTensorDelta] = []
        for p in patches:
            if p.delta_mode not in _VALID_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={p.delta_mode} for {p.name!r}")
            _validate_sparse_pair(
                p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16
            )
            idx_s = p.indices_i32.detach().clone() if clone else p.indices_i32.detach()
            val_s = p.values_u16.detach().clone() if clone else p.values_u16.detach()
            stored.append(SparseTensorDelta(p.name, idx_s, val_s, int(p.delta_mode)))
        sig_copy = dict(layout_signature) if layout_signature is not None else None
        rec = DeltaRecord(
            from_ver=fv,
            to_ver=tv,
            patches=tuple(stored),
            overflow=bool(overflow),
            layout_signature=sig_copy,
        )
        self.train_ver = tv
        self._ring.append(rec)
        # Retain records with d.from_ver + capacity >= train_ver (AsyncDeltaSync.tla L67).
        while self._ring and (self._ring[0].from_ver + self.capacity) < self.train_ver:
            self._ring.popleft()
        return rec

    def retained_records(self) -> tuple[DeltaRecord, ...]:
        return tuple(self._ring)

    def plan_sync(
        self,
        worker_ver: int,
        *,
        layout: str = CHECKPOINT_LAYOUT,
        moe_backend: str | None = None,
        is_moe: bool = False,
        use_load_plan: bool = True,
        model: Any | None = None,
    ) -> tuple[str, tuple[DeltaRecord, ...]]:
        """Return `("noop" | "sparse_deltas" | "anchor_full_sync", records)`."""
        wv = int(worker_ver)
        if wv > self.train_ver:
            return "anchor_full_sync", ()
        if wv == self.train_ver:
            return "noop", ()
        ok, _reason = check_sparse_plannable(
            moe_backend,
            is_moe=is_moe,
            layout=layout,
            use_load_plan=use_load_plan,
            model=model,
        )
        if not ok:
            return "anchor_full_sync", ()
        if not self._ring or self._ring[0].from_ver > wv:
            return "anchor_full_sync", ()
        seq: list[DeltaRecord] = []
        cursor = wv
        for rec in self._ring:
            if rec.from_ver < cursor:
                continue
            if rec.from_ver != cursor or rec.overflow:
                return "anchor_full_sync", ()
            seq.append(rec)
            cursor = rec.to_ver
        if cursor != self.train_ver:
            return "anchor_full_sync", ()
        return "sparse_deltas", tuple(seq)


def _coalesce_name_patches(
    name: str,
    group: list[SparseTensorDelta],
    *,
    base_weights: Mapping[str, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    modes = {int(p.delta_mode) for p in group}
    has_base = base_weights is not None and name in base_weights
    if len(modes) > 1 and not has_base:
        raise ValueError(f"Mixed delta_mode patches for {name!r} require base_weights.")
    if has_base:
        assert base_weights is not None
        bw = base_weights[name]
        _validate_target_bf16_contig(bw, name)
        bw_i16 = bw.view(-1).view(torch.int16)
        dev = bw_i16.device
        idx_parts = [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in group]
        lengths = [int(t.numel()) for t in idx_parts]
        total = sum(lengths)
        if total == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=dev),
                torch.empty(0, dtype=torch.bfloat16, device=dev),
            )
        all_idx = torch.cat(idx_parts, dim=0)
        uniq_idx, all_inv = torch.unique(all_idx, sorted=True, return_inverse=True)
        cur = bw_i16.index_select(0, uniq_idx).clone()
        pos = 0
        for p, ln in zip(group, lengths, strict=True):
            if ln == 0:
                continue
            p_inv = all_inv[pos : pos + ln]
            pos += ln
            vals_i16 = p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16)
            if p.delta_mode == DELTA_MODE_OVERWRITE_U16:
                cur.index_copy_(0, p_inv, vals_i16)
            else:
                cur.index_copy_(0, p_inv, cur.index_select(0, p_inv) ^ vals_i16)
        return uniq_idx.to(torch.int32), cur.view(torch.bfloat16)
    # Pure OVERWRITE_U16 without base_weights: union + last-write-wins (zero host sync).
    mode = next(iter(modes))
    if mode != DELTA_MODE_OVERWRITE_U16:
        raise ValueError(
            f"XOR_U16 patch {name!r} requires base_weights to materialize OVERWRITE values."
        )
    if len(group) == 1:
        p0 = group[0]
        return p0.indices_i32, p0.values_u16.view(torch.bfloat16)
    dev = group[-1].indices_i32.device
    idx_parts = [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in group]
    lengths = [int(t.numel()) for t in idx_parts]
    if sum(lengths) == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.bfloat16, device=dev),
        )
    all_idx = torch.cat(idx_parts, dim=0)
    uniq_idx, all_inv = torch.unique(all_idx, sorted=True, return_inverse=True)
    cur = torch.empty(uniq_idx.numel(), dtype=torch.int16, device=dev)
    pos = 0
    for p, ln in zip(group, lengths, strict=True):
        if ln == 0:
            continue
        p_inv = all_inv[pos : pos + ln]
        pos += ln
        vals_i16 = p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16)
        cur.index_copy_(0, p_inv, vals_i16)
    return uniq_idx.to(torch.int32), cur.view(torch.bfloat16)


def build_vllm_sparse_patch_payload(
    patches: Iterable[SparseTensorDelta],
    *,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build vLLM `SparseNCCLWeightTransferEngine` payload: `{name: (idx_i32, values_bf16)}`."""
    ok, reason = check_sparse_plannable(
        moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
        model=model,
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for patch in patches:
        if patch.delta_mode not in _VALID_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={patch.delta_mode} for {patch.name!r}")
        _validate_sparse_pair(
            patch.indices_i32,
            patch.values_u16,
            name=patch.name,
            expected_val_dtype=torch.uint16,
        )
        grouped.setdefault(patch.name, []).append(patch)
    return {
        name: _coalesce_name_patches(name, grp, base_weights=base_weights)
        for name, grp in grouped.items()
    }


def build_vllm_sparse_weight_patches(
    patches: Iterable[SparseTensorDelta],
    full_shapes: Mapping[str, tuple[int, ...] | torch.Size],
    *,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
) -> list[Any]:
    """Build vLLM `SparseWeightPatch(name, indices, values, full_shape)` objects.

    Uses native `vllm.distributed.weight_transfer.sparse_nccl_engine.SparseWeightPatch`
    when importable, falling back to `ZipSRSparseWeightPatch`.
    """
    payload = build_vllm_sparse_patch_payload(
        patches,
        base_weights=base_weights,
        moe_backend=moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
        model=model,
    )
    patch_cls: type[Any] = ZipSRSparseWeightPatch
    try:
        from vllm.distributed.weight_transfer.sparse_nccl_engine import (
            SparseWeightPatch as _VLLMSparseWeightPatch,
        )

        patch_cls = _VLLMSparseWeightPatch
    except ImportError:
        pass
    out: list[Any] = []
    for name, (idx_i32, vals_bf16) in payload.items():
        if name not in full_shapes:
            raise KeyError(f"Missing full_shape for sparse weight patch {name!r}.")
        shape_t = tuple(int(d) for d in full_shapes[name])
        if any(d < 0 for d in shape_t):
            raise ValueError(f"Negative dimension in full_shape {shape_t} for {name!r}.")
        total = math.prod(shape_t)
        if idx_i32.numel() > 0:
            if total == 0:
                raise ValueError(
                    f"Non-empty indices ({idx_i32.numel()}) for zero-element full_shape {shape_t} on {name!r}."
                )
            lo = int(idx_i32.min().item())
            hi = int(idx_i32.max().item())
            if lo < 0 or hi >= total:
                raise ValueError(
                    f"Index out of bounds [{lo}, {hi}] for full_shape {shape_t} (numel={total}) on {name!r}."
                )
        out.append(patch_cls(name=name, indices=idx_i32, values=vals_bf16, full_shape=shape_t))
    return out


@torch.no_grad()
def apply_vllm_sparse_patch(
    target_params: Mapping[str, torch.Tensor],
    payload: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
    header_sig: Mapping[str, Any] | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
) -> int:
    """Single-GPU / test helper applying `(indices_i32, values_bf16)` OVERWRITE patches.

    For multi-GPU TP/EP production sync in vLLM `> v0.36.0` (including `#73265`;
    `v0.35.0` and `v0.36.0` GA still raise `ValueError` on `use_load_plan=True`),
    emit patches via `build_vllm_sparse_weight_patches(...)` and send through
    `SparseNCCLTrainerWeightTransferEngine` with `use_load_plan=True`.
    """
    if header_sig is not None:
        validate_sparse_delta_layout(
            header_sig,
            target_moe_backend=moe_backend,
            target_w13_layout_tag=target_w13_layout_tag,
            allow_repack_reload=allow_repack_reload,
            target_layer_names=target_params.keys(),
        )
    ok, reason = check_sparse_plannable(
        moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
        model=model,
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    # Read-only pre-validation pass before mutating any parameter (RTB1-P1-9).
    validated: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for name, (idx_i32, vals_bf16) in payload.items():
        if name not in target_params:
            raise KeyError(f"Missing target parameter {name!r} for sparse patch apply.")
        tgt = target_params[name]
        _validate_target_bf16_contig(tgt, name)
        _validate_sparse_pair(idx_i32, vals_bf16, name=name, expected_val_dtype=torch.bfloat16)
        validated.append((tgt, idx_i32, vals_bf16))
    applied = 0
    for tgt, idx_i32, vals_bf16 in validated:
        if idx_i32.numel() > 0:
            idx64 = idx_i32.to(device=tgt.device, dtype=torch.int64)
            vals = vals_bf16.to(device=tgt.device, dtype=torch.bfloat16)
            tgt.view(-1).index_copy_(0, idx64, vals)
            applied += int(idx64.numel())
    return applied


@torch.no_grad()
def apply_xor_delta_inplace(target: torch.Tensor, patch: SparseTensorDelta) -> int:
    """Apply `XOR_U16` or `OVERWRITE_U16` sparse patch directly onto a BF16 tensor in-place."""
    if patch.delta_mode not in _VALID_DELTA_MODES:
        raise ValueError(f"Unsupported delta_mode={patch.delta_mode}")
    _validate_target_bf16_contig(target, patch.name)
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.indices_i32.numel() == 0:
        return 0
    idx64 = patch.indices_i32.to(device=target.device, dtype=torch.int64)
    vals_i16 = patch.values_u16.to(device=target.device, dtype=torch.uint16).view(torch.int16)
    # View as int16 because CUDA/ROCm ATen lacks index/index_copy kernels for uint16.
    flat_i16 = target.view(-1).view(torch.int16)
    if patch.delta_mode == DELTA_MODE_XOR_U16:
        flat_i16.index_copy_(0, idx64, flat_i16.index_select(0, idx64) ^ vals_i16)
    else:
        flat_i16.index_copy_(0, idx64, vals_i16)
    return int(idx64.numel())


def encode_sglang_sparse_named_tensors(
    patches: Iterable[SparseTensorDelta],
) -> list[tuple[str, torch.Tensor]]:
    """Encode sparse deltas as plain `(name, torch.Tensor)` pairs for SGLang `_unwrap_tensor`."""
    out: list[tuple[str, torch.Tensor]] = []
    for p in patches:
        if p.delta_mode not in _VALID_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={p.delta_mode} for {p.name!r}")
        _validate_sparse_pair(
            p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16
        )
        val_suffix = (
            SGLANG_SPARSE_VAL_XOR_SUFFIX
            if p.delta_mode == DELTA_MODE_XOR_U16
            else SGLANG_SPARSE_VAL_OW_SUFFIX
        )
        out.append((f"{p.name}{SGLANG_SPARSE_IDX_SUFFIX}", p.indices_i32))
        out.append((f"{p.name}{val_suffix}", p.values_u16))
    return out


def _coerce_sparse_vals_u16(vals: torch.Tensor, name: str) -> torch.Tensor:
    if vals.dtype == torch.bfloat16:
        return vals.view(torch.uint16)
    if vals.dtype == torch.uint16:
        return vals
    raise TypeError(f"Patch {name!r} values must be uint16 or bfloat16, got {vals.dtype}.")


@torch.no_grad()
def sglang_zipsr_sparse_weight_loader(
    model: nn.Module,
    named_tensors: Iterable[tuple[str, Any]],
    *,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    header_sig: Mapping[str, Any] | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
) -> int:
    """Zero-fork SGLang `--custom-weight-loader` accepting tensor pairs, dense tensors, or deltas."""
    if header_sig is not None:
        validate_sparse_delta_layout(
            header_sig,
            target_moe_backend=moe_backend,
            target_w13_layout_tag=target_w13_layout_tag,
            allow_repack_reload=allow_repack_reload,
            target_layer_names=(n for n, _p in model.named_parameters()),
        )
    ok, reason = check_sparse_plannable(
        moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    if bool(getattr(model, "enable_eplb", False)):
        raise AnchorFullSyncRequired("model_enable_eplb")
    if bool(getattr(model, "quantizes_on_load", False)):
        raise AnchorFullSyncRequired("model_quantizes_on_load")
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    items = list(named_tensors)
    # Read-only pre-validation pass before mutating any model weight (RTB1-P1-9).
    plan: list[tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]] = []
    pending_idx: dict[str, torch.Tensor] = {}
    pending_val: dict[str, tuple[torch.Tensor, int]] = {}
    pair_order: list[str] = []
    seen_pair_base: set[str] = set()
    for name, item in items:
        if name.endswith(SGLANG_SPARSE_IDX_SUFFIX):
            base = name[: -len(SGLANG_SPARSE_IDX_SUFFIX)]
            if not base:
                raise ValueError(f"Empty base parameter name for suffix tensor {name!r}.")
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"Sparse index entry {name!r} must be a torch.Tensor.")
            if base in pending_idx:
                raise ValueError(f"Duplicate sparse index tensor for {base!r}: {name!r}.")
            pending_idx[base] = item
            if base not in seen_pair_base:
                seen_pair_base.add(base)
                pair_order.append(base)
            continue
        if name.endswith(SGLANG_SPARSE_VAL_XOR_SUFFIX) or name.endswith(
            SGLANG_SPARSE_VAL_OW_SUFFIX
        ):
            is_xor = name.endswith(SGLANG_SPARSE_VAL_XOR_SUFFIX)
            suffix = SGLANG_SPARSE_VAL_XOR_SUFFIX if is_xor else SGLANG_SPARSE_VAL_OW_SUFFIX
            mode = DELTA_MODE_XOR_U16 if is_xor else DELTA_MODE_OVERWRITE_U16
            base = name[: -len(suffix)]
            if not base:
                raise ValueError(f"Empty base parameter name for suffix tensor {name!r}.")
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"Sparse value entry {name!r} must be a torch.Tensor.")
            if base in pending_val:
                raise ValueError(
                    f"Duplicate or conflicting xor/ow sparse value tensor for {base!r}: {name!r}."
                )
            pending_val[base] = (item, mode)
            if base not in seen_pair_base:
                seen_pair_base.add(base)
                pair_order.append(base)
            continue
        tgt = params.get(name, buffers.get(name))
        if tgt is None:
            raise KeyError(f"Parameter/buffer {name!r} not found in model.")
        if isinstance(item, SparseTensorDelta):
            if item.delta_mode not in _VALID_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={item.delta_mode} for {name!r}")
            _validate_target_bf16_contig(tgt, name)
            _validate_sparse_pair(
                item.indices_i32, item.values_u16, name=name, expected_val_dtype=torch.uint16
            )
            plan.append((tgt, item))
        elif isinstance(item, tuple) and len(item) in (2, 3):
            idx_i32, vals = item[0], item[1]
            mode = int(item[2]) if len(item) == 3 else DELTA_MODE_OVERWRITE_U16
            if mode not in _VALID_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={mode} for {name!r}")
            _validate_target_bf16_contig(tgt, name)
            if not isinstance(idx_i32, torch.Tensor) or not isinstance(vals, torch.Tensor):
                raise TypeError(f"Sparse tuple for {name!r} must contain Tensor elements.")
            vals_u16 = _coerce_sparse_vals_u16(vals, name)
            _validate_sparse_pair(idx_i32, vals_u16, name=name, expected_val_dtype=torch.uint16)
            plan.append((tgt, SparseTensorDelta(name, idx_i32, vals_u16, mode)))
        elif isinstance(item, torch.Tensor):
            if item.shape != tgt.shape:
                raise ValueError(
                    f"Dense weight shape mismatch for {name!r}: {tuple(item.shape)} vs {tuple(tgt.shape)}"
                )
            plan.append((tgt, item))
        else:
            raise TypeError(
                f"Unsupported SGLang weight payload for {name!r}: {type(item).__name__}"
            )
    orphan_idx = sorted(set(pending_idx) - set(pending_val))
    if orphan_idx:
        raise ValueError(
            f"Orphan {SGLANG_SPARSE_IDX_SUFFIX} tensor(s) without values: {orphan_idx}"
        )
    orphan_val = sorted(set(pending_val) - set(pending_idx))
    if orphan_val:
        raise ValueError(
            f"Orphan sparse value tensor(s) without {SGLANG_SPARSE_IDX_SUFFIX}: {orphan_val}"
        )
    for base in pair_order:
        tgt = params.get(base, buffers.get(base))
        if tgt is None:
            raise KeyError(f"Parameter/buffer {base!r} not found in model.")
        _validate_target_bf16_contig(tgt, base)
        idx_i32 = pending_idx[base]
        vals, mode = pending_val[base]
        vals_u16 = _coerce_sparse_vals_u16(vals, base)
        _validate_sparse_pair(idx_i32, vals_u16, name=base, expected_val_dtype=torch.uint16)
        plan.append((tgt, SparseTensorDelta(base, idx_i32, vals_u16, mode)))
    for tgt, payload in plan:
        if isinstance(payload, SparseTensorDelta):
            apply_xor_delta_inplace(tgt, payload)
        else:
            tgt.copy_(payload.to(device=tgt.device, dtype=tgt.dtype))
    return len(plan)


def compress_delta_zstd1(raw_bytes: bytes) -> bytes:
    """Compress raw delta stream using `zstd -1` (optional `zstandard` pkg or system `zstd` CLI)."""
    try:
        zstd_mod = __import__("zstandard")

        return bytes(zstd_mod.ZstdCompressor(level=1).compress(raw_bytes))
    except ImportError as exc:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available.") from exc
        res = subprocess.run(
            [zstd_bin, "-1", "-q", "-c", f"--stream-size={len(raw_bytes)}"],
            input=raw_bytes,
            capture_output=True,
            check=True,
            timeout=30.0,
        )
        return res.stdout


def decompress_delta_zstd1(
    blob: bytes,
    *,
    max_output_bytes: int = 256 * 1024 * 1024,
    timeout_s: float = 30.0,
) -> bytes:
    """Bounded `zstd -1` decompression protecting against zip-bombs and hung CLI pipes."""
    limit = int(max_output_bytes)
    if limit <= 0:
        raise ValueError(f"max_output_bytes must be > 0, got {max_output_bytes}")
    deadline = time.monotonic() + float(timeout_s)
    try:
        zstd_mod = __import__("zstandard")
        dctx = zstd_mod.ZstdDecompressor()
        out = bytearray()
        import io

        with dctx.stream_reader(io.BytesIO(blob)) as reader:
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"zstd decompression exceeded {timeout_s}s timeout.")
                chunk = reader.read(65536)
                if not chunk:
                    break
                if len(out) + len(chunk) > limit:
                    raise ValueError(f"zstd output exceeded max_output_bytes={limit}.")
                out.extend(chunk)
        return bytes(out)
    except ImportError as exc:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available.") from exc
        proc = subprocess.Popen(
            [zstd_bin, "-d", "-q", "-c"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        def _feed() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(blob)
            except BrokenPipeError:
                pass
            finally:
                if proc.stdin is not None:
                    proc.stdin.close()

        writer = threading.Thread(target=_feed, daemon=True)
        writer.start()
        out = bytearray()
        try:
            assert proc.stdout is not None
            while True:
                if time.monotonic() > deadline:
                    proc.kill()
                    raise TimeoutError(f"zstd CLI decompression exceeded {timeout_s}s timeout.")
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                if len(out) + len(chunk) > limit:
                    proc.kill()
                    raise ValueError(f"zstd CLI output exceeded max_output_bytes={limit}.")
                out.extend(chunk)
            rem = max(0.1, deadline - time.monotonic())
            rc = proc.wait(timeout=rem)
            if rc != 0:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"zstd CLI failed (rc={rc}): {err.strip()}")
            return bytes(out)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
            writer.join(timeout=2.0)


__all__ = [
    "AnchorFullSyncRequired",
    "CHECKPOINT_LAYOUT",
    "DELTA_MODE_OVERWRITE_U16",
    "DELTA_MODE_XOR_U16",
    "DeltaRecord",
    "REPACKED_MOE_BACKENDS",
    "REPACKED_MOE_LAYOUT",
    "SGLANG_SPARSE_IDX_SUFFIX",
    "SGLANG_SPARSE_VAL_OW_SUFFIX",
    "SGLANG_SPARSE_VAL_XOR_SUFFIX",
    "SparseTensorDelta",
    "VersionedDeltaRing",
    "ZipSRSparseWeightPatch",
    "_UNSAFE_REPACKED_MOE_BACKENDS",
    "apply_vllm_sparse_patch",
    "apply_xor_delta_inplace",
    "build_vllm_sparse_patch_payload",
    "build_vllm_sparse_weight_patches",
    "check_sparse_plannable",
    "compress_delta_zstd1",
    "compute_layout_signature",
    "decompress_delta_zstd1",
    "encode_sglang_sparse_named_tensors",
    "sglang_zipsr_sparse_weight_loader",
    "validate_sparse_delta_layout",
]
