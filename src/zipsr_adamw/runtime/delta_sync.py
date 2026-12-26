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
from typing import Any, TypeVar

import torch
import torch.nn as nn

from .kernels.triton_delta_epilogue import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
)

CHECKPOINT_LAYOUT: str = "checkpoint_layout"
REPACKED_MOE_LAYOUT: str = "repacked_moe"
SCHEMA_VER_ZDR_V3: str = "zdr_layout_v3"
SLICE_GUARD_OPEN: str = "open"
SLICE_GUARD_FENCED: str = "fenced"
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
    """Normalize MoE backend names (strip, upper, collapse delimiters to underscores)."""
    if val is None:
        return ""
    s = str(val).strip().upper()
    if not s:
        return ""
    return re.sub(r"[\s./:\\-]+", "_", s)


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


DELTA_MODE_SIGNED_ULP_MOD16: int = 3
_MOD16_MASK: int = 0xFFFF
_DeltaValT = TypeVar("_DeltaValT", int, torch.Tensor)
_SGLANG_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})
_VALID_DELTA_MODES: frozenset[int] = frozenset(
    {DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16, DELTA_MODE_SIGNED_ULP_MOD16}
)


def bf16_to_mono_u16(values: torch.Tensor) -> torch.Tensor:
    """Map BF16 (or uint16 bit pattern) tensor to order-preserving ordinals in `[0, 65535]`."""
    x = (values.view(torch.uint16) if values.dtype == torch.bfloat16 else values).to(torch.int32)
    return torch.where((x & 0x8000) == 0, x ^ 0x8000, x ^ _MOD16_MASK)


def mono_u16_to_bf16_u16(ordinals: torch.Tensor) -> torch.Tensor:
    """Exact inverse mapping `[0, 65535]` ordinals back to BF16 `uint16` bit patterns."""
    m = ordinals.to(torch.int32) & _MOD16_MASK
    return torch.where(m >= 0x8000, m ^ 0x8000, m ^ _MOD16_MASK).to(torch.uint16)


def invert_signed_delta_mod16(du_mod16: _DeltaValT) -> _DeltaValT:
    """Additive inverse in the Abelian group Z/65536Z (`(-du) & 0xFFFF`)."""
    if isinstance(du_mod16, torch.Tensor):
        return ((-du_mod16.to(torch.int64)) & _MOD16_MASK).to(torch.uint16)
    return (-int(du_mod16)) & _MOD16_MASK


def _validate_index_bounds(idx_i32: torch.Tensor, numel: int, name: str) -> None:
    if idx_i32.numel() == 0:
        return
    if numel <= 0:
        raise ValueError(f"Sparse patch for {name!r} targets empty tensor (numel={numel}).")
    min_i = int(idx_i32.min().item())
    max_i = int(idx_i32.max().item())
    if min_i < 0 or max_i >= numel:
        raise ValueError(
            f"Sparse patch index out of bounds for {name!r}: min={min_i}, max={max_i}, numel={numel}."
        )


def compute_signed_ulp_delta(
    name: str, w_old: torch.Tensor, w_new: torch.Tensor
) -> SparseTensorDelta:
    """Build a reversible `DELTA_MODE_SIGNED_ULP_MOD16` sparse delta from BF16 `(w_old, w_new)`."""
    _validate_target_bf16_contig(w_old, name)
    _validate_target_bf16_contig(w_new, name)
    if w_old.shape != w_new.shape:
        raise ValueError(
            f"Shape mismatch for {name!r}: {tuple(w_old.shape)} vs {tuple(w_new.shape)}."
        )
    if w_old.numel() > (1 << 31) - 1:
        raise ValueError(
            f"compute_signed_ulp_delta requires numel <= 2^31 - 1 for int32 indices, got {w_old.numel()} for {name!r}."
        )
    with torch.no_grad():
        old_u16 = w_old.view(-1).view(torch.uint16)
        new_u16 = w_new.view(-1).view(torch.uint16)
        du_i32 = (bf16_to_mono_u16(new_u16) - bf16_to_mono_u16(old_u16)) & _MOD16_MASK
        idx = torch.nonzero(du_i32 != 0, as_tuple=False).flatten().to(torch.int32)
        vals = du_i32.index_select(0, idx.to(torch.int64)).to(torch.uint16)
    return SparseTensorDelta(name, idx, vals, DELTA_MODE_SIGNED_ULP_MOD16)


def apply_signed_ulp_delta_inplace(target: torch.Tensor, patch: SparseTensorDelta) -> int:
    """Apply a `DELTA_MODE_SIGNED_ULP_MOD16` patch in-place onto a BF16 tensor (0-ULP exact)."""
    if patch.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
        raise ValueError(
            f"Expected delta_mode={DELTA_MODE_SIGNED_ULP_MOD16}, got {patch.delta_mode}."
        )
    _validate_target_bf16_contig(target, patch.name)
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.indices_i32.numel() == 0:
        return 0
    _validate_index_bounds(patch.indices_i32, target.numel(), patch.name)
    with torch.no_grad():
        idx64 = patch.indices_i32.to(device=target.device, dtype=torch.int64)
        du_i32 = patch.values_u16.to(device=target.device, dtype=torch.uint16).to(torch.int32)
        n_in = int(idx64.numel())
        uniq_idx, inv = torch.unique(idx64, sorted=True, return_inverse=True)
        if int(uniq_idx.numel()) != n_in:
            acc = torch.zeros(uniq_idx.numel(), dtype=torch.int64, device=target.device)
            acc.scatter_add_(0, inv, du_i32.to(torch.int64))
            idx64 = uniq_idx
            du_i32 = (acc & _MOD16_MASK).to(torch.int32)
        flat_i16 = target.view(-1).view(torch.int16)
        old_u16 = flat_i16.index_select(0, idx64).view(torch.uint16)
        new_i16 = mono_u16_to_bf16_u16((bf16_to_mono_u16(old_u16) + du_i32) & _MOD16_MASK).view(
            torch.int16
        )
        flat_i16.index_copy_(0, idx64, new_i16)
    return n_in


def invert_sparse_delta(patch: SparseTensorDelta) -> SparseTensorDelta:
    """Return the exact inverse patch (fail-closed on non-invertible `OVERWRITE_U16`)."""
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
        return SparseTensorDelta(
            patch.name,
            patch.indices_i32.detach().clone(),
            invert_signed_delta_mod16(patch.values_u16.detach()),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
    if patch.delta_mode == DELTA_MODE_XOR_U16:
        return SparseTensorDelta(
            patch.name,
            patch.indices_i32.detach().clone(),
            patch.values_u16.detach().clone(),
            DELTA_MODE_XOR_U16,
        )
    raise ValueError(
        f"Cannot invert non-reversible delta_mode={patch.delta_mode} for {patch.name!r}."
    )


@dataclass(frozen=True)
class CoalescedSignedDeltaResult:
    """Result of W_old-free signed Z/65536Z delta coalescing over `[from_ver, to_ver]`."""

    from_ver: int
    to_ver: int
    patches: tuple[SparseTensorDelta, ...]
    input_entries: int
    unique_entries: int
    cancelled_count: int
    surviving_count: int
    cancellation_rate: float


def coalesce_signed_delta_patches(
    patches: Iterable[SparseTensorDelta],
    *,
    from_ver: int = 0,
    to_ver: int = 0,
) -> CoalescedSignedDeltaResult:
    """Accumulate `DELTA_MODE_SIGNED_ULP_MOD16` patches mod 65536 and drop zero cancellations."""
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for p in patches:
        if p.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
            raise ValueError(
                f"coalesce_signed_delta_patches requires DELTA_MODE_SIGNED_ULP_MOD16 "
                f"({DELTA_MODE_SIGNED_ULP_MOD16}), got {p.delta_mode} for {p.name!r}."
            )
        _validate_sparse_pair(
            p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16
        )
        grouped.setdefault(p.name, []).append(p)

    merged: list[SparseTensorDelta] = []
    input_entries = 0
    unique_entries = 0
    surviving_count = 0
    for name, grp in grouped.items():
        dev = grp[-1].indices_i32.device
        idx_parts = [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in grp]
        du_parts = [
            p.values_u16.detach().to(device=dev, dtype=torch.uint16).to(torch.int64) for p in grp
        ]
        all_idx = torch.cat(idx_parts, dim=0)
        all_du = torch.cat(du_parts, dim=0)
        if all_idx.numel() == 0:
            continue
        if int(all_idx.min().item()) < 0:
            raise ValueError(
                f"Negative index in signed delta patch for {name!r}: min={int(all_idx.min().item())}."
            )
        input_entries += int(all_idx.numel())
        uniq_idx, inv = torch.unique(all_idx, sorted=True, return_inverse=True)
        n_uniq = int(uniq_idx.numel())
        unique_entries += n_uniq
        acc = torch.zeros(n_uniq, dtype=torch.int64, device=dev)
        acc.scatter_add_(0, inv, all_du)
        net_i64 = acc & _MOD16_MASK
        nz = net_i64 != 0
        surv_idx = uniq_idx[nz].to(torch.int32)
        surv_du = net_i64[nz].to(torch.uint16)
        n_surv = int(surv_idx.numel())
        surviving_count += n_surv
        if n_surv > 0:
            merged.append(SparseTensorDelta(name, surv_idx, surv_du, DELTA_MODE_SIGNED_ULP_MOD16))

    cancelled_count = unique_entries - surviving_count
    cancellation_rate = (cancelled_count / unique_entries) if unique_entries > 0 else 0.0
    return CoalescedSignedDeltaResult(
        from_ver=int(from_ver),
        to_ver=int(to_ver),
        patches=tuple(merged),
        input_entries=input_entries,
        unique_entries=unique_entries,
        cancelled_count=cancelled_count,
        surviving_count=surviving_count,
        cancellation_rate=cancellation_rate,
    )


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
    if header_sig.get("process_weights_applied") and not allow_repack_reload:
        raise ValueError(
            "Sparse delta header has process_weights_applied=True; "
            "refusing unsafe delta sync without canonical reload (allow_repack_reload=True)."
        )
    hdr_schema = header_sig.get("schema_ver")
    if hdr_schema is not None and hdr_schema != SCHEMA_VER_ZDR_V3:
        raise ValueError(f"Unrecognized sparse delta header schema_ver: {hdr_schema!r}.")
    if hdr_schema == SCHEMA_VER_ZDR_V3 and not allow_repack_reload:
        guards = header_sig.get("slice_guards")
        if not isinstance(guards, list):
            raise ValueError(
                "Invalid zdr_layout_v3 sparse delta header: missing or non-list 'slice_guards'."
            )
        seen_slots: set[tuple[str, int]] = set()
        digest_items: list[str] = []
        for g in guards:
            if not isinstance(g, Mapping) or g.get("state") != SLICE_GUARD_OPEN:
                sk = g.get("slice_key") if isinstance(g, Mapping) else None
                st = g.get("state") if isinstance(g, Mapping) else type(g).__name__
                raise ValueError(
                    f"Sparse delta header references non-open slice guard {sk!r} (state={st!r}); "
                    "wait for EPLB rebalance release or enable allow_repack_reload=True."
                )
            slot_key = (str(g.get("layer_name", "")), int(g.get("physical_slot_id", -1)))
            if slot_key in seen_slots:
                raise ValueError(
                    f"Duplicate physical_slot_id in zdr_layout_v3 slice_guards: {slot_key!r}."
                )
            seen_slots.add(slot_key)
            digest_items.append(
                f"{g['slice_key']}:{g['layer_name']}:{g['logical_expert_id']}:"
                f"{g['physical_slot_id']}:{g['slice_offset']}:{g['slice_numel']}:"
                f"{g['epoch_token']}:{g['data_ptr']}:{g['state']}"
            )
        exp_sth = _fnv1a64_hex(digest_items)
        hdr_sth = header_sig.get("slice_table_hash")
        if hdr_sth is not None and hdr_sth != exp_sth:
            raise ValueError(
                f"zdr_layout_v3 slice_table_hash mismatch: header={hdr_sth!r} vs computed={exp_sth!r}."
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
class ExpertSliceGuard:
    """Immutable per-slice CTRL-EPLB guard matching `formal/AsyncDeltaSync.tla` (`LSI`)."""

    slice_key: str
    layer_name: str
    logical_expert_id: int
    physical_slot_id: int
    slice_offset: int
    slice_numel: int
    epoch_token: int
    data_ptr: int
    state: str = SLICE_GUARD_OPEN

    def __post_init__(self) -> None:
        if self.state not in (SLICE_GUARD_OPEN, SLICE_GUARD_FENCED):
            raise ValueError(
                f"Invalid slice guard state {self.state!r}; expected 'open' or 'fenced'."
            )
        if int(self.epoch_token) < 0:
            raise ValueError(f"epoch_token must be >= 0, got {self.epoch_token}.")
        if int(self.physical_slot_id) < 0:
            raise ValueError(f"physical_slot_id must be >= 0, got {self.physical_slot_id}.")
        if int(self.data_ptr) < 0:
            raise ValueError(f"data_ptr must be >= 0, got {self.data_ptr}.")
        if int(self.slice_offset) < 0 or int(self.slice_numel) < 0:
            raise ValueError(
                f"slice_offset/slice_numel must be >= 0, got ({self.slice_offset}, {self.slice_numel})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_key": str(self.slice_key),
            "layer_name": str(self.layer_name),
            "logical_expert_id": int(self.logical_expert_id),
            "physical_slot_id": int(self.physical_slot_id),
            "slice_offset": int(self.slice_offset),
            "slice_numel": int(self.slice_numel),
            "epoch_token": int(self.epoch_token),
            "data_ptr": int(self.data_ptr),
            "state": str(self.state),
        }


class _LockedSliceApplyContext:
    """Atomic validate-then-apply context manager holding `SliceGuardTable._lock`."""

    def __init__(
        self,
        table: SliceGuardTable,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
    ) -> None:
        self._table = table
        self._slice_key = str(slice_key)
        self._epoch_token = int(epoch_token)
        self._physical_slot_id = int(physical_slot_id)
        self._data_ptr = int(data_ptr)
        self._from_ver = int(from_ver)
        self._to_ver = int(to_ver)
        self._guard: ExpertSliceGuard | None = None

    def __enter__(self) -> ExpertSliceGuard:
        self._table._lock.acquire()
        try:
            self._guard = self._table.validate_slice_delta(
                self._slice_key,
                epoch_token=self._epoch_token,
                physical_slot_id=self._physical_slot_id,
                data_ptr=self._data_ptr,
                from_ver=self._from_ver,
                to_ver=self._to_ver,
                advance=False,
            )
            return self._guard
        except BaseException:
            self._table._lock.release()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self._table._slice_vers[self._slice_key] = self._to_ver
        finally:
            self._table._lock.release()


class SliceGuardTable:
    """Thread-safe per-slice EPLB fence & epoch registry (`SetGuard` / `LinearizableSliceInvariant`).

    Caller-lock contract: for atomic validate-then-apply on a live tensor buffer, wrap
    the mutation inside `with table.locked_slice_apply(...):` so `_lock` spans both the
    guard check and the in-place write before `_slice_vers` advances.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._guards: dict[str, ExpertSliceGuard] = {}
        self._slice_vers: dict[str, int] = {}

    def _assert_disjoint_locked(
        self, slice_key: str, *, physical_slot_id: int, data_ptr: int
    ) -> None:
        ver = self._slice_vers.get(slice_key, 0)
        for other_key, other in self._guards.items():
            if other_key == slice_key:
                continue
            if physical_slot_id == other.physical_slot_id:
                raise AnchorFullSyncRequired(
                    f"physical_slot_collision:{slice_key}={physical_slot_id}=={other_key}",
                    worker_ver=ver,
                    target_ver=ver,
                )
            if data_ptr != 0 and data_ptr == other.data_ptr:
                raise AnchorFullSyncRequired(
                    f"data_ptr_collision:{slice_key}={data_ptr}=={other_key}",
                    worker_ver=ver,
                    target_ver=ver,
                )

    def register_slice(
        self,
        slice_key: str,
        *,
        layer_name: str,
        logical_expert_id: int,
        physical_slot_id: int,
        slice_offset: int,
        slice_numel: int,
        epoch_token: int = 0,
        data_ptr: int = 0,
        state: str = SLICE_GUARD_OPEN,
        slice_ver: int = 0,
    ) -> ExpertSliceGuard:
        """Register a new per-slice guard descriptor (fail-closed if already registered)."""
        guard = ExpertSliceGuard(
            slice_key=str(slice_key),
            layer_name=str(layer_name),
            logical_expert_id=int(logical_expert_id),
            physical_slot_id=int(physical_slot_id),
            slice_offset=int(slice_offset),
            slice_numel=int(slice_numel),
            epoch_token=int(epoch_token),
            data_ptr=int(data_ptr),
            state=str(state),
        )
        if int(slice_ver) < 0:
            raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
        with self._lock:
            if guard.slice_key in self._guards:
                raise ValueError(
                    f"Slice guard {guard.slice_key!r} is already registered; "
                    "use set_guard() with a strictly higher epoch_token to mutate."
                )
            self._assert_disjoint_locked(
                guard.slice_key,
                physical_slot_id=guard.physical_slot_id,
                data_ptr=guard.data_ptr,
            )
            self._guards[guard.slice_key] = guard
            self._slice_vers[guard.slice_key] = int(slice_ver)
            return guard

    def get_guard(self, slice_key: str) -> ExpertSliceGuard | None:
        with self._lock:
            return self._guards.get(str(slice_key))

    def get_slice_ver(self, slice_key: str) -> int | None:
        with self._lock:
            return self._slice_vers.get(str(slice_key))

    def snapshot_guards(self) -> tuple[ExpertSliceGuard, ...]:
        with self._lock:
            return tuple(self._guards[k] for k in sorted(self._guards))

    def set_guard(
        self,
        slice_key: str,
        epoch_token: int,
        *,
        physical_slot_id: int,
        data_ptr: int,
        fenced: bool = True,
        layer_name: str | None = None,
        logical_expert_id: int | None = None,
        slice_offset: int | None = None,
        slice_numel: int | None = None,
        slice_ver: int | None = None,
    ) -> ExpertSliceGuard:
        """Install/bump a per-slice guard (`SetGuard(slice_key, epoch_token)`), fail-closed on replay."""
        key = str(slice_key)
        tok = int(epoch_token)
        slot_id = int(physical_slot_id)
        ptr = int(data_ptr)
        if tok < 0:
            raise ValueError(f"epoch_token must be >= 0, got {epoch_token}.")
        if slot_id < 0:
            raise ValueError(f"physical_slot_id must be >= 0, got {physical_slot_id}.")
        if ptr < 0:
            raise ValueError(f"data_ptr must be >= 0, got {data_ptr}.")
        if slice_ver is not None and int(slice_ver) < 0:
            raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
        with self._lock:
            prev = self._guards.get(key)
            cur_ver = self._slice_vers.get(key, 0)
            if prev is not None and tok < prev.epoch_token:
                raise AnchorFullSyncRequired(
                    f"stale_epoch_token:{key}:{tok}<{prev.epoch_token}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if prev is not None and prev.state == SLICE_GUARD_FENCED and not fenced:
                raise AnchorFullSyncRequired(
                    f"cannot_reopen_fenced_via_set_guard:{key};use_release_guard",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and (slot_id != prev.physical_slot_id or ptr != prev.data_ptr)
                and tok <= prev.epoch_token
            ):
                raise AnchorFullSyncRequired(
                    f"replayed_epoch_token_mutation:{key}:{tok}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and prev.state == SLICE_GUARD_OPEN
                and fenced
                and tok <= prev.epoch_token
            ):
                raise AnchorFullSyncRequired(
                    f"replayed_epoch_token_on_fence:{key}:{tok}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and (slot_id != prev.physical_slot_id or ptr != prev.data_ptr)
                and not fenced
            ):
                raise AnchorFullSyncRequired(
                    f"unfence_slot_mutation_forbidden:{key}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and slice_ver is not None
                and int(slice_ver) < cur_ver
                and tok <= prev.epoch_token
            ):
                raise AnchorFullSyncRequired(
                    f"slice_ver_rewind:{key}:{slice_ver}<{cur_ver}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            self._assert_disjoint_locked(key, physical_slot_id=slot_id, data_ptr=ptr)
            ln = (
                str(layer_name)
                if layer_name is not None
                else (prev.layer_name if prev is not None else key)
            )
            le = (
                int(logical_expert_id)
                if logical_expert_id is not None
                else (prev.logical_expert_id if prev is not None else 0)
            )
            so = (
                int(slice_offset)
                if slice_offset is not None
                else (prev.slice_offset if prev is not None else 0)
            )
            sn = (
                int(slice_numel)
                if slice_numel is not None
                else (prev.slice_numel if prev is not None else 0)
            )
            guard = ExpertSliceGuard(
                slice_key=key,
                layer_name=ln,
                logical_expert_id=le,
                physical_slot_id=slot_id,
                slice_offset=so,
                slice_numel=sn,
                epoch_token=tok,
                data_ptr=ptr,
                state=SLICE_GUARD_FENCED if fenced else SLICE_GUARD_OPEN,
            )
            self._guards[key] = guard
            if slice_ver is not None:
                self._slice_vers[key] = int(slice_ver)
            elif key not in self._slice_vers:
                self._slice_vers[key] = 0
            return guard

    def release_guard(
        self,
        slice_key: str,
        epoch_token: int,
        *,
        physical_slot_id: int | None = None,
        data_ptr: int | None = None,
        slice_ver: int | None = None,
    ) -> ExpertSliceGuard:
        """Open a fenced slice guard after authoritative resync matching `epoch_token`."""
        key = str(slice_key)
        tok = int(epoch_token)
        with self._lock:
            prev = self._guards.get(key)
            if prev is None:
                raise AnchorFullSyncRequired(f"unknown_slice_guard:{key}")
            cur_ver = self._slice_vers.get(key, 0)
            if prev.state != SLICE_GUARD_FENCED:
                raise AnchorFullSyncRequired(
                    f"slice_not_fenced:{key}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if tok != prev.epoch_token:
                raise AnchorFullSyncRequired(
                    f"epoch_token_mismatch_on_release:{key}:{tok}!={prev.epoch_token}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if physical_slot_id is not None and int(physical_slot_id) != prev.physical_slot_id:
                raise AnchorFullSyncRequired(
                    f"slot_mutation_on_release_forbidden:{key}:{physical_slot_id}!={prev.physical_slot_id}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if data_ptr is not None and int(data_ptr) != prev.data_ptr:
                raise AnchorFullSyncRequired(
                    f"data_ptr_mutation_on_release_forbidden:{key}:{data_ptr}!={prev.data_ptr}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if slice_ver is not None:
                sv = int(slice_ver)
                if sv < 0:
                    raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
                if sv < cur_ver:
                    raise AnchorFullSyncRequired(
                        f"slice_ver_rewind_on_release:{key}:{sv}<{cur_ver}",
                        worker_ver=cur_ver,
                        target_ver=cur_ver,
                    )
            slot_id = prev.physical_slot_id
            ptr = prev.data_ptr
            self._assert_disjoint_locked(key, physical_slot_id=slot_id, data_ptr=ptr)
            guard = ExpertSliceGuard(
                slice_key=key,
                layer_name=prev.layer_name,
                logical_expert_id=prev.logical_expert_id,
                physical_slot_id=slot_id,
                slice_offset=prev.slice_offset,
                slice_numel=prev.slice_numel,
                epoch_token=prev.epoch_token,
                data_ptr=ptr,
                state=SLICE_GUARD_OPEN,
            )
            self._guards[key] = guard
            if slice_ver is not None:
                self._slice_vers[key] = int(slice_ver)
            return guard

    def compute_layout_signature_v3(
        self,
        layer_names: Iterable[str] | None = None,
        *,
        moe_backend: str | None = None,
        w13_layout_tag: str = "canonical_gate_up",
        process_weights_applied: bool = False,
        slice_keys: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Compute backward-compatible `zdr_layout_v3` signature with per-slice EPLB guards."""
        with self._lock:
            if slice_keys is None:
                keys = sorted(self._guards)
            else:
                keys = sorted({str(k) for k in slice_keys})
                missing = [k for k in keys if k not in self._guards]
                if missing:
                    raise AnchorFullSyncRequired(f"missing_slice_guard:{missing[0]}")
            guard_entries = [self._guards[k].to_dict() for k in keys]
            names = (
                layer_names if layer_names is not None else (g["layer_name"] for g in guard_entries)
            )
            base_sig = compute_layout_signature(
                names,
                moe_backend=moe_backend,
                w13_layout_tag=w13_layout_tag,
                process_weights_applied=process_weights_applied,
            )
            slice_digest_items = [
                (
                    f"{g['slice_key']}:{g['layer_name']}:{g['logical_expert_id']}:"
                    f"{g['physical_slot_id']}:{g['slice_offset']}:{g['slice_numel']}:"
                    f"{g['epoch_token']}:{g['data_ptr']}:{g['state']}"
                )
                for g in guard_entries
            ]
            base_sig["schema_ver"] = SCHEMA_VER_ZDR_V3
            base_sig["slice_guards"] = guard_entries
            base_sig["slice_table_hash"] = _fnv1a64_hex(slice_digest_items)
            return base_sig

    def validate_slice_delta(
        self,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
        advance: bool = True,
    ) -> ExpertSliceGuard:
        """Validate a per-slice delta BEFORE mutation; raises `AnchorFullSyncRequired` on violation."""
        key = str(slice_key)
        tok = int(epoch_token)
        slot_id = int(physical_slot_id)
        ptr = int(data_ptr)
        fv = int(from_ver)
        tv = int(to_ver)
        with self._lock:
            guard = self._guards.get(key)
            if guard is None:
                raise AnchorFullSyncRequired(
                    f"missing_slice_guard:{key}", worker_ver=fv, target_ver=tv
                )
            cur_ver = self._slice_vers.get(key, 0)
            if guard.state != SLICE_GUARD_OPEN:
                raise AnchorFullSyncRequired(
                    f"slice_fenced:{key}", worker_ver=cur_ver, target_ver=tv
                )
            if tok != guard.epoch_token:
                reason = (
                    f"stale_epoch:{key}:{tok}<{guard.epoch_token}"
                    if tok < guard.epoch_token
                    else f"future_epoch:{key}:{tok}>{guard.epoch_token}"
                )
                raise AnchorFullSyncRequired(reason, worker_ver=cur_ver, target_ver=tv)
            if slot_id != guard.physical_slot_id:
                raise AnchorFullSyncRequired(
                    f"physical_slot_drift:{key}:{slot_id}!={guard.physical_slot_id}",
                    worker_ver=cur_ver,
                    target_ver=tv,
                )
            if ptr != guard.data_ptr:
                raise AnchorFullSyncRequired(
                    f"data_ptr_drift:{key}:{ptr}!={guard.data_ptr}",
                    worker_ver=cur_ver,
                    target_ver=tv,
                )
            if fv != cur_ver or tv <= fv:
                raise AnchorFullSyncRequired(
                    f"non_contiguous_slice_ver:{key}:from={fv},to={tv},cur={cur_ver}",
                    worker_ver=cur_ver,
                    target_ver=tv,
                )
            if advance:
                self._slice_vers[key] = tv
            return guard

    def locked_slice_apply(
        self,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
    ) -> _LockedSliceApplyContext:
        """Return a context manager holding `_lock` across validate, mutation, and version advance."""
        return _LockedSliceApplyContext(
            self,
            slice_key,
            epoch_token=epoch_token,
            physical_slot_id=physical_slot_id,
            data_ptr=data_ptr,
            from_ver=from_ver,
            to_ver=to_ver,
        )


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

    def _collect_contiguous_span(self, v_from: int, v_to: int) -> tuple[DeltaRecord, ...]:
        vf = int(v_from)
        vt = int(v_to)
        if vf < 0 or vt < 0 or vf > vt or vt > self.train_ver:
            raise ValueError(
                f"Invalid delta ring version span [{vf}, {vt}] for train_ver={self.train_ver}."
            )
        if vf == vt:
            return ()
        if not self._ring or self._ring[0].from_ver > vf:
            raise AnchorFullSyncRequired("ring_evicted", worker_ver=vf, target_ver=vt)
        seq: list[DeltaRecord] = []
        cursor = vf
        for rec in self._ring:
            if rec.from_ver < cursor:
                continue
            if rec.to_ver > vt:
                break
            if rec.from_ver != cursor or rec.overflow:
                raise AnchorFullSyncRequired(
                    "ring_gap_or_overflow", worker_ver=cursor, target_ver=vt
                )
            seq.append(rec)
            cursor = rec.to_ver
        if cursor != vt:
            raise AnchorFullSyncRequired("ring_incomplete", worker_ver=cursor, target_ver=vt)
        return tuple(seq)

    def rollback_to(
        self,
        target_version: int,
        *,
        current_version: int | None = None,
        target_params: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[SparseTensorDelta, ...]:
        """Return reverse-ordered inverse patches rolling `current_version -> target_version`."""
        cur_v = self.train_ver if current_version is None else int(current_version)
        tgt_v = int(target_version)
        if tgt_v < 0 or cur_v < 0 or tgt_v > cur_v or cur_v > self.train_ver:
            raise ValueError(
                f"Invalid rollback request [{cur_v} -> {tgt_v}] for train_ver={self.train_ver}."
            )
        if tgt_v == cur_v:
            return ()
        span = self._collect_contiguous_span(tgt_v, cur_v)
        inv_patches: list[SparseTensorDelta] = []
        for rec in reversed(span):
            for p in reversed(rec.patches):
                inv_patches.append(invert_sparse_delta(p))
        if target_params is not None:
            for p in inv_patches:
                if p.name not in target_params:
                    raise KeyError(f"Missing target parameter {p.name!r} for rollback.")
                _validate_target_bf16_contig(target_params[p.name], p.name)
                _validate_index_bounds(p.indices_i32, target_params[p.name].numel(), p.name)
            for p in inv_patches:
                tgt = target_params[p.name]
                if p.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
                    apply_signed_ulp_delta_inplace(tgt, p)
                else:
                    apply_xor_delta_inplace(tgt, p)
        return tuple(inv_patches)

    def coalesce_signed_deltas(self, v_from: int, v_to: int) -> CoalescedSignedDeltaResult:
        """Merge contiguous signed Z/65536Z deltas `[v_from, v_to]` without `W_old`."""
        span = self._collect_contiguous_span(v_from, v_to)
        all_patches = [p for rec in span for p in rec.patches]
        return coalesce_signed_delta_patches(all_patches, from_ver=v_from, to_ver=v_to)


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
            elif p.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
                p_uniq, sub_inv = torch.unique(p_inv, sorted=True, return_inverse=True)
                du_i32 = vals_i16.view(torch.uint16).to(torch.int32)
                if int(p_uniq.numel()) != ln:
                    acc = torch.zeros(p_uniq.numel(), dtype=torch.int64, device=dev)
                    acc.scatter_add_(0, sub_inv, du_i32.to(torch.int64))
                    p_inv_eff = p_uniq
                    du_i32 = (acc & _MOD16_MASK).to(torch.int32)
                else:
                    p_inv_eff = p_inv
                cur_u16 = cur.index_select(0, p_inv_eff).view(torch.uint16)
                nxt_i16 = mono_u16_to_bf16_u16(
                    (bf16_to_mono_u16(cur_u16) + du_i32) & _MOD16_MASK
                ).view(torch.int16)
                cur.index_copy_(0, p_inv_eff, nxt_i16)
            else:
                if int(torch.unique(p_inv).numel()) != ln:
                    for i_pos, v_val in zip(p_inv.tolist(), vals_i16.tolist(), strict=True):
                        cur[i_pos] = cur[i_pos] ^ v_val
                else:
                    cur.index_copy_(0, p_inv, cur.index_select(0, p_inv) ^ vals_i16)
        return uniq_idx.to(torch.int32), cur.view(torch.bfloat16)
    # Pure OVERWRITE_U16 without base_weights: union + last-write-wins (zero host sync).
    mode = next(iter(modes))
    if mode != DELTA_MODE_OVERWRITE_U16:
        raise ValueError(
            f"Relative delta patch {name!r} (mode={mode}) requires base_weights to materialize OVERWRITE values."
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
        _validate_index_bounds(idx_i32, tgt.numel(), name)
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
    if patch.delta_mode not in _SGLANG_DELTA_MODES:
        raise ValueError(f"Unsupported delta_mode={patch.delta_mode}")
    _validate_target_bf16_contig(target, patch.name)
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.indices_i32.numel() == 0:
        return 0
    _validate_index_bounds(patch.indices_i32, target.numel(), patch.name)
    idx64 = patch.indices_i32.to(device=target.device, dtype=torch.int64)
    vals_i16 = patch.values_u16.to(device=target.device, dtype=torch.uint16).view(torch.int16)
    # View as int16 because CUDA/ROCm ATen lacks index/index_copy kernels for uint16.
    flat_i16 = target.view(-1).view(torch.int16)
    if patch.delta_mode == DELTA_MODE_XOR_U16:
        if int(torch.unique(idx64).numel()) != int(idx64.numel()):
            for ii, vv in zip(idx64.tolist(), vals_i16.tolist(), strict=True):
                flat_i16[ii] = flat_i16[ii] ^ vv
        else:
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
        if p.delta_mode not in _SGLANG_DELTA_MODES:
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
    if bool(getattr(model, "allow_rocm_bf16x3_router_gemm", False)):
        raise AnchorFullSyncRequired("model_allow_rocm_bf16x3_router_gemm")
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
            if item.delta_mode not in _SGLANG_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={item.delta_mode} for {name!r}")
            _validate_target_bf16_contig(tgt, name)
            _validate_sparse_pair(
                item.indices_i32, item.values_u16, name=name, expected_val_dtype=torch.uint16
            )
            _validate_index_bounds(item.indices_i32, tgt.numel(), name)
            plan.append((tgt, item))
        elif isinstance(item, tuple) and len(item) in (2, 3):
            idx_i32, vals = item[0], item[1]
            mode = int(item[2]) if len(item) == 3 else DELTA_MODE_OVERWRITE_U16
            if mode not in _SGLANG_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={mode} for {name!r}")
            _validate_target_bf16_contig(tgt, name)
            if not isinstance(idx_i32, torch.Tensor) or not isinstance(vals, torch.Tensor):
                raise TypeError(f"Sparse tuple for {name!r} must contain Tensor elements.")
            vals_u16 = _coerce_sparse_vals_u16(vals, name)
            _validate_sparse_pair(idx_i32, vals_u16, name=name, expected_val_dtype=torch.uint16)
            _validate_index_bounds(idx_i32, tgt.numel(), name)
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
        _validate_index_bounds(idx_i32, tgt.numel(), base)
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
    "CoalescedSignedDeltaResult",
    "DELTA_MODE_OVERWRITE_U16",
    "DELTA_MODE_SIGNED_ULP_MOD16",
    "DELTA_MODE_XOR_U16",
    "DeltaRecord",
    "ExpertSliceGuard",
    "REPACKED_MOE_BACKENDS",
    "REPACKED_MOE_LAYOUT",
    "SCHEMA_VER_ZDR_V3",
    "SGLANG_SPARSE_IDX_SUFFIX",
    "SGLANG_SPARSE_VAL_OW_SUFFIX",
    "SGLANG_SPARSE_VAL_XOR_SUFFIX",
    "SLICE_GUARD_FENCED",
    "SLICE_GUARD_OPEN",
    "SliceGuardTable",
    "SparseTensorDelta",
    "VersionedDeltaRing",
    "ZipSRSparseWeightPatch",
    "_UNSAFE_REPACKED_MOE_BACKENDS",
    "apply_signed_ulp_delta_inplace",
    "apply_vllm_sparse_patch",
    "apply_xor_delta_inplace",
    "bf16_to_mono_u16",
    "build_vllm_sparse_patch_payload",
    "build_vllm_sparse_weight_patches",
    "check_sparse_plannable",
    "coalesce_signed_delta_patches",
    "compress_delta_zstd1",
    "compute_layout_signature",
    "compute_signed_ulp_delta",
    "decompress_delta_zstd1",
    "encode_sglang_sparse_named_tensors",
    "invert_signed_delta_mod16",
    "invert_sparse_delta",
    "mono_u16_to_bf16_u16",
    "sglang_zipsr_sparse_weight_loader",
    "validate_sparse_delta_layout",
]
