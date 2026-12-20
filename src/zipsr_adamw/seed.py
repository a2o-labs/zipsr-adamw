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
"""Deterministic full 64-bit SR seed derivation for single-GPU, DDP, and HSDP/TP/EP meshes."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from typing import Any

_U64_MASK = 0xFFFFFFFFFFFFFFFF
_U32_MASK = 0xFFFFFFFF


def split_seed64_to_u32_pair(seed64: int) -> tuple[int, int]:
    """Split a 64-bit seed into `(seed_lo, seed_hi)` unsigned 32-bit key words."""
    s = int(seed64) & _U64_MASK
    return int(s & _U32_MASK), int((s >> 32) & _U32_MASK)


def to_signed_i64(seed64: int) -> int:
    """Reinterpret an unsigned 64-bit seed as signed `int64` for ATen / `torch.library`."""
    s = int(seed64) & _U64_MASK
    return s - (1 << 64) if s >= (1 << 63) else s


def fold_seed_to_i32(seed64: int) -> int:
    """Legacy 31-bit helper retained only for backwards API compatibility.

    WARNING: prefer full 64-bit `compute_ddp_sr_step_seed` / `derive_hsdp_sr_seed` to avoid
    birthday collisions after ~55,000 draws.
    """
    s = int(seed64) & _U64_MASK
    return int((s ^ (s >> 32)) & 0x7FFFFFFF)


def compute_ddp_sr_step_seed(
    step: int,
    param_idx: int,
    *,
    rank: int = 0,
    sharded_optimizer: bool = False,
) -> int:
    """Compute a deterministic full 64-bit stochastic-rounding seed for DDP or sharded optimizers.

    Preserves all 64 bits of entropy (`k1 = (seed >> 32)` populated) so the 50% birthday
    collision threshold is ~5.1e9 draws. When `sharded_optimizer=False`, `rank` is excluded
    so replicated optimizer states draw bit-identical Philox streams across all DDP ranks.
    """
    eff_rank = int(rank) if sharded_optimizer else 0
    payload = struct.pack("<qqq", int(step), int(param_idx), eff_rank)
    digest = hashlib.blake2b(payload, digest_size=8, person=b"zipsr-ddp-v2").digest()
    return int(struct.unpack("<Q", digest)[0])


def derive_hsdp_sr_seed(
    global_seed: int,
    step: int,
    canonical_fqn: str,
    shard_coord_tuple: Sequence[int] = (),
) -> int:
    """Derive a deterministic full 64-bit SR seed for HSDP / FSDP2 / TP / EP topologies.

    Uses stdlib `blake2b` (64-bit digest, independent of `PYTHONHASHSEED`) over
    `(global_seed, canonical_fqn, shard_coord_tuple, step)`. Pass `0` in
    `shard_coord_tuple` for `Replicate` mesh dimensions and `mesh.get_local_rank(dim)`
    for `Shard` dimensions so replicated owners stay bit-identical while distinct
    shards receive statistically independent streams.
    """
    coords = tuple(int(c) for c in shard_coord_tuple)
    fqn_bytes = str(canonical_fqn).encode("utf-8")
    h = hashlib.blake2b(digest_size=8, person=b"zipsr-hsdp-v1")
    h.update(struct.pack("<qqI", int(global_seed), int(step), len(fqn_bytes)))
    h.update(fqn_bytes)
    h.update(struct.pack("<I", len(coords)))
    if coords:
        h.update(struct.pack(f"<{len(coords)}q", *coords))
    return int(struct.unpack("<Q", h.digest())[0])


def extract_dtensor_shard_coord(param: Any) -> tuple[int, ...]:
    """Extract canonical mesh coordinate tuple from a `DTensor`-like parameter.

    - `Shard` (including FSDP2+TP `_StridedShard`) maps to `mesh.get_local_rank(dim)` via `is_shard()`.
    - `Replicate` maps to `0` so replicas share identical SR noise.
    - `Partial` raises `RuntimeError` because weights must be reduced before stepping.
    - Plain `torch.Tensor` parameters return `()`.
    """
    mesh = getattr(param, "device_mesh", None)
    placements = getattr(param, "placements", None)
    if mesh is None or placements is None:
        return ()

    coords: list[int] = []
    for dim_idx, placement in enumerate(placements):
        cls_name = type(placement).__name__
        is_partial = (
            bool(placement.is_partial())
            if hasattr(placement, "is_partial")
            else cls_name == "Partial"
        )
        if is_partial:
            raise RuntimeError(
                f"Cannot derive SR seed for parameter with Partial placement at mesh dim {dim_idx}"
            )
        is_shard = (
            bool(placement.is_shard())
            if hasattr(placement, "is_shard")
            else cls_name in ("Shard", "_StridedShard")
        )
        is_rep = (
            bool(placement.is_replicate())
            if hasattr(placement, "is_replicate")
            else cls_name == "Replicate"
        )
        if is_shard:
            if hasattr(mesh, "get_local_rank"):
                coords.append(int(mesh.get_local_rank(dim_idx)))
            elif hasattr(mesh, "get_coordinate"):
                coord = mesh.get_coordinate()
                coords.append(int(coord[dim_idx]) if coord is not None else 0)
            else:
                coords.append(0)
        elif is_rep:
            coords.append(0)
        else:
            coords.append(0)
    return tuple(coords)
