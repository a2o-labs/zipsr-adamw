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
"""Zero-stall periodic HSDP `dp_replicate` weight-hash patrol (`M3.3`).

Detects silent masterless BF16-SR replica divergence caused by non-associative NCCL
all-reduce rounding over long HSDP runs:
  - Single-pass order-invariant Triton kernel (`triton_bf16_fnv64_hash_kernel`) reading raw
    `uint16`/`uint32` words with position-mixed FNV-1a-64 + SplitMix64 avalanche and
    `tl.atomic_xor` accumulation into a single `int64[1]` device scalar.
  - Exact bit-matching vectorized PyTorch CPU fallback (`compute_tensor_fnv64_xor_ref`).
  - Async 8-byte `dist.all_gather_into_tensor` over `dp_replicate_pg`, logging slot `5`
    (`zipsr/hsdp_hash_drift_flag`) in `ZipSRMonitor` with `on_drift="broadcast_src0" | "warn" | "raise"`.
"""

from __future__ import annotations

import atexit
import warnings
import weakref
from collections.abc import Iterable
from typing import Any, Literal

import torch
import torch.distributed as dist

from .._dtensor import unwrap_local
from ..core.plugin import ParamStepStats, StepContext
from ..kernels.backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, tl, triton
from ..seed import to_signed_i64

_FNV_OFFSET_U64: int = 0xCBF29CE484222325
_FNV_PRIME_U64: int = 0x100000001B3
_IDX_MIX_U64: int = 0x9E3779B97F4A7C15
_SM64_C1_U64: int = 0xBF58476D1CE4E5B9
_SM64_C2_U64: int = 0x94D049BB133111EB

_FNV_OFFSET_I64: int = to_signed_i64(_FNV_OFFSET_U64)
_FNV_PRIME_I64: int = to_signed_i64(_FNV_PRIME_U64)
_IDX_MIX_I64: int = to_signed_i64(_IDX_MIX_U64)
_SM64_C1_I64: int = to_signed_i64(_SM64_C1_U64)
_SM64_C2_I64: int = to_signed_i64(_SM64_C2_U64)


def _splitmix64_u64(x: int) -> int:
    """Compute an independent 64-bit SplitMix64 domain-separation salt (`RT030-12`)."""
    z = (int(x) + _IDX_MIX_U64) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * _SM64_C1_U64) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * _SM64_C2_U64) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _resolve_patrol_tensor(p: torch.Tensor, optimizer: Any | None) -> tuple[torch.Tensor, bool]:
    """Return `(tensor, from_host_weights)` resolving `(0,)` dual/layer-paged params (`RT030-11`)."""
    pl = unwrap_local(p)
    if pl.numel() > 0:
        return pl, False
    for opt_obj in (
        optimizer,
        getattr(optimizer, "base_optimizer", None) if optimizer is not None else None,
    ):
        if opt_obj is None:
            continue
        hw_map = getattr(opt_obj, "host_weights", None)
        if isinstance(hw_map, dict) and p in hw_map:
            hw = hw_map[p]
            if isinstance(hw, torch.Tensor) and hw.numel() > 0:
                return unwrap_local(hw), True
    return pl, False


def _invalidate_fp8_targets_for_optimizer(optimizer: Any | None) -> None:
    if optimizer is None:
        return
    for opt_obj in (optimizer, getattr(optimizer, "base_optimizer", None)):
        if opt_obj is None:
            continue
        reg = getattr(opt_obj, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict):
            for tgt in reg.values():
                tgt.invalidate()


def _lsr_i64(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Logical right-shift on signed `torch.int64` matching unsigned `uint64 >> shift`."""
    mask = (1 << (64 - shift)) - 1
    return torch.bitwise_and(torch.bitwise_right_shift(x, shift), mask)


def _xor_reduce_i64(x: torch.Tensor) -> torch.Tensor:
    """Vectorized order-invariant XOR reduction over a 1D `int64` tensor."""
    cur = x.reshape(-1)
    if cur.numel() == 0:
        return torch.zeros((1,), dtype=torch.int64, device=x.device)
    while cur.numel() > 1:
        n = cur.numel()
        half = n // 2
        acc = torch.bitwise_xor(cur[:half], cur[half : 2 * half])
        if n & 1:
            acc = acc.clone()
            acc[0] = torch.bitwise_xor(acc[0], cur[-1])
        cur = acc
    return cur.reshape(1)


@_triton_jit
def _xor_i64_combine(a, b):
    return a ^ b


@_triton_jit
def triton_bf16_fnv64_hash_kernel(
    data_ptr,
    out_ptr,
    numel_i64,
    param_salt_i64,
    IS_32BIT: tl.constexpr,
    BLOCK: tl.constexpr = 1024,
    CANONICALIZE_SIGNED_ZERO: tl.constexpr = True,
):
    """Single-pass position-mixed FNV-1a-64 + SplitMix64 XOR hash kernel (`atomic_xor`).

    Precondition: callers MUST pass unsigned `uint16`/`uint32` pointers so `to(tl.uint64)`
    zero-extends instead of sign-extending `0x8000` / `0x80000000`.
    """
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < numel_i64.to(tl.int64)

    word = tl.load(data_ptr + offs, mask=mask, other=0).to(tl.uint64)

    if CANONICALIZE_SIGNED_ZERO:
        if IS_32BIT:
            neg_zero_u64 = tl.full((), 0x80000000, dtype=tl.uint64)
        else:
            neg_zero_u64 = tl.full((), 0x8000, dtype=tl.uint64)
        word = tl.where(word == neg_zero_u64, tl.zeros([BLOCK], dtype=tl.uint64), word)

    salt_u64 = param_salt_i64.to(tl.uint64)
    fnv_off = tl.full((), 0xCBF29CE484222325, dtype=tl.uint64)
    fnv_prime = tl.full((), 0x100000001B3, dtype=tl.uint64)
    idx_mix = tl.full((), 0x9E3779B97F4A7C15, dtype=tl.uint64)
    c1 = tl.full((), 0xBF58476D1CE4E5B9, dtype=tl.uint64)
    c2 = tl.full((), 0x94D049BB133111EB, dtype=tl.uint64)

    # RT030-12: XOR independent 64-bit domain-separation salt instead of linear offset addition.
    h = (fnv_off ^ (word ^ (offs.to(tl.uint64) * idx_mix) ^ salt_u64)) * fnv_prime
    h = (h ^ (h >> 30)) * c1
    h = (h ^ (h >> 27)) * c2
    h = h ^ (h >> 31)
    h_masked = tl.where(mask, h, tl.zeros([BLOCK], dtype=tl.uint64))
    blk_xor = tl.reduce(h_masked, axis=0, combine_fn=_xor_i64_combine)
    tl.atomic_xor(out_ptr, blk_xor.to(tl.int64, bitcast=True))


def compute_tensor_fnv64_xor_ref(
    tensor: torch.Tensor,
    *,
    param_salt: int = 0,
    chunk_elems: int = 1_048_576,
    canonicalize_signed_zero: bool = True,
) -> torch.Tensor:
    """Bit-exact vectorized PyTorch fallback matching `triton_bf16_fnv64_hash_kernel`.

    Detects single 1-ULP bit flips AND element swaps (position-mixed by `idx + param_salt`)
    while remaining 100% CTA-order invariant via XOR reduction. When
    `canonicalize_signed_zero=True`, floating-point `-0.0` is canonicalized to `+0.0`
    before hashing (integer tensors are never altered).
    """
    t = unwrap_local(tensor)
    dev = t.device
    if t.numel() == 0:
        return torch.zeros((1,), dtype=torch.int64, device=dev)

    t_flat = (t if t.is_contiguous() else t.contiguous()).reshape(-1)
    is_float = bool(t_flat.is_floating_point())
    es = int(t_flat.element_size())
    fp8_canon_dtypes = tuple(
        dt
        for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
        if dt is not None
    )
    if es == 2:
        raw = t_flat.view(torch.int16)
        mask_val = 0xFFFF
    elif es == 4:
        raw = t_flat.view(torch.int32)
        mask_val = 0xFFFFFFFF
    elif es == 1:
        raw = t_flat.view(torch.uint8)
        mask_val = 0xFF
    elif es == 8:
        raw = t_flat.view(torch.int64)
        mask_val = None
    else:
        raw = t_flat.view(torch.uint8)
        mask_val = 0xFF

    n = int(raw.numel())
    salt_i64 = to_signed_i64(int(param_salt))
    acc = torch.zeros((1,), dtype=torch.int64, device=dev)

    for start in range(0, n, int(chunk_elems)):
        end = min(start + int(chunk_elems), n)
        chunk = raw[start:end]
        word = chunk.to(torch.int64) if mask_val is None else (chunk.to(torch.int64) & mask_val)
        if canonicalize_signed_zero and is_float:
            if es == 2:
                word = torch.where(word == 0x8000, 0, word)
            elif es == 4:
                word = torch.where(word == 0x80000000, 0, word)
            elif es == 8:
                word = torch.where(word == -(1 << 63), 0, word)
            elif es == 1 and t_flat.dtype in fp8_canon_dtypes:
                word = torch.where(word == 0x80, 0, word)
        idx = torch.arange(start, end, dtype=torch.int64, device=dev)

        mixed = torch.bitwise_xor(torch.bitwise_xor(word, idx * _IDX_MIX_I64), salt_i64)
        h = torch.bitwise_xor(mixed, _FNV_OFFSET_I64) * _FNV_PRIME_I64
        h = torch.bitwise_xor(h, _lsr_i64(h, 30)) * _SM64_C1_I64
        h = torch.bitwise_xor(h, _lsr_i64(h, 27)) * _SM64_C2_I64
        h = torch.bitwise_xor(h, _lsr_i64(h, 31))
        acc = torch.bitwise_xor(acc, _xor_reduce_i64(h))
    return acc.reshape(1)


def _compute_tensor_hash(
    tensor: torch.Tensor,
    *,
    param_salt: int,
    use_triton: bool,
    canonicalize_signed_zero: bool = True,
) -> torch.Tensor:
    t = unwrap_local(tensor)
    dev = t.device
    if t.numel() == 0:
        return torch.zeros((1,), dtype=torch.int64, device=dev)
    es = int(t.element_size())
    can_triton = (
        use_triton
        and TRITON_ZIPSR_AVAILABLE
        and dev.type in ("cuda", "xpu")
        and t.is_contiguous()
        and es in (2, 4)
    )
    if not can_triton:
        return compute_tensor_fnv64_xor_ref(
            t,
            param_salt=param_salt,
            canonicalize_signed_zero=canonicalize_signed_zero,
        )
    out = torch.zeros((1,), dtype=torch.int64, device=dev)
    n = int(t.numel())
    raw = t.view(-1).view(torch.uint16 if es == 2 else torch.uint32)
    grid = (triton.cdiv(n, 1024),)
    triton_bf16_fnv64_hash_kernel[grid](
        raw,
        out,
        n,
        to_signed_i64(int(param_salt)),
        IS_32BIT=(es == 4),
        BLOCK=1024,
        CANONICALIZE_SIGNED_ZERO=(bool(canonicalize_signed_zero) and bool(t.is_floating_point())),
        num_warps=4,
    )
    return out


def _iter_opt_state_tensors(optimizer: Any, params: list[torch.Tensor]) -> list[torch.Tensor]:
    if optimizer is None:
        return []
    state = getattr(optimizer, "state", None)
    if not isinstance(state, dict):
        return []
    tensors: list[torch.Tensor] = []
    for p in params:
        st = state.get(p)
        if not isinstance(st, dict):
            continue
        for key in ("m_q", "m_scale", "v_q", "v_scale", "kahan_i8", "expert_steps"):
            val = st.get(key)
            if isinstance(val, torch.Tensor):
                tensors.append(unwrap_local(val))
        for key in ("exp_avg", "exp_avg_sq"):
            val = st.get(key)
            if val is None:
                continue
            loc = unwrap_local(val)
            codes = getattr(loc, "codes", None)
            scale = getattr(loc, "scale", None)
            if isinstance(codes, torch.Tensor) and isinstance(scale, torch.Tensor):
                tensors.append(unwrap_local(codes))
                tensors.append(unwrap_local(scale))
            elif isinstance(loc, torch.Tensor):
                tensors.append(loc)
    return tensors


class HSDPReplicaHashPatrol:
    """Periodic async `dp_replicate` 8-byte hash patrol with drift recovery (`M3.3`)."""

    def __init__(
        self,
        *,
        patrol_interval: int = 100,
        dp_replicate_pg: Any | None = None,
        dp_rep_src0: int | None = None,
        on_drift: Literal["broadcast_src0", "warn", "raise"] = "broadcast_src0",
        include_opt_states: bool = False,
        canonicalize_signed_zero: bool = True,
        sync_check: bool = False,
        monitor: Any | None = None,
        use_triton: bool = True,
    ) -> None:
        if int(patrol_interval) < 0:
            raise ValueError(f"patrol_interval must be >= 0, got {patrol_interval}")
        if on_drift not in ("broadcast_src0", "warn", "raise"):
            raise ValueError(
                f"on_drift must be 'broadcast_src0', 'warn', or 'raise', got {on_drift!r}"
            )
        self.patrol_interval = int(patrol_interval)
        self.dp_replicate_pg = dp_replicate_pg
        self.dp_rep_src0 = dp_rep_src0
        self.on_drift: Literal["broadcast_src0", "warn", "raise"] = on_drift
        self.include_opt_states = bool(include_opt_states)
        self.canonicalize_signed_zero = bool(canonicalize_signed_zero)
        self.sync_check = bool(sync_check)
        self.monitor = monitor
        self.use_triton = bool(use_triton)

        self.drift_count: int = 0
        self.resync_count: int = 0
        self.patrols_run: int = 0
        self._pending_work: Any | None = None
        self._pending_hashes: torch.Tensor | None = None
        self._pending_step: int | None = None
        self._pending_params: list[torch.Tensor] = []
        self._closed: bool = False
        _self_ref = weakref.ref(self)

        def _atexit_close() -> None:
            obj = _self_ref()
            if obj is not None:
                obj.close()

        self._atexit_cb = _atexit_close
        atexit.register(_atexit_close)

    def _resolve_src_rank(self) -> int:
        if self.dp_rep_src0 is not None:
            return int(self.dp_rep_src0)
        if self.dp_replicate_pg is not None and hasattr(dist, "get_global_rank"):
            try:
                return int(dist.get_global_rank(self.dp_replicate_pg, 0))
            except Exception:
                return 0
        return 0

    def compute_local_hash(
        self,
        params: Iterable[torch.Tensor],
        *,
        optimizer: Any | None = None,
    ) -> torch.Tensor:
        """Compute a single `int64[1]` order-invariant XOR hash across all tracked local tensors."""
        param_list = list(params)
        target_dev = torch.device("cpu")
        for p in param_list:
            pl, _from_hw = _resolve_patrol_tensor(p, optimizer)
            if pl.numel() > 0:
                target_dev = pl.device
                break

        total_hash = torch.zeros((1,), dtype=torch.int64, device=target_dev)
        for p_idx, p in enumerate(param_list):
            pl, _from_hw = _resolve_patrol_tensor(p, optimizer)
            p_salt = _splitmix64_u64((p_idx + 1) * _IDX_MIX_U64)
            h = _compute_tensor_hash(
                pl,
                param_salt=p_salt,
                use_triton=self.use_triton,
                canonicalize_signed_zero=self.canonicalize_signed_zero,
            )
            total_hash = torch.bitwise_xor(total_hash, h.to(device=target_dev))

        if self.include_opt_states and optimizer is not None:
            for s_idx, st_t in enumerate(_iter_opt_state_tensors(optimizer, param_list)):
                s_salt = _splitmix64_u64(((1_000_003 + s_idx) * _IDX_MIX_U64) ^ 0xA5A5A5A5A5A5A5A5)
                h = _compute_tensor_hash(
                    st_t,
                    param_salt=s_salt,
                    use_triton=self.use_triton,
                    canonicalize_signed_zero=self.canonicalize_signed_zero,
                )
                total_hash = torch.bitwise_xor(total_hash, h.to(device=target_dev))
        return total_hash.reshape(1)

    def _finalize_pending(
        self,
        params: list[torch.Tensor],
        *,
        optimizer: Any | None = None,
    ) -> dict[str, Any]:
        if self._pending_work is None or self._pending_hashes is None:
            return {
                "checked": False,
                "step": None,
                "drift_detected": False,
                "drifted_ranks": [],
                "resynced": False,
            }

        work = self._pending_work
        hashes = self._pending_hashes
        chk_step = self._pending_step
        tracked = self._pending_params if self._pending_params else params
        self._pending_work = None
        self._pending_hashes = None
        self._pending_step = None
        self._pending_params = []

        work.wait()
        has_drift_t = (hashes != hashes[0]).any()
        drift_flag_f32 = has_drift_t.to(dtype=torch.float32)
        if self.monitor is not None and getattr(self.monitor, "enabled", True):
            try:
                self.monitor.record_metrics(hsdp_hash_drift_flag=drift_flag_f32, step=chk_step)
            except TypeError:
                self.monitor.record_metrics(hsdp_hash_drift_flag=drift_flag_f32)

        drift_detected = bool(has_drift_t.item())
        drifted_ranks: list[int] = []
        resynced = False
        if drift_detected:
            self.drift_count += 1
            ref_h = int(hashes[0].item())
            drifted_ranks = [i for i, v in enumerate(hashes.tolist()) if int(v) != ref_h]
            if self.on_drift == "raise":
                raise RuntimeError(
                    f"HSDPReplicaHashPatrol detected replica weight drift at step={chk_step} "
                    f"across dp_replicate group indices {drifted_ranks} (hashes={hashes.tolist()})."
                )
            if self.on_drift == "warn":
                warnings.warn(
                    f"HSDPReplicaHashPatrol detected replica weight drift at step={chk_step} "
                    f"across dp_replicate group indices {drifted_ranks}.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                src_rank = self._resolve_src_rank()
                try:
                    pg_backend = str(dist.get_backend(self.dp_replicate_pg)).lower()
                except Exception:
                    pg_backend = ""
                stage_nccl = pg_backend == "nccl" and torch.cuda.is_available()
                stage_dev = (
                    torch.device("cuda", torch.cuda.current_device()) if stage_nccl else None
                )

                def _bcast_safe(t: torch.Tensor) -> None:
                    if stage_dev is not None and t.device.type == "cpu":
                        tmp = t.to(device=stage_dev)
                        dist.broadcast(tmp, src=src_rank, group=self.dp_replicate_pg)
                        t.copy_(tmp.to(device="cpu"))
                    else:
                        dist.broadcast(t, src=src_rank, group=self.dp_replicate_pg)

                for p in tracked:
                    p_sync, _from_hw = _resolve_patrol_tensor(p, optimizer)
                    _bcast_safe(p_sync)
                if optimizer is not None:
                    for opt_obj in (optimizer, getattr(optimizer, "base_optimizer", None)):
                        lru = getattr(opt_obj, "_lru_cache", None) if opt_obj is not None else None
                        if lru is not None and hasattr(lru, "clear"):
                            lru.clear()
                if self.include_opt_states and optimizer is not None:
                    for st_t in _iter_opt_state_tensors(optimizer, tracked):
                        _bcast_safe(st_t)
                elif optimizer is not None:
                    # RT030-11: clear stale Kahan residuals when syncing weights only.
                    for opt_obj in (optimizer, getattr(optimizer, "base_optimizer", None)):
                        st_map = getattr(opt_obj, "state", None) if opt_obj is not None else None
                        if isinstance(st_map, dict):
                            for p in tracked:
                                st = st_map.get(p)
                                if isinstance(st, dict) and isinstance(
                                    st.get("kahan_i8"), torch.Tensor
                                ):
                                    unwrap_local(st["kahan_i8"]).zero_()
                _invalidate_fp8_targets_for_optimizer(optimizer)
                self.resync_count += 1
                resynced = True

        return {
            "checked": True,
            "step": chk_step,
            "drift_detected": drift_detected,
            "drifted_ranks": drifted_ranks,
            "resynced": resynced,
            "hashes": hashes.detach().clone(),
        }

    name: str = "hsdp_replica_hash_patrol"

    def on_attach(self, optimizer: Any) -> None:
        del optimizer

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
        if self._closed:
            return
        params = [p for g in getattr(optimizer, "param_groups", ()) for p in g.get("params", ())]
        self.step_patrol(step_ctx.step, params, optimizer=optimizer)

    def state_dict(self) -> dict[str, Any]:
        return {
            "patrol_interval": self.patrol_interval,
            "on_drift": self.on_drift,
            "drift_count": self.drift_count,
            "resync_count": self.resync_count,
            "patrols_run": self.patrols_run,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "patrol_interval" in state:
            self.patrol_interval = int(state["patrol_interval"])
        if "on_drift" in state:
            mode = str(state["on_drift"])
            if mode not in ("broadcast_src0", "warn", "raise"):
                raise ValueError(f"Invalid on_drift={mode!r}")
            self.on_drift = mode  # type: ignore[assignment]
        if "drift_count" in state:
            self.drift_count = int(state["drift_count"])
        if "resync_count" in state:
            self.resync_count = int(state["resync_count"])
        if "patrols_run" in state:
            self.patrols_run = int(state["patrols_run"])

    def on_detach(self, optimizer: Any) -> None:
        if not self._closed:
            params = [
                p for g in getattr(optimizer, "param_groups", ()) for p in g.get("params", ())
            ]
            self._finalize_pending(params, optimizer=optimizer)

    def close(self) -> None:
        """Join any un-drained async patrol collective before process-group teardown (`RT030-11`)."""
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass
        work = self._pending_work
        self._pending_work = None
        self._pending_hashes = None
        self._pending_step = None
        self._pending_params = []
        if work is not None:
            try:
                work.wait()
            except Exception:
                pass

    def flush_pending(
        self,
        params: Iterable[torch.Tensor],
        *,
        optimizer: Any | None = None,
    ) -> dict[str, Any]:
        """Synchronously wait on and resolve any in-flight async patrol check."""
        if self._closed:
            raise RuntimeError("HSDPReplicaHashPatrol is closed.")
        return self._finalize_pending(list(params), optimizer=optimizer)

    def step_patrol(
        self,
        step: int,
        params: Iterable[torch.Tensor],
        *,
        optimizer: Any | None = None,
    ) -> dict[str, Any]:
        """Drain prior async check (if any) and launch an 8-byte patrol on `patrol_interval`."""
        if self._closed:
            raise RuntimeError("HSDPReplicaHashPatrol is closed.")
        param_list = list(params)
        prior = self._finalize_pending(param_list, optimizer=optimizer)
        if self.patrol_interval <= 0 or (int(step) % self.patrol_interval) != 0:
            return prior

        if self.dp_replicate_pg is None or not (dist.is_available() and dist.is_initialized()):
            return prior
        ws = dist.get_world_size(self.dp_replicate_pg)
        if ws <= 1:
            return prior

        local_hash = self.compute_local_hash(param_list, optimizer=optimizer)
        hashes_buf = torch.empty((ws,), dtype=torch.int64, device=local_hash.device)
        work = dist.all_gather_into_tensor(
            hashes_buf, local_hash, group=self.dp_replicate_pg, async_op=True
        )
        self._pending_work = work
        self._pending_hashes = hashes_buf
        self._pending_step = int(step)
        self._pending_params = param_list
        self.patrols_run += 1

        if self.sync_check:
            return self._finalize_pending(param_list, optimizer=optimizer)
        return {
            "checked": prior["checked"],
            "checked_step": prior.get("step"),
            "launched": True,
            "step": int(step),
            "drift_detected": prior["drift_detected"],
            "drifted_ranks": prior["drifted_ranks"],
            "resynced": prior["resynced"],
        }


__all__ = [
    "HSDPReplicaHashPatrol",
    "compute_tensor_fnv64_xor_ref",
    "triton_bf16_fnv64_hash_kernel",
]
