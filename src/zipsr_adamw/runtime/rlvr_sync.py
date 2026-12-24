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
"""Zero-copy BF16 weight sync bridge for vLLM V1 and SGLang RLVR/GRPO loops.

Zero hard dependencies on `vllm` or `sglang`: optional engine/process-group imports happen
lazily inside runtime methods only.

Key properties:
  - Native BF16 ZipSR weights (`theta_t == q_t`) push **zero-copy** (no cast kernel or temp buffer).
  - Promoted FP32 tensors (`Emb32` / `LN32` — `~14.3%–15.2%` of params on 152k-vocab models such
    as `Qwen2.5-1.5B/7B`) cast via **unbiased deterministic Philox-7 stochastic rounding**
    (`sr_cast_fp32_to_bf16`) by default (`fp32_cast_mode="sr"`).
  - Tied `lm_head` pointer deduplication (`seen_ptrs`), FSDP2 layer-by-layer unshard/reshard,
    and fused/per-expert 3D MoE weight mapping (`default_moe_weight_mapper`).
"""

from __future__ import annotations

import contextlib
import inspect
import re
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal

import torch
import torch.nn as nn

from .._dtensor import unwrap_local as _unwrap_local
from ..core.runtime_meta import get_expert_pager, get_layer_pager, get_logical_shape
from ..kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    tl,
    triton,
    triton_launch_kwargs,
)
from ..kernels.philox_sr import (
    _fp32_to_bf16_sr_u16_triton,
    _philox4x32_scalar_hi,
)
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32
from ..seed import derive_hsdp_sr_seed, to_signed_i64
from .delta_sync import (
    _UNSAFE_REPACKED_MOE_BACKENDS,
    compute_layout_signature,
    validate_sparse_delta_layout,
)
from .tensor_bucket import (
    FlattenedTensorMetadata,
    ZipSRFlattenedTensorBucket,
    pack_flattened_bucket_payloads,
)

_VALID_BACKENDS: tuple[str, ...] = ("vllm_v1", "sglang")
_VALID_TRANSPORTS: tuple[str, ...] = ("auto", "colocate_ipc", "nccl_bucketed")
_VALID_CAST_MODES: tuple[str, ...] = ("sr", "rtn")
_SR_CAST_BLOCK: int = 1024

_MOE_GATE_UP_RE = re.compile(
    r"^(?P<prefix>.*?)(?:\.experts)?\.(?:gate_up_proj|w13(?:_weight|\.weight)?)$"
)
_MOE_DOWN_RE = re.compile(r"^(?P<prefix>.*?)(?:\.experts)?\.(?:down_proj|w2(?:_weight|\.weight)?)$")


@_triton_jit
def _sr_cast_fp32_to_bf16_triton_kernel(
    in_ptr,
    out_ptr,
    numel_i64,
    base_seed_i64,
    step_counter_i64,
    N_ROUNDS: tl.constexpr,
    BLOCK: tl.constexpr = 1024,
):
    """Single-pass zero-temp-buffer fused FP32 -> BF16 Philox-4x32 SR cast (64-bit offsets)."""
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs_i64 = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs_i64 < numel_i64.to(tl.int64)
    seed_u64 = tl.full((), base_seed_i64, dtype=tl.int64).to(tl.uint64)
    step_u64 = tl.full((), step_counter_i64, dtype=tl.int64).to(tl.uint64)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    x_f32 = tl.load(in_ptr + offs_i64, mask=mask, other=0.0).to(tl.float32)
    c0_vec = (offs_i64 & 0xFFFFFFFF).to(tl.uint32)
    c1_scalar = ((tile_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    ctr0, _c1, _c2, _c3 = _philox4x32_scalar_hi(
        seed_u64,
        c0_vec,
        c1_scalar,
        c2_scalar,
        c3_scalar,
        N_ROUNDS=N_ROUNDS,
        VEC_LEN=BLOCK,
    )
    r16 = ctr0 & 0xFFFF
    y_bf16 = _fp32_to_bf16_sr_u16_triton(x_f32, r16)
    tl.store(out_ptr + offs_i64, y_bf16, mask=mask)


def _pack_step_shard_counter(step: int, shard_index: int) -> int:
    return ((int(step) & 0xFFFFFFFF) << 32) | (int(shard_index) & 0xFFFFFFFF)


def sr_cast_fp32_to_bf16(
    tensor: torch.Tensor,
    *,
    seed: int = 0,
    step: int = 0,
    shard_index: int = 0,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_fused_triton: bool = True,
) -> torch.Tensor:
    """Unbiased deterministic Philox-4x32-7 FP32 -> BF16 stochastic rounding cast.

    Packs `(step, shard_index)` into the 64-bit counter `((step & 0xFFFFFFFF) << 32) | (shard_index & 0xFFFFFFFF)`.
    Uses a single-pass zero-temp-buffer fused Triton kernel on CUDA/ROCm/XPU when available,
    falling back to a bit-identical pure-PyTorch reference on CPU or when `use_fused_triton=False`.
    """
    if tensor.dtype == torch.bfloat16:
        return tensor
    x = tensor.detach().to(dtype=torch.float32).contiguous()
    numel = x.numel()
    if numel == 0:
        return torch.empty(tensor.shape, dtype=torch.bfloat16, device=tensor.device)
    step_counter = _pack_step_shard_counter(step, shard_index)
    if use_fused_triton and TRITON_ZIPSR_AVAILABLE and x.device.type in ("cuda", "xpu"):
        out = torch.empty(tensor.shape, dtype=torch.bfloat16, device=x.device)
        grid = (triton.cdiv(numel, _SR_CAST_BLOCK),)
        lk = triton_launch_kwargs(x.device, kernel_fn=_sr_cast_fp32_to_bf16_triton_kernel)
        _sr_cast_fp32_to_bf16_triton_kernel[grid](
            x,
            out,
            int(numel),
            to_signed_i64(int(seed)),
            to_signed_i64(step_counter),
            N_ROUNDS=int(philox_rounds),
            BLOCK=_SR_CAST_BLOCK,
            **lk,
        )
        return out
    offsets = torch.arange(numel, dtype=torch.int64, device=x.device)
    ctr0, _c1, _c2, _c3 = philox4x32(
        int(seed),
        offsets,
        step_counter=step_counter,
        n_rounds=int(philox_rounds),
    )
    r16 = ctr0 & 0xFFFF
    return fp32_to_bf16_sr_u16(x.reshape(-1), r16).view(tensor.shape)


def default_moe_weight_mapper(
    name: str,
    tensor: torch.Tensor,
    *,
    target_layout: Literal["fused", "per_expert"] = "fused",
) -> list[tuple[str, torch.Tensor]]:
    """Map 3D (`[E, 2F, D]` / `[E, D, F]`) or 4D (`[E, 2, F, D]`) grouped MoE tensors."""
    if target_layout not in ("fused", "per_expert"):
        raise ValueError(f"target_layout must be 'fused' or 'per_expert', got {target_layout!r}")
    if tensor.ndim not in (3, 4):
        return [(name, tensor)]

    m_gu = _MOE_GATE_UP_RE.match(name)
    if m_gu is not None:
        prefix = m_gu.group("prefix")
        base = f"{prefix}.experts" if prefix else "experts"
        if tensor.ndim == 4:
            if tensor.shape[1] != 2:
                raise ValueError(
                    f"Expected 4D gate_up dim 1 == 2 for {name!r}, got shape {tuple(tensor.shape)}"
                )
            if target_layout == "fused":
                flat_gu = tensor.reshape(tensor.shape[0], 2 * tensor.shape[2], tensor.shape[3])
                return [(f"{base}.w13_weight", flat_gu)]
            out4: list[tuple[str, torch.Tensor]] = []
            for e in range(tensor.shape[0]):
                out4.append((f"{base}.{e}.gate_proj.weight", tensor[e, 0]))
                out4.append((f"{base}.{e}.up_proj.weight", tensor[e, 1]))
            return out4
        if target_layout == "fused":
            return [(f"{base}.w13_weight", tensor)]
        num_e = tensor.shape[0]
        two_f = tensor.shape[1]
        if two_f % 2 != 0:
            raise ValueError(
                f"Expected even fused gate_up dim 1 for {name!r}, got shape {tuple(tensor.shape)}"
            )
        half = two_f // 2
        out: list[tuple[str, torch.Tensor]] = []
        for e in range(num_e):
            out.append((f"{base}.{e}.gate_proj.weight", tensor[e, :half]))
            out.append((f"{base}.{e}.up_proj.weight", tensor[e, half:]))
        return out

    m_dn = _MOE_DOWN_RE.match(name)
    if m_dn is not None:
        if tensor.ndim == 4:
            raise ValueError(
                f"Expected 3D down_proj/w2 tensor for {name!r}, got invalid 4D shape {tuple(tensor.shape)}"
            )
        prefix = m_dn.group("prefix")
        base = f"{prefix}.experts" if prefix else "experts"
        if target_layout == "fused":
            return [(f"{base}.w2_weight", tensor)]
        num_e = tensor.shape[0]
        return [(f"{base}.{e}.down_proj.weight", tensor[e]) for e in range(num_e)]

    return [(name, tensor)]


@contextlib.contextmanager
def _maybe_unshard_module(module: nn.Module) -> Iterator[None]:
    unshard = getattr(module, "unshard", None)
    reshard = getattr(module, "reshard", None)
    if callable(unshard) and callable(reshard):
        unshard()
        try:
            yield
        finally:
            reshard()
    else:
        yield


def _storage_ptr(t: torch.Tensor) -> int:
    tl = _unwrap_local(t)
    return int(tl.untyped_storage().data_ptr()) + int(tl.storage_offset() * tl.element_size())


def _is_fsdp_duck(module: nn.Module) -> bool:
    return callable(getattr(module, "unshard", None)) and callable(getattr(module, "reshard", None))


def _unwrap_global(t: torch.Tensor) -> torch.Tensor:
    if hasattr(t, "full_tensor"):
        return t.full_tensor()
    return t


def _sync_accelerator_stream() -> None:
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()
    elif hasattr(torch, "accelerator") and callable(
        getattr(torch.accelerator, "is_available", None)
    ):
        try:
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
        except Exception:
            pass


def _iter_fsdp_scopes(
    model: nn.Module,
    *,
    fsdp2_layerwise_unshard: bool,
) -> Iterator[tuple[bool, list[tuple[str, torch.Tensor]]]]:
    """Yield `(in_fsdp_layer, named_params)` keeping each child FSDP2 layer unsharded across the body.

    Tracks covered parameters by canonical FQN (`covered_names`) rather than ephemeral
    `id(p_unsharded)` because PyTorch FSDP2 swaps parameter identities back on `reshard()`.
    """
    if not fsdp2_layerwise_unshard:
        yield False, list(model.named_parameters())
        return

    # Collect leaf-most FSDP modules (avoid double-wrapping nested root+child simultaneously).
    fsdp_layers: list[tuple[str, nn.Module]] = []
    for m_name, mod in model.named_modules():
        if not _is_fsdp_duck(mod):
            continue
        has_fsdp_child = any(child is not mod and _is_fsdp_duck(child) for child in mod.modules())
        if not has_fsdp_child:
            fsdp_layers.append((m_name, mod))

    if not fsdp_layers:
        yield False, list(model.named_parameters())
        return

    covered_names: set[str] = set()
    for m_name, mod in fsdp_layers:
        with _maybe_unshard_module(mod):
            scope_items: list[tuple[str, torch.Tensor]] = []
            for p_name, p in mod.named_parameters():
                full_name = f"{m_name}.{p_name}" if m_name else p_name
                covered_names.add(full_name)
                scope_items.append((full_name, p))
            yield True, scope_items

    # Emit remaining root / non-FSDP parameters strictly excluding already-pushed leaf FQNs.
    rem: list[tuple[str, torch.Tensor]] = [
        (full_name, p)
        for full_name, p in model.named_parameters()
        if full_name not in covered_names
    ]
    if rem:
        yield False, rem


class ZipSRWeightSync:
    """Push live ZipSR weights to vLLM V1 or SGLang rollout engines (zero-copy BF16 + SR FP32)."""

    def __init__(
        self,
        model: nn.Module,
        engine: Any,
        *,
        backend: Literal["vllm_v1", "sglang"] = "vllm_v1",
        transport: Literal["auto", "colocate_ipc", "nccl_bucketed"] = "auto",
        bucket_mb: int = 256,
        target_dtype: torch.dtype = torch.bfloat16,
        fsdp2_layerwise_unshard: bool = True,
        fp32_cast_mode: Literal["sr", "rtn"] = "sr",
        moe_name_mapper: Callable[[str, torch.Tensor], Iterable[tuple[str, torch.Tensor]]]
        | None = None,
        verify_finite: bool = False,
        seed: int = 0,
        shard_index: int = 0,
        use_fused_triton: bool = True,
        strict_engine: bool = False,
        use_flattened_bucket: bool = True,
        moe_backend: str | None = None,
        w13_layout_tag: str = "canonical_gate_up",
        process_weights_applied: bool = False,
    ) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {_VALID_BACKENDS}")
        if transport not in _VALID_TRANSPORTS:
            raise ValueError(
                f"Unsupported transport={transport!r}; expected one of {_VALID_TRANSPORTS}"
            )
        if fp32_cast_mode not in _VALID_CAST_MODES:
            raise ValueError(
                f"Unsupported fp32_cast_mode={fp32_cast_mode!r}; expected one of {_VALID_CAST_MODES}"
            )
        if int(bucket_mb) <= 0:
            raise ValueError(f"bucket_mb must be positive, got {bucket_mb}")

        self.model = model
        self.engine = engine
        self.backend: Literal["vllm_v1", "sglang"] = backend
        self.bucket_mb = int(bucket_mb)
        self.bucket_bytes = self.bucket_mb * 1024 * 1024
        self.target_dtype = target_dtype
        self.fsdp2_layerwise_unshard = bool(fsdp2_layerwise_unshard)
        self.fp32_cast_mode: Literal["sr", "rtn"] = fp32_cast_mode
        self.moe_name_mapper = moe_name_mapper
        self.verify_finite = bool(verify_finite)
        self.seed = int(seed)
        self.shard_index = int(shard_index)
        self.use_fused_triton = bool(use_fused_triton)
        self.strict_engine = bool(strict_engine)
        self.use_flattened_bucket = bool(use_flattened_bucket)
        self.moe_backend: str | None = (
            None if moe_backend is None else (str(moe_backend).strip().upper() or None)
        )
        self.w13_layout_tag: str = str(w13_layout_tag).strip() or "canonical_gate_up"
        self.process_weights_applied: bool = bool(process_weights_applied)
        self._sync_step: int = 0
        self._group: Any | None = None
        self._group_name: str = "zipsr_sync"
        self._weight_transfer_engine: Any | None = None

        if transport == "auto":
            self.transport: Literal["colocate_ipc", "nccl_bucketed"] = self._infer_transport()
        else:
            self.transport = transport

    def _infer_transport(self) -> Literal["colocate_ipc", "nccl_bucketed"]:
        if self.backend == "vllm_v1":
            if hasattr(self.engine, "model_runner") or hasattr(self.engine, "llm_engine"):
                return "colocate_ipc"
            return "nccl_bucketed"
        if hasattr(self.engine, "update_weights_from_tensor"):
            return "colocate_ipc"
        return "nccl_bucketed"

    def _unwrap_engine(self) -> Any:
        return getattr(self.engine, "llm_engine", self.engine)

    def _sglang_num_ranks(self) -> int:
        eng = self._unwrap_engine()
        sa = getattr(self.engine, "server_args", None) or getattr(eng, "server_args", None)
        if sa is None:
            return 1
        tp = int(getattr(sa, "tp_size", 1) or 1)
        pp = int(getattr(sa, "pp_size", 1) or 1)
        return max(1, tp * pp)

    def _vllm_wt_attr(self, attr: str) -> Any | None:
        eng = self._unwrap_engine()
        for obj in (self._weight_transfer_engine, self.engine, eng):
            fn = getattr(obj, attr, None) if obj is not None else None
            if callable(fn):
                return fn
        return None

    @staticmethod
    def _wrap_pynccl_if_needed(pg: Any | None, backend: str) -> Any | None:
        if pg is None or callable(getattr(pg, "broadcast", None)):
            return pg
        cls: Any | None = None
        try:
            if backend == "vllm_v1":
                from vllm.distributed.device_communicators.pynccl import (
                    PyNcclCommunicator as _VPynccl,
                )

                cls = _VPynccl
            else:
                from sglang.srt.distributed.device_communicators.pynccl import (
                    PyNcclCommunicator as _SPynccl,
                )

                cls = _SPynccl
        except ImportError:
            return pg
        dev: Any = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        try:
            comm = cls(group=pg, device=dev)
        except Exception:
            return pg
        return comm if callable(getattr(comm, "broadcast", None)) else pg

    def init_group(
        self,
        *,
        master_addr: str = "127.0.0.1",
        master_port: int = 29550,
        world_size: int = 2,
        rank_offset: int = 1,
        group_name: str = "zipsr_sync",
    ) -> None:
        """Initialize NCCL / stateless weight update process group for split-GPU sync."""
        self._group_name = str(group_name)
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            init_wt = getattr(self.engine, "init_weight_transfer_engine", None) or getattr(
                eng, "init_weight_transfer_engine", None
            )
            if callable(init_wt):
                cfg = {
                    "backend": "nccl",
                    "master_address": master_addr,
                    "master_port": int(master_port),
                    "rank_offset": int(rank_offset),
                    "world_size": int(world_size),
                    "group_name": self._group_name,
                }
                try:
                    sig = inspect.signature(init_wt)
                    pos_params = [
                        p
                        for p in sig.parameters.values()
                        if p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        )
                    ]
                    if len(pos_params) == 1 and "master_address" not in sig.parameters:
                        wt_res = init_wt(cfg)
                    else:
                        wt_res = init_wt(**{k: v for k, v in cfg.items() if k in sig.parameters})
                except (TypeError, ValueError):
                    wt_res = init_wt(cfg)
                if wt_res is not None:
                    self._weight_transfer_engine = wt_res
            else:
                rpc_fn = getattr(self.engine, "collective_rpc", None) or getattr(
                    eng, "collective_rpc", None
                )
                if callable(rpc_fn):
                    rpc_fn(
                        "init_weight_update_group",
                        args=(master_addr, int(master_port), int(rank_offset), int(world_size)),
                    )
            try:
                from vllm.distributed.utils import (
                    StatelessProcessGroup,
                )

                pg = StatelessProcessGroup.create(
                    host=master_addr,
                    port=int(master_port),
                    rank=0,
                    world_size=int(world_size),
                )
                self._group = self._wrap_pynccl_if_needed(pg, "vllm_v1")
            except ImportError:
                self._group = None
        else:
            init_fn = getattr(self.engine, "init_weights_update_group", None) or getattr(
                eng, "init_weights_update_group", None
            )
            if callable(init_fn):
                init_fn(
                    master_address=master_addr,
                    master_port=int(master_port),
                    rank_offset=int(rank_offset),
                    world_size=int(world_size),
                    group_name=self._group_name,
                    backend="nccl",
                )
            # StatelessProcessGroup is metadata-only; wrap with PyNcclCommunicator when available.
            try:
                from sglang.srt.distributed.utils import (
                    StatelessProcessGroup as _SGPG,
                )

                pg = _SGPG.create(
                    host=master_addr,
                    port=int(master_port),
                    rank=0,
                    world_size=int(world_size),
                )
                self._group = self._wrap_pynccl_if_needed(pg, "sglang")
            except Exception:
                try:
                    from vllm.distributed.utils import (
                        StatelessProcessGroup as _VPG,
                    )

                    pg = _VPG.create(
                        host=master_addr,
                        port=int(master_port),
                        rank=0,
                        world_size=int(world_size),
                    )
                    self._group = self._wrap_pynccl_if_needed(pg, "sglang")
                except Exception:
                    self._group = None

    def sleep_rollout(self, *, level: int = 1) -> None:
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            fn = getattr(self.engine, "sleep", None) or getattr(eng, "sleep", None)
            if callable(fn):
                fn(level=int(level))
        else:
            fn = getattr(self.engine, "release_memory_occupation", None) or getattr(
                eng, "release_memory_occupation", None
            )
            if callable(fn):
                fn(tags=["kv_cache", "weights"])

    def wake_rollout(self, *, tags: list[str] | None = None) -> None:
        eff_tags = list(tags) if tags is not None else ["weights", "kv_cache"]
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            fn = getattr(self.engine, "wake_up", None) or getattr(eng, "wake_up", None)
            if callable(fn):
                fn(tags=eff_tags)
        else:
            fn = getattr(self.engine, "resume_memory_occupation", None) or getattr(
                eng, "resume_memory_occupation", None
            )
            if callable(fn):
                fn(tags=eff_tags)

    def _prepare_tensor(
        self,
        name: str,
        raw_tensor: torch.Tensor,
        step_num: int,
    ) -> tuple[torch.Tensor, bool]:
        """Return `(tensor_in_target_dtype, was_zero_copy)`."""
        t = _unwrap_global(raw_tensor).detach()
        if t.dtype == self.target_dtype:
            return t, True
        if t.dtype == torch.float32 and self.target_dtype == torch.bfloat16:
            if self.fp32_cast_mode == "sr":
                p_seed = derive_hsdp_sr_seed(self.seed, step_num, name, ())
                return (
                    sr_cast_fp32_to_bf16(
                        t,
                        seed=p_seed,
                        step=step_num,
                        shard_index=self.shard_index,
                        use_fused_triton=self.use_fused_triton,
                    ),
                    False,
                )
            return t.to(dtype=torch.bfloat16), False
        return t.to(dtype=self.target_dtype), False

    def _send_colocate(self, named_tensors: list[tuple[str, torch.Tensor]]) -> tuple[bool, bool]:
        _sync_accelerator_stream()
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            runner = getattr(self.engine, "model_runner", None)
            if runner is None:
                exec_obj = getattr(eng, "model_executor", None) if eng is not None else None
                drv = getattr(exec_obj, "driver_worker", None) if exec_obj is not None else None
                runner = getattr(drv, "model_runner", None) if drv is not None else None
            if (
                runner is not None
                and hasattr(runner, "model")
                and hasattr(runner.model, "load_weights")
            ):
                runner.model.load_weights(named_tensors)
                return False, False
            eng_model = getattr(self.engine, "model", None) or getattr(eng, "model", None)
            if eng_model is not None and hasattr(eng_model, "load_weights"):
                eng_model.load_weights(named_tensors)
                return False, False
            rpc_fn = getattr(self.engine, "collective_rpc", None) or getattr(
                eng, "collective_rpc", None
            )
            if callable(rpc_fn):
                if self.use_flattened_bucket and (
                    getattr(self.engine, "supports_flattened_bucket", False)
                    or getattr(eng, "supports_flattened_bucket", False)
                ):
                    payloads, keep_alive, _used_sg = pack_flattened_bucket_payloads(
                        named_tensors, prefer_sglang=False, serialize=False
                    )
                    rpc_fn("update_weights_flattened_bucket", args=(payloads,))
                    _ = keep_alive
                    return True, False
                rpc_fn("update_weights", args=(named_tensors,))
                return False, False
        else:
            upd_fn = getattr(self.engine, "update_weights_from_tensor", None) or getattr(
                eng, "update_weights_from_tensor", None
            )
            if callable(upd_fn):
                if not self.use_flattened_bucket:
                    upd_fn(named_tensors)
                    return False, False
                accepts_named_buckets = False
                accepts_serialized = False
                has_load_format = False
                try:
                    sig = inspect.signature(upd_fn)
                    has_varkw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    has_load_format = "load_format" in sig.parameters
                    # Require explicit load_format for named_tensors so generic **kwargs stays zero-copy.
                    accepts_named_buckets = "named_tensors" in sig.parameters and has_load_format
                    accepts_serialized = "serialized_named_tensors" in sig.parameters and (
                        has_load_format or has_varkw
                    )
                except (TypeError, ValueError):
                    accepts_named_buckets = False
                    accepts_serialized = False
                if accepts_named_buckets:
                    num_ranks = self._sglang_num_ranks()
                    payloads, keep_alive, used_sg = pack_flattened_bucket_payloads(
                        named_tensors,
                        prefer_sglang=True,
                        serialize=True,
                        num_ranks=num_ranks,
                        per_rank_list=True,
                    )
                    for rank_payloads in payloads:
                        upd_fn(named_tensors=rank_payloads, load_format="flattened_bucket")
                    _ = keep_alive
                    return True, used_sg
                if accepts_serialized:
                    num_ranks = self._sglang_num_ranks()
                    if num_ranks > 1:
                        payloads, keep_alive, used_sg = pack_flattened_bucket_payloads(
                            named_tensors,
                            prefer_sglang=True,
                            serialize=True,
                            num_ranks=num_ranks,
                            per_rank_list=True,
                        )
                        for rank_payloads in payloads:
                            upd_fn(
                                serialized_named_tensors=rank_payloads,
                                load_format="flattened_bucket",
                            )
                    else:
                        payloads, keep_alive, used_sg = pack_flattened_bucket_payloads(
                            named_tensors, prefer_sglang=True, serialize=True
                        )
                        for payload in payloads:
                            upd_fn(
                                serialized_named_tensors=[payload],
                                load_format="flattened_bucket",
                            )
                    _ = keep_alive
                    return True, used_sg
                # Positional zero-copy fallback (avoid torch.cat + reconstruct_tensors copy!).
                upd_fn(named_tensors)
                return False, False
            eng_model = getattr(self.engine, "model", None) or getattr(eng, "model", None)
            if eng_model is not None and hasattr(eng_model, "load_weights"):
                eng_model.load_weights(named_tensors)
                return False, False
        msg = (
            f"ZipSRWeightSync(backend={self.backend!r}, transport='colocate_ipc') found no compatible "
            "weight-loading entrypoint (expected model_runner.model.load_weights, model.load_weights, "
            "collective_rpc, or update_weights_from_tensor) — weights were NOT delivered."
        )
        if self.strict_engine:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return False, False

    def _flush_bucket(
        self,
        bucket_buf: torch.Tensor,
        used_elems: int,
        meta: list[dict[str, Any]],
    ) -> None:
        if used_elems <= 0:
            return
        _sync_accelerator_stream()
        payload = bucket_buf[:used_elems]
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            wt_upd = self._vllm_wt_attr("update_weights")
            if callable(wt_upd):
                wt_upd(meta, payload)
                return
            bcast_fn = getattr(self._group, "broadcast", None) if self._group is not None else None
            if callable(bcast_fn):
                bcast_fn(payload, src=0)
            rpc_fn = getattr(self.engine, "collective_rpc", None) or getattr(
                eng, "collective_rpc", None
            )
            if callable(rpc_fn):
                rpc_fn("update_weights_bucket", args=(meta, payload))
            elif self.strict_engine and self._group is not None and not callable(bcast_fn):
                raise RuntimeError(
                    "ZipSRWeightSync(backend='vllm_v1', transport='nccl_bucketed') has a "
                    "metadata-only StatelessProcessGroup without .broadcast() and no WeightTransferEngine."
                )
        else:
            dist_fn = getattr(self.engine, "update_weights_from_distributed", None) or getattr(
                eng, "update_weights_from_distributed", None
            )
            if callable(dist_fn):
                bcast_fn = (
                    getattr(self._group, "broadcast", None) if self._group is not None else None
                )
                if not callable(bcast_fn):
                    raise RuntimeError(
                        "ZipSRWeightSync(backend='sglang', transport='nccl_bucketed') has no "
                        "broadcast-capable communicator (StatelessProcessGroup is metadata-only; "
                        "wrap with PyNcclCommunicator); refusing to call update_weights_from_distributed (would deadlock)."
                    )
                names = [m["name"] for m in meta]
                dtypes = [m["dtype"] for m in meta]
                shapes = [m["shape"] for m in meta]
                bcast_err: list[BaseException] = []

                def _do_broadcast() -> None:
                    try:
                        bcast_fn(payload, src=0)
                    except BaseException as exc:  # pragma: no cover - re-raised below
                        bcast_err.append(exc)

                t = threading.Thread(target=_do_broadcast, daemon=True)
                t.start()
                try:
                    dist_fn(
                        names=names,
                        dtypes=dtypes,
                        shapes=shapes,
                        group_name=self._group_name,
                    )
                finally:
                    t.join()
                if bcast_err:
                    raise bcast_err[0]

    def push_weights(self, *, wake_tags: list[str] | None = None) -> dict[str, Any]:
        """Push live weights to rollout engine and return transfer telemetry."""
        t0 = time.perf_counter()
        self._sync_step += 1
        step_num = self._sync_step

        if wake_tags is not None:
            self.wake_rollout(tags=wake_tags)

        seen_param_names: set[str] = set()
        seen_param_ids: set[int] = set()
        seen_ptrs: set[int] = set()
        zero_copy_bytes = 0
        cast_bytes = 0
        bytes_pushed = 0
        nonfinite_count = 0
        n_buckets = 0
        n_flattened_buckets = 0
        used_sglang_flattened_bucket = False
        pager_host_weights: dict[Any, torch.Tensor] = {}
        for _pg in (get_expert_pager(self.model), get_layer_pager(self.model)):
            _hw = getattr(_pg, "host_weights", None) if _pg is not None else None
            if isinstance(_hw, dict):
                pager_host_weights.update(_hw)

        elem_size = torch.empty((), dtype=self.target_dtype).element_size()
        bucket_cap_elems = max(1, self.bucket_bytes // elem_size)
        colocate_batch: list[tuple[str, torch.Tensor]] = []
        colocate_bytes = 0
        colocate_zc_bytes = 0
        bucket_buf: torch.Tensor | None = None
        bucket_meta: list[dict[str, Any]] = []
        bucket_used = 0
        bucket_dev: torch.device | None = None

        def _flush_colocate() -> None:
            nonlocal colocate_batch, colocate_bytes, colocate_zc_bytes
            nonlocal n_buckets, n_flattened_buckets, used_sglang_flattened_bucket
            nonlocal zero_copy_bytes, cast_bytes
            if not colocate_batch:
                return
            used_fb, used_sg = self._send_colocate(colocate_batch)
            n_buckets += 1
            if used_fb:
                n_flattened_buckets += 1
                # FlattenedTensorBucket performs a torch.cat copy -> do NOT falsely count as zero-copy!
                cast_bytes += colocate_zc_bytes
            else:
                zero_copy_bytes += colocate_zc_bytes
            if used_sg:
                used_sglang_flattened_bucket = True
            colocate_batch = []
            colocate_bytes = 0
            colocate_zc_bytes = 0

        eng = self._unwrap_engine()
        begin_fn: Any | None = None
        end_fn: Any | None = None
        if self.backend == "sglang":
            b_cand = getattr(self.engine, "begin_weight_update", None) or getattr(
                eng, "begin_weight_update", None
            )
            e_cand = getattr(self.engine, "end_weight_update", None) or getattr(
                eng, "end_weight_update", None
            )
            begin_fn = b_cand if callable(b_cand) else None
            end_fn = e_cand if callable(e_cand) else None
        elif self.backend == "vllm_v1" and self.transport == "nccl_bucketed":
            begin_fn = self._vllm_wt_attr("start_weight_update")
            end_fn = self._vllm_wt_attr("finish_weight_update")

        if begin_fn is not None:
            begin_fn()
        try:
            with torch.no_grad():
                for in_fsdp_layer, scope_items in _iter_fsdp_scopes(
                    self.model, fsdp2_layerwise_unshard=self.fsdp2_layerwise_unshard
                ):
                    for raw_name, param in scope_items:
                        if raw_name in seen_param_names:
                            continue
                        seen_param_names.add(raw_name)
                        pid = id(param)
                        if pid in seen_param_ids:
                            continue
                        seen_param_ids.add(pid)
                        is_dual_paged = param in pager_host_weights
                        src_param = pager_host_weights[param] if is_dual_paged else param
                        if not in_fsdp_layer and not is_dual_paged:
                            ptr = _storage_ptr(param)
                            if ptr != 0 and ptr in seen_ptrs:
                                continue
                            if ptr != 0:
                                seen_ptrs.add(ptr)

                        mapped = (
                            list(self.moe_name_mapper(raw_name, src_param))
                            if self.moe_name_mapper is not None
                            else [(raw_name, src_param)]
                        )
                        for name, tensor in mapped:
                            t_local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
                            log_sh = get_logical_shape(param)
                            if t_local.numel() == 0 and log_sh:
                                raise RuntimeError(
                                    f"ZipSRWeightSync refused to push 0-element sentinel tensor for {name!r} "
                                    f"(logical_shape={tuple(int(d) for d in log_sh)}); ensure pager is attached "
                                    "and exposes host_weights."
                                )
                            out_t, was_zero_copy = self._prepare_tensor(name, tensor, step_num)
                            if self.verify_finite and not bool(torch.isfinite(out_t).all().item()):
                                nonfinite_count += 1
                            nbytes = int(out_t.numel() * out_t.element_size())
                            bytes_pushed += nbytes

                            if self.transport == "colocate_ipc":
                                if colocate_batch and colocate_bytes + nbytes > self.bucket_bytes:
                                    _flush_colocate()
                                colocate_batch.append((name, out_t))
                                colocate_bytes += nbytes
                                if was_zero_copy:
                                    colocate_zc_bytes += nbytes
                                else:
                                    cast_bytes += nbytes
                            else:
                                if was_zero_copy:
                                    zero_copy_bytes += nbytes
                                else:
                                    cast_bytes += nbytes
                                flat = out_t.contiguous().reshape(-1)
                                n_el = flat.numel()
                                if bucket_buf is None or bucket_dev != flat.device:
                                    if bucket_buf is not None and bucket_used > 0:
                                        self._flush_bucket(bucket_buf, bucket_used, bucket_meta)
                                        n_buckets += 1
                                        bucket_meta = []
                                        bucket_used = 0
                                    alloc_elems = max(bucket_cap_elems, n_el)
                                    bucket_buf = torch.empty(
                                        alloc_elems, dtype=self.target_dtype, device=flat.device
                                    )
                                    bucket_dev = flat.device
                                if n_el > bucket_buf.numel():
                                    if bucket_used > 0:
                                        self._flush_bucket(bucket_buf, bucket_used, bucket_meta)
                                        n_buckets += 1
                                        bucket_meta = []
                                        bucket_used = 0
                                    # Single tensor larger than bucket_mb -> push standalone slice.
                                    self._flush_bucket(
                                        flat,
                                        n_el,
                                        [
                                            {
                                                "name": name,
                                                "offset": 0,
                                                "shape": tuple(out_t.shape),
                                                "dtype": str(self.target_dtype),
                                            }
                                        ],
                                    )
                                    n_buckets += 1
                                    continue
                                if bucket_used + n_el > bucket_cap_elems and bucket_used > 0:
                                    self._flush_bucket(bucket_buf, bucket_used, bucket_meta)
                                    n_buckets += 1
                                    bucket_meta = []
                                    bucket_used = 0
                                bucket_buf[bucket_used : bucket_used + n_el].copy_(flat)
                                bucket_meta.append(
                                    {
                                        "name": name,
                                        "offset": bucket_used,
                                        "shape": tuple(out_t.shape),
                                        "dtype": str(self.target_dtype),
                                    }
                                )
                                bucket_used += n_el

                    # Strictly flush BEFORE each sequential FSDP2 child layer calls reshard()!
                    if in_fsdp_layer:
                        if self.transport == "colocate_ipc":
                            _flush_colocate()
                        elif bucket_buf is not None and bucket_used > 0:
                            self._flush_bucket(bucket_buf, bucket_used, bucket_meta)
                            n_buckets += 1
                            bucket_meta = []
                            bucket_used = 0

                if self.transport == "colocate_ipc":
                    _flush_colocate()
                elif bucket_buf is not None and bucket_used > 0:
                    self._flush_bucket(bucket_buf, bucket_used, bucket_meta)
                    n_buckets += 1
        finally:
            if end_fn is not None:
                end_fn()

        sync_ms = (time.perf_counter() - t0) * 1000.0
        denom = float(max(1, bytes_pushed))
        return {
            "sync_ms": float(sync_ms),
            "bytes_pushed": int(bytes_pushed),
            "zero_copy_bf16_pct": round(100.0 * float(zero_copy_bytes) / denom, 4),
            "cast_fp32_pct": round(100.0 * float(cast_bytes) / denom, 4),
            "n_buckets": int(n_buckets),
            "nonfinite_count": int(nonfinite_count),
            "fp32_cast_mode": self.fp32_cast_mode,
            "use_flattened_bucket": bool(self.use_flattened_bucket),
            "n_flattened_buckets": int(n_flattened_buckets),
            "used_sglang_flattened_bucket": bool(used_sglang_flattened_bucket),
            "layout_signature": compute_layout_signature(
                seen_param_names,
                moe_backend=self.moe_backend,
                w13_layout_tag=self.w13_layout_tag,
                process_weights_applied=self.process_weights_applied,
            ),
        }


__all__ = [
    "FlattenedTensorMetadata",
    "ZipSRFlattenedTensorBucket",
    "ZipSRWeightSync",
    "_UNSAFE_REPACKED_MOE_BACKENDS",
    "compute_layout_signature",
    "default_moe_weight_mapper",
    "sr_cast_fp32_to_bf16",
    "validate_sparse_delta_layout",
]
