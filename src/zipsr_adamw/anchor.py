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
"""Zero-VRAM pinned-host anchor (`HostAnchorW0`), proximal pull, and `WiSE-FT` weight blending."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from ._dtensor import unwrap_local
from .core.plugin import ParamStepStats, StepContext
from .core.runtime_meta import get_expert_pager, get_host_weight, get_layer_pager
from .quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DEFAULT_PHILOX_ROUNDS,
    NF4_LEVELS_TUPLE,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    fp32_to_bf16_sr_u16,
    make_codebook_tensor,
    pack_kahan_i8_rtn,
    philox4x32,
    quantize_nf4_block128,
)

AnchorStorageDType = Literal["bf16", "nf4_block128"]
WiseFTMode = Literal["linear", "slerp"]


def _is_excluded(name: str, exclude_patterns: Sequence[str] | None) -> bool:
    if not exclude_patterns:
        return False
    return any(pat in name for pat in exclude_patterns)


def _safe_pin(t: torch.Tensor) -> torch.Tensor:
    if t.device.type != "cpu" or not torch.cuda.is_available():
        return t
    try:
        return t.pin_memory()
    except Exception:
        return t


class HostAnchorW0:
    """Read-only host-resident initial weight anchor (`0 B` persistent GPU VRAM).

    Applies every-`K`-step proximal L2-SP pulls toward `W_0`:
      `w <- w - clamp(lr * anchor_decay * pull_every, 0, 1) * (w - w0)`
    using chunked staging, unbiased Philox BF16 stochastic rounding, and Kahan residual
    folding when `kahan_i8` exists in optimizer state.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        storage_dtype: AnchorStorageDType = "bf16",
        anchor_decay: float = 0.01,
        pull_every: int = 16,
        anchor_2d_only: bool = True,
        pin_anchor: bool = False,
        staging_chunk_mb: float = 64.0,
        exclude_patterns: Sequence[str] | None = None,
        sr_seed: int = 0,
        skip_cold_experts: bool = True,
    ) -> None:
        if storage_dtype not in ("bf16", "nf4_block128"):
            raise ValueError(
                f"Unsupported storage_dtype={storage_dtype!r}; expected 'bf16' or 'nf4_block128'."
            )
        if anchor_decay < 0.0 or not math.isfinite(anchor_decay):
            raise ValueError(f"anchor_decay must be finite and >= 0, got {anchor_decay}")
        if pull_every < 1:
            raise ValueError(f"pull_every must be >= 1, got {pull_every}")
        if staging_chunk_mb <= 0.0:
            raise ValueError(f"staging_chunk_mb must be > 0, got {staging_chunk_mb}")

        self.storage_dtype: AnchorStorageDType = storage_dtype
        self.anchor_decay = float(anchor_decay)
        self.pull_every = int(pull_every)
        self.anchor_2d_only = bool(anchor_2d_only)
        self.pin_anchor = bool(pin_anchor)
        self.skip_cold_experts = bool(skip_cold_experts)
        self.staging_chunk_elems = max(
            ADAMW4BIT_BLOCK_SIZE, int(staging_chunk_mb * 1024 * 1024) // 4
        )
        self.sr_seed = int(sr_seed)
        self._step_count: int = 0
        self._hook_handle: Any | None = None

        self._names_by_pid: dict[int, str] = {}
        self._params_by_name: dict[str, nn.Parameter] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._numels: dict[str, int] = {}
        self._bf16_anchors: dict[str, torch.Tensor] = {}
        self._nf4_anchors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._nf4_codebook_cpu: torch.Tensor | None = (
            make_codebook_tensor(NF4_LEVELS_TUPLE, "cpu")
            if storage_dtype == "nf4_block128"
            else None
        )

        seen_ptrs: set[int] = set()
        for name, param in model.named_parameters(remove_duplicate=False):
            if not param.requires_grad:
                continue
            if _is_excluded(name, exclude_patterns):
                continue
            p_local = unwrap_local(param)
            if p_local.numel() == 0:
                hw = get_host_weight(param)
                if isinstance(hw, torch.Tensor) and hw.numel() > 0:
                    p_local = unwrap_local(hw)
            if self.anchor_2d_only and p_local.ndim < 2:
                continue
            if p_local.numel() == 0 or not p_local.is_floating_point():
                continue
            ptr = int(p_local.data_ptr())
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)

            self._names_by_pid[id(param)] = name
            self._params_by_name[name] = param
            self._shapes[name] = tuple(int(d) for d in p_local.shape)
            self._numels[name] = int(p_local.numel())

            if storage_dtype == "bf16":
                snap = p_local.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().clone()
                self._bf16_anchors[name] = _safe_pin(snap) if self.pin_anchor else snap
            else:
                packed, scale = quantize_nf4_block128(
                    p_local.detach().to(device="cpu", dtype=torch.float32),
                    block_size=ADAMW4BIT_BLOCK_SIZE,
                )
                packed = _safe_pin(packed) if self.pin_anchor else packed
                scale = _safe_pin(scale) if self.pin_anchor else scale
                self._nf4_anchors[name] = (packed, scale)

    def tracked_names(self) -> list[str]:
        return list(self._params_by_name.keys())

    def total_tracked_params(self) -> int:
        return sum(self._numels.values())

    def host_bytes(self) -> int:
        total = 0
        for t in self._bf16_anchors.values():
            total += int(t.numel() * t.element_size())
        for packed, scale in self._nf4_anchors.values():
            total += int(packed.numel() * packed.element_size())
            total += int(scale.numel() * scale.element_size())
        return total

    def gpu_persistent_bytes(self) -> int:
        """Anchor tensors live strictly on CPU/pinned host RAM (`0 B` persistent GPU VRAM)."""
        return 0

    def bytes_per_param(self) -> float:
        n = self.total_tracked_params()
        return (self.host_bytes() / n) if n > 0 else 0.0

    def get_w0_cpu(self, name: str, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Materialize a single parameter's anchor tensor on CPU."""
        if name not in self._shapes:
            raise KeyError(f"Unknown anchor parameter name: {name!r}")
        shape = self._shapes[name]
        if self.storage_dtype == "bf16":
            return self._bf16_anchors[name].to(dtype=dtype).reshape(shape).contiguous()
        packed, scale = self._nf4_anchors[name]
        assert self._nf4_codebook_cpu is not None
        vals = dequantize_table_block128(
            packed,
            scale,
            self._nf4_codebook_cpu,
            self._numels[name],
            block_size=ADAMW4BIT_BLOCK_SIZE,
        )
        return vals.reshape(shape).to(dtype=dtype).contiguous()

    def attach(self, optimizer: Any) -> Any:
        """Register an optimizer `step_post_hook` invoking `apply_pull` every `pull_every` steps."""
        self.detach()

        def _post_hook(opt: Any, _args: Any, _kwargs: Any) -> None:
            self.apply_pull(opt, force=False)

        self._hook_handle = optimizer.register_step_post_hook(_post_hook)
        return self._hook_handle

    name: str = "host_anchor_w0"

    def detach(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def on_attach(self, optimizer: Any) -> None:
        """Attach via `ZipSRPlugin` (dispatched at outer `step()` boundary)."""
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
        del step_ctx
        self.apply_pull(optimizer, force=False)

    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        self.detach()

    def close(self) -> None:
        """Detach hooks and release all host anchor tensors and param references (`RT1-18`)."""
        self.detach()
        self._bf16_anchors.clear()
        self._nf4_anchors.clear()
        self._params_by_name.clear()
        self._names_by_pid.clear()
        self._shapes.clear()
        self._numels.clear()

    def state_dict(self) -> dict[str, Any]:
        """Return portable CPU state dict for checkpoint/resume (`RT1-18`)."""
        return {
            "storage_dtype": self.storage_dtype,
            "anchor_decay": self.anchor_decay,
            "pull_every": self.pull_every,
            "anchor_2d_only": self.anchor_2d_only,
            "skip_cold_experts": self.skip_cold_experts,
            "sr_seed": self.sr_seed,
            "step_count": self._step_count,
            "shapes": {k: list(v) for k, v in self._shapes.items()},
            "numels": dict(self._numels),
            "bf16_anchors": {k: v.detach().cpu().clone() for k, v in self._bf16_anchors.items()},
            "nf4_anchors": {
                k: (p.detach().cpu().clone(), s.detach().cpu().clone())
                for k, (p, s) in self._nf4_anchors.items()
            },
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore `HostAnchorW0` metadata and CPU anchor buffers (`RT1-18`)."""
        sd_dtype = str(state_dict.get("storage_dtype", self.storage_dtype))
        if sd_dtype != self.storage_dtype:
            raise ValueError(
                f"HostAnchorW0 storage_dtype mismatch: state_dict={sd_dtype!r} "
                f"vs instance={self.storage_dtype!r}"
            )
        self._step_count = int(state_dict.get("step_count", 0))
        if "skip_cold_experts" in state_dict:
            self.skip_cold_experts = bool(state_dict["skip_cold_experts"])
        if "sr_seed" in state_dict:
            self.sr_seed = int(state_dict["sr_seed"])
        if "shapes" in state_dict:
            self._shapes = {
                str(k): tuple(int(d) for d in v) for k, v in state_dict["shapes"].items()
            }
        if "numels" in state_dict:
            self._numels = {str(k): int(v) for k, v in state_dict["numels"].items()}
        if self.storage_dtype == "bf16" and "bf16_anchors" in state_dict:
            self._bf16_anchors = {
                str(k): v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().clone()
                for k, v in state_dict["bf16_anchors"].items()
            }
        elif self.storage_dtype == "nf4_block128" and "nf4_anchors" in state_dict:
            self._nf4_anchors = {
                str(k): (
                    p.detach().cpu().contiguous().clone(),
                    s.detach().cpu().contiguous().clone(),
                )
                for k, (p, s) in state_dict["nf4_anchors"].items()
            }

    def _w0_chunk_f32(self, name: str, start: int, end: int, device: torch.device) -> torch.Tensor:
        if self.storage_dtype == "bf16":
            flat = self._bf16_anchors[name].reshape(-1)
            return flat[start:end].to(device=device, dtype=torch.float32, non_blocking=False)
        packed, scale = self._nf4_anchors[name]
        assert self._nf4_codebook_cpu is not None
        b0 = start // ADAMW4BIT_BLOCK_SIZE
        b1 = (end + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
        p0 = b0 * (ADAMW4BIT_BLOCK_SIZE // 2)
        p1 = min(int(packed.numel()), b1 * (ADAMW4BIT_BLOCK_SIZE // 2))
        blk_numel = min(
            self._numels[name] - b0 * ADAMW4BIT_BLOCK_SIZE, (b1 - b0) * ADAMW4BIT_BLOCK_SIZE
        )
        chunk_f32 = dequantize_table_block128(
            packed[p0:p1],
            scale[b0:b1],
            self._nf4_codebook_cpu,
            blk_numel,
            block_size=ADAMW4BIT_BLOCK_SIZE,
        )
        local_off = start - b0 * ADAMW4BIT_BLOCK_SIZE
        return chunk_f32[local_off : local_off + (end - start)].to(device=device)

    @torch.no_grad()
    def apply_pull(self, optimizer: Any, *, force: bool = False) -> dict[str, Any]:
        """Execute proximal L2-SP pull toward `W_0` if due (or when `force=True`)."""
        if not force:
            self._step_count += 1
            if self._step_count % self.pull_every != 0:
                return {"pulled": False, "step": self._step_count, "n_params": 0}
        if self.anchor_decay == 0.0:
            return {"pulled": False, "step": self._step_count, "n_params": 0}

        n_params = 0
        nonfinite_skipped = 0
        cold_experts_skipped = 0
        alphas: list[float] = []
        chunk_step = max(
            ADAMW4BIT_BLOCK_SIZE,
            (self.staging_chunk_elems // ADAMW4BIT_BLOCK_SIZE) * ADAMW4BIT_BLOCK_SIZE,
        )
        host_state_map = getattr(optimizer, "host_state", None)
        opt_state_map = getattr(optimizer, "state", {})
        cleared_lru = False

        for _p_idx, group in enumerate(optimizer.param_groups):
            lr_raw = group.get("lr", 0.0)
            lr_eff = float(lr_raw.item()) if isinstance(lr_raw, torch.Tensor) else float(lr_raw)
            raw_alpha = lr_eff * self.anchor_decay * float(self.pull_every)
            if not math.isfinite(raw_alpha) or raw_alpha <= 0.0:
                continue
            alpha_pull = min(1.0, raw_alpha)
            for param in group["params"]:
                name = self._names_by_pid.get(id(param))
                if name is None:
                    continue
                p_local = unwrap_local(param)
                from_host_weight = False
                if p_local.numel() == 0:
                    hw = get_host_weight(param)
                    if isinstance(hw, torch.Tensor) and hw.numel() > 0:
                        p_local = unwrap_local(hw)
                        from_host_weight = True
                if not p_local.is_floating_point() or p_local.numel() == 0:
                    continue
                dev = p_local.device
                numel = int(p_local.numel())
                p_flat = p_local.reshape(-1)
                st = opt_state_map.get(param, None)
                if st is None and isinstance(host_state_map, Mapping):
                    st = host_state_map.get(param, None)
                if not isinstance(st, Mapping):
                    st = {}
                if from_host_weight and not cleared_lru and hasattr(optimizer, "flush_async"):
                    optimizer.flush_async()
                kahan_raw = st.get("kahan_i8")
                kahan_flat = (
                    unwrap_local(kahan_raw).reshape(-1)
                    if isinstance(kahan_raw, torch.Tensor) and int(kahan_raw.numel()) == numel
                    else None
                )
                if (
                    self.skip_cold_experts
                    and p_local.ndim in (3, 4)
                    and isinstance(st.get("expert_steps"), torch.Tensor)
                ):
                    es_cpu = unwrap_local(st["expert_steps"]).detach().to(device="cpu").reshape(-1)
                    num_e = int(p_local.shape[0])
                    if int(es_cpu.numel()) == num_e:
                        expert_numel = numel // max(1, num_e)
                        active_eids = [
                            int(e)
                            for e in torch.nonzero(es_cpu > 0, as_tuple=False).reshape(-1).tolist()
                            if 0 <= int(e) < num_e
                        ]
                        cold_experts_skipped += num_e - len(active_eids)
                        if not active_eids:
                            continue
                        pull_ranges = [
                            (e * expert_numel, (e + 1) * expert_numel) for e in active_eids
                        ]
                    else:
                        pull_ranges = [(0, numel)]
                else:
                    pull_ranges = [(0, numel)]

                for r_start, r_end in pull_ranges:
                    for start in range(r_start, r_end, chunk_step):
                        end = min(r_end, start + chunk_step)
                        w0_c = self._w0_chunk_f32(name, start, end, dev)
                        w_c = p_flat[start:end].to(dtype=torch.float32)
                        if kahan_flat is not None and p_local.dtype == torch.bfloat16:
                            hu_cur = bf16_half_ulp_f32(w_c)
                            k_loc = kahan_flat[start:end].to(device=dev, dtype=torch.float32)
                            w_c = w_c + (k_loc / 127.0) * hu_cur
                        w_new = w_c - alpha_pull * (w_c - w0_c)
                        if not bool(torch.isfinite(w_new).all().item()):
                            nonfinite_skipped += 1
                            continue
                        if p_local.dtype == torch.bfloat16:
                            if kahan_flat is not None:
                                w_bf16 = w_new.to(dtype=torch.bfloat16)
                                w_bf16_f32 = w_bf16.to(dtype=torch.float32)
                                k_new = pack_kahan_i8_rtn(
                                    w_new - w_bf16_f32, bf16_half_ulp_f32(w_bf16_f32)
                                )
                                p_flat[start:end].copy_(w_bf16)
                                kahan_flat[start:end].copy_(k_new)
                            else:
                                from .seed import derive_hsdp_sr_seed, extract_dtensor_shard_coord

                                ctr = torch.arange(start, end, dtype=torch.int64, device=dev)
                                shard_coord = extract_dtensor_shard_coord(param)
                                p_seed = derive_hsdp_sr_seed(
                                    int(self.sr_seed),
                                    int(self._step_count),
                                    name,
                                    shard_coord,
                                )
                                r0, _r1, _r2, _r3 = philox4x32(
                                    p_seed,
                                    ctr,
                                    step_counter=int(self._step_count),
                                    n_rounds=DEFAULT_PHILOX_ROUNDS,
                                )
                                r16 = r0 & 0xFFFF
                                p_flat[start:end].copy_(fp32_to_bf16_sr_u16(w_new, r16))
                        else:
                            p_flat[start:end].copy_(w_new.to(dtype=p_local.dtype))

                if from_host_weight and not cleared_lru:
                    lru = getattr(optimizer, "_lru_cache", None)
                    if lru is not None and hasattr(lru, "clear"):
                        lru.clear()
                    bwd_pin = getattr(optimizer, "_bwd_weight_pin", None)
                    if bwd_pin is not None and hasattr(bwd_pin, "clear"):
                        bwd_pin.clear()
                    cleared_lru = True
                n_params += 1
                alphas.append(alpha_pull)

        return {
            "pulled": True,
            "step": self._step_count,
            "n_params": n_params,
            "alpha_min": min(alphas) if alphas else 0.0,
            "alpha_max": max(alphas) if alphas else 0.0,
            "nonfinite_skipped": nonfinite_skipped,
            "cold_experts_skipped": cold_experts_skipped,
        }


def _slerp_rows_f32(
    w0_f32: torch.Tensor,
    wft_f32: torch.Tensor,
    alpha: float,
    *,
    eps: float = 1e-8,
    collinear_cos: float = 0.9995,
) -> tuple[torch.Tensor, int, int]:
    """Row-wise SLERP with smooth linear fallback when `cos(theta) > 0.9995` or norm <= `eps`."""
    orig_shape = w0_f32.shape
    rows_0 = w0_f32.reshape(1, -1) if w0_f32.ndim <= 1 else w0_f32.reshape(int(w0_f32.shape[0]), -1)
    rows_ft = (
        wft_f32.reshape(1, -1) if wft_f32.ndim <= 1 else wft_f32.reshape(int(wft_f32.shape[0]), -1)
    )
    n0 = torch.linalg.norm(rows_0, dim=1, keepdim=True)
    n1 = torch.linalg.norm(rows_ft, dim=1, keepdim=True)
    safe_n0 = torch.clamp(n0, min=eps)
    safe_n1 = torch.clamp(n1, min=eps)
    u0 = rows_0 / safe_n0
    u1 = rows_ft / safe_n1
    cos_t = torch.clamp((u0 * u1).sum(dim=1, keepdim=True), -1.0, 1.0)
    use_linear = (cos_t.abs() > float(collinear_cos)) | (n0 <= float(eps)) | (n1 <= float(eps))

    theta = torch.acos(torch.clamp(cos_t, -1.0 + 1e-7, 1.0 - 1e-7))
    sin_t = torch.clamp(torch.sin(theta), min=float(eps))
    s0 = torch.sin((1.0 - alpha) * theta) / sin_t
    s1 = torch.sin(alpha * theta) / sin_t
    dir_mix = s0 * u0 + s1 * u1
    norm_mix = (1.0 - alpha) * n0 + alpha * n1
    slerp_out = dir_mix * norm_mix
    lin_out = (1.0 - alpha) * rows_0 + alpha * rows_ft

    blended = torch.where(use_linear, lin_out, slerp_out).reshape(orig_shape)
    n_lin = int(use_linear.sum().item())
    n_slerp = int(use_linear.numel()) - n_lin
    return blended, n_slerp, n_lin


@torch.no_grad()
def wise_ft_blend(
    model: nn.Module,
    w0_source: HostAnchorW0 | Mapping[str, torch.Tensor] | str | Path,
    *,
    alpha: float = 0.5,
    mode: WiseFTMode = "linear",
    eps: float = 1e-8,
    exclude_patterns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """In-place zero-extra-VRAM `WiSE-FT` blend between `W_0` and `model` weights.

    `alpha=0.0` restores pure `W_0`; `alpha=1.0` keeps pure fine-tuned `model`.
    Supports `mode='linear'` and row-wise `mode='slerp'` (with `cos(theta) > 0.9995`
    collinear fallback to linear).
    """
    if not math.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be finite and in [0, 1], got {alpha}")
    if mode not in ("linear", "slerp"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'linear' or 'slerp'.")

    state_src: Mapping[str, torch.Tensor] | None = None
    if not isinstance(w0_source, HostAnchorW0):
        if isinstance(w0_source, Mapping):
            state_src = w0_source
        else:
            from .delta.apply import load_state_dict_source

            state_src = load_state_dict_source(w0_source)

    a = float(alpha)
    n_blended = 0
    n_skipped = 0
    n_slerp_rows = 0
    n_linear_fallback_rows = 0
    seen_ptrs: set[int] = set()

    pagers = [pg for pg in (get_expert_pager(model), get_layer_pager(model)) if pg is not None]
    for pg in pagers:
        if hasattr(pg, "flush_async"):
            pg.flush_async()

    for name, param in model.named_parameters(remove_duplicate=False):
        if _is_excluded(name, exclude_patterns):
            n_skipped += 1
            continue
        p_local = unwrap_local(param)
        if p_local.numel() == 0:
            hw = get_host_weight(param)
            if isinstance(hw, torch.Tensor) and hw.numel() > 0:
                p_local = unwrap_local(hw)
        if not p_local.is_floating_point() or p_local.numel() == 0:
            n_skipped += 1
            continue
        ptr = int(p_local.data_ptr())
        if ptr in seen_ptrs:
            continue

        if isinstance(w0_source, HostAnchorW0):
            if name not in w0_source._shapes:
                n_skipped += 1
                continue
            w0_cpu = w0_source.get_w0_cpu(name, dtype=torch.float32)
        else:
            assert state_src is not None
            if name not in state_src:
                n_skipped += 1
                continue
            w0_cpu = state_src[name].detach().to(device="cpu", dtype=torch.float32)

        w0_dev = w0_cpu.to(device=p_local.device, dtype=torch.float32)
        if tuple(w0_dev.shape) != tuple(p_local.shape):
            raise ValueError(
                f"Shape mismatch blending {name!r}: anchor {tuple(w0_dev.shape)} "
                f"vs model {tuple(p_local.shape)}"
            )
        wft_f32 = p_local.detach().to(dtype=torch.float32)
        if mode == "linear":
            blended = (1.0 - a) * w0_dev + a * wft_f32
        else:
            blended, s_rows, l_rows = _slerp_rows_f32(w0_dev, wft_f32, a, eps=eps)
            n_slerp_rows += s_rows
            n_linear_fallback_rows += l_rows
        p_local.copy_(blended.to(dtype=p_local.dtype))
        seen_ptrs.add(ptr)
        n_blended += 1

    if n_blended > 0:
        for pg in pagers:
            lru = getattr(pg, "_lru_cache", None)
            if lru is not None and hasattr(lru, "clear"):
                lru.clear()
            bwd_pin = getattr(pg, "_bwd_weight_pin", None)
            if bwd_pin is not None and hasattr(bwd_pin, "clear"):
                bwd_pin.clear()

    return {
        "mode": mode,
        "alpha": a,
        "n_blended": n_blended,
        "n_skipped": n_skipped,
        "n_slerp_rows": n_slerp_rows,
        "n_linear_fallback_rows": n_linear_fallback_rows,
    }


__all__ = [
    "AnchorStorageDType",
    "HostAnchorW0",
    "WiseFTMode",
    "wise_ft_blend",
]
