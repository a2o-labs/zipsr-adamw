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
"""Zero-`.item()`, zero-graph-break exact chunked linear cross-entropy.

Supports:
  - `lm_head: nn.Module | torch.Tensor` (plain `nn.Linear`, raw weight Tensor, or wrapped/quantized modules)
  - `chunk_size` and legacy alias `chunk_tokens`
  - `shift_labels`, `n_items`, `label_smoothing`, `logit_softcapping`, `logit_scale_multiply`,
    `logit_scale_divide`, `z_loss` / `z_loss_weight`, adaptive `target_mb`, `reduction`
  - Analytical softmax/softcap/z-loss backward accumulating weight gradients in-place via `addmm_`
    (zero `torch.autograd.grad`, zero `.item()` syncs, zero Dynamo graph breaks)
  - Multi-backend autocast (`cuda`, `cpu`, `xpu`, `mps`) and BF16-hidden + FP32-head alignment
  - Safe all-ignored fallback with `requires_grad=True` anchor and `parameters(recurse=True)` dtype probe

Note on `fsdp2_unshard=True`: wrapping only the Python forward call does not prevent FSDP2's
post-forward resharding hook from resharding `lm_head` before `loss.backward()` unless the caller
manages `set_reshard_after_forward(False)` outside the loss invocation.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_plain_linear(module: nn.Module) -> bool:
    """Return True only for an unwrapped, non-quantized `torch.nn.Linear`."""
    if type(module) is not nn.Linear:
        return False
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    if w.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return False
    if type(w) is not torch.Tensor and type(w) is not nn.Parameter:
        return False
    return True


def _resolve_chunk_size(
    n_tokens: int,
    vocab_size: int,
    *,
    chunk_size: int | None,
    target_mb: float,
) -> int:
    if chunk_size is not None:
        return max(1, min(n_tokens, int(chunk_size)))
    eff_mb = min(4096.0, max(1.0, float(target_mb)))
    bytes_per_token = max(1, int(vocab_size) * 16)
    budget_bytes = eff_mb * (1024.0 * 1024.0)
    auto_c = max(1, int(budget_bytes // bytes_per_token))
    if auto_c >= 128:
        auto_c = (auto_c // 128) * 128
    return max(1, min(n_tokens, auto_c))


def _compiler_disable(fn: Any) -> Any:
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
        return torch.compiler.disable(fn)
    return fn


@_compiler_disable
def _fsdp2_unshard_submodules(module: nn.Module) -> list[Any]:
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FSDPModule", None) if fsdp_mod is not None else None
    unsharded: list[Any] = []
    if fsdp_cls is not None:
        for sub in module.modules():
            if isinstance(sub, fsdp_cls) and hasattr(sub, "unshard"):
                handle = sub.unshard()
                if handle is not None and hasattr(handle, "wait"):
                    handle.wait()
                unsharded.append(sub)
    if not unsharded and hasattr(module, "unshard"):
        handle = module.unshard()
        if handle is not None and hasattr(handle, "wait"):
            handle.wait()
        unsharded.append(module)
    return unsharded


@_compiler_disable
def _fsdp2_reshard_submodules(modules: list[Any]) -> None:
    for sub in reversed(modules):
        reshard_fn = getattr(sub, "reshard", None)
        if callable(reshard_fn):
            reshard_fn()


@contextlib.contextmanager
def _maybe_fsdp2_unshard(module: nn.Module, enabled: bool) -> Iterator[None]:
    """Lazily call FSDP2 `unshard()`/`reshard()` around forward chunk execution only.

    For avoiding repeated AllGathers/ReduceScatters across `loss.backward()`, callers must
    configure FSDP2 `set_reshard_after_forward(False)` outside the loss call.
    """
    if not enabled:
        yield
        return
    unsharded = _fsdp2_unshard_submodules(module)
    try:
        yield
    finally:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)


def _compute_logit_scale(
    logit_scale_multiply: float | None,
    logit_scale_divide: float | None,
) -> float:
    eff = 1.0
    if logit_scale_multiply is not None:
        eff *= float(logit_scale_multiply)
    if logit_scale_divide is not None and float(logit_scale_divide) != 0.0:
        eff /= float(logit_scale_divide)
    return eff


def _chunk_loss_and_terms_branchless(
    logits_f32: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    label_smoothing: float,
    logit_softcapping: float | None,
    eff_scale: float,
    z_loss: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless per-chunk loss sum and valid token count (zero `.item()`, zero boolean index)."""
    valid_mask = targets != ignore_index
    valid_f = valid_mask.to(dtype=torch.float32)
    valid_count = valid_f.sum()

    if eff_scale != 1.0:
        logits_f32 = logits_f32 * eff_scale
    if logit_softcapping is not None and logit_softcapping > 0.0:
        cap = float(logit_softcapping)
        logits_f32 = cap * torch.tanh(logits_f32 / cap)

    ce_sum = F.cross_entropy(
        logits_f32,
        targets,
        ignore_index=ignore_index,
        reduction="sum",
        label_smoothing=float(label_smoothing),
    )
    total = ce_sum
    if z_loss > 0.0:
        lse = torch.logsumexp(logits_f32, dim=-1)
        total = total + float(z_loss) * ((lse * lse) * valid_f).sum()
    return total, valid_count


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Exact zero-`.item()`, zero-graph-break chunked linear CE with in-place `addmm_` backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        label_smoothing: float,
        logit_softcapping: float | None,
        eff_scale: float,
        z_loss: float,
        n_items: torch.Tensor | None,
        reduction: str,
    ) -> torch.Tensor:
        n_tokens = hidden.shape[0]
        device = hidden.device
        if hidden.is_cuda and torch.is_autocast_enabled("cuda"):
            compute_dtype = torch.get_autocast_dtype("cuda")
        elif hidden.dtype == weight.dtype:
            compute_dtype = hidden.dtype
        else:
            compute_dtype = torch.float32

        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )

        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        valid_count = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden[start:end]
                if h_c.dtype != compute_dtype:
                    h_c = h_c.to(dtype=compute_dtype)
                t_c = targets[start:end]
                logits_c = F.linear(h_c, w_comp, b_comp).float()
                c_loss, c_cnt = _chunk_loss_and_terms_branchless(
                    logits_c,
                    t_c,
                    ignore_index=ignore_index,
                    label_smoothing=label_smoothing,
                    logit_softcapping=logit_softcapping,
                    eff_scale=eff_scale,
                    z_loss=z_loss,
                )
                loss_sum = loss_sum + c_loss
                valid_count = valid_count + c_cnt

        if reduction == "sum":
            denom = torch.ones((), dtype=torch.float32, device=device)
            out = torch.where(
                valid_count > 0.0,
                loss_sum,
                torch.zeros((), dtype=torch.float32, device=device),
            )
        elif n_items is not None:
            denom = torch.clamp(n_items.to(device=device, dtype=torch.float32).reshape(()), min=1.0)
            out = torch.where(
                valid_count > 0.0,
                loss_sum / denom,
                torch.zeros((), dtype=torch.float32, device=device),
            )
        else:
            denom = torch.clamp(valid_count, min=1.0)
            out = torch.where(
                valid_count > 0.0,
                loss_sum / denom,
                torch.zeros((), dtype=torch.float32, device=device),
            )

        if bias is not None:
            ctx.save_for_backward(hidden, weight, bias, targets, valid_count, denom)
        else:
            ctx.save_for_backward(hidden, weight, targets, valid_count, denom)
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.label_smoothing = float(label_smoothing)
        ctx.logit_softcapping = logit_softcapping
        ctx.eff_scale = float(eff_scale)
        ctx.z_loss = float(z_loss)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        if ctx.has_bias:
            hidden, weight, bias, targets, valid_count, denom = ctx.saved_tensors
        else:
            hidden, weight, targets, valid_count, denom = ctx.saved_tensors
            bias = None

        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(bias is not None and ctx.needs_input_grad[2])

        n_tokens = hidden.shape[0]
        compute_dtype: torch.dtype = ctx.compute_dtype
        c_size: int = ctx.chunk_size
        ign: int = ctx.ignore_index
        ls: float = ctx.label_smoothing
        softcap: float | None = ctx.logit_softcapping
        eff_scale: float = ctx.eff_scale
        z_loss: float = ctx.z_loss
        softcap_active = softcap is not None and softcap > 0.0

        grad_h = torch.zeros_like(hidden) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_b = torch.zeros_like(bias) if need_b else None

        scale = torch.where(
            valid_count > 0.0,
            grad_output.to(dtype=torch.float32) / denom,
            torch.zeros((), dtype=torch.float32, device=hidden.device),
        )
        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )
        vocab_size = float(weight.shape[0])

        with torch.no_grad():
            for start in range(0, n_tokens, c_size):
                end = min(start + c_size, n_tokens)
                t_c = targets[start:end]
                valid_mask = t_c != ign

                h_orig = hidden[start:end]
                h_c = h_orig if h_orig.dtype == compute_dtype else h_orig.to(dtype=compute_dtype)
                logits_c = F.linear(h_c, w_comp, b_comp).float()
                if eff_scale != 1.0:
                    logits_c.mul_(eff_scale)
                tanh_c: torch.Tensor | None = None
                if softcap_active:
                    cap = float(softcap)  # type: ignore[arg-type]
                    tanh_c = torch.tanh(logits_c / cap)
                    logits_c = cap * tanh_c

                lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                probs_c = torch.exp(logits_c - lse_c)
                del logits_c

                if z_loss > 0.0:
                    probs_c.mul_(1.0 + (2.0 * z_loss) * lse_c)
                if ls > 0.0:
                    probs_c.sub_(ls / vocab_size)

                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
                valid_col = valid_mask.unsqueeze(-1).to(dtype=probs_c.dtype)
                probs_c.scatter_add_(1, safe_t.unsqueeze(1), -(1.0 - ls) * valid_col)
                probs_c.mul_(valid_col)
                if tanh_c is not None:
                    probs_c.mul_(1.0 - tanh_c * tanh_c)
                    del tanh_c
                if eff_scale != 1.0:
                    probs_c.mul_(eff_scale)
                probs_c.mul_(scale)
                d_logits_c = probs_c if probs_c.dtype == compute_dtype else probs_c.to(dtype=compute_dtype)
                del probs_c

                if grad_h is not None:
                    gh_c = torch.matmul(d_logits_c, w_comp)
                    grad_h[start:end] = gh_c if gh_c.dtype == grad_h.dtype else gh_c.to(dtype=grad_h.dtype)
                    del gh_c

                if grad_w is not None:
                    if grad_w.dtype == compute_dtype:
                        grad_w.addmm_(d_logits_c.t(), h_c)
                    elif grad_w.dtype == torch.float32:
                        grad_w.addmm_(d_logits_c.float().t(), h_c.float())
                    else:
                        grad_w.addmm_(
                            d_logits_c.to(dtype=grad_w.dtype).t(),
                            h_c.to(dtype=grad_w.dtype),
                        )

                if grad_b is not None:
                    grad_b.add_(d_logits_c.sum(dim=0, dtype=torch.float32).to(dtype=grad_b.dtype))

                del d_logits_c

        return (
            grad_h,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _chunked_module_fallback(
    hidden_2d: torch.Tensor,
    lm_head: nn.Module,
    targets_1d: torch.Tensor,
    *,
    chunk_size: int,
    ignore_index: int,
    label_smoothing: float,
    logit_softcapping: float | None,
    eff_scale: float,
    z_loss: float,
    n_items: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    """Branchless chunked forward/backward fallback for wrapped/quantized `lm_head` modules."""
    n_tokens = hidden_2d.shape[0]
    device = hidden_2d.device
    head_dtype = None
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point():
            head_dtype = p.dtype
            break

    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_valid = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        t_c = targets_1d[start:end]
        h_c = hidden_2d[start:end]
        if head_dtype is not None and h_c.dtype != head_dtype:
            h_c = h_c.to(dtype=head_dtype)
        logits_c = lm_head(h_c).float()
        c_loss, c_cnt = _chunk_loss_and_terms_branchless(
            logits_c,
            t_c,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            logit_softcapping=logit_softcapping,
            eff_scale=eff_scale,
            z_loss=z_loss,
        )
        total_loss = total_loss + c_loss
        total_valid = total_valid + c_cnt

    # Zero-multiplied anchor guarantees `loss.requires_grad=True` on all-ignored microbatches.
    anchor = hidden_2d.sum().float() * 0.0
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point() and p.requires_grad:
            anchor = anchor + p.sum().float() * 0.0
    total_loss = total_loss + anchor

    if reduction == "sum":
        return total_loss
    if n_items is not None:
        return total_loss / torch.clamp(n_items.to(device=device, dtype=torch.float32).reshape(()), min=1.0)
    return total_loss / torch.clamp(total_valid, min=1.0)


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head: nn.Module | torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: bool = False,
    n_items: torch.Tensor | float | int | None = None,
    label_smoothing: float = 0.0,
    logit_softcapping: float | None = None,
    logit_scale_multiply: float | None = None,
    logit_scale_divide: float | None = None,
    z_loss: float = 0.0,
    z_loss_weight: float | None = None,
    chunk_size: int | None = None,
    chunk_tokens: int | None = None,
    target_mb: float = 32.0,
    reduction: str = "mean",
    fsdp2_unshard: bool = False,
) -> torch.Tensor:
    """Compute cross-entropy over `(hidden, lm_head, labels)` without full `[N, V]` logits.

    Accepts either an `nn.Module` (plain `nn.Linear` or wrapped/quantized module) or a raw
    `torch.Tensor` weight matrix as `lm_head`, and accepts `chunk_tokens` as an alias for
    `chunk_size` for compatibility with legacy harnesses.
    """
    eff_z_loss = float(z_loss if z_loss_weight is None else z_loss_weight)
    eff_chunk_arg = chunk_tokens if chunk_tokens is not None else chunk_size
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction: {reduction!r} (expected 'mean' or 'sum')")
    if not (0.0 <= float(label_smoothing) < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if eff_z_loss < 0.0:
        raise ValueError(f"z_loss must be >= 0, got {eff_z_loss}")

    if shift_labels:
        if hidden.ndim < 2 or labels.ndim < 1:
            raise ValueError("shift_labels=True requires sequence dimension on hidden and labels")
        h_work = hidden[..., :-1, :].contiguous()
        t_work = labels[..., 1:].contiguous()
    else:
        h_work = hidden
        t_work = labels

    h_2d = h_work.reshape(-1, h_work.shape[-1])
    t_1d = t_work.reshape(-1).to(dtype=torch.long)
    if h_2d.shape[0] != t_1d.shape[0]:
        raise ValueError(
            f"Token count mismatch after flattening: hidden={h_2d.shape[0]} vs labels={t_1d.shape[0]}"
        )
    if h_2d.shape[0] == 0:
        return h_2d.sum().float() * 0.0

    if isinstance(lm_head, torch.Tensor):
        vocab_size = int(lm_head.shape[0])
    else:
        vocab_size = int(getattr(lm_head, "out_features", 0) or 0)
        if vocab_size <= 0 and hasattr(lm_head, "weight") and isinstance(lm_head.weight, torch.Tensor):
            vocab_size = int(lm_head.weight.shape[0])
        if vocab_size <= 0:
            vocab_size = 32000

    eff_chunk = _resolve_chunk_size(
        h_2d.shape[0],
        vocab_size,
        chunk_size=eff_chunk_arg,
        target_mb=target_mb,
    )
    eff_scale = _compute_logit_scale(logit_scale_multiply, logit_scale_divide)
    eff_softcap = float(logit_softcapping) if logit_softcapping is not None else None

    if n_items is None:
        n_items_t: torch.Tensor | None = None
    elif isinstance(n_items, torch.Tensor):
        n_items_t = n_items.to(device=h_2d.device, dtype=torch.float32).reshape(())
    else:
        n_items_t = torch.tensor(float(n_items), dtype=torch.float32, device=h_2d.device)

    if isinstance(lm_head, torch.Tensor):
        return _ChunkedLinearCrossEntropyFn.apply(
            h_2d,
            lm_head,
            bias,
            t_1d,
            eff_chunk,
            int(ignore_index),
            float(label_smoothing),
            eff_softcap,
            eff_scale,
            eff_z_loss,
            n_items_t,
            reduction,
        )

    with _maybe_fsdp2_unshard(lm_head, enabled=fsdp2_unshard):
        if _is_plain_linear(lm_head):
            assert isinstance(lm_head, nn.Linear)
            return _ChunkedLinearCrossEntropyFn.apply(
                h_2d,
                lm_head.weight,
                lm_head.bias,
                t_1d,
                eff_chunk,
                int(ignore_index),
                float(label_smoothing),
                eff_softcap,
                eff_scale,
                eff_z_loss,
                n_items_t,
                reduction,
            )
        return _chunked_module_fallback(
            h_2d,
            lm_head,
            t_1d,
            chunk_size=eff_chunk,
            ignore_index=int(ignore_index),
            label_smoothing=float(label_smoothing),
            logit_softcapping=eff_softcap,
            eff_scale=eff_scale,
            z_loss=eff_z_loss,
            n_items=n_items_t,
            reduction=reduction,
        )


chunked_lm_head_cross_entropy = chunked_linear_cross_entropy
