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
import math
import sys
import weakref
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_fsdp2_module(module: nn.Module) -> bool:
    """Return True if `module` is an FSDP2 `FSDPModule` or exposes `unshard`/`reshard`."""
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FSDPModule", None) if fsdp_mod is not None else None
    if fsdp_cls is not None and isinstance(module, fsdp_cls):
        return True
    return callable(getattr(module, "unshard", None)) and callable(getattr(module, "reshard", None))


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


def _is_fast_linear(module: nn.Module) -> bool:
    """Return True for plain `nn.Linear` or unsharded FSDP2 `FSDPLinear` with dense weight."""
    if not isinstance(module, nn.Linear):
        return False
    if type(module) is not nn.Linear and not _is_fsdp2_module(module):
        return False
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    if w.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return False
    if type(w) is not torch.Tensor and type(w) is not nn.Parameter:
        return False
    return True


def _get_fsdp2_reshard_after_forward(sub: Any) -> Any:
    """Read actual FSDP2 `post_forward_mesh_info` verbatim when present (preserves HSDP int degrees)."""
    get_state = getattr(sub, "_get_fsdp_state", None)
    if callable(get_state):
        state = get_state()
        pg = getattr(state, "_fsdp_param_group", None)
        if pg is not None and hasattr(pg, "post_forward_mesh_info"):
            return ("__mesh_info__", pg.post_forward_mesh_info)
    if hasattr(sub, "reshard_after_forward"):
        return sub.reshard_after_forward
    if hasattr(sub, "_reshard_after_forward"):
        return sub._reshard_after_forward
    return True


def _restore_fsdp2_reshard_after_forward(sub: Any, prev_raf: Any) -> None:
    """Restore FSDP2 `post_forward_mesh_info` verbatim (or call `set_reshard_after_forward`)."""
    if isinstance(prev_raf, tuple) and len(prev_raf) == 2 and prev_raf[0] == "__mesh_info__":
        get_state = getattr(sub, "_get_fsdp_state", None)
        if callable(get_state):
            pg = getattr(get_state(), "_fsdp_param_group", None)
            if pg is not None and hasattr(pg, "post_forward_mesh_info"):
                pg.post_forward_mesh_info = prev_raf[1]
                return
        prev_raf = prev_raf[1] is not None
    set_raf = getattr(sub, "set_reshard_after_forward", None)
    if callable(set_raf):
        set_raf(prev_raf)


def _make_fsdp2_zero_anchor_scalar(
    h_2d: torch.Tensor,
    lm_head: nn.Module,
    *,
    detach_input: bool = False,
) -> torch.Tensor:
    """Run a zero-token forward through `FSDPLinear` returning a `0.0`-scaled hook anchor scalar."""
    h_zero = h_2d[:0]
    if detach_input:
        h_zero = h_zero.detach()
    w = getattr(lm_head, "weight", None)
    if (
        isinstance(w, torch.Tensor)
        and not torch.is_autocast_enabled(h_zero.device.type)
        and h_zero.dtype != w.dtype
    ):
        h_zero = h_zero.to(dtype=w.dtype)
    # FSDP2 skips RegisterPostBackwardFunction if no input tensor requires_grad (frozen hidden).
    if not h_zero.requires_grad and (
        detach_input
        or any(
            isinstance(p, torch.Tensor) and p.requires_grad
            for p in lm_head.parameters(recurse=True)
        )
    ):
        h_zero = h_zero.detach().requires_grad_(True)
    y_zero = lm_head(h_zero)
    return y_zero.sum().to(dtype=torch.float32) * 0.0


def _attach_fsdp2_zero_anchor(
    h_2d: torch.Tensor,
    lm_head: nn.Module,
    *,
    precomputed_anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attach a zero-token `FSDPLinear` forward anchor so FSDP2 registers post-backward hooks."""
    if not (_is_fsdp2_module(lm_head) and torch.is_grad_enabled()):
        return h_2d
    if precomputed_anchor is not None:
        return h_2d + precomputed_anchor.to(device=h_2d.device, dtype=h_2d.dtype)
    zero_anchor = _make_fsdp2_zero_anchor_scalar(h_2d, lm_head, detach_input=False)
    return h_2d + zero_anchor.to(dtype=h_2d.dtype)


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
def _fsdp2_discover_modules(module: nn.Module) -> list[Any]:
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FSDPModule", None) if fsdp_mod is not None else None
    found: list[Any] = []
    if fsdp_cls is not None:
        for sub in module.modules():
            if isinstance(sub, fsdp_cls) and hasattr(sub, "unshard"):
                found.append(sub)
    if not found and hasattr(module, "unshard") and callable(module.unshard):
        found.append(module)
    return found


@_compiler_disable
def _fsdp2_unshard_submodules(module: nn.Module) -> list[tuple[Any, Any]]:
    unsharded: list[tuple[Any, Any]] = []
    for sub in _fsdp2_discover_modules(module):
        prev_raf = _get_fsdp2_reshard_after_forward(sub)
        set_raf = getattr(sub, "set_reshard_after_forward", None)
        if callable(set_raf):
            set_raf(False)
        handle = sub.unshard()
        if handle is not None and hasattr(handle, "wait"):
            handle.wait()
        unsharded.append((sub, prev_raf))
    return unsharded


@_compiler_disable
def _fsdp2_reshard_submodules(modules: list[tuple[Any, Any]]) -> None:
    for sub, prev_raf in reversed(modules):
        reshard_fn = getattr(sub, "reshard", None)
        if callable(reshard_fn):
            reshard_fn()
        _restore_fsdp2_reshard_after_forward(sub, prev_raf)


@_compiler_disable
def _bind_standalone_fsdp2_release(
    lm_head: nn.Module,
    unsharded: list[tuple[Any, Any]],
    out_tensors: tuple[torch.Tensor, ...],
) -> None:
    """Defer `fsdp2_unshard=True` reshard until post-backward (with GC finalizer for skipped bwd)."""
    req_out = tuple(t for t in out_tensors if t.requires_grad)
    if not req_out:
        _fsdp2_reshard_submodules(unsharded)
        return
    req_params = tuple(p for p in lm_head.parameters(recurse=True) if p.requires_grad)
    req_targets = req_params if req_params else req_out
    released = [False]
    handles: list[Any] = []
    finalizers: list[Any] = []

    def _done() -> None:
        if not released[0]:
            released[0] = True
            for fin in finalizers:
                fin.detach()
            finalizers.clear()
            for hd in handles:
                hd.remove()
            handles.clear()
            _fsdp2_reshard_submodules(unsharded)

    def _on_grad(_grad: torch.Tensor) -> None:
        torch.autograd.Variable._execution_engine.queue_callback(_done)

    for t in req_targets:
        handles.append(t.register_hook(_on_grad))
    for ot in req_out:
        finalizers.append(weakref.finalize(ot, _done))


@contextlib.contextmanager
def _maybe_fsdp2_unshard(module: nn.Module, enabled: bool) -> Iterator[None]:
    """Lazily call FSDP2 `unshard()`/`reshard()` around forward chunk execution only.

    For autograd-enabled `chunked_linear_cross_entropy` / `chunked_per_token_logps_and_entropy`
    calls, reshard is deferred to post-backward via `_bind_standalone_fsdp2_release` so saved
    unsharded weight tensors remain valid during `.backward()`.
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
        dev_type = device.type
        if dev_type in ("cuda", "xpu", "cpu", "mps") and torch.is_autocast_enabled(dev_type):
            compute_dtype = torch.get_autocast_dtype(dev_type)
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
                valid_mask = t_c != ignore_index
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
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
                # RT021-07: scrub ignored rows BEFORE F.linear so Inf/NaN hidden states cannot poison grads.
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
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
                probs_c = torch.where(valid_mask.unsqueeze(-1), probs_c, torch.zeros_like(probs_c))
                if tanh_c is not None:
                    probs_c.mul_(1.0 - tanh_c * tanh_c)
                    del tanh_c
                if eff_scale != 1.0:
                    probs_c.mul_(eff_scale)
                probs_c.mul_(scale)
                d_logits_c = (
                    probs_c if probs_c.dtype == compute_dtype else probs_c.to(dtype=compute_dtype)
                )
                del probs_c

                if grad_h is not None:
                    gh_c = torch.matmul(d_logits_c, w_comp)
                    grad_h[start:end] = (
                        gh_c if gh_c.dtype == grad_h.dtype else gh_c.to(dtype=grad_h.dtype)
                    )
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
        h_c = torch.where((t_c != ignore_index).unsqueeze(-1), h_c, torch.zeros_like(h_c))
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
        return total_loss / torch.clamp(
            n_items.to(device=device, dtype=torch.float32).reshape(()), min=1.0
        )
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
    _precomputed_zero_anchor: torch.Tensor | None = None,
    _skip_zero_anchor: bool = False,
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
    if logit_softcapping is not None and not (
        math.isfinite(float(logit_softcapping)) and float(logit_softcapping) > 0.0
    ):
        raise ValueError(
            f"logit_softcapping must be finite and > 0.0 when set, got {logit_softcapping}"
        )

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
        if (
            vocab_size <= 0
            and hasattr(lm_head, "weight")
            and isinstance(lm_head.weight, torch.Tensor)
        ):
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

    unsharded = _fsdp2_unshard_submodules(lm_head) if fsdp2_unshard else []
    try:
        if _is_fast_linear(lm_head):
            assert isinstance(lm_head, nn.Linear)
            h_in = (
                h_2d
                if _skip_zero_anchor
                else _attach_fsdp2_zero_anchor(
                    h_2d, lm_head, precomputed_anchor=_precomputed_zero_anchor
                )
            )
            out = _ChunkedLinearCrossEntropyFn.apply(
                h_in,
                lm_head.weight,
                lm_head.bias if lm_head.bias is not None else bias,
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
        else:
            out = _chunked_module_fallback(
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
    except BaseException:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)
        raise
    if unsharded:
        if torch.is_grad_enabled() and out.requires_grad:
            _bind_standalone_fsdp2_release(lm_head, unsharded, (out,))
        else:
            _fsdp2_reshard_submodules(unsharded)
    return out


chunked_lm_head_cross_entropy = chunked_linear_cross_entropy


def _resolve_compute_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    dev_type = hidden.device.type
    if dev_type in ("cuda", "xpu", "cpu", "mps") and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    if hidden.dtype == weight.dtype:
        return hidden.dtype
    return torch.float32


class _ChunkedLogpsEntropyFn(torch.autograd.Function):
    """Exact zero-`.item()` chunked per-token log-probs and optional Shannon entropy.

    Forward and backward materialize at most `[chunk_size, V]` logits in FP32, giving
    `O(chunk_size * V)` peak memory for long-completion RLVR (GRPO / PPO).
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        chunk_size: int,
        temperature: float,
        compute_entropy: bool,
        ignore_index: int,
        logit_softcapping: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens = hidden.shape[0]
        device = hidden.device
        compute_dtype = _resolve_compute_dtype(hidden, weight)
        temp_f = float(temperature)
        softcap_f = (
            float(logit_softcapping)
            if (logit_softcapping is not None and float(logit_softcapping) > 0.0)
            else None
        )

        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )

        logps_out = torch.empty(n_tokens, dtype=torch.float32, device=device)
        ent_out = torch.empty(
            n_tokens if compute_entropy else 0,
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden[start:end]
                if h_c.dtype != compute_dtype:
                    h_c = h_c.to(dtype=compute_dtype)
                t_c = targets[start:end]
                valid_mask = t_c != ignore_index
                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))

                z = F.linear(h_c, w_comp, b_comp).float()
                if temp_f != 1.0:
                    z = z / temp_f
                if softcap_f is not None:
                    z = softcap_f * torch.tanh(z / softcap_f)
                lse = torch.logsumexp(z, dim=-1)
                z_y = z.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                logp_c = torch.where(valid_mask, z_y - lse, torch.zeros_like(lse))
                logps_out[start:end] = logp_c

                if compute_entropy:
                    log_p = z - lse.unsqueeze(-1)
                    p_c = torch.exp(log_p)
                    ent_c = -(p_c * log_p).sum(dim=-1)
                    ent_out[start:end] = torch.where(valid_mask, ent_c, torch.zeros_like(ent_c))

        if bias is not None:
            ctx.save_for_backward(hidden, weight, bias, targets)
        else:
            ctx.save_for_backward(hidden, weight, targets)
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.chunk_size = int(chunk_size)
        ctx.temperature = temp_f
        ctx.compute_entropy = bool(compute_entropy)
        ctx.ignore_index = int(ignore_index)
        ctx.logit_softcapping = softcap_f
        return logps_out, ent_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_logps: torch.Tensor | None,
        grad_ent: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        if ctx.has_bias:
            hidden, weight, bias, targets = ctx.saved_tensors
        else:
            hidden, weight, targets = ctx.saved_tensors
            bias = None

        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(bias is not None and ctx.needs_input_grad[2])

        n_tokens = hidden.shape[0]
        compute_dtype: torch.dtype = ctx.compute_dtype
        c_size: int = ctx.chunk_size
        temp_f: float = ctx.temperature
        compute_entropy: bool = ctx.compute_entropy
        ign: int = ctx.ignore_index
        softcap_f: float | None = ctx.logit_softcapping

        grad_h = torch.zeros_like(hidden) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_b = torch.zeros_like(bias) if need_b else None

        if grad_logps is None and grad_ent is None:
            return grad_h, grad_w, grad_b, None, None, None, None, None, None

        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )

        with torch.no_grad():
            for start in range(0, n_tokens, c_size):
                end = min(start + c_size, n_tokens)
                t_c = targets[start:end]
                valid_mask = t_c != ign
                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))

                h_orig = hidden[start:end]
                h_c = h_orig if h_orig.dtype == compute_dtype else h_orig.to(dtype=compute_dtype)
                # RT021-07: scrub ignored rows BEFORE F.linear so Inf/NaN hidden states cannot poison grads.
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
                z = F.linear(h_c, w_comp, b_comp).float()
                if temp_f != 1.0:
                    z = z / temp_f
                tanh_c: torch.Tensor | None = None
                if softcap_f is not None:
                    tanh_c = torch.tanh(z / softcap_f)
                    z = softcap_f * tanh_c
                lse = torch.logsumexp(z, dim=-1, keepdim=True)
                p_c = torch.exp(z - lse)

                d_z = torch.zeros_like(p_c)
                if grad_logps is not None:
                    gl_c = grad_logps[start:end].float().unsqueeze(-1)
                    # d(logp_y)/dz_j = (1_{j==y} - p_j)
                    d_logp = -p_c * gl_c
                    d_logp.scatter_add_(1, safe_t.unsqueeze(1), gl_c)
                    d_z.add_(d_logp)

                if compute_entropy and grad_ent is not None:
                    ge_c = grad_ent[start:end].float().unsqueeze(-1)
                    # H = -sum p log p => dH/dz_j = -p_j * (z_j - lse + H)
                    log_p = z - lse
                    ent_c = -(p_c * log_p).sum(dim=-1, keepdim=True)
                    d_z.add_(-p_c * (log_p + ent_c) * ge_c)

                d_z = torch.where(valid_mask.unsqueeze(-1), d_z, torch.zeros_like(d_z))
                if tanh_c is not None:
                    d_z.mul_(1.0 - tanh_c * tanh_c)
                    del tanh_c
                if temp_f != 1.0:
                    d_z.div_(temp_f)

                d_logits_c = d_z if d_z.dtype == compute_dtype else d_z.to(dtype=compute_dtype)
                del d_z, p_c, z

                if grad_h is not None:
                    gh_c = torch.matmul(d_logits_c, w_comp)
                    grad_h[start:end] = (
                        gh_c if gh_c.dtype == grad_h.dtype else gh_c.to(dtype=grad_h.dtype)
                    )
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

        return grad_h, grad_w, grad_b, None, None, None, None, None, None


def _chunked_logps_module_fallback(
    hidden_2d: torch.Tensor,
    lm_head: nn.Module,
    targets_1d: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None,
    chunk_size: int,
    temperature: float,
    compute_entropy: bool,
    ignore_index: int,
    logit_softcapping: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked module-call fallback for wrapped/quantized `lm_head` lacking raw `.weight` (`RT021-07`)."""
    n_tokens = hidden_2d.shape[0]
    head_dtype = None
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point():
            head_dtype = p.dtype
            break
    temp_f = float(temperature)
    softcap_f = float(logit_softcapping) if logit_softcapping is not None else None
    mod_has_bias = getattr(lm_head, "bias", None) is not None
    logps_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        t_c = targets_1d[start:end]
        valid_mask = t_c != ignore_index
        safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
        h_c = hidden_2d[start:end]
        if head_dtype is not None and h_c.dtype != head_dtype:
            h_c = h_c.to(dtype=head_dtype)
        h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
        z = lm_head(h_c).float()
        if lm_head_bias is not None and not mod_has_bias:
            z = z + lm_head_bias.float()
        if temp_f != 1.0:
            z = z / temp_f
        if softcap_f is not None:
            z = softcap_f * torch.tanh(z / softcap_f)
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        log_p = z - lse
        lp_c = log_p.gather(1, safe_t.unsqueeze(1)).squeeze(1)
        logps_chunks.append(torch.where(valid_mask, lp_c, torch.zeros_like(lp_c)))
        if compute_entropy:
            p_c = torch.exp(log_p)
            ent_c = -(p_c * log_p).sum(dim=-1)
            ent_chunks.append(torch.where(valid_mask, ent_c, torch.zeros_like(ent_c)))
    logps_1d = torch.cat(logps_chunks, dim=0) if logps_chunks else hidden_2d[:, 0].float() * 0.0
    ent_1d = (
        (torch.cat(ent_chunks, dim=0) if ent_chunks else hidden_2d[:, 0].float() * 0.0)
        if compute_entropy
        else None
    )
    return logps_1d, ent_1d


def chunked_per_token_logps_and_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: nn.Module | torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    logits_to_keep: int | None = None,
    shift_inputs: bool = True,
    temperature: float = 1.0,
    compute_entropy: bool = False,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    logit_softcapping: float | None = None,
    fsdp2_unshard: bool = False,
    _precomputed_zero_anchor: torch.Tensor | None = None,
    _skip_zero_anchor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact per-token log-probabilities and optional Shannon entropy in `[chunk_size, V]` slices.

    Alignment contract:
      - When `logits_to_keep is not None`:
        - If `shift_inputs=True` (default): requires `hidden_states.shape[1] >= k + 1` and
          aligns `hidden[:, -k-1:-1]` with `target_ids[:, -k:]` (prevents causal self-prediction leak).
        - If `shift_inputs=False`: aligns pre-shifted `hidden[:, -k:]` with `target_ids[:, -k:]`.
      - When `logits_to_keep is None`:
        - If `hidden_states.shape[1] == target_ids.shape[1]`: applies causal shift (`[:, :-1]` vs `[:, 1:]`).
        - Else if `hidden_states.shape[1] >= target_ids.shape[1] + 1`: aligns `[:, -t_len-1:-1]` vs `target_ids`.
    - Accepts `lm_head_weight: nn.Module | torch.Tensor` uniformly; `fsdp2_unshard=True` requires an `nn.Module`.
    - Optional `logit_softcapping` applies `sc * tanh(logits / sc)` prior to `log_softmax` (Gemma-2/3/4 RLVR).
    - Zero `.item()` host syncs; empty returns stay anchored to `hidden_states` for autograd safety.
    """
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}")
    if logit_softcapping is not None and not (
        math.isfinite(float(logit_softcapping)) and float(logit_softcapping) > 0.0
    ):
        raise ValueError(
            f"logit_softcapping must be finite and > 0.0 when set, got {logit_softcapping}"
        )
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if hidden_states.ndim != 3 or target_ids.ndim != 2:
        raise ValueError(
            f"Expected hidden_states [B, T, H] and target_ids [B, T_tgt], got "
            f"{tuple(hidden_states.shape)} and {tuple(target_ids.shape)}"
        )
    bsz, h_len, h_dim = hidden_states.shape
    t_bsz, t_len = target_ids.shape
    if bsz != t_bsz:
        raise ValueError(f"Batch size mismatch: hidden={bsz} vs target_ids={t_bsz}")

    if logits_to_keep is not None:
        k = int(logits_to_keep)
        if k < 0:
            raise ValueError(f"logits_to_keep must be >= 0, got {k}")
        if k == 0:
            empty = hidden_states[:, :0, 0].float() * 0.0
            return empty, (empty.clone() if compute_entropy else None)
        if shift_inputs:
            if h_len < k + 1:
                raise ValueError(
                    f"Causal shift requires hidden_states seq len >= logits_to_keep + 1 "
                    f"(got hidden={h_len}, logits_to_keep={k}). Pass shift_inputs=False only "
                    "if hidden_states and target_ids are already pre-shifted."
                )
            h_keep = hidden_states[:, -k - 1 : -1, :]
        elif h_len >= k:
            h_keep = hidden_states[:, -k:, :]
        else:
            raise ValueError(f"hidden_states seq len {h_len} too short for logits_to_keep={k}")
        if t_len < k:
            raise ValueError(f"target_ids seq len {t_len} too short for logits_to_keep={k}")
        y_keep = target_ids[:, -k:]
    elif h_len == t_len:
        if h_len < 2:
            empty = hidden_states[:, :0, 0].float() * 0.0
            return empty, (empty.clone() if compute_entropy else None)
        h_keep = hidden_states[:, :-1, :]
        y_keep = target_ids[:, 1:]
    elif h_len >= t_len + 1:
        h_keep = hidden_states[:, -t_len - 1 : -1, :]
        y_keep = target_ids
    else:
        raise ValueError(f"Incompatible sequence lengths: hidden={h_len}, target_ids={t_len}")

    keep_len = y_keep.shape[1]
    h_2d = h_keep.contiguous().reshape(-1, h_dim)
    y_1d = y_keep.contiguous().reshape(-1).to(dtype=torch.long)
    eff_chunk = max(1, min(int(chunk_size), max(1, h_2d.shape[0])))

    if not isinstance(lm_head_weight, nn.Module) and fsdp2_unshard:
        raise ValueError(
            "fsdp2_unshard=True requires passing the FSDP2-wrapped lm_head nn.Module, not a raw Tensor."
        )
    unsharded = (
        _fsdp2_unshard_submodules(lm_head_weight)
        if (fsdp2_unshard and isinstance(lm_head_weight, nn.Module))
        else []
    )
    try:
        use_fast_fn = True
        if isinstance(lm_head_weight, nn.Module):
            inner_mod = (
                lm_head_weight.lm_head
                if isinstance(lm_head_weight, ZipSRFSDP2LMHead)
                else lm_head_weight
            )
            raw_w = getattr(inner_mod, "weight", None)
            if isinstance(raw_w, torch.Tensor):
                h_in = (
                    h_2d
                    if _skip_zero_anchor
                    else _attach_fsdp2_zero_anchor(
                        h_2d, inner_mod, precomputed_anchor=_precomputed_zero_anchor
                    )
                )
                w_t = raw_w
                mod_b = getattr(inner_mod, "bias", None)
                b_t = mod_b if mod_b is not None else lm_head_bias
            else:
                use_fast_fn = False
                logps_1d, ent_1d = _chunked_logps_module_fallback(
                    h_2d,
                    lm_head_weight,
                    y_1d,
                    lm_head_bias=lm_head_bias,
                    chunk_size=eff_chunk,
                    temperature=float(temperature),
                    compute_entropy=bool(compute_entropy),
                    ignore_index=int(ignore_index),
                    logit_softcapping=None
                    if logit_softcapping is None
                    else float(logit_softcapping),
                )
        else:
            h_in = h_2d
            w_t = lm_head_weight
            b_t = lm_head_bias
        if use_fast_fn:
            logps_1d, ent_1d = _ChunkedLogpsEntropyFn.apply(
                h_in,
                w_t,
                b_t,
                y_1d,
                eff_chunk,
                float(temperature),
                bool(compute_entropy),
                int(ignore_index),
                None if logit_softcapping is None else float(logit_softcapping),
            )
    except BaseException:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)
        raise
    logps_2d = logps_1d.reshape(bsz, keep_len)
    ent_2d = ent_1d.reshape(bsz, keep_len) if (compute_entropy and ent_1d is not None) else None
    if unsharded and isinstance(lm_head_weight, nn.Module):
        out_t = (logps_2d, ent_2d) if ent_2d is not None else (logps_2d,)
        if torch.is_grad_enabled() and any(t.requires_grad for t in out_t):
            _bind_standalone_fsdp2_release(lm_head_weight, unsharded, out_t)
        else:
            _fsdp2_reshard_submodules(unsharded)
    return logps_2d, ent_2d


class ZipSRFSDP2LMHead(nn.Module):
    """Lightweight wrapper around plain or FSDP2-wrapped `lm_head` for chunked loss/logps.

    - On plain `nn.Linear`: zero-overhead passthrough to `chunked_linear_cross_entropy` and
      `chunked_per_token_logps_and_entropy`.
    - On FSDP2-wrapped modules: sets `set_reshard_after_forward(False)` and calls `unshard()`
      once across forward + backward, then reshards and restores prior `reshard_after_forward`
      deterministically at the end of backward (via autograd `queue_callback` for standalone
      calls, or on context exit when using `with head.unsharded_context():`).
    """

    def __init__(
        self,
        lm_head: nn.Module,
        *,
        default_chunk_size: int | None = None,
        default_target_mb: float = 32.0,
        auto_manage_reshard: bool = True,
    ) -> None:
        super().__init__()
        self.lm_head = lm_head
        self.default_chunk_size = default_chunk_size
        self.default_target_mb = float(default_target_mb)
        self.auto_manage_reshard = bool(auto_manage_reshard)
        self._in_context: int = 0
        self._active_owners: int = 0
        self._held_entries: list[tuple[Any, Any]] = []
        self._has_fsdp2_submodules: bool = bool(_fsdp2_discover_modules(lm_head))
        self._ctx_zero_anchor: torch.Tensor | None = None
        self._ctx_zero_anchor_dev: torch.device | None = None
        self._ctx_anchor_gen: int = 0
        self._ctx_saw_backward: bool = False
        self._ctx_pending_done: list[Any] = []

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)

    @_compiler_disable
    def _reduce_deferred_fsdp2_grads(
        self, saved_grads: list[tuple[Any, str, torch.Tensor]]
    ) -> None:
        """Reduce-scatter unsharded grads captured prior to `sub.reshard()` onto sharded `DTensor`s."""
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            for sub, pname, g in saved_grads:
                p = dict(sub.named_parameters(recurse=False)).get(pname)
                if p is not None:
                    p.grad = g if p.grad is None else (p.grad + g)
            return
        try:
            from torch.distributed.tensor import DTensor
        except ImportError:
            return
        for sub, pname, g in saved_grads:
            p = dict(sub.named_parameters(recurse=False)).get(pname)
            if p is None:
                continue
            if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
                p.grad = g if p.grad is None else (p.grad + g)
                continue
            pls = p.placements
            mesh = p.device_mesh
            shard_dims = [
                (i, int(pl.dim)) for i, pl in enumerate(pls) if type(pl).__name__ == "Shard"
            ]
            if len(shard_dims) != 1 or shard_dims[0][1] != 0 or g.shape != p.shape:
                continue
            sh_m_dim = shard_dims[0][0]
            g_work = g.clone()
            for m_dim in range(int(getattr(mesh, "ndim", 1))):
                if int(mesh.size(m_dim)) > 1:
                    dist.all_reduce(g_work, op=dist.ReduceOp.AVG, group=mesh.get_group(m_dim))
            ws = int(mesh.size(sh_m_dim))
            rk = int(mesh.get_local_rank(sh_m_dim))
            local_g = torch.tensor_split(g_work, ws, dim=0)[rk].contiguous()
            dt_g = DTensor.from_local(
                local_g,
                device_mesh=mesh,
                placements=pls,
                run_check=False,
                shape=p.shape,
                stride=p.stride(),
            )
            p.grad = dt_g if p.grad is None else (p.grad + dt_g)

    @_compiler_disable
    def _bind_ctx_output_release(self, tensors: tuple[torch.Tensor, ...]) -> None:
        """Hold unsharded FSDP2 weights alive until every output created in context finishes backward or GCs."""
        req_out = tuple(t for t in tensors if t.requires_grad)
        if not req_out:
            return
        self._active_owners += 1
        released = [False]
        handles: list[Any] = []
        finalizers: list[Any] = []
        self_ref = weakref.ref(self)

        def _done(*, ran_bwd: bool = False) -> None:
            if not released[0]:
                released[0] = True
                for fin in finalizers:
                    fin.detach()
                finalizers.clear()
                for hd in handles:
                    hd.remove()
                handles.clear()
                obj = self_ref()
                if obj is not None:
                    if ran_bwd:
                        obj._ctx_saw_backward = True
                    obj._release_fsdp2()

        def _on_grad(_grad: torch.Tensor) -> None:
            torch.autograd.Variable._execution_engine.queue_callback(lambda: _done(ran_bwd=True))

        self._ctx_pending_done.append(_done)
        for ot in req_out:
            handles.append(ot.register_hook(_on_grad))
            finalizers.append(weakref.finalize(ot, _done))

    @_compiler_disable
    def _acquire_fsdp2(self) -> bool:
        if not self.auto_manage_reshard:
            return False
        modules = _fsdp2_discover_modules(self.lm_head)
        if not modules:
            return False
        if self._active_owners == 0:
            held: list[tuple[Any, Any]] = []
            for sub in modules:
                prev_raf = _get_fsdp2_reshard_after_forward(sub)
                set_raf = getattr(sub, "set_reshard_after_forward", None)
                if callable(set_raf):
                    set_raf(False)
                handle = sub.unshard()
                if handle is not None and hasattr(handle, "wait"):
                    handle.wait()
                held.append((sub, prev_raf))
            self._held_entries = held
        self._active_owners += 1
        return True

    @_compiler_disable
    def _release_fsdp2(self) -> None:
        if self._active_owners > 0:
            self._active_owners -= 1
        if self._active_owners == 0 and self._held_entries:
            entries = self._held_entries
            saw_bwd = self._ctx_saw_backward
            self._held_entries = []
            self._ctx_saw_backward = False
            self._ctx_pending_done.clear()
            saved_grads: list[tuple[Any, str, torch.Tensor]] = []
            if saw_bwd:
                for sub, _prev_raf in entries:
                    for pname, p in sub.named_parameters(recurse=False):
                        g = p.grad
                        if isinstance(g, torch.Tensor) and not (
                            hasattr(g, "device_mesh") and hasattr(g, "placements")
                        ):
                            saved_grads.append((sub, pname, g.detach()))
            for sub, prev_raf in reversed(entries):
                reshard_fn = getattr(sub, "reshard", None)
                if callable(reshard_fn):
                    reshard_fn()
                _restore_fsdp2_reshard_after_forward(sub, prev_raf)
            if saved_grads:
                self._reduce_deferred_fsdp2_grads(saved_grads)

    @_compiler_disable
    def reshard(self) -> None:
        """Manually release any held FSDP2 unshard state and restore `reshard_after_forward`."""
        self._ctx_zero_anchor = None
        self._ctx_zero_anchor_dev = None
        self._active_owners = 1
        self._release_fsdp2()

    @_compiler_disable
    def _bind_post_backward_release(self, tensors: tuple[torch.Tensor, ...]) -> None:
        req_out = tuple(t for t in tensors if t.requires_grad)
        req_params = tuple(p for p in self.lm_head.parameters(recurse=True) if p.requires_grad)
        req_targets = req_params if req_params else req_out
        if not req_targets:
            self._release_fsdp2()
            return
        released = [False]
        handles: list[Any] = []
        finalizers: list[Any] = []
        self_ref = weakref.ref(self)

        def _done() -> None:
            if not released[0]:
                released[0] = True
                for fin in finalizers:
                    fin.detach()
                finalizers.clear()
                for hd in handles:
                    hd.remove()
                handles.clear()
                obj = self_ref()
                if obj is not None:
                    obj._release_fsdp2()

        def _on_grad(_grad: torch.Tensor) -> None:
            torch.autograd.Variable._execution_engine.queue_callback(_done)

        for t in req_targets:
            handles.append(t.register_hook(_on_grad))
        for ot in req_out:
            finalizers.append(weakref.finalize(ot, _done))

    @contextlib.contextmanager
    def unsharded_context(self) -> Iterator[None]:
        """Keep an FSDP2 `lm_head` unsharded with `reshard_after_forward=False` across fwd+bwd."""
        self._in_context += 1
        acquired = False
        pending_start = len(self._ctx_pending_done)
        try:
            acquired = self._acquire_fsdp2()
            yield
        except BaseException:
            # On abort/exception, immediately release output ownership tokens created in this context.
            aborted = self._ctx_pending_done[pending_start:]
            del self._ctx_pending_done[pending_start:]
            for done_fn in aborted:
                done_fn(ran_bwd=False)
            raise
        finally:
            self._in_context -= 1
            if self._in_context == 0:
                self._ctx_zero_anchor = None
                self._ctx_zero_anchor_dev = None
            if acquired:
                self._release_fsdp2()

    def chunked_loss(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        *,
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
        target_mb: float | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute chunked linear cross-entropy while managing FSDP2 resharding cleanly."""
        eff_chunk = self.default_chunk_size if chunk_size is None else chunk_size
        eff_mb = self.default_target_mb if target_mb is None else target_mb
        need_fsdp2 = (
            self.auto_manage_reshard
            and self._in_context == 0
            and (self._has_fsdp2_submodules or hasattr(self.lm_head, "unshard"))
        )
        in_ctx_fsdp2 = (
            self._in_context > 0 and self.auto_manage_reshard and bool(self._held_entries)
        )
        acquired = self._acquire_fsdp2() if need_fsdp2 else False
        try:
            loss = chunked_linear_cross_entropy(
                hidden,
                self.lm_head,
                labels,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
                n_items=n_items,
                label_smoothing=label_smoothing,
                logit_softcapping=logit_softcapping,
                logit_scale_multiply=logit_scale_multiply,
                logit_scale_divide=logit_scale_divide,
                z_loss=z_loss,
                z_loss_weight=z_loss_weight,
                chunk_size=eff_chunk,
                chunk_tokens=chunk_tokens,
                target_mb=eff_mb,
                reduction=reduction,
                fsdp2_unshard=False,
                _skip_zero_anchor=in_ctx_fsdp2,
            )
        except BaseException:
            if acquired:
                self._release_fsdp2()
            raise
        if acquired:
            if torch.is_grad_enabled() and loss.requires_grad:
                self._bind_post_backward_release((loss,))
            else:
                self._release_fsdp2()
        elif in_ctx_fsdp2 and torch.is_grad_enabled() and loss.requires_grad:
            self._bind_ctx_output_release((loss,))
        return loss

    def chunked_logps_and_entropy(
        self,
        hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        logits_to_keep: int | None = None,
        shift_inputs: bool = True,
        temperature: float = 1.0,
        compute_entropy: bool = False,
        chunk_size: int | None = None,
        ignore_index: int = -100,
        logit_softcapping: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute chunked per-token log-probs/entropy while managing FSDP2 resharding cleanly."""
        eff_chunk = (
            self.default_chunk_size
            if (chunk_size is None and self.default_chunk_size is not None)
            else (1024 if chunk_size is None else chunk_size)
        )
        need_fsdp2 = (
            self.auto_manage_reshard
            and self._in_context == 0
            and (self._has_fsdp2_submodules or hasattr(self.lm_head, "unshard"))
        )
        in_ctx_fsdp2 = (
            self._in_context > 0 and self.auto_manage_reshard and bool(self._held_entries)
        )
        acquired = self._acquire_fsdp2() if need_fsdp2 else False
        try:
            logps, ent = chunked_per_token_logps_and_entropy(
                hidden_states,
                self.lm_head,
                target_ids,
                logits_to_keep=logits_to_keep,
                shift_inputs=shift_inputs,
                temperature=temperature,
                compute_entropy=compute_entropy,
                chunk_size=eff_chunk,
                ignore_index=ignore_index,
                logit_softcapping=logit_softcapping,
                fsdp2_unshard=False,
                _skip_zero_anchor=in_ctx_fsdp2,
            )
        except BaseException:
            if acquired:
                self._release_fsdp2()
            raise
        out_t = (logps, ent) if ent is not None else (logps,)
        if acquired:
            if torch.is_grad_enabled() and any(t.requires_grad for t in out_t):
                self._bind_post_backward_release(out_t)
            else:
                self._release_fsdp2()
        elif in_ctx_fsdp2 and torch.is_grad_enabled() and any(t.requires_grad for t in out_t):
            self._bind_ctx_output_release(out_t)
        return logps, ent
