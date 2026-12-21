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
"""Standalone small-batch vs. large-batch crossover benchmark (`BS = 1, 4, 16, 64` x `grad_ckpt`).

Compares `torch.optim.AdamW(fused=True)` vs `ZipSRAdamW` vs optional `torchao` 4-bit AdamW
on a ModernLlama-style decoder block stack (`RMSNorm`, `SwiGLU`, `chunked_linear_cross_entropy`).
Zero hard dependencies beyond `torch>=2.4` and `zipsr-adamw`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from zipsr_adamw import build_zipsr_adamw
from zipsr_adamw.losses import chunked_linear_cross_entropy

_PRESETS: dict[str, dict[str, int]] = {
    "3.5b": {
        "vocab_size": 32000,
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "num_layers": 28,
        "num_heads": 24,
    },
    "6.7b": {
        "vocab_size": 32000,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_layers": 32,
        "num_heads": 32,
    },
    "tiny": {
        "vocab_size": 2048,
        "hidden_size": 256,
        "intermediate_size": 688,
        "num_layers": 2,
        "num_heads": 4,
    },
}


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.weight


class _LlamaBlock(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.attn_norm = _RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ffn_norm = _RMSNorm(d)
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).contiguous().view(b, t, d))
        hf = self.ffn_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(hf)) * self.up_proj(hf))


class _ModernLlamaBench(nn.Module):
    def __init__(self, cfg: dict[str, int], *, grad_ckpt: bool) -> None:
        super().__init__()
        self.grad_ckpt = bool(grad_ckpt)
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(
            [
                _LlamaBlock(cfg["hidden_size"], cfg["intermediate_size"], cfg["num_heads"])
                for _ in range(cfg["num_layers"])
            ]
        )
        self.norm = _RMSNorm(cfg["hidden_size"])
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            if self.grad_ckpt and h.requires_grad:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        return self.norm(h)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.reset_peak_memory_stats(device)


def _peak_gib(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
    if device.type == "xpu" and hasattr(torch, "xpu"):
        return float(torch.xpu.max_memory_allocated(device)) / float(1024**3)
    return 0.0


def _build_optimizer(kind: str, model: nn.Module, *, lr: float, device: torch.device) -> Any:
    if kind == "adamw_fused":
        use_fused = device.type == "cuda"
        return torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=use_fused
        )
    if kind == "zipsr":
        bundle = build_zipsr_adamw(
            model,
            mode="bf16_sr_noeco",
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.1,
            cast_2d_to_bf16=True,
            create_step_controller=False,
        )
        return bundle.optimizer
    if kind == "torchao_4bit":
        try:
            from torchao.optim import AdamW4bit  # type: ignore[import-not-found]
        except ImportError:
            return None
        return AdamW4bit(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    raise ValueError(f"Unsupported optimizer kind={kind!r}")


def _run_cell(
    cfg: dict[str, int],
    *,
    opt_kind: str,
    batch_size: int,
    seq_len: int,
    grad_ckpt: bool,
    device: torch.device,
    warmup: int,
    steps: int,
    lr: float,
    chunk_size: int,
) -> dict[str, Any]:
    dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
    torch.manual_seed(0)
    try:
        model = _ModernLlamaBench(cfg, grad_ckpt=grad_ckpt).to(device=device, dtype=dtype)
        opt = _build_optimizer(opt_kind, model, lr=lr, device=device)
        if opt is None:
            return {
                "status": "SKIPPED_NOT_INSTALLED",
                "optimizer": opt_kind,
                "bsz": batch_size,
                "grad_ckpt": grad_ckpt,
            }
        n_params = sum(p.numel() for p in model.parameters())
        _sync(device)
        _reset_peak(device)
        step_ms: list[float] = []
        opt_ms: list[float] = []
        use_ac = device.type in ("cuda", "xpu")
        for s in range(warmup + steps):
            x = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len), device=device)
            _sync(device)
            t0 = time.perf_counter()
            if use_ac:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    h = model.forward_hidden(x)
                    loss = chunked_linear_cross_entropy(
                        h, model.lm_head, labels=x, shift_labels=True, chunk_size=chunk_size
                    )
            else:
                h = model.forward_hidden(x)
                loss = chunked_linear_cross_entropy(
                    h, model.lm_head, labels=x, shift_labels=True, chunk_size=chunk_size
                )
            loss.backward()
            _sync(device)
            to0 = time.perf_counter()
            opt.step()
            opt.zero_grad(set_to_none=True)
            _sync(device)
            t1 = time.perf_counter()
            if s >= warmup:
                step_ms.append((t1 - t0) * 1000.0)
                opt_ms.append((t1 - to0) * 1000.0)
        med_step = statistics.median(step_ms)
        med_opt = statistics.median(opt_ms)
        toks_per_s = float(batch_size * seq_len) / max(med_step / 1000.0, 1e-9)
        return {
            "status": "OK",
            "optimizer": opt_kind,
            "bsz": batch_size,
            "seq_len": seq_len,
            "grad_ckpt": grad_ckpt,
            "n_params": int(n_params),
            "step_ms_median": round(med_step, 3),
            "opt_step_ms_median": round(med_opt, 3),
            "tok_per_s": round(toks_per_s, 1),
            "peak_gib": round(_peak_gib(device), 3),
            "loss_last": round(float(loss.detach().float().item()), 6)
            if math.isfinite(float(loss.detach().float().item()))
            else "nan",
        }
    except torch.OutOfMemoryError:
        return {
            "status": "OOM",
            "optimizer": opt_kind,
            "bsz": batch_size,
            "seq_len": seq_len,
            "grad_ckpt": grad_ckpt,
        }
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Small-batch vs. large-batch crossover benchmark for ZipSR-AdamW."
    )
    parser.add_argument(
        "--preset",
        choices=sorted(_PRESETS.keys()),
        default="3.5b",
        help="Model size preset (default: 3.5b).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device (cuda/xpu/cpu).",
    )
    parser.add_argument(
        "--batch-sizes", default="1,4,16,64", help="Comma-separated micro-batch sizes."
    )
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length per sample.")
    parser.add_argument(
        "--grad-ckpt", default="false,true", help="Comma-separated booleans (false,true)."
    )
    parser.add_argument(
        "--optimizers", default="adamw_fused,zipsr,torchao_4bit", help="Comma-separated optimizers."
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warmup steps per cell.")
    parser.add_argument("--steps", type=int, default=5, help="Measured steps per cell.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Chunked CE token chunk size.")
    parser.add_argument("--out", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    cfg = _PRESETS[args.preset]
    device = torch.device(args.device)
    bszs = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    ckpts = [
        x.strip().lower() in ("1", "true", "yes") for x in args.grad_ckpt.split(",") if x.strip()
    ]
    opts = [x.strip() for x in args.optimizers.split(",") if x.strip()]

    results: list[dict[str, Any]] = []
    for ckpt in ckpts:
        for bsz in bszs:
            for opt_kind in opts:
                res = _run_cell(
                    cfg,
                    opt_kind=opt_kind,
                    batch_size=bsz,
                    seq_len=args.seq_len,
                    grad_ckpt=ckpt,
                    device=device,
                    warmup=args.warmup,
                    steps=args.steps,
                    lr=args.lr,
                    chunk_size=args.chunk_size,
                )
                results.append(res)
                print(json.dumps(res, sort_keys=True))

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"preset": args.preset, "config": cfg, "device": str(device), "results": results}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
