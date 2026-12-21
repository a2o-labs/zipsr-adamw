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
"""Consumer-GPU (16 GiB class) full-parameter SFT demo template (~3B scale config).

Combines:
  - Masterless BF16 `ZipSRAdamW` (`bf16_sr_noeco`, `3.0625 B/p` persistent on 2D weights)
  - `chunked_linear_cross_entropy` (no full `[B*T, V]` FP32 logit materialization)
  - Activation checkpointing (`torch.utils.checkpoint.checkpoint`)
  - Optional transient FP32 gradient accumulation (`use_transient_fp32_grad="auto"`)

Pass `--dry-run-tiny` (default) to verify end-to-end on CPU in < 1 second without downloading data.
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from zipsr_adamw import build_zipsr_adamw
from zipsr_adamw.losses import chunked_linear_cross_entropy


class _Block(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).to(dtype=self.up.weight.dtype)
        return x + self.down(torch.nn.functional.gelu(self.up(h))).to(dtype=x.dtype)


class _TinyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 1024,
        d_model: int = 128,
        d_ff: int = 256,
        n_layers: int = 2,
        use_grad_ckpt: bool = True,
    ) -> None:
        super().__init__()
        self.use_grad_ckpt = use_grad_ckpt
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_Block(d_model, d_ff) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for blk in self.blocks:
            if self.use_grad_ckpt and self.training:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return self.norm(h)


def estimate_3b_persistent_gib(
    n_params: int = 3_000_000_000,
    bytes_per_param: float = 3.15,
) -> float:
    """Analytical estimate (~3.15 B/p with FP32 emb/norms + 4-bit moments; 3.0625 B/p 2D-only)."""
    return (float(n_params) * bytes_per_param) / (1024.0**3)


def main() -> None:
    parser = argparse.ArgumentParser(description="ZipSR-AdamW + chunked CE + grad_ckpt SFT demo")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    torch.manual_seed(0)

    model = _TinyCausalLM().to(device=device)
    for blk in model.blocks:
        blk.up.weight.data = blk.up.weight.data.to(dtype=torch.bfloat16)
        blk.down.weight.data = blk.down.weight.data.to(dtype=torch.bfloat16)

    bundle = build_zipsr_adamw(
        model,
        mode="bf16_sr_noeco",
        lr=1e-3,
        weight_decay=0.1,
        grad_accum=args.grad_accum,
        use_transient_fp32_grad="auto",
        scale_grads_by_inv_ga=False,
    )
    opt = bundle.optimizer
    ctl = bundle.controller
    assert ctl is not None

    losses: list[float] = []
    peak_transient_bytes = 0
    for _step in range(args.steps):
        step_loss = 0.0
        for m in range(args.grad_accum):
            input_ids = torch.randint(0, 1024, (args.batch_size, args.seq_len), device=device)
            with ctl.microstep_context(m):
                hidden = model.forward_hidden(input_ids)
                loss = chunked_linear_cross_entropy(
                    hidden,
                    model.lm_head,
                    input_ids,
                    shift_labels=True,
                    target_mb=16.0,
                ) / float(args.grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                peak_transient_bytes = max(peak_transient_bytes, ctl.active_transient_bytes)
        ctl.step(set_to_none=True)
        losses.append(round(step_loss, 6))

    print(
        json.dumps(
            {
                "device": str(device),
                "steps": args.steps,
                "grad_accum": args.grad_accum,
                "transient_fp32_active": ctl.use_transient_fp32_grad,
                "peak_transient_bytes": peak_transient_bytes,
                "losses": losses,
                "estimated_3b_weight_plus_state_gib": round(estimate_3b_persistent_gib(), 3),
            }
        )
    )
    _ = opt


if __name__ == "__main__":
    main()
