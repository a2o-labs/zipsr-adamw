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
"""Zero-download synthetic benchmark for `zipsr-adamw` emitting structured JSON."""

from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn

from zipsr_adamw import SUPPORTED_MODES, build_zipsr_adamw
from zipsr_adamw.losses import chunked_linear_cross_entropy


class _SyntheticLM(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int, ff_dim: int) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab_size, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, ff_dim, bias=False)
        self.fc2 = nn.Linear(ff_dim, hidden_dim, bias=False)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.wte(idx)).to(dtype=self.fc1.weight.dtype)
        h = self.fc2(torch.nn.functional.gelu(self.fc1(h)))
        return h


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic ZipSR-AdamW quickstart benchmark")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--mode", default="bf16_sr_noeco", choices=list(SUPPORTED_MODES))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--ff-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA/ROCm device requested (--device cuda) but torch.cuda.is_available() is False."
        )

    device = torch.device(args.device)
    torch.manual_seed(2026)

    model = _SyntheticLM(args.vocab_size, args.hidden_dim, args.ff_dim).to(device=device)
    if args.mode != "fp32_master":
        model.fc1.weight.data = model.fc1.weight.data.to(dtype=torch.bfloat16)
        model.fc2.weight.data = model.fc2.weight.data.to(dtype=torch.bfloat16)

    bundle = build_zipsr_adamw(
        model,
        mode=args.mode,
        lr=args.lr,
        weight_decay=0.1,
        use_triton=(args.device == "cuda"),
        create_step_controller=False,
    )
    opt = bundle.optimizer

    t0 = time.perf_counter()
    final_loss = 0.0
    probe: dict = {}
    for step in range(args.steps):
        idx = torch.randint(0, args.vocab_size, (args.batch_size, args.seq_len), device=device)
        hidden = model.forward_hidden(idx)
        loss = chunked_linear_cross_entropy(
            hidden,
            model.lm_head,
            idx,
            shift_labels=True,
            chunk_size=16,
        )
        loss.backward()
        probe = opt.step_with_probe()
        opt.zero_grad(set_to_none=True)
        final_loss = float(loss.item())
        _ = step

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_params = sum(p.numel() for p in model.parameters())
    payload = {
        "device": str(device),
        "mode": args.mode,
        "torch_version": torch.__version__,
        "steps": args.steps,
        "total_params": total_params,
        "final_loss": round(final_loss, 6),
        "elapsed_ms": round(elapsed_ms, 3),
        "state_bytes": int(probe.get("state_bytes", 0)),
        "num_quantized_params": int(probe.get("num_quantized_params", 0)),
        "num_fp32_params": int(probe.get("num_fp32_params", 0)),
        "state_bpp_actual": round(float(probe.get("state_bytes", 0)) / max(1, total_params), 4),
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
