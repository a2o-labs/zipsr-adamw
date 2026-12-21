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
"""Zero-download synthetic DiT/SiT rectified flow-matching benchmark.

Compares standard FP32 `torch.optim.AdamW` + GPU/resident FP32 EMA (`16.0 B/p` analytical)
against `build_zipsr_preset(model, "diffusion_flow")` (`0 B` GPU VRAM Host EDM2 Power EMA).
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from zipsr_adamw import build_zipsr_preset


class AdaLayerNormZero(nn.Module):
    """Synthetic AdaLN-Zero block matching diffusers child `linear` projection structure."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.linear = nn.Linear(dim, 3 * dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = self.linear(torch.nn.functional.silu(cond)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h, gate.unsqueeze(1)


class _DiTBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = AdaLayerNormZero(dim)
        self.proj1 = nn.Linear(dim, dim * 2, bias=False)
        self.proj2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h, gate = self.norm1(x, cond)
        return x + gate * self.proj2(torch.nn.functional.gelu(self.proj1(h)))


class SyntheticDiT(nn.Module):
    """Minimal DiT/SiT-style rectified flow transformer with sensitive conditioning layers."""

    def __init__(self, *, dim: int = 128, depth: int = 2, in_ch: int = 4) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=2, stride=2)
        self.t_embedder = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 16, dim))
        self.blocks = nn.ModuleList([_DiTBlock(dim) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, in_ch * 4)
        self._dim = dim

    def _time_emb(self, t: torch.Tensor) -> torch.Tensor:
        half = self._dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device, dtype=torch.float32) * (9.21034 / max(1, half))
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2)
        if h.shape[1] != self.pos_embed.shape[1]:
            h = h + self.pos_embed[:, : h.shape[1], :].to(dtype=h.dtype)
        else:
            h = h + self.pos_embed.to(dtype=h.dtype)
        cond = self.t_embedder(self._time_emb(t).to(dtype=next(self.t_embedder.parameters()).dtype))
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.proj_out(self.norm_out(h))
        b, n, c = h.shape
        side = int(round(n**0.5))
        return h.transpose(1, 2).reshape(b, c // 4, side * 2, side * 2)


def _run_arm(
    arm: str,
    *,
    device: torch.device,
    dim: int,
    depth: int,
    steps: int,
    batch_size: int,
) -> dict[str, Any]:
    torch.manual_seed(17)
    model = SyntheticDiT(dim=dim, depth=depth).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        mem_before_ema = int(torch.cuda.memory_allocated(device))
    else:
        mem_before_ema = 0

    if arm == "adamw_fp32_ema":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        ema_shadow = [p.detach().float().clone() for p in model.parameters()]
        host_ema = None
        resident_bpp = 16.0
    else:
        bundle = build_zipsr_preset(
            model,
            "diffusion_flow",
            lr=1e-4,
            weight_decay=0.01,
            cast_2d_to_bf16=is_cuda,
            use_triton=is_cuda,
            ema_kwargs={"update_every": 1, "async_cpu_thread": False},
        )
        opt = bundle.optimizer
        ema_shadow = None
        host_ema = bundle.ema
        resident_bpp = 4.0625

    ema_vram_delta = int(torch.cuda.memory_allocated(device) - mem_before_ema) if is_cuda else 0
    step_ms: list[float] = []
    final_mse = 0.0

    for step in range(1, steps + 1):
        torch.manual_seed(1000 + step)
        x0 = torch.randn(batch_size, 4, 8, 8, device=device)
        noise = torch.randn_like(x0)
        t = torch.rand(batch_size, device=device)
        x_t = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
        v_target = noise - x0

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if is_cuda and arm != "adamw_fp32_ema":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x_t, t)
                loss = torch.nn.functional.mse_loss(pred.float(), v_target)
        else:
            pred = model(x_t, t)
            loss = torch.nn.functional.mse_loss(pred.float(), v_target)
        loss.backward()
        opt.step()
        if host_ema is not None:
            host_ema.update(step=step)
        elif ema_shadow is not None:
            with torch.no_grad():
                for sh, p in zip(ema_shadow, model.parameters(), strict=True):
                    sh.mul_(0.99).add_(p.detach().float(), alpha=0.01)
        if is_cuda:
            torch.cuda.synchronize(device)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        final_mse = float(loss.detach().item())

    # Evaluate EMA shadow on fixed probe batch.
    torch.manual_seed(9999)
    x0_e = torch.randn(batch_size, 4, 8, 8, device=device)
    noise_e = torch.randn_like(x0_e)
    t_e = torch.rand(batch_size, device=device)
    x_t_e = (1.0 - t_e.view(-1, 1, 1, 1)) * x0_e + t_e.view(-1, 1, 1, 1) * noise_e
    v_e = noise_e - x0_e
    with torch.no_grad():
        if host_ema is not None:
            with host_ema.swap_for_eval():
                if is_cuda:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        eval_pred = model(x_t_e, t_e)
                else:
                    eval_pred = model(x_t_e, t_e)
                ema_eval_mse = float(torch.nn.functional.mse_loss(eval_pred.float(), v_e).item())
            host_mem = host_ema.report_memory_bytes()
            ema_gpu_bytes = host_mem["gpu_persistent_bytes"] + host_mem["gpu_scratch_bytes"]
            host_ema.close()
        else:
            assert ema_shadow is not None
            backup = [p.detach().clone() for p in model.parameters()]
            for p, sh in zip(model.parameters(), ema_shadow, strict=True):
                p.copy_(sh.to(dtype=p.dtype))
            eval_pred = model(x_t_e, t_e)
            ema_eval_mse = float(torch.nn.functional.mse_loss(eval_pred.float(), v_e).item())
            for p, bk in zip(model.parameters(), backup, strict=True):
                p.copy_(bk)
            ema_gpu_bytes = sum(t.numel() * t.element_size() for t in ema_shadow)

    peak_gib = float(torch.cuda.max_memory_allocated(device)) / float(1024**3) if is_cuda else 0.0
    if arm == "zipsr_diffusion_flow":
        assert ema_gpu_bytes == 0
    return {
        "arm": arm,
        "device": str(device),
        "total_params": int(total_params),
        "resident_bpp": resident_bpp,
        "peak_vram_gib": round(peak_gib, 6),
        "median_step_ms": round(statistics.median(step_ms), 3),
        "ema_vram_delta_bytes": ema_vram_delta,
        "ema_tracked_gpu_bytes": int(ema_gpu_bytes),
        "final_flow_mse": round(final_mse, 6),
        "host_ema_eval_mse": round(ema_eval_mse, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic DiT flow-matching benchmark")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    dev = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    results = [
        _run_arm(
            "adamw_fp32_ema",
            device=dev,
            dim=args.dim,
            depth=args.depth,
            steps=args.steps,
            batch_size=args.batch_size,
        ),
        _run_arm(
            "zipsr_diffusion_flow",
            device=dev,
            dim=args.dim,
            depth=args.depth,
            steps=args.steps,
            batch_size=args.batch_size,
        ),
    ]
    payload = copy.deepcopy({"benchmark": "bench_dit_flow_matching", "results": results})
    text = json.dumps(payload, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
