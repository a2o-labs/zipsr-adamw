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
"""Nightly GPT-2 124M `opt.step()` latency, VRAM, and spill telemetry benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import ZipSRAdamW


def _git_sha12() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def _gpt2_124m_shapes() -> list[tuple[int, ...]]:
    shapes: list[tuple[int, ...]] = [(50304, 768), (1024, 768)]
    for _ in range(12):
        shapes.extend(
            [
                (768 * 3, 768),
                (768, 768),
                (768 * 4, 768),
                (768, 768 * 4),
                (768,),
                (768,),
                (768,),
                (768,),
            ]
        )
    shapes.extend([(768,), (768,)])
    return shapes


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _bench_optimizer(
    kind: str,
    device: torch.device,
    *,
    warmup_steps: int,
    timed_steps: int,
) -> tuple[float, float, float, int]:
    shapes = _gpt2_124m_shapes()
    if device.type == "cuda" and device.index is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    torch.cuda.set_device(device)
    _ = torch.empty(0, device=device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    if kind == "fused":
        ps = [
            nn.Parameter(torch.randn(s, device=device, dtype=torch.float32) * 0.02) for s in shapes
        ]
        opt: torch.optim.Optimizer = torch.optim.AdamW(
            ps, lr=1e-3, betas=(0.85, 0.95), weight_decay=0.1, fused=True
        )
    else:
        ps_2d = [
            nn.Parameter(torch.randn(s, device=device, dtype=torch.bfloat16) * 0.02)
            for s in shapes
            if len(s) == 2 and s not in ((50304, 768), (1024, 768))
        ]
        ps_emb = [
            nn.Parameter(torch.randn(s, device=device, dtype=torch.float32) * 0.02)
            for s in shapes
            if s in ((50304, 768), (1024, 768))
        ]
        ps_1d = [
            nn.Parameter(torch.randn(s, device=device, dtype=torch.float32) * 0.02)
            for s in shapes
            if len(s) == 1
        ]
        ps = ps_2d + ps_emb + ps_1d
        opt = ZipSRAdamW(
            [
                {"params": ps_2d, "weight_decay": 0.1},
                {"params": ps_emb, "weight_decay": 0.1},
                {"params": ps_1d, "weight_decay": 0.0, "fp32_state": True},
            ],
            lr=1e-3,
            betas=(0.85, 0.95),
            mode="bf16_sr_noeco",
            use_triton=True,
        )

    for p in ps:
        p.grad = torch.randn_like(p) * 0.01
    for _ in range(warmup_steps):
        opt.step()
    torch.cuda.synchronize(device)

    samples_ms: list[float] = []
    for _ in range(timed_steps):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        opt.step()
        ev1.record()
        torch.cuda.synchronize(device)
        samples_ms.append(float(ev0.elapsed_time(ev1)))

    samples_ms.sort()
    median_ms = _percentile(samples_ms, 50.0)
    p95_ms = _percentile(samples_ms, 95.0)
    resv_gib = float(torch.cuda.max_memory_reserved(device) / (1024**3))
    nonfinite = sum(1 for p in ps if not torch.isfinite(p.float()).all())
    del opt, ps
    return median_ms, p95_ms, resv_gib, nonfinite


def _max_triton_spills() -> int:
    try:
        from zipsr_adamw.kernels.backend import iter_triton_compiled_kernels, scan_kernel_spills
        from zipsr_adamw.kernels.triton_v3 import (
            zipsr_adamw_4bit_multitensor_v3_kernel,
            zipsr_adamw_4bit_single_v3_kernel,
        )
    except Exception:
        return -1
    max_sp = 0
    checked = 0
    for kern in (zipsr_adamw_4bit_single_v3_kernel, zipsr_adamw_4bit_multitensor_v3_kernel):
        for compiled in iter_triton_compiled_kernels(kern):
            checked += 1
            sp, _issues = scan_kernel_spills(compiled)
            if sp > max_sp:
                max_sp = sp
    return -1 if checked == 0 else max_sp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nightly GPT-2 124M opt.step() GPU benchmark.")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--timed-steps", type=int, default=30)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: GPU required for bench_124m_step_nightly.py")

    dev = torch.device("cuda", 0)
    is_hip = bool(getattr(torch.version, "hip", None))
    try:
        import triton  # type: ignore[import-not-found]

        triton_ver = str(getattr(triton, "__version__", "unknown"))
    except Exception:
        triton_ver = "none"

    fused_med, _fused_p95, fused_resv, fused_nf = _bench_optimizer(
        "fused", dev, warmup_steps=args.warmup_steps, timed_steps=args.timed_steps
    )
    zipsr_med, zipsr_p95, zipsr_resv, zipsr_nf = _bench_optimizer(
        "zipsr", dev, warmup_steps=args.warmup_steps, timed_steps=args.timed_steps
    )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha12(),
        "zipsr_version": str(zipsr_adamw.__version__),
        "backend": "rocm" if is_hip else "cuda",
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "torch_version": str(torch.__version__),
        "triton_version": triton_ver,
        "model": "gpt2_124m_exact",
        "warmup_steps": int(args.warmup_steps),
        "timed_steps": int(args.timed_steps),
        "zipsr_median_ms": round(zipsr_med, 4),
        "zipsr_p95_ms": round(zipsr_p95, 4),
        "fused_adamw_median_ms": round(fused_med, 4),
        "speedup_x": round(fused_med / max(zipsr_med, 1e-9), 3),
        "zipsr_peak_resv_gib": round(zipsr_resv, 3),
        "fused_peak_resv_gib": round(fused_resv, 3),
        "max_register_spills": _max_triton_spills(),
        "nonfinite_params": int(fused_nf + zipsr_nf),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
