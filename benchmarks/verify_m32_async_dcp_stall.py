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
"""Companion GPU benchmark script for `v0.3.0` Stage 3 (`M3.2` Async DCP).

Measures on CUDA/ROCm accelerators (do NOT execute on CPU-only workers):
  1. Foreground `snapshot_to_slot()` staging latency (`stage_ms`, target `< 5 ms` on PCIe Gen4/5).
  2. One-shot `register_step_pre_hook` GPU-side `wait_event(ev_stage)` fence auto-clearing.
  3. Checkpoint compression ratio vs `12.0 B/p` FP32 AdamW baseline.
"""

from __future__ import annotations

import argparse
import json
import tempfile

import torch
import torch.nn as nn

from zipsr_adamw import (
    AsyncZipSRCheckpointAdapter,
    HostPolyakEMA,
    ZipSRAdamW,
    estimate_checkpoint_compression_vs_fp32,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark M3.2 AsyncZipSRCheckpointAdapter on GPU."
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("verify_m32_async_dcp_stall.py requires a CUDA/ROCm GPU.")
    device = torch.device(args.device)
    model = nn.Sequential(
        *[nn.Linear(args.dim, args.dim, bias=False) for _ in range(args.layers)]
    ).to(device=device, dtype=torch.bfloat16)
    opt = ZipSRAdamW(model, lr=1e-3, warn_untagged_params=False)
    ema = HostPolyakEMA(model, decay=0.99, update_every=1)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    ema.update()
    ema.wait()
    torch.cuda.synchronize(device)

    adapter = AsyncZipSRCheckpointAdapter(model, opt, ema=ema, use_pinned_mem=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        handle = adapter.async_save(tmpdir)
        assert adapter._pre_step_hook_handle is not None or device.type != "cuda"
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        # One-shot fence must have cleared automatically after the first post-save step.
        fence_cleared = adapter._pre_step_hook_handle is None
        handle.result()
        z_b, f_b, ratio = estimate_checkpoint_compression_vs_fp32(model, opt)
        report = {
            "stage_ms": handle.telemetry["stage_ms"],
            "snapshot_bytes": handle.telemetry["snapshot_bytes"],
            "pinned": handle.telemetry["pinned"],
            "backend": handle.backend,
            "fence_cleared": fence_cleared,
            "zipsr_bytes": z_b,
            "fp32_adamw_bytes": f_b,
            "compression_ratio": ratio,
        }
        print(json.dumps(report, indent=2))
    adapter.close()
    ema.close()


if __name__ == "__main__":
    main()
