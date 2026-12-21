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
"""RLVR weight-sync latency benchmark & interconnect regime estimator (`M2.3`).

Explicitly distinguishes:
  - 1-GPU colocated IPC / HBM D2D (`1.0–1.8 TB/s`): `< 35 ms` at 7B (`< 15 ms` at 1.5B)
  - 2-GPU NVLink (`>= 200 GB/s`): `< 100 ms` at 7B (`~20–45 ms` at 1.5B)
  - 2-GPU PCIe-only Gen4x16 / Gen5x16 (`23–46 GB/s` effective): `~293–586 ms` at 7B (NOT `< 100 ms`!)
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from zipsr_adamw.integrations.rlvr_sync import ZipSRWeightSync


class _NoOpRollout:
    def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
        _ = (method, args, kwargs)


def estimate_regime_latency_ms(bf16_bytes: int) -> dict[str, dict[str, float | bool]]:
    gb = float(bf16_bytes) / 1e9
    regimes = {
        "colocate_1gpu_hbm_d2d": 1200.0,  # conservative 1.2 TB/s effective D2D
        "nvlink_2gpu_200gbps": 200.0,
        "pcie_gen5x16_2gpu_46gbps": 46.0,
        "pcie_gen4x16_2gpu_23gbps": 23.0,
    }
    return {
        name: {
            "est_ms": round(1000.0 * gb / bw_gbs, 2),
            "meets_100ms_gate": (1000.0 * gb / bw_gbs) < 100.0,
        }
        for name, bw_gbs in regimes.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RLVR zero-copy weight sync latency harness.")
    parser.add_argument("--preset", default="1.5b", choices=["synthetic", "1.5b", "7b"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bucket-mb", type=int, default=256)
    args = parser.parse_args()

    if args.preset == "1.5b":
        bf16_bytes = int(1.5e9 * 2)
    elif args.preset == "7b":
        bf16_bytes = int(6.74e9 * 2)
    else:
        bf16_bytes = 0

    out: dict[str, object] = {"preset": args.preset, "device": args.device}
    if args.preset == "synthetic":
        model = nn.ModuleDict(
            {
                "embed_tokens": nn.Embedding(152064, 64),  # FP32 large-vocab stub
                "proj": nn.Linear(1024, 1024, bias=False).to(torch.bfloat16),
            }
        ).to(args.device)
        sync = ZipSRWeightSync(
            model,
            _NoOpRollout(),
            backend="vllm_v1",
            transport="nccl_bucketed",
            bucket_mb=args.bucket_mb,
            verify_finite=True,
        )
        stats = sync.push_weights()
        bf16_bytes = int(stats["bytes_pushed"])
        out["synthetic_stats"] = stats

    out["bf16_bytes"] = bf16_bytes
    out["interconnect_estimates"] = estimate_regime_latency_ms(bf16_bytes)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
