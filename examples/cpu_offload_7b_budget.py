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
"""Pure-CPU 7B device-vs-host memory budget accounting + 2-step `CPUOffloadZipSR` smoke demo."""

from __future__ import annotations

import json

import torch
import torch.nn as nn

from zipsr_adamw import CPUOffloadZipSR, build_zipsr_adamw


def main() -> None:
    est_7b = CPUOffloadZipSR.estimate_offload_bytes(
        7_000_000_000,
        weight_bpp=2.0,
        state_bpp=1.0625,
    )

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(128, 128, bias=False),
        nn.SiLU(),
        nn.Linear(128, 128, bias=False),
    )
    bundle = build_zipsr_adamw(
        model, mode="bf16_sr_noeco", lr=1e-3, use_triton=False, create_step_controller=False
    )
    offload_opt = CPUOffloadZipSR(bundle.optimizer, pin_memory=True, double_buffer=True)

    losses: list[float] = []
    for _ in range(2):
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        offload_opt.step()
        offload_opt.zero_grad(set_to_none=True)
        losses.append(round(float(loss.item()), 6))

    acct = offload_opt.report_device_vs_host_bytes()
    print(
        json.dumps(
            {
                "estimate_7b": {k: round(v, 3) for k, v in est_7b.items()},
                "smoke_2step_losses": losses,
                "smoke_accounting": acct,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
