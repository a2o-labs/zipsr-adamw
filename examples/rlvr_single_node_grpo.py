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
"""Single-node 1-2 GPU full-parameter GRPO/RLVR quickstart using `ZipSRWeightSync`.

10-line live recipe (requires `trl` + `vllm` installed):
    from transformers import TrainerCallback
    from trl import GRPOConfig
    from zipsr_adamw.integrations.trl import ZipSRGRPOTrainer, ZipSRTRLConfig
    from zipsr_adamw.integrations.rlvr_sync import ZipSRWeightSync

    cfg = GRPOConfig(output_dir="./out", bf16=True, beta=0.01, use_vllm=True, vllm_mode="colocate")
    zcfg = ZipSRTRLConfig(mode="bf16_sr_noeco", use_cautious=True, use_chunked_ce=True, chunk_size=1024)
    trainer = ZipSRGRPOTrainer(model="Qwen/Qwen2.5-3B-Instruct", args=cfg, zipsr_config=zcfg,
                               reward_funcs=lambda completions, **_: [1.0] * len(completions), train_dataset=None)
    sync = ZipSRWeightSync(trainer.model, trainer.vllm_generation.llm, backend="vllm_v1")

    class _PushWeightsCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            sync.push_weights()

    trainer.add_callback(_PushWeightsCallback())
    trainer.train()

Run with `--dry-run` on CPU to verify the zero-copy weight sync path with a mock rollout engine.
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from zipsr_adamw.integrations.rlvr_sync import ZipSRWeightSync


class _MockVLLMEngine:
    def __init__(self) -> None:
        self.received = 0

    def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
        if method == "update_weights" and args:
            self.received += len(args[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-node GRPO/RLVR ZipSRWeightSync quickstart."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Run CPU mock verification without GPU/vLLM."
    )
    args = parser.parse_args()
    if not args.dry_run:
        raise SystemExit(
            "Pass --dry-run on CPU, or install trl + vllm and follow the 10-line recipe in the module docstring."
        )
    model = nn.Sequential(nn.Linear(64, 64, bias=False).to(torch.bfloat16))
    emb = nn.Embedding(128, 64)
    full = nn.ModuleDict({"embed_tokens": emb, "layers": model})
    engine = _MockVLLMEngine()
    sync = ZipSRWeightSync(full, engine, backend="vllm_v1", transport="colocate_ipc")
    stats = sync.push_weights()
    print(json.dumps({"dry_run": True, "received_tensors": engine.received, **stats}, indent=2))


if __name__ == "__main__":
    main()
