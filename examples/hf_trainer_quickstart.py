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
"""Hugging Face Trainer quickstart preserving Emb32/LN32 and untied `lm_head` exemptions."""

from __future__ import annotations

import torch.nn as nn

from zipsr_adamw.integrations import make_zipsr_factory


def build_trainer_kwargs(
    model: nn.Module,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
) -> dict:
    """Return kwargs ready to unpack into `transformers.Trainer(...)`.

    Passes the constructed model-aware `ZipSRAdamW` via `optimizers=(opt, None)` instead of
    `optimizer_cls_and_kwargs` so Emb32/LN32 promotion and segment-matched Cautious exemptions
    (`embed_tokens`, `router`, `mlp.gate`, untied `lm_head`) are applied properly.
    """
    optimizer = make_zipsr_factory(
        model,
        mode="bf16_sr_noeco",
        lr=lr,
        weight_decay=weight_decay,
        emb_state_fp32=False,
        use_l1_lut=True,
    )
    return {"optimizers": (optimizer, None)}


if __name__ == "__main__":
    demo_model = nn.Sequential(nn.Embedding(128, 64), nn.RMSNorm(64), nn.Linear(64, 64, bias=False))
    kw = build_trainer_kwargs(demo_model)
    opt, sched = kw["optimizers"]
    print(
        f"Configured HF Trainer optimizer={type(opt).__name__} scheduler={sched} groups={len(opt.param_groups)}"
    )
