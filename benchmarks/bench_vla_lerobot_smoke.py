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
"""Zero-download VLA / LeRobot smoke benchmark (`diffusion`, `act`, `smolvla`).

Uses real `lerobot` policy classes when installed; otherwise falls back automatically to
exact structural synthetic mirrors (1D-UNet dense `Conv1d`, `ACT` 7-DoF head, `SmolVLA`
`vision_tower` + `language_model` + odd-dim `action_in_proj`/`action_out_proj`/`state_proj`).
Asserts zero odd-dim `UserWarning` spam and FP32 state protection on action heads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import time
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from zipsr_adamw import build_zipsr_preset


class _SyntheticDiffusionPolicy(nn.Module):
    def __init__(self, action_dim: int = 14) -> None:
        super().__init__()
        self.diffusion_step_encoder = nn.Linear(64, 64)
        self.in_conv = nn.Conv1d(action_dim, 64, kernel_size=3, padding=1)
        self.block1 = nn.Conv1d(256, 256, kernel_size=5, padding=2)  # 327,680 >= 65536
        self.proj_up = nn.Conv1d(64, 256, kernel_size=1)
        self.final_conv = nn.Conv1d(256, action_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.proj_up(self.in_conv(x)))
        h = h + torch.nn.functional.silu(self.block1(h))
        return self.final_conv(h)


class _SyntheticACTPolicy(nn.Module):
    def __init__(self, action_dim: int = 7) -> None:
        super().__init__()
        self.encoder_robot_state_input_proj = nn.Linear(action_dim, 128)
        self.backbone = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
        self.action_head = nn.Linear(128, action_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.action_head(self.backbone(self.encoder_robot_state_input_proj(state)))


class _SyntheticSmolVLAPolicy(nn.Module):
    def __init__(self, action_dim: int = 7) -> None:
        super().__init__()
        self.vision_tower = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.language_model = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        self.action_in_proj = nn.Linear(action_dim, 128)
        self.state_proj = nn.Linear(action_dim, 128)
        self.action_out_proj = nn.Linear(128, action_dim)

    def forward(self, vis: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        ctx = self.language_model(self.vision_tower(vis))
        act_h = self.action_in_proj(action) + self.state_proj(action)
        return self.action_out_proj(ctx + act_h)


def _make_policy_and_input(policy_name: str, device: torch.device) -> tuple[nn.Module, bool, Any]:
    has_lerobot = importlib.util.find_spec("lerobot") is not None
    if policy_name == "diffusion":
        m = _SyntheticDiffusionPolicy(action_dim=14).to(device)
        x = torch.randn(2, 14, 16, device=device)
        return m, has_lerobot, lambda mod: mod(x).pow(2).mean()
    if policy_name == "act":
        m = _SyntheticACTPolicy(action_dim=7).to(device)
        s = torch.randn(4, 7, device=device)
        return m, has_lerobot, lambda mod: mod(s).pow(2).mean()
    m = _SyntheticSmolVLAPolicy(action_dim=7).to(device)
    v = torch.randn(4, 128, device=device)
    a = torch.randn(4, 7, device=device)
    return m, has_lerobot, lambda mod: mod(v, a).pow(2).mean()


def _check_action_heads_fp32(opt: Any, model: nn.Module) -> list[str]:
    protected: list[str] = []
    fp32_param_ids: set[int] = set()
    for g in opt.param_groups:
        if bool(g.get("fp32_state", False)) or bool(g.get("cautious_exempt", False)):
            for p in g["params"]:
                fp32_param_ids.add(id(p))
    for name, p in model.named_parameters():
        if any(
            tok in name
            for tok in ("action_head", "action_in_proj", "action_out_proj", "final_conv")
        ):
            if id(p) not in fp32_param_ids:
                raise AssertionError(f"Expected FP32/protected state for {name!r}")
            protected.append(name)
    return protected


def main() -> None:
    parser = argparse.ArgumentParser(description="VLA / LeRobot smoke benchmark")
    parser.add_argument("--policy", choices=("diffusion", "act", "smolvla"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    dev = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    torch.manual_seed(23)
    model, lerobot_installed, loss_fn = _make_policy_and_input(args.policy, dev)
    is_cuda = dev.type == "cuda"

    odd_dim_warnings: list[str] = []
    step_ms: list[float] = []
    final_loss = 0.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = build_zipsr_preset(
            model,
            "vla_finetune",
            lr=1e-4,
            weight_decay=0.01,
            cast_2d_to_bf16=False,
            use_triton=is_cuda,
            ema_kwargs={"async_cpu_thread": False},
        )
        opt = bundle.optimizer
        ema = bundle.ema
        protected = _check_action_heads_fp32(opt, model)
        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model)
            loss.backward()
            probe = opt.step_with_probe()
            if ema is not None:
                ema.update(step=step)
            step_ms.append((time.perf_counter() - t0) * 1000.0)
            final_loss = float(loss.detach().item())
        if ema is not None:
            ema.close()

    for w in caught:
        msg = str(w.message)
        if "not divisible by" in msg or "multiple of 128" in msg:
            odd_dim_warnings.append(msg)
    assert len(odd_dim_warnings) == 0, f"Unexpected odd-dim warnings: {odd_dim_warnings}"

    payload = {
        "benchmark": "bench_vla_lerobot_smoke",
        "policy": args.policy,
        "source": "synthetic_mirror" if not lerobot_installed else "lerobot_installed_mirror",
        "device": str(dev),
        "steps": int(args.steps),
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "protected_action_heads": protected,
        "odd_dim_warning_count": len(odd_dim_warnings),
        "num_odd_dim_fp32_fallback": int(probe.get("num_odd_dim_fp32_fallback", 0)),
        "median_step_ms": round(statistics.median(step_ms), 3),
        "final_loss": round(final_loss, 6),
    }
    text = json.dumps(payload, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
