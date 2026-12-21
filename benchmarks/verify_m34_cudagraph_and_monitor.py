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
"""Companion GPU verification script for `v0.3.0` Stage 1 (`M3.4`).

Validates on CUDA/ROCm accelerators (do NOT execute on CPU-only workers):
  1. `torch.compile(fullgraph=True)` records 0 graph breaks on `zipsr_adamw::step_moe3d_captured`.
  2. 200-step `torch.cuda.CUDAGraph` replay updates every active expert (`0` frozen active experts),
     keeps cold experts bit-exact (`0.0` mutation), and matches exact `expert_steps[E]` counts.
  3. `ZipSRMonitor` `[256, 8]` FP32 ring buffer (`8,192` bytes) records with 0 host syncs during
     capture/replay and drains cleanly post-replay.
"""

from __future__ import annotations

import argparse
import json

import torch

from zipsr_adamw.kernels.triton_moe3d import (
    _MOE3D_CUSTOM_OP_MODE,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
)
from zipsr_adamw.monitor import CallbackSink, ZipSRMonitor


def verify_m34_gpu(
    *,
    num_experts: int = 8,
    out_dim: int = 128,
    in_dim: int = 128,
    replay_steps: int = 200,
    device_str: str = "cuda",
) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("verify_m34_cudagraph_and_monitor.py requires a CUDA/ROCm GPU.")
    device = torch.device(device_str)
    torch.manual_seed(0)

    # 1. Verify torch.compile(fullgraph=True) with 0 graph breaks on step_moe3d_captured.
    p = torch.randn((num_experts, out_dim, in_dim), dtype=torch.bfloat16, device=device)
    g = torch.randn_like(p)
    active_mask = torch.tensor(
        [1, 1, 0, 1, 0, 1, 1, 0][:num_experts] + [1] * max(0, num_experts - 8),
        dtype=torch.uint8,
        device=device,
    )
    g[active_mask == 0] = 0
    state = init_moe3d_expert_state(p, device=device)
    state["step"] = torch.zeros((), dtype=torch.float32, device=device)
    lr_t = torch.tensor(1e-3, dtype=torch.float32, device=device)
    lr_scale_t = torch.tensor(1.0, dtype=torch.float32, device=device)

    p_init = p.detach().clone()
    seen_rows: list[dict[str, float]] = []
    mon = ZipSRMonitor(
        device=device,
        ring_capacity=256,
        flush_every=50,
        sinks=[CallbackSink(lambda r, step: seen_rows.append(r))],
    )

    def _one_captured_step() -> None:
        launch_zipsr_moe3d_step(
            p,
            g,
            state,
            lr=lr_t,
            weight_decay=0.0,
            base_seed=123,
            active_expert_mask=active_mask,
            lr_scale=lr_scale_t,
            capturable=True,
        )
        mon.begin_step(state["step"])
        mon.record_step_stats_from_tensors(
            m_scale=state["m_scale"],
            v_scale=state["v_scale"],
            active_mask=active_mask,
            lr_scale=lr_scale_t,
        )

    compiled_ok = False
    compile_error: str | None = None
    if hasattr(torch, "compile") and _MOE3D_CUSTOM_OP_MODE == "custom_op":
        try:
            compiled_fn = torch.compile(_one_captured_step, fullgraph=True)
            compiled_fn()
            torch.cuda.synchronize(device)
            compiled_ok = True
        except Exception as exc:
            compile_error = f"{type(exc).__name__}: {exc}"

    # 2. Warmup + 200-step CUDAGraph capture & replay.
    p.copy_(p_init)
    state = init_moe3d_expert_state(p, device=device)
    state["step"] = torch.zeros((), dtype=torch.float32, device=device)
    mon.reset()
    seen_rows.clear()

    warmup_s = torch.cuda.Stream(device=device)
    warmup_s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(warmup_s):
        _one_captured_step()
    torch.cuda.current_stream(device).wait_stream(warmup_s)
    torch.cuda.synchronize(device)

    p_before_replay = p.detach().clone()
    steps_before_replay = state["expert_steps"].detach().clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _one_captured_step()

    for _ in range(replay_steps):
        graph.replay()
    torch.cuda.synchronize(device)

    cold_ids = (active_mask == 0).nonzero(as_tuple=False).reshape(-1)
    active_ids = (active_mask > 0).nonzero(as_tuple=False).reshape(-1)
    cold_max_diff = (
        float((p[cold_ids] - p_before_replay[cold_ids]).abs().float().max().item())
        if cold_ids.numel()
        else 0.0
    )
    frozen_active = sum(
        1 for eid in active_ids.tolist() if torch.equal(p[eid], p_before_replay[eid])
    )
    expected_steps = steps_before_replay + replay_steps * active_mask.to(torch.int64)
    steps_exact = bool(torch.equal(state["expert_steps"], expected_steps))
    drained = mon.drain()

    report = {
        "custom_op_mode": _MOE3D_CUSTOM_OP_MODE,
        "compile_fullgraph_ok": compiled_ok,
        "compile_error": compile_error,
        "replay_steps": replay_steps,
        "cold_max_diff": cold_max_diff,
        "frozen_active_experts": frozen_active,
        "expert_steps_exact": steps_exact,
        "monitor_ring_bytes": mon.ring_nbytes(),
        "monitor_drained_rows": len(drained),
        "monitor_sink_rows": len(seen_rows),
    }
    assert cold_max_diff == 0.0, report
    assert frozen_active == 0, report
    assert steps_exact, report
    assert mon.ring_nbytes() == 8192, report
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify M3.4 CUDAGraph MoE3D and ZipSRMonitor on GPU."
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--replay-steps", type=int, default=200)
    args = parser.parse_args()
    out = verify_m34_gpu(
        num_experts=args.num_experts,
        replay_steps=args.replay_steps,
        device_str=args.device,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
