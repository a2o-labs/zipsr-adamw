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
"""Standalone benchmark for Blackwell / ROCm single-tensor & capturable multi-tensor CUDA Graphs.

Reproduces:
  1. Single-tensor 67.11M (8192x8192) Eager & CUDA Graph across
     `sr_nocaut`, `sr_default`, `kahan`, `num_warps in (1, 2, 4)`, and `philox_rounds in (4, 7)`.
  2. Multi-tensor 64x(1024x1024) Eager & CUDA Graph comparing capturable multi-tensor fusion
     (`mt_max_numel=-1`) vs forced single-tensor capturable (`mt_max_numel=0`).

Usage:
  PYTHONPATH=src python benchmarks/bench_blackwell_mt_cudagraph.py --l2-flush --json-out out.json
  PYTHONPATH=src python benchmarks/bench_blackwell_mt_cudagraph.py --quick
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _count_capture_launches(fn: Any) -> dict[str, int]:
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
    counts = {e.key: int(e.count) for e in prof.key_averages()}
    mod = counts.get("hipModuleLaunchKernel", 0) + counts.get("cuLaunchKernel", 0)
    rt = counts.get("hipLaunchKernel", 0) + counts.get("cudaLaunchKernel", 0)
    return {"module_launches": mod, "runtime_launches": rt, "total_launches": mod + rt}


def _count_graph_kernel_nodes(graph: torch.cuda.CUDAGraph) -> int | None:
    if not hasattr(graph, "debug_dump"):
        return None
    fd, tmp_path = tempfile.mkstemp(suffix=".dot")
    os.close(fd)
    try:
        graph.debug_dump(tmp_path)
        if not Path(tmp_path).exists():
            return None
        text = Path(tmp_path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    labels = re.findall(r'label="([^"]*)"', text)
    if not labels:
        return None
    klabels = [
        lbl
        for lbl in labels
        if "KERNEL" in lbl.upper()
        or "zipsr" in lbl.lower()
        or "add_" in lbl.lower()
        or "aten::" in lbl.lower()
        or "vectorized_elementwise" in lbl.lower()
        or "elementwise_kernel" in lbl.lower()
    ]
    return len(klabels) if klabels else len(labels)


def _measure_us(
    fn: Any,
    *,
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
) -> dict[str, float]:
    for _ in range(warmup):
        if l2_buf is not None:
            l2_buf.zero_()
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        if l2_buf is not None:
            l2_buf.zero_()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        fn()
        ev_end.record()
        ev_end.synchronize()
        times_ms.append(float(ev_start.elapsed_time(ev_end)))
    times_us = [t * 1000.0 for t in times_ms]
    times_us.sort()
    p90_idx = min(len(times_us) - 1, int(0.9 * (len(times_us) - 1)))
    return {
        "median_us": round(statistics.median(times_us), 3),
        "mean_us": round(statistics.fmean(times_us), 3),
        "min_us": round(times_us[0], 3),
        "p90_us": round(times_us[p90_idx], 3),
    }


def _make_params(
    shapes: list[tuple[int, ...]],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 123,
) -> list[nn.Parameter]:
    gen = torch.Generator(device=device).manual_seed(seed)
    params = [
        nn.Parameter(torch.randn(s, device=device, dtype=dtype, generator=gen)) for s in shapes
    ]
    for p in params:
        p.grad = torch.randn(p.shape, device=device, dtype=dtype, generator=gen) * 0.05
    return params


def _estimated_bytes_per_elem(mode: str) -> float:
    # BF16 param (R+W=4B) + BF16 grad (R=2B) + 4-bit m/v packed (R+W=2B) + scales (~0.125B)
    # Kahan adds int8 residual (R+W=2B).
    return 10.125 if mode == "bf16_int8_kahan" else 8.125


def _bench_single(
    device: torch.device,
    *,
    shape: tuple[int, int],
    num_warps_list: list[int],
    philox_list: list[int],
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
) -> list[dict[str, Any]]:
    configs = [
        ("sr_nocaut", "bf16_sr_noeco", False),
        ("sr_default", "bf16_sr_noeco", True),
        ("kahan", "bf16_int8_kahan", True),
    ]
    numel = shape[0] * shape[1]
    rows: list[dict[str, Any]] = []
    for cfg_name, mode, use_cautious in configs:
        bpe = _estimated_bytes_per_elem(mode)
        for nw in num_warps_list:
            for pr in philox_list:
                params = _make_params([shape], device, seed=17)
                lr_t = torch.tensor(1e-3, device=device, dtype=torch.float32)
                opt = ZipSRAdamW(
                    params,
                    lr=lr_t,
                    mode=mode,
                    use_cautious=use_cautious,
                    capturable=True,
                    triton_num_warps=nw,
                    philox_rounds=pr,
                    mt_max_numel=0,
                    global_seed=7,
                )
                opt.step()
                torch.cuda.synchronize()
                eager = _measure_us(opt.step, warmup=warmup, iters=iters, l2_buf=l2_buf)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    opt.step()
                cg = _measure_us(graph.replay, warmup=warmup, iters=iters, l2_buf=l2_buf)
                cg_tb_s = (numel * bpe / 1e12) / (cg["median_us"] / 1e6)
                row = {
                    "suite": "single",
                    "shape": list(shape),
                    "config": cfg_name,
                    "mode": mode,
                    "use_cautious": use_cautious,
                    "num_warps": nw,
                    "philox_rounds": pr,
                    "eager": eager,
                    "cudagraph": cg,
                    "cg_est_tb_s": round(cg_tb_s, 4),
                }
                rows.append(row)
                print(
                    f"[single {shape[0]}x{shape[1]}] {cfg_name:10s} nw={nw} philox={pr} "
                    f"eager={eager['median_us']:8.1f}us cg={cg['median_us']:8.1f}us "
                    f"est={cg_tb_s:.3f} TB/s"
                )
                del graph, opt, params
                torch.cuda.empty_cache()
    return rows


def _bench_multitensor(
    device: torch.device,
    *,
    n_tensors: int,
    shape: tuple[int, int],
    warmup: int,
    iters: int,
    l2_buf: torch.Tensor | None,
) -> list[dict[str, Any]]:
    shapes = [shape] * n_tensors
    total_numel = n_tensors * shape[0] * shape[1]
    bpe = _estimated_bytes_per_elem("bf16_sr_noeco")
    rows: list[dict[str, Any]] = []
    for label, mt_max_numel in (("mt_fused", -1), ("single_capturable_ref", 0)):
        params = _make_params(shapes, device, seed=31)
        lr_t = torch.tensor(1e-3, device=device, dtype=torch.float32)
        opt = ZipSRAdamW(
            params,
            lr=lr_t,
            mode="bf16_sr_noeco",
            use_cautious=True,
            capturable=True,
            mt_max_numel=mt_max_numel,
            global_seed=7,
        )
        opt.step()
        torch.cuda.synchronize()
        eager = _measure_us(opt.step, warmup=warmup, iters=iters, l2_buf=l2_buf)
        graph = torch.cuda.CUDAGraph()
        graph.enable_debug_mode()

        def _cap(g: torch.cuda.CUDAGraph = graph, o: ZipSRAdamW = opt) -> None:
            with torch.cuda.graph(g):
                o.step()

        launch_info = _count_capture_launches(_cap)
        nodes = _count_graph_kernel_nodes(graph)
        cg = _measure_us(graph.replay, warmup=warmup, iters=iters, l2_buf=l2_buf)
        cg_tb_s = (total_numel * bpe / 1e12) / (cg["median_us"] / 1e6)
        row = {
            "suite": "multitensor",
            "n_tensors": n_tensors,
            "shape": list(shape),
            "variant": label,
            "mt_max_numel": mt_max_numel,
            "graph_kernel_nodes": nodes,
            "capture_launches": launch_info,
            "eager": eager,
            "cudagraph": cg,
            "cg_est_tb_s": round(cg_tb_s, 4),
        }
        rows.append(row)
        print(
            f"[mt {n_tensors}x{shape[0]}x{shape[1]}] {label:22s} "
            f"mod={launch_info['module_launches']:2d} tot={launch_info['total_launches']:3d} "
            f"dot={str(nodes):>4s} eager={eager['median_us']:8.1f}us cg={cg['median_us']:8.1f}us "
            f"est={cg_tb_s:.3f} TB/s"
        )
        del graph, opt, params
        torch.cuda.empty_cache()
    if len(rows) == 2 and rows[0]["cudagraph"]["median_us"] > 0:
        sp = rows[1]["cudagraph"]["median_us"] / rows[0]["cudagraph"]["median_us"]
        print(f"[mt summary] cudagraph speedup (ref / mt_fused) = {sp:.3f}x")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--single-shape", default="8192,8192")
    ap.add_argument("--mt-count", type=int, default=64)
    ap.add_argument("--mt-shape", default="1024,1024")
    ap.add_argument("--num-warps", default="1,2,4")
    ap.add_argument("--philox-rounds", default="4,7")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--l2-flush", action="store_true")
    ap.add_argument("--l2-flush-mb", type=int, default=256)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-single", action="store_true")
    ap.add_argument("--skip-mt", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm GPU required for bench_blackwell_mt_cudagraph.py")
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    print(
        f"device={props.name} cc=({props.major},{props.minor}) "
        f"sms={props.multi_processor_count} torch={torch.__version__}"
    )

    if args.quick:
        warmup = min(args.warmup, 3)
        iters = min(args.iters, 10)
    else:
        warmup = args.warmup
        iters = args.iters

    s_h, s_w = _parse_int_list(args.single_shape)
    m_h, m_w = _parse_int_list(args.mt_shape)
    nw_list = _parse_int_list(args.num_warps)
    pr_list = _parse_int_list(args.philox_rounds)
    l2_buf = (
        torch.empty((args.l2_flush_mb * 1024 * 1024) // 4, dtype=torch.float32, device=device)
        if args.l2_flush
        else None
    )

    results: dict[str, Any] = {
        "device_name": props.name,
        "compute_capability": [props.major, props.minor],
        "multi_processor_count": props.multi_processor_count,
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "l2_flush": bool(args.l2_flush),
        "l2_flush_mb": int(args.l2_flush_mb) if args.l2_flush else 0,
        "warmup": warmup,
        "iters": iters,
        "single": [],
        "multitensor": [],
    }
    if not args.skip_single:
        results["single"] = _bench_single(
            device,
            shape=(s_h, s_w),
            num_warps_list=nw_list,
            philox_list=pr_list,
            warmup=warmup,
            iters=iters,
            l2_buf=l2_buf,
        )
    if not args.skip_mt:
        results["multitensor"] = _bench_multitensor(
            device,
            n_tensors=args.mt_count,
            shape=(m_h, m_w),
            warmup=warmup,
            iters=iters,
            l2_buf=l2_buf,
        )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
