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
"""Local NVMe benchmark comparing FP32 POSIX DCP vs ZipSR POSIX DCP vs ZipSR io_uring+FDP DCP.

Writes strictly inside `--work-dir` and deletes every temporary checkpoint directory immediately
after timing each arm. Zero sudo, zero raw block-device writes.

Usage:
  PYTHONPATH=src python benchmarks/bench_dcp_iouring_fdp.py --num-params 268435456 --json-out out.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter

from zipsr_adamw.distributed.dcp_fdp_writer import (
    ZipSRIOUringFDPStorageReader,
    ZipSRIOUringFDPStorageWriter,
)
from zipsr_adamw.distributed.iouring_fdp import fsync_dir, fsync_fd, probe_iouring_fdp_capabilities


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _fsync_tree(path: Path) -> float:
    ms = 0.0
    for p in sorted(path.rglob("*")):
        if p.is_file():
            fd = os.open(str(p), os.O_RDONLY)
            try:
                ms += fsync_fd(fd)
            finally:
                os.close(fd)
    ms += fsync_dir(path)
    return ms


def _build_fp32_state(num_params: int) -> dict[str, torch.Tensor]:
    # 12 B/p: FP32 weight (4B) + FP32 exp_avg (4B) + FP32 exp_avg_sq (4B).
    return {
        "model.w0": torch.empty((num_params,), dtype=torch.float32).fill_(0.25),
        "opt.state.0.exp_avg": torch.empty((num_params,), dtype=torch.float32).fill_(0.01),
        "opt.state.0.exp_avg_sq": torch.empty((num_params,), dtype=torch.float32).fill_(0.001),
    }


def _build_zipsr_state(num_params: int) -> dict[str, torch.Tensor]:
    # 3.0625 B/p: BF16 weight (2B) + u8 m_q (0.5B) + u8 v_q (0.5B) + f32 m_scale/v_scale (2/32B).
    assert num_params % 128 == 0
    return {
        "model.w0": torch.empty((num_params,), dtype=torch.bfloat16).fill_(0.25),
        "opt.state.0.m_q": torch.empty((num_params // 2,), dtype=torch.uint8).fill_(0x77),
        "opt.state.0.v_q": torch.empty((num_params // 2,), dtype=torch.uint8).fill_(0x33),
        "opt.state.0.m_scale": torch.empty((num_params // 128,), dtype=torch.float32).fill_(1e-3),
        "opt.state.0.v_scale": torch.empty((num_params // 128,), dtype=torch.float32).fill_(1e-4),
    }


def _verify_sample_roundtrip(
    ckpt_dir: Path,
    orig: dict[str, torch.Tensor],
    *,
    use_fdp: bool,
) -> bool:
    dst = {k: torch.zeros_like(v) for k, v in orig.items()}
    if use_fdp:
        with ZipSRIOUringFDPStorageReader(ckpt_dir) as reader:
            dcp.load(dst, checkpoint_id=ckpt_dir, storage_reader=reader, no_dist=True)
    else:
        reader_fs = FileSystemReader(str(ckpt_dir))
        dcp.load(dst, checkpoint_id=ckpt_dir, storage_reader=reader_fs, no_dist=True)
    return all(torch.equal(dst[k], orig[k]) for k in orig)


def _run_arm(
    name: str,
    state: dict[str, torch.Tensor],
    num_params: int,
    work_dir: Path,
    *,
    use_fdp: bool,
    verify_roundtrip: bool,
    staging_buffer_bytes: int,
    chunk_bytes: int,
) -> dict[str, Any]:
    ckpt_dir = work_dir / f"ckpt_{name}"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logical_bytes = sum(t.numel() * t.element_size() for t in state.values())
    try:
        if use_fdp:
            with ZipSRIOUringFDPStorageWriter(
                ckpt_dir,
                prefer_iouring=True,
                prefer_odirect=True,
                chunk_bytes=chunk_bytes,
                staging_buffer_bytes=staging_buffer_bytes,
            ) as writer:
                t0 = time.perf_counter()
                dcp.save(state, checkpoint_id=ckpt_dir, storage_writer=writer, no_dist=True)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                stats = writer.stats
            disk_bytes = _dir_bytes(ckpt_dir)
            fsync_ms = stats.fsync_ms
            backend_used = stats.backend_used
            extra = {
                "bytes_written_aligned": stats.bytes_written_aligned,
                "sqe_count": stats.sqe_count,
                "cqe_errors": stats.cqe_errors,
                "write_stream_hints_applied": stats.write_stream_hints_applied,
                "sqe_write_stream_applied": stats.sqe_write_stream_applied,
                "stream_bytes_by_class": dict(stats.stream_bytes_by_class),
                "fallback_reasons": list(stats.fallback_reasons),
            }
        else:
            writer_fs = FileSystemWriter(str(ckpt_dir), single_file_per_rank=True, thread_count=1)
            t0 = time.perf_counter()
            dcp.save(state, checkpoint_id=ckpt_dir, storage_writer=writer_fs, no_dist=True)
            fsync_ms = _fsync_tree(ckpt_dir)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            disk_bytes = _dir_bytes(ckpt_dir)
            backend_used = "posix_filesystem_writer"
            extra = {}

        rt_ok = (
            _verify_sample_roundtrip(ckpt_dir, state, use_fdp=use_fdp) if verify_roundtrip else None
        )
        eff_gb_s = (disk_bytes / 1e9) / (wall_ms / 1e3) if wall_ms > 0 else 0.0
        row = {
            "arm": name,
            "backend_used": backend_used,
            "num_params": num_params,
            "logical_bytes": logical_bytes,
            "disk_bytes": disk_bytes,
            "bytes_per_param": round(disk_bytes / num_params, 6),
            "write_wall_ms": round(wall_ms, 3),
            "fsync_ms": round(fsync_ms, 3),
            "effective_gb_s": round(eff_gb_s, 4),
            "roundtrip_bit_exact": rt_ok,
            **extra,
        }
        print(
            f"[{name:22s}] backend={backend_used:23s} "
            f"bytes={disk_bytes / 1e6:8.1f}MB ({disk_bytes / num_params:.4f} B/p) "
            f"wall={wall_ms:8.1f}ms fsync={fsync_ms:6.1f}ms bw={eff_gb_s:.3f} GB/s "
            f"rt={rt_ok}"
        )
        return row
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-params", type=int, default=268_435_456)
    ap.add_argument("--work-dir", default=".zipsr_fdp_bench_tmp")
    ap.add_argument("--chunk-mb", type=int, default=4)
    ap.add_argument("--staging-mb", type=int, default=32)
    ap.add_argument("--skip-roundtrip", action="store_true")
    ap.add_argument("--include-ema-bytes", type=int, default=0)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        caps = probe_iouring_fdp_capabilities(work_dir)
        print(f"caps={caps.to_dict()}")
        arms: list[dict[str, Any]] = []
        n = int(args.num_params)
        c_bytes = int(args.chunk_mb) * 1024 * 1024
        s_bytes = int(args.staging_mb) * 1024 * 1024

        fp32_sd = _build_fp32_state(n)
        arms.append(
            _run_arm(
                "fp32_posix_dcp",
                fp32_sd,
                n,
                work_dir,
                use_fdp=False,
                verify_roundtrip=not args.skip_roundtrip,
                staging_buffer_bytes=s_bytes,
                chunk_bytes=c_bytes,
            )
        )
        del fp32_sd

        zipsr_sd = _build_zipsr_state(n)
        if args.include_ema_bytes > 0:
            zipsr_sd["ema.shadows.w0"] = torch.empty(
                (args.include_ema_bytes // 2,), dtype=torch.bfloat16
            ).fill_(0.125)
        arms.append(
            _run_arm(
                "zipsr_posix_dcp",
                zipsr_sd,
                n,
                work_dir,
                use_fdp=False,
                verify_roundtrip=not args.skip_roundtrip,
                staging_buffer_bytes=s_bytes,
                chunk_bytes=c_bytes,
            )
        )
        arms.append(
            _run_arm(
                "zipsr_iouring_fdp_dcp",
                zipsr_sd,
                n,
                work_dir,
                use_fdp=True,
                verify_roundtrip=not args.skip_roundtrip,
                staging_buffer_bytes=s_bytes,
                chunk_bytes=c_bytes,
            )
        )
        del zipsr_sd

        payload = {
            "capabilities": caps.to_dict(),
            "num_params": n,
            "chunk_mb": int(args.chunk_mb),
            "staging_mb": int(args.staging_mb),
            "include_ema_bytes": int(args.include_ema_bytes),
            "arms": arms,
            "hardware_note": (
                "Local consumer NVMe (ext4) exercises real unprivileged io_uring O_DIRECT, "
                "F_SET_RW_HINT, and Linux >=6.16 sqe->write_stream submission; physical WAF ~1.0 "
                "Reclaim Unit Handle (DTYPE=2) isolation requires enterprise NVMe FDP hardware."
            ),
        }
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {out_p}")
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
