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
"""CLI entrypoint for `zipsr-export-delta` (export and apply/merge checkpoint deltas)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

_DELTA_FORMATS: tuple[str, ...] = (
    "peft-lora",
    "diffusers-lora",
    "comfyui-lora",
    "ulp-diff",
    "bitdelta",
    "lora-sparse",
)
_COMFY_PREFIXES: tuple[str, ...] = ("flux", "flux2", "wan", "sdxl", "dit")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zipsr-export-delta",
        description="Export or apply clean-room ZipSR checkpoint deltas (PEFT/Diffusers/ComfyUI LoRA, ULP-diff, BitDelta, LoRA+sparse).",
    )
    p.add_argument(
        "--apply", action="store_true", help="Apply/merge an exported delta onto --base."
    )
    p.add_argument(
        "--base", required=True, help="Base checkpoint path (dir, .safetensors, or .pt)."
    )
    p.add_argument("--ft", default=None, help="Fine-tuned checkpoint path (export mode).")
    p.add_argument("--delta", default=None, help="Delta artifact path (--apply mode).")
    p.add_argument("--out", required=True, help="Output file or directory path.")
    p.add_argument(
        "--format",
        dest="fmt",
        default="peft-lora",
        choices=list(_DELTA_FORMATS),
        help="Delta export format (default: peft-lora).",
    )
    p.add_argument("--rank", type=int, default=64, help="LoRA / SVD rank (default: 64).")
    p.add_argument(
        "--energy-threshold",
        type=float,
        default=None,
        help="Optional adaptive SVD energy threshold in (0, 1], e.g. 0.99.",
    )
    p.add_argument(
        "--warn-energy-threshold",
        type=float,
        default=0.85,
        help="Squared Frobenius energy warning threshold (default: 0.85).",
    )
    p.add_argument(
        "--sparse-ratio",
        type=float,
        default=0.01,
        help="Top-k sparse residual fraction for lora-sparse (default: 0.01).",
    )
    p.add_argument(
        "--arch-prefix",
        default="flux",
        choices=list(_COMFY_PREFIXES),
        help="ComfyUI key prefix convention (default: flux).",
    )
    p.add_argument(
        "--base-model-name-or-path",
        default="",
        help="Optional base_model_name_or_path recorded in PEFT adapter_config.json.",
    )
    p.add_argument("--task-type", default="CAUSAL_LM", help="PEFT task_type (default: CAUSAL_LM).")
    p.add_argument(
        "--target-modules",
        default=None,
        help="Comma-separated target module names or suffixes (default: all 2D/matched).",
    )
    p.add_argument(
        "--allow-non-vllm-rank",
        action="store_true",
        help="Allow LoRA ranks outside vLLM MaxLoRARanks.",
    )
    p.add_argument(
        "--snap-vllm-rank",
        action="store_true",
        help="Snap non-standard rank upward to nearest vLLM MaxLoRARanks value.",
    )
    p.add_argument(
        "--compression",
        default="auto",
        choices=["auto", "zstd", "zlib", "raw"],
        help="ulp-diff compression codec (default: auto).",
    )
    p.add_argument(
        "--dtype",
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Factor/residual storage dtype (default: bf16).",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic randomized SVD seed.")
    p.add_argument("--n-iter", type=int, default=2, help="SVD power iterations (default: 2).")
    p.add_argument("--alpha", type=float, default=1.0, help="Scaling alpha for --apply mode.")
    p.add_argument(
        "--verify",
        dest="verify",
        action="store_true",
        default=True,
        help="Verify SHA-256 digest on ulp-diff --apply (default: enabled).",
    )
    p.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Disable SHA-256 verification on ulp-diff --apply (unsafe opt-out).",
    )
    p.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow unsafe weights_only=False loading for legacy .pt checkpoints.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    from ..delta.apply import apply_delta, export_delta

    if args.apply:
        if not args.delta:
            parser.error("--delta is required when --apply is set.")
        merged = apply_delta(
            args.base,
            args.delta,
            out_path=args.out,
            alpha=args.alpha,
            verify=args.verify,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
        )
        print(
            json.dumps(
                {
                    "command": "apply-delta",
                    "n_tensors": len(merged),
                    "alpha": float(args.alpha),
                    "out_path": str(args.out),
                },
                indent=2,
            )
        )
        return 0

    if not args.ft:
        parser.error("--ft is required in export mode (or pass --apply).")
    targets = (
        [t.strip() for t in str(args.target_modules).split(",") if t.strip()]
        if args.target_modules
        else None
    )
    summary = export_delta(
        args.base,
        args.ft,
        args.out,
        fmt=args.fmt,
        rank=args.rank,
        energy_threshold=args.energy_threshold,
        sparse_ratio=args.sparse_ratio,
        arch_prefix=args.arch_prefix,
        base_model_name_or_path=args.base_model_name_or_path,
        task_type=args.task_type,
        target_modules=targets,
        allow_non_vllm_rank=args.allow_non_vllm_rank,
        snap_vllm_rank=args.snap_vllm_rank,
        compression=args.compression,
        dtype=args.dtype,
        seed=args.seed,
        n_iter=args.n_iter,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
        warn_energy_threshold=args.warn_energy_threshold,
    )
    if "rho_r_global" in summary:
        print(
            f"[zipsr-export-delta] rho_r_global={summary['rho_r_global']:.4f} "
            f"eps_r_global={summary['eps_r_global']:.4f} "
            f"min={summary['rho_r_min']:.4f} p10={summary['rho_r_p10']:.4f} "
            f"median={summary['rho_r_median']:.4f} severity={summary['energy_severity']}",
            file=sys.stderr,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
