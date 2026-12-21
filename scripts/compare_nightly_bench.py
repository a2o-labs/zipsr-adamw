#!/usr/bin/env python3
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
"""Fail-closed RFC-8259 comparator for nightly `124M opt.step()` GPU telemetry JSON."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def _sanitize_float(val: float | None, ndigits: int) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, ndigits)


def _parse_finite_float(mapping: dict[str, Any], key: str) -> tuple[float | None, str | None]:
    if key not in mapping:
        return None, f"missing_key:{key}"
    raw = mapping[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"invalid_type:{key}"
    val = float(raw)
    if not math.isfinite(val):
        return val, f"nonfinite:{key}"
    return val, None


def _parse_int_field(mapping: dict[str, Any], key: str) -> tuple[int, str | None]:
    if key not in mapping:
        return -1, f"missing_key:{key}"
    raw = mapping[key]
    if isinstance(raw, bool) or not isinstance(raw, int):
        return -1, f"invalid_int:{key}"
    return int(raw), None


def compare_nightly_metrics(
    current: Any,
    baseline: Any | None,
    *,
    max_regression_pct: float = 5.0,
    min_speedup_x: float = 1.35,
) -> dict[str, Any]:
    """Compare `current` nightly metrics against `baseline`, failing closed on malformed/NaN input."""
    reasons: list[str] = []
    if not isinstance(current, dict):
        return {
            "schema_version": 1,
            "backend": "unknown",
            "git_sha": "unknown",
            "baseline_seeded": baseline is None,
            "regressed": True,
            "reasons": ["invalid_current_type"],
            "delta_pct": None,
            "zipsr_median_ms": None,
            "baseline_median_ms": None,
            "speedup_x": None,
            "max_register_spills": -1,
            "nonfinite_params": -1,
        }

    cur_med, err_med = _parse_finite_float(current, "zipsr_median_ms")
    if err_med is not None:
        reasons.append(err_med)
    elif cur_med is None or not (math.isfinite(cur_med) and cur_med > 0.0):
        reasons.append(f"invalid_zipsr_median_ms:{cur_med}")

    speedup_x, err_spd = _parse_finite_float(current, "speedup_x")
    if err_spd is not None:
        reasons.append(err_spd)
    elif speedup_x is None or not (math.isfinite(speedup_x) and speedup_x >= min_speedup_x):
        reasons.append(f"speedup_below_floor:{speedup_x}<{min_speedup_x:.3f}")

    spills, err_sp = _parse_int_field(current, "max_register_spills")
    if err_sp is not None:
        reasons.append(err_sp)
    elif spills != 0:
        reasons.append(f"register_spills:{spills}")

    nonfinite, err_nf = _parse_int_field(current, "nonfinite_params")
    if err_nf is not None:
        reasons.append(err_nf)
    elif nonfinite != 0:
        reasons.append(f"nonfinite_params:{nonfinite}")

    baseline_seeded = baseline is None
    delta_pct: float | None = 0.0
    base_med: float | None = cur_med
    if baseline is not None:
        if not isinstance(baseline, dict):
            reasons.append("invalid_baseline_type")
            base_med = None
            delta_pct = None
        else:
            parsed_base, err_base = _parse_finite_float(baseline, "zipsr_median_ms")
            if err_base is not None:
                reasons.append(f"baseline_{err_base}")
                base_med = None
                delta_pct = None
            elif parsed_base is None or not (math.isfinite(parsed_base) and parsed_base > 0.0):
                reasons.append(f"invalid_baseline_median_ms:{parsed_base}")
                base_med = parsed_base
                delta_pct = None
            else:
                base_med = parsed_base
                if cur_med is not None and math.isfinite(cur_med) and cur_med > 0.0:
                    dp = 100.0 * (cur_med - base_med) / base_med
                    if not math.isfinite(dp):
                        reasons.append("nonfinite:delta_pct")
                        delta_pct = None
                    else:
                        delta_pct = dp
                        if dp > max_regression_pct:
                            reasons.append(
                                f"latency_regression:{dp:.2f}%>{max_regression_pct:.2f}%"
                            )
                else:
                    delta_pct = None

    return {
        "schema_version": 1,
        "backend": str(current.get("backend", "unknown")),
        "git_sha": str(current.get("git_sha", "unknown")),
        "baseline_seeded": baseline_seeded,
        "regressed": bool(reasons),
        "reasons": reasons,
        "delta_pct": _sanitize_float(delta_pct, 4),
        "zipsr_median_ms": _sanitize_float(cur_med, 4),
        "baseline_median_ms": _sanitize_float(base_med, 4),
        "speedup_x": _sanitize_float(speedup_x, 3),
        "max_register_spills": spills,
        "nonfinite_params": nonfinite,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare nightly GPU benchmark JSON against baseline."
    )
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--max-regression-pct", type=float, default=5.0)
    parser.add_argument("--min-speedup-x", type=float, default=1.35)
    parser.add_argument("--out-summary", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        current: Any = json.loads(args.current.read_text(encoding="utf-8"))
    except Exception:
        current = None
    baseline: Any | None = None
    if args.baseline.is_file():
        try:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        except Exception:
            baseline = "__INVALID_BASELINE_JSON__"

    summary = compare_nightly_metrics(
        current,
        baseline,
        max_regression_pct=args.max_regression_pct,
        min_speedup_x=args.min_speedup_x,
    )
    rendered = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.out_summary is not None:
        args.out_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_summary.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 1 if summary["regressed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
