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
"""CPU unit tests for fail-closed RFC-8259 `scripts/compare_nightly_bench.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "compare_nightly_bench.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("compare_nightly_bench", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample(**overrides):
    base = {
        "schema_version": 1,
        "backend": "cuda",
        "git_sha": "abcdef123456",
        "zipsr_median_ms": 2.0,
        "fused_adamw_median_ms": 4.0,
        "speedup_x": 2.0,
        "max_register_spills": 0,
        "nonfinite_params": 0,
    }
    base.update(overrides)
    return base


def test_seeds_baseline_when_absent(tmp_path: Path) -> None:
    mod = _load_mod()
    cur_p = tmp_path / "cur.json"
    out_p = tmp_path / "alert.json"
    cur_p.write_text(json.dumps(_sample()), encoding="utf-8")
    rc = mod.main(
        [
            "--current",
            str(cur_p),
            "--baseline",
            str(tmp_path / "missing.json"),
            "--out-summary",
            str(out_p),
        ]
    )
    assert rc == 0
    summary = json.loads(out_p.read_text(encoding="utf-8"))
    assert summary["baseline_seeded"] is True and summary["regressed"] is False


def test_flags_latency_spills_nonfinite_and_speedup_floor() -> None:
    mod = _load_mod()
    base = _sample(zipsr_median_ms=2.0)

    assert mod.compare_nightly_metrics(_sample(zipsr_median_ms=2.08), base)["regressed"] is False
    lat_bad = mod.compare_nightly_metrics(_sample(zipsr_median_ms=2.12), base)
    assert lat_bad["regressed"] is True and any(
        "latency_regression" in r for r in lat_bad["reasons"]
    )

    sp_bad = mod.compare_nightly_metrics(_sample(max_register_spills=2), base)
    assert sp_bad["regressed"] is True and "register_spills:2" in sp_bad["reasons"]

    nf_bad = mod.compare_nightly_metrics(_sample(nonfinite_params=1), base)
    assert nf_bad["regressed"] is True and "nonfinite_params:1" in nf_bad["reasons"]

    spd_bad = mod.compare_nightly_metrics(_sample(speedup_x=1.20), base)
    assert spd_bad["regressed"] is True and any(
        "speedup_below_floor" in r for r in spd_bad["reasons"]
    )


def test_fails_closed_on_nan_inf_negative_sentinels_and_malformed_json(tmp_path: Path) -> None:
    """Regression test for RT022-06: strict RFC-8259 output + zero fail-open bypasses."""
    mod = _load_mod()
    base = _sample(zipsr_median_ms=2.0)

    for bad_cur in (
        _sample(zipsr_median_ms=float("nan")),
        _sample(zipsr_median_ms=float("inf")),
        _sample(zipsr_median_ms=float("-inf")),
        _sample(speedup_x=float("nan")),
        _sample(speedup_x=float("inf")),
        _sample(max_register_spills=-1),
        _sample(nonfinite_params=-1),
        {"backend": "cuda"},
        ["not", "a", "dict"],
    ):
        res = mod.compare_nightly_metrics(bad_cur, base)
        assert res["regressed"] is True, f"Failed open on {bad_cur!r}: {res}"
        raw = json.dumps(res, allow_nan=False)
        assert "NaN" not in raw and "Infinity" not in raw

    cur_p = tmp_path / "nan.json"
    out_p = tmp_path / "alert_nan.json"
    cur_p.write_text(
        '{"zipsr_median_ms": NaN, "speedup_x": Infinity, "max_register_spills": -1, "nonfinite_params": -1}',
        encoding="utf-8",
    )
    rc = mod.main(
        [
            "--current",
            str(cur_p),
            "--baseline",
            str(tmp_path / "missing.json"),
            "--out-summary",
            str(out_p),
        ]
    )
    assert rc == 1
    parsed = json.loads(
        out_p.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    assert parsed["regressed"] is True
