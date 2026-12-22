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
"""Capture pre-refactor GPU kernel outputs into `tests/fixtures/kernel_parity/*.pt`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "kernel_parity"


def _load_collectors() -> dict[str, object]:
    path = REPO_ROOT / "tests" / "gpu" / "test_wave3_kernel_bitwise_parity.py"
    spec = importlib.util.spec_from_file_location("wave3_parity_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.COLLECTORS)


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: GPU required to capture Wave 3 kernel parity fixtures.")
    dev = torch.device("cuda", 0)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    collectors = _load_collectors()
    total_bytes = 0
    for name, fn in collectors.items():
        data = fn(dev)  # type: ignore[operator]
        out_path = FIXTURE_DIR / f"{name}.pt"
        torch.save(data, out_path)
        sz = out_path.stat().st_size
        total_bytes += sz
        print(f"CAPTURED {name}: {len(data)} cases, {sz} bytes -> {out_path.name}")
    print(f"TOTAL_FIXTURE_BYTES={total_bytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
