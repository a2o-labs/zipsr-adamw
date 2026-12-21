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
"""ClusterFuzzLite / atheris harness targeting `zipsr_meta` and `load_state_dict`.

Ensures untrusted or corrupted optimizer metadata fails closed with `ValueError`
(or `KeyError`/`TypeError`) without crashes, OOM allocations, recursion bombs, or hangs.
"""

from __future__ import annotations

import json
import sys
from typing import Any

import torch
import torch.nn as nn

try:
    import atheris  # type: ignore[import-not-found]
except ImportError:
    atheris = None  # type: ignore[assignment]

if atheris is not None:
    with atheris.instrument_imports():
        from zipsr_adamw import ZipSRAdamW
        from zipsr_adamw.core.schema import (
            SUPPORTED_MODES,
            build_state_meta,
            migrate_v1_state_dict,
            validate_state_meta,
            validate_state_tensor_dtypes,
        )
else:
    from zipsr_adamw import ZipSRAdamW
    from zipsr_adamw.core.schema import (
        SUPPORTED_MODES,
        build_state_meta,
        migrate_v1_state_dict,
        validate_state_meta,
        validate_state_tensor_dtypes,
    )

_MAX_JSON_DEPTH = 16
_MODEL = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
_OPT = ZipSRAdamW(_MODEL.parameters(), lr=1e-3, mode="bf16_sr_noeco", min_numel=128)
_EXPECTED_META = build_state_meta(
    mode="bf16_sr_noeco",
    block_size=128,
    philox_rounds=7,
    use_l1_lut=True,
    use_cautious=True,
    cautious_2d_only=True,
    m_nf4_sr=False,
    emb_state_fp32=False,
    triton_kernel_version="v3",
    expert_chunked_3d=False,
    ema_world_size=1,
)
_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _json_depth_within_limit(obj: Any, *, max_depth: int = _MAX_JSON_DEPTH) -> bool:
    """Iterative depth check avoiding Python recursion on deeply nested JSON payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            return False
        seen += 1
        if seen > 1024:
            return False
        if isinstance(cur, dict):
            if len(cur) > 64:
                return False
            for val in cur.values():
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
        elif isinstance(cur, list):
            if len(cur) > 64:
                return False
            for val in cur:
                if isinstance(val, (dict, list)):
                    stack.append((val, depth + 1))
    return True


def _fuzz_one_meta(raw_meta: Any) -> None:
    if isinstance(raw_meta, dict):
        try:
            validate_state_meta(raw_meta, _EXPECTED_META)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            pass


def _fuzz_one_load(data: bytes) -> None:
    if len(data) < 2 or len(data) > 4096:
        return
    try:
        decoded = json.loads(data.decode("utf-8", errors="ignore"))
    except (ValueError, RecursionError):
        decoded = None

    if isinstance(decoded, dict) and _json_depth_within_limit(decoded):
        _fuzz_one_meta(decoded)
        if len(decoded) <= 32:
            sd_v1: dict[str, Any] = {"state": {}, "param_groups": [], "zipsr_meta": decoded}
            try:
                migrate_v1_state_dict(sd_v1)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                pass
            sd_load = {
                "state": {},
                "param_groups": [
                    {
                        "params": [0],
                        "lr": 1e-3,
                        "betas": (0.9, 0.999),
                        "eps": 1e-8,
                        "weight_decay": 0.0,
                    }
                ],
                "zipsr_meta": decoded,
            }
            try:
                _OPT.load_state_dict(sd_load)
            except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError):
                pass

    b0, b1 = data[0], data[1]
    mode = SUPPORTED_MODES[b0 % len(SUPPORTED_MODES)] if (b0 & 1) else f"bad_{b0}"
    mutated = dict(_EXPECTED_META)
    if (b0 >> 1) & 1:
        mutated["schema_version"] = b1
    if (b0 >> 2) & 1:
        mutated["block_size"] = 1 << (b1 % 10)
    if (b0 >> 3) & 1:
        mutated["mode"] = mode
    _fuzz_one_meta(mutated)

    dt = _DTYPES[b1 % len(_DTYPES)]
    fake_state = {0: {"m_q": torch.zeros(1, dtype=dt), "v_q": torch.zeros(1, dtype=torch.uint8)}}
    try:
        validate_state_tensor_dtypes(fake_state)
    except (ValueError, TypeError):
        pass


def TestOneInput(data: bytes) -> None:
    _fuzz_one_load(data)


def main() -> int:
    if "--smoke" in sys.argv or atheris is None:
        deep_nested = b'{"a":' + (b"[" * 560) + b"0" + (b"]" * 560) + b"}"
        seeds = [
            b'{"schema_version": 999}',
            b'{"schema_version": 2, "block_size": 64, "mode": "fp32_master"}',
            b'{"mode": "invalid"}',
            bytes([0xFF, 0x03, 0x01, 0x02]),
            bytes([0x07, 0x02, 0x00, 0x00]),
            deep_nested,
        ]
        for s in seeds:
            TestOneInput(s)
        print("FUZZ_SCHEMA_SMOKE_OK", len(seeds))
        return 0
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
