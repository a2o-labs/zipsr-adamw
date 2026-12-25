#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Verify version consistency across `pyproject.toml`, `__init__.py`, `calc_spec.py`, and `CITATION.cff`."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("pyproject", "pyproject.toml", r'^version\s*=\s*"([^"]+)"'),
    ("init", "src/zipsr_adamw/__init__.py", r'^__version__\s*=\s*"([^"]+)"'),
    ("calc_spec", "src/zipsr_adamw/cli/calc_spec.py", r'^ZIPSR_VERSION\s*=\s*"([^"]+)"'),
    ("citation", "CITATION.cff", r'^version:\s*"([^"]+)"'),
)


def main() -> int:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for key, rel, pat in _TARGETS:
        txt = (ROOT / rel).read_text(encoding="utf-8")
        m = re.search(pat, txt, flags=re.MULTILINE)
        if m is None:
            missing.append(rel)
        else:
            versions[key] = m.group(1)
    if missing:
        print(json.dumps({"ok": False, "error": "version_string_missing", "missing": missing}))
        return 1
    ok = len(set(versions.values())) == 1
    print(json.dumps({"ok": ok, "versions": versions}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
