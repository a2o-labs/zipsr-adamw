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
"""Fail-closed validator ensuring every GitHub Action `uses:` is SHA-pinned.

Accepts local action references (`./...`) and Docker digest references
(`docker://...@sha256:<64-hex>`). Rejects any external action ref that is not
pinned to a full 40-character lowercase hexadecimal commit SHA, including
multiline, folded/literal block, and inline flow-mapping `uses:` forms.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_USES_KEY_RE = re.compile(r"^\s*(?:-\s*)?uses\s*:\s*(.*)$")
_FLOW_USES_RE = re.compile(r"[,\{]\s*uses\s*:\s*([^,\}\n]+)")
_BLOCK_HEADER_RE = re.compile(r":[ \t]*[|>][0-9+-]*[ \t]*(?:#.*)?$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_DOCKER_DIGEST_RE = re.compile(r"^docker://[^\s@]+@sha256:[0-9a-f]{64}$")


def _strip_comment_and_quotes(raw: str) -> str:
    """Strip an unquoted trailing YAML comment and surrounding quotes."""
    in_single = False
    in_double = False
    out_chars: list[str] = []
    for ch in raw:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            break
        out_chars.append(ch)
    cleaned = "".join(out_chars).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        return cleaned[1:-1].strip()
    return cleaned


def validate_uses_ref(ref: str) -> str | None:
    """Return an error message if `ref` is not safely pinned, else `None`."""
    if not ref:
        return "empty uses reference"
    if ref.startswith("./"):
        return None
    if ref.startswith("docker://"):
        if _DOCKER_DIGEST_RE.match(ref):
            return None
        return f"docker reference must be pinned by @sha256:<64-hex> without whitespace: {ref}"
    if "@" not in ref:
        return f"missing commit SHA pin: {ref}"
    action, pin = ref.rsplit("@", 1)
    if not action or any(ch.isspace() for ch in action):
        return f"invalid action name: {ref}"
    if not _HEX40_RE.match(pin):
        return f"expected 40-char lowercase hex commit SHA, got {pin!r} in {ref}"
    return None


def scan_workflow_text(text: str, *, source: str = "<string>") -> list[str]:
    """Scan YAML workflow content for unpinned `uses:` entries across YAML forms."""
    errors: list[str] = []
    lines = text.splitlines()
    in_block_scalar_indent: int | None = None
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        lineno = idx + 1
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if in_block_scalar_indent is not None:
            if not stripped or indent > in_block_scalar_indent:
                idx += 1
                continue
            in_block_scalar_indent = None
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue

        m_uses = _USES_KEY_RE.match(line)
        if m_uses:
            raw_val = m_uses.group(1)
            val_no_comment = _strip_comment_and_quotes(raw_val)
            if not val_no_comment:
                # Multiline plain scalar (`uses:\n  owner/repo@ref`)
                next_parts: list[str] = []
                j = idx + 1
                while j < len(lines):
                    nxt = lines[j]
                    nxt_strip = nxt.lstrip(" ")
                    nxt_ind = len(nxt) - len(nxt_strip)
                    if not nxt_strip or nxt_strip.startswith("#"):
                        j += 1
                        continue
                    if nxt_ind <= indent:
                        break
                    next_parts.append(_strip_comment_and_quotes(nxt_strip))
                    j += 1
                ref = " ".join(p for p in next_parts if p)
                err = validate_uses_ref(ref)
                if err is not None:
                    errors.append(f"{source}:{lineno}: {err}")
                idx = j
                continue
            if re.match(r"^[|>][0-9+-]*$", val_no_comment):
                # Folded/literal block scalar on `uses:`
                next_parts = []
                j = idx + 1
                while j < len(lines):
                    nxt = lines[j]
                    nxt_strip = nxt.lstrip(" ")
                    nxt_ind = len(nxt) - len(nxt_strip)
                    if not nxt_strip or nxt_strip.startswith("#"):
                        j += 1
                        continue
                    if nxt_ind <= indent:
                        break
                    next_parts.append(nxt_strip.strip())
                    j += 1
                ref = " ".join(p for p in next_parts if p)
                err = validate_uses_ref(ref)
                if err is not None:
                    errors.append(f"{source}:{lineno}: {err}")
                idx = j
                continue
            err = validate_uses_ref(val_no_comment)
            if err is not None:
                errors.append(f"{source}:{lineno}: {err}")
            idx += 1
            continue

        for m_flow in _FLOW_USES_RE.finditer(line):
            ref = _strip_comment_and_quotes(m_flow.group(1))
            err = validate_uses_ref(ref)
            if err is not None:
                errors.append(f"{source}:{lineno}: {err}")

        if _BLOCK_HEADER_RE.search(stripped):
            in_block_scalar_indent = indent
        idx += 1
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify all GitHub Actions uses: lines are 40-hex SHA pinned."
    )
    parser.add_argument("paths", nargs="+", help="Workflow YAML files or directories to scan.")
    args = parser.parse_args(argv)

    files: list[Path] = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.glob("*.yml")))
            files.extend(sorted(p.glob("*.yaml")))
        elif p.is_file():
            files.append(p)
        else:
            print(f"ERROR: path not found: {p}", file=sys.stderr)
            return 2

    if not files:
        print("ERROR: no workflow files found to check.", file=sys.stderr)
        return 2

    all_errors: list[str] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8")
        all_errors.extend(scan_workflow_text(text, source=str(fp)))

    if all_errors:
        for err in all_errors:
            print(f"UNPINNED: {err}", file=sys.stderr)
        print(
            f"FAILED: {len(all_errors)} unpinned GitHub Actions reference(s) found.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: {len(files)} workflow file(s) strictly SHA-pinned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
