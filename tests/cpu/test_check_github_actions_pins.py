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
"""CPU unit tests for `scripts/check_github_actions_pins.py`, license headers, and fuzz depth."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_github_actions_pins.py"
FUZZ_PATH = REPO_ROOT / "fuzz" / "fuzz_schema.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_accepts_40_hex_local_docker_and_block_scalar_run_forms() -> None:
    mod = _load_mod(SCRIPT_PATH, "check_github_actions_pins")
    good_yaml = """
jobs:
  test:
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - uses: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
      - uses: ./local-action
      - uses: docker://alpine@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
      - name: Ignore uses inside run block scalar with comment
        run: | # inline comment on block header
          uses: some/example@v1
      - name: Ignore uses inside run block scalar with indent indicator
        run: |2
          uses: another/example@v2
"""
    assert mod.scan_workflow_text(good_yaml, source="good.yml") == []


def test_rejects_mutable_tags_and_rt022_10_yaml_bypasses() -> None:
    mod = _load_mod(SCRIPT_PATH, "check_github_actions_pins")
    bad_yaml = """
jobs:
  test:
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@main
      - uses: actions/cache@55cc8345863c
      - uses: actions/labeler@BF12E9B00B37C5C0CA2B87B79B2DAF7891DBDA13
      - uses: docker://alpine:3.20
      - uses: actions/attest
      - uses:
          actions/checkout@v4
      - uses: >-
          actions/setup-python@main
      - { uses: pypa/gh-action-pypi-publish@unstable }
      - uses: docker://alpine:latest @sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
"""
    errors = mod.scan_workflow_text(bad_yaml, source="bad.yml")
    assert len(errors) == 10, errors


def test_all_repo_workflows_strictly_sha_pinned() -> None:
    mod = _load_mod(SCRIPT_PATH, "check_github_actions_pins")
    wf_dir = REPO_ROOT / ".github" / "workflows"
    wf_files = sorted(wf_dir.glob("*.yml"))
    assert len(wf_files) >= 9, f"Expected >= 9 workflows, got {[p.name for p in wf_files]}"
    assert mod.main([str(p) for p in wf_files]) == 0


def test_all_src_modules_carry_apache2_header() -> None:
    """Mirror `security.yml` `license-audit` Apache-2.0 header check (RT022-01)."""
    missing = []
    for p in sorted((REPO_ROOT / "src" / "zipsr_adamw").rglob("*.py")):
        head = p.read_text(encoding="utf-8")[:600]
        if "Apache License, Version 2.0" not in head:
            missing.append(str(p.relative_to(REPO_ROOT)))
    assert missing == [], f"Missing Apache-2.0 header: {missing}"


def test_fuzz_schema_handles_deeply_nested_json_without_recursion_error() -> None:
    """Verify RT022-05 recursion-bomb hardening on 560-level nested JSON."""
    mod = _load_mod(FUZZ_PATH, "fuzz_schema")
    payload = b'{"a":' + (b"[" * 560) + b"0" + (b"]" * 560) + b"}"
    mod.TestOneInput(payload)
    payload_dict = (b'{"a":' * 560) + b"0" + (b"}" * 560)
    mod.TestOneInput(payload_dict)
