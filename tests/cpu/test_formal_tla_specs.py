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
"""Static contract checks for the TLA+ formal CI specs and workflow."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPECTED_TLA_SHA256 = "b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7"


def _load_pin_checker():
    script_path = _REPO_ROOT / "scripts" / "check_github_actions_pins.py"
    spec = importlib.util.spec_from_file_location("check_github_actions_pins", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_formal_tla_files_exist() -> None:
    expected = [
        _REPO_ROOT / "formal" / "AsyncDCP.tla",
        _REPO_ROOT / "formal" / "AsyncDCP_safe.cfg",
        _REPO_ROOT / "formal" / "AsyncDCP_bug_nofence.cfg",
        _REPO_ROOT / "formal" / "AsyncDeltaSync.tla",
        _REPO_ROOT / "formal" / "AsyncDeltaSync_safe.cfg",
        _REPO_ROOT / "formal" / "AsyncDeltaSync_bug_gap.cfg",
        _REPO_ROOT / "formal" / "check_tla.sh",
        _REPO_ROOT / "formal" / "README.md",
        _REPO_ROOT / ".github" / "workflows" / "ci-formal.yml",
    ]
    missing = [str(p.relative_to(_REPO_ROOT)) for p in expected if not p.is_file()]
    assert not missing, f"Missing formal CI files: {missing}"


def test_check_tla_script_pins_sha256_and_uses_paired_controls() -> None:
    txt = (_REPO_ROOT / "formal" / "check_tla.sh").read_text(encoding="utf-8")
    assert f'TLA_SHA256="{_EXPECTED_TLA_SHA256}"' in txt
    assert "sha256sum" in txt
    for cfg in (
        "AsyncDCP_safe.cfg",
        "AsyncDCP_bug_nofence.cfg",
        "AsyncDeltaSync_safe.cfg",
        "AsyncDeltaSync_bug_gap.cfg",
    ):
        assert cfg in txt


def test_ci_formal_workflow_permissions_and_sha_pins() -> None:
    wf_path = _REPO_ROOT / ".github" / "workflows" / "ci-formal.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert "\npermissions: {}\n" in wf_text
    assert "bash formal/check_tla.sh --download" in wf_text
    pin_mod = _load_pin_checker()
    errors = pin_mod.scan_workflow_text(wf_text, source=str(wf_path))
    assert errors == [], f"Unpinned actions in ci-formal.yml: {errors}"
