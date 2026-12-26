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
import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPECTED_TLA_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"

_CFG_SPECS = {
    "AsyncDCP_safe.cfg": "SPECIFICATION SpecSafe",
    "AsyncDCP_bug_nofence.cfg": "SPECIFICATION SpecNoFence",
    "AsyncDCP_bug_overwrite.cfg": "SPECIFICATION SpecOverwriteBug",
    "AsyncDCP_bug_reuse_before_cqe.cfg": "SPECIFICATION SpecReuseBeforeCQEBug",
    "AsyncDCP_bug_rename_before_fsync.cfg": "SPECIFICATION SpecRenameBeforeFsyncBug",
    "AsyncDeltaSync_safe.cfg": "SPECIFICATION SpecSafe",
    "AsyncDeltaSync_bug_gap.cfg": "SPECIFICATION SpecBugGap",
    "AsyncDeltaSync_bug_layout.cfg": "SPECIFICATION SpecBugLayout",
    "AsyncDeltaSync_bug_xor_double.cfg": "SPECIFICATION SpecBugXorDouble",
    "AsyncDeltaSync_eplb_safe.cfg": "SPECIFICATION SpecEplbSafe",
    "AsyncDeltaSync_bug_eplb_nofence.cfg": "SPECIFICATION SpecBugEplbNoFence",
    "AsyncDeltaSync_bug_eplb_stale_epoch.cfg": "SPECIFICATION SpecBugEplbStaleEpoch",
}


def _load_pin_checker():
    script_path = _REPO_ROOT / "scripts" / "check_github_actions_pins.py"
    spec = importlib.util.spec_from_file_location("check_github_actions_pins", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_formal_tla_files_exist_and_bind_expected_specs() -> None:
    expected = [
        _REPO_ROOT / "formal" / "AsyncDCP.tla",
        _REPO_ROOT / "formal" / "AsyncDeltaSync.tla",
        _REPO_ROOT / "formal" / "check_tla.sh",
        _REPO_ROOT / "formal" / "README.md",
        _REPO_ROOT / ".github" / "workflows" / "ci-formal.yml",
        *[_REPO_ROOT / "formal" / name for name in _CFG_SPECS],
    ]
    missing = [str(p.relative_to(_REPO_ROOT)) for p in expected if not p.is_file()]
    assert not missing, f"Missing formal CI files: {missing}"
    for cfg_name, spec_line in _CFG_SPECS.items():
        cfg_text = (_REPO_ROOT / "formal" / cfg_name).read_text(encoding="utf-8")
        assert spec_line in cfg_text, f"{cfg_name} missing {spec_line!r}"


def test_check_tla_script_hardening_and_syntax() -> None:
    script = _REPO_ROOT / "formal" / "check_tla.sh"
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"
    txt = script.read_text(encoding="utf-8")
    assert f'TLA_SHA256="{_EXPECTED_TLA_SHA256}"' in txt
    assert "chmod 0700" in txt
    assert "--proto '=https'" in txt
    assert '"$rc" -eq 12' in txt
    for cfg in _CFG_SPECS:
        assert cfg in txt


def test_ci_formal_workflow_permissions_and_sha_pins() -> None:
    wf_path = _REPO_ROOT / ".github" / "workflows" / "ci-formal.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert "\npermissions: {}\n" in wf_text
    assert "contents: read" in wf_text
    assert "persist-credentials: false" in wf_text
    assert "timeout-minutes:" in wf_text
    assert "bash formal/check_tla.sh --download" in wf_text
    pin_mod = _load_pin_checker()
    errors = pin_mod.scan_workflow_text(wf_text, source=str(wf_path))
    assert errors == [], f"Unpinned actions in ci-formal.yml: {errors}"
