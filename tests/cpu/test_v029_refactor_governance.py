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
"""Governance tests for `v0.2.9` Refactor v2: PEP 562 FutureWarnings, emb_rowv registration, LOC."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"

_CORE_TOP_LEVEL_FILES = frozenset(
    {"_device.py", "_dtensor.py", "grouping.py", "optim.py", "quant.py", "seed.py"}
)


def _measure_core_loc() -> tuple[int, int]:
    core_non_kernels = 0
    core_total = 0
    for path in sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel == "__init__.py":
            continue
        if rel.startswith(("core/", "kernels/")) or rel in _CORE_TOP_LEVEL_FILES:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            core_total += n_lines
            if not rel.startswith(("kernels/", "core/kernels/")):
                core_non_kernels += n_lines
    return core_non_kernels, core_total


@pytest.mark.parametrize(
    ("mod_name", "attr_name", "target_hint"),
    [
        ("zipsr_adamw", "ADAMW4BIT_BLOCK_SIZE", "zipsr_adamw.quant"),
        (
            "zipsr_adamw.kernels.triton_emb_rowv",
            "init_emb_rowv_state",
            "zipsr_adamw.runtime.kernels.triton_emb_rowv",
        ),
        (
            "zipsr_adamw.kernels.triton_muon_int8",
            "MUON_INT8_BLOCK_SIZE",
            "zipsr_adamw.integrations.muon.triton_muon_int8",
        ),
        (
            "zipsr_adamw.kernels.triton_fp8_epilogue",
            "launch_zipsr_fp8_epilogue_step",
            "zipsr_adamw.runtime.kernels.triton_fp8_epilogue",
        ),
        (
            "zipsr_adamw.kernels.triton_target_ema_epilogue",
            "launch_zipsr_target_ema_step",
            "zipsr_adamw.runtime.kernels.triton_target_ema_epilogue",
        ),
        (
            "zipsr_adamw.kernels",
            "MUON_INT8_BLOCK_SIZE",
            "zipsr_adamw.integrations.muon.triton_muon_int8",
        ),
        (
            "zipsr_adamw.distributed.state_subclass",
            "ZipSRState4Bit",
            "zipsr_adamw.core.state_subclass",
        ),
        ("zipsr_adamw.presets", "PRESET_CONFIGS", "zipsr_adamw.runtime.presets"),
        (
            "zipsr_adamw.integrations.rlvr_sync",
            "ZipSRWeightSync",
            "zipsr_adamw.runtime.rlvr_sync",
        ),
        (
            "zipsr_adamw.integrations.target_ema",
            "SUPPORTED_TARGET_EMA_MODES",
            "zipsr_adamw.runtime.target_ema",
        ),
        (
            "zipsr_adamw.integrations.tensor_bucket",
            "FlattenedTensorMetadata",
            "zipsr_adamw.runtime.tensor_bucket",
        ),
        (
            "zipsr_adamw.integrations.fp8_cache",
            "FP8EpilogueTarget",
            "zipsr_adamw.runtime.fp8_cache",
        ),
    ],
)
def test_deprecated_shims_warn_future_and_hide_from_all_and_dir(
    mod_name: str, attr_name: str, target_hint: str
) -> None:
    probe = r"""
import importlib, sys, warnings
sys.path[:0] = [sys.argv[1]]
mod_name, attr_name, target_hint = sys.argv[2], sys.argv[3], sys.argv[4]
mod = importlib.import_module(mod_name)
assert attr_name not in getattr(mod, "__all__", []), f"{attr_name} leaked into __all__"
assert attr_name not in dir(mod), f"{attr_name} leaked into dir() before access"
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    val = getattr(mod, attr_name)
assert val is not None
fw = [w for w in caught if issubclass(w.category, FutureWarning)]
assert fw, f"Expected FutureWarning for {mod_name}.{attr_name}, got {[w.category for w in caught]}"
msg = str(fw[0].message)
assert "v0.3.0" in msg and target_hint in msg, f"Unexpected warning msg: {msg!r}"
assert attr_name not in dir(mod), f"{attr_name} leaked into dir() after access"
print("SHIM_OK")
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            probe,
            str(REPO_ROOT / "src"),
            mod_name,
            attr_name,
            target_hint,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Shim probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SHIM_OK" in proc.stdout


def test_public_ema_and_emb_rowv_config_do_not_warn() -> None:
    probe = r"""
import sys, warnings
sys.path[:0] = [sys.argv[1]]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    from zipsr_adamw.ema import HostPolyakEMA
    from zipsr_adamw.integrations import (
        FP8EpilogueTarget,
        SUPPORTED_FP8_EPILOGUE_MODES,
        SUPPORTED_TARGET_EMA_MODES,
        ZipSRWeightSync,
        quantize_mxfp8_ue8m0_dual_ref,
        quantize_mxfp8_ue8m0_rowwise_ref,
    )
    from zipsr_adamw.kernels.triton_emb_rowv import normalize_emb_state_mode
    assert HostPolyakEMA is not None
    assert FP8EpilogueTarget is not None and ZipSRWeightSync is not None
    assert SUPPORTED_FP8_EPILOGUE_MODES and SUPPORTED_TARGET_EMA_MODES
    assert callable(quantize_mxfp8_ue8m0_dual_ref) and callable(quantize_mxfp8_ue8m0_rowwise_ref)
    assert normalize_emb_state_mode("row_v_int8_m") == ("row_v_int8_m", False)
fw = [w for w in caught if issubclass(w.category, FutureWarning)]
assert not fw, f"Unexpected FutureWarning: {[str(w.message) for w in fw]}"
print("SILENT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Silent probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SILENT_OK" in proc.stdout


def test_emb_rowv_registration_contract_isolated() -> None:
    direct_probe = r"""
import sys, torch, torch.nn as nn
sys.path[:0] = [sys.argv[1]]
from zipsr_adamw.optim import ZipSRAdamW
emb = nn.Embedding(16, 128)
opt = ZipSRAdamW(
    [{"params": [emb.weight], "zipsr_emb": True, "emb_row_v_int8_m": True}],
    lr=1e-3,
    emb_state_mode="row_v_int8_m",
    use_triton=False,
    warn_untagged_params=False,
)
emb.weight.grad = torch.ones_like(emb.weight)
try:
    opt.step()
    raise AssertionError("Expected RuntimeError when runtime.kernels.triton_emb_rowv not imported")
except RuntimeError as exc:
    msg = str(exc)
    assert "zipsr_adamw.runtime.kernels.triton_emb_rowv" in msg
    assert "from zipsr_adamw import ZipSRAdamW" in msg
print("UNREG_ERR_OK")
"""
    p1 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", direct_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"Unregistered probe failed:\nstdout={p1.stdout}\nstderr={p1.stderr}"
    assert "UNREG_ERR_OK" in p1.stdout

    top_probe = r"""
import sys, torch, torch.nn as nn
sys.path[:0] = [sys.argv[1]]
from zipsr_adamw import ZipSRAdamW
emb = nn.Embedding(16, 128)
opt = ZipSRAdamW(
    [{"params": [emb.weight], "zipsr_emb": True, "emb_row_v_int8_m": True}],
    lr=1e-3,
    emb_state_mode="row_v_int8_m",
    use_triton=False,
    warn_untagged_params=False,
)
emb.weight.grad = torch.ones_like(emb.weight)
opt.step()
assert "v_row" in opt.state[emb.weight]
print("AUTO_REG_OK")
"""
    p2 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", top_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"Auto-reg probe failed:\nstdout={p2.stdout}\nstderr={p2.stderr}"
    assert "AUTO_REG_OK" in p2.stdout


def test_core_loc_strictly_reduced_and_zero_core_to_runtime_imports() -> None:
    core_non_kernels, core_total = _measure_core_loc()
    assert core_non_kernels < 8000, f"core_non_kernels_loc={core_non_kernels} >= 8000"
    assert core_total < 12000, f"core_total_loc={core_total} >= 12000"
    assert not (SRC_ROOT / "kernels" / "_epilogue_launch.py").exists(), (
        "Removed _epilogue_launch.py must not exist"
    )

    for path in sorted((SRC_ROOT / "core").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and "runtime" in node.module.split(".")
            ):
                # core/runtime_meta.py is inside core/, not runtime/.
                raise AssertionError(
                    f"core -> runtime import in {path}:{node.lineno}: {node.module}"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("zipsr_adamw.runtime"):
                        raise AssertionError(
                            f"core -> runtime import in {path}:{node.lineno}: {alias.name}"
                        )


def test_ema_aggregators_decoupled_and_engine_loc_budget() -> None:
    agg_path = SRC_ROOT / "runtime" / "ema" / "aggregators.py"
    eng_path = SRC_ROOT / "runtime" / "ema" / "engine.py"
    agg_src = agg_path.read_text(encoding="utf-8")
    assert "HostPolyakEMA" not in agg_src, "aggregators.py must have 0 HostPolyakEMA references"
    agg_tree = ast.parse(agg_src, filename=str(agg_path))
    for node in ast.walk(agg_tree):
        if isinstance(node, ast.Name) and node.id == "HostPolyakEMA":
            raise AssertionError("HostPolyakEMA Name AST node found in aggregators.py")
        if isinstance(node, ast.Attribute) and node.attr == "HostPolyakEMA":
            raise AssertionError("HostPolyakEMA Attribute AST node found in aggregators.py")
    eng_lines = len(eng_path.read_text(encoding="utf-8").splitlines())
    assert eng_lines <= 650, f"runtime/ema/engine.py must be <= 650 LOC, got {eng_lines}"


def test_epilogue_launcher_registration_contract_isolated() -> None:
    unreg_probe = r"""
import sys
sys.path[:0] = [sys.argv[1]]
from zipsr_adamw.core.plugin import get_fp8_epilogue_launcher, get_target_ema_launcher
for fn, hint in (
    (get_fp8_epilogue_launcher, "zipsr_adamw.runtime.kernels.triton_fp8_epilogue"),
    (get_target_ema_launcher, "zipsr_adamw.runtime.kernels.triton_target_ema_epilogue"),
):
    try:
        fn()
        raise AssertionError(f"Expected RuntimeError for unregistered {fn.__name__}")
    except RuntimeError as exc:
        assert hint in str(exc), str(exc)
print("EPILOGUE_UNREG_OK")
"""
    p1 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", unreg_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"stdout={p1.stdout}\nstderr={p1.stderr}"
    assert "EPILOGUE_UNREG_OK" in p1.stdout

    reg_probe = r"""
import sys
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw.runtime.fp8_cache
import zipsr_adamw.runtime.target_ema
from zipsr_adamw.core.plugin import get_fp8_epilogue_launcher, get_target_ema_launcher
assert callable(get_fp8_epilogue_launcher())
assert callable(get_target_ema_launcher())
print("EPILOGUE_REG_OK")
"""
    p2 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", reg_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"stdout={p2.stdout}\nstderr={p2.stderr}"
    assert "EPILOGUE_REG_OK" in p2.stdout
