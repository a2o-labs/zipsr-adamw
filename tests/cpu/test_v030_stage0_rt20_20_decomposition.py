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
"""CPU regression suite for `v0.3.0.dev0` Stage 0 (`RT20-20` modular decomposition)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"


def test_line_budgets_and_zero_duplicate_dtensor_defs() -> None:
    optim_lines = sum(1 for _ in (SRC_ROOT / "optim.py").open(encoding="utf-8"))
    triton_lines = sum(1 for _ in (SRC_ROOT / "kernels" / "triton_v3.py").open(encoding="utf-8"))
    # Adjusted for v0.2.2 mechanical `ruff format` (line-length=100): 841->1017 and 732->1163 with 0 logic growth.
    assert optim_lines < 1050, f"optim.py must be < 1050 lines, got {optim_lines}"
    assert triton_lines < 1200, f"kernels/triton_v3.py must be < 1200 lines, got {triton_lines}"

    dup_hits: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"def (_unwrap_local|_is_dtensor|_unwrap_plain_tensor)\b", line):
                dup_hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not dup_hits, f"Duplicate DTensor helper defs found: {dup_hits}"


def test_backward_compat_reexports_and_shared_identities() -> None:
    import zipsr_adamw
    import zipsr_adamw._dtensor as dtensor_mod
    import zipsr_adamw.core as core_mod
    import zipsr_adamw.core.builder as builder_mod
    import zipsr_adamw.core.schema as schema_mod
    import zipsr_adamw.core.step_cpu as step_cpu_mod
    import zipsr_adamw.integrations.rlvr_sync as rlvr_mod
    import zipsr_adamw.kernels as kernels_mod
    import zipsr_adamw.kernels.backend as backend_mod
    import zipsr_adamw.kernels.philox_sr as philox_mod
    import zipsr_adamw.kernels.quant_device as quant_dev_mod
    import zipsr_adamw.kernels.triton_moe3d as moe3d_mod
    import zipsr_adamw.kernels.triton_muon_int8 as muon_k_mod
    import zipsr_adamw.kernels.triton_v3 as tv3_mod
    import zipsr_adamw.optim as optim_mod

    assert zipsr_adamw.__version__ == "0.2.5"

    for name in (
        "is_dtensor",
        "unwrap_local",
        "wrap_like_dtensor",
        "as_cpu_mirror_dtensor",
        "global_shape",
    ):
        assert callable(getattr(dtensor_mod, name))

    t_sent = torch.empty(0, dtype=torch.bfloat16)
    t_sent._zipsr_logical_shape = (8, 16)  # type: ignore[attr-defined]
    assert dtensor_mod.global_shape(t_sent) == (8, 16)
    assert dtensor_mod.as_cpu_mirror_dtensor(torch.ones(2, 2)).device.type == "cpu"

    for name in (
        "ZipSRAdamW",
        "ZIPSRSynthAdamW",
        "ZipSRBundle",
        "build_zipsr_adamw",
        "migrate_v1_state_dict",
        "ZIPSR_STATE_SCHEMA_VERSION",
        "SUPPORTED_MODES",
        "_apply_cautious_block128",
        "_unwrap_local",
    ):
        assert hasattr(optim_mod, name), f"missing optim.{name}"

    assert optim_mod._unwrap_local is dtensor_mod.unwrap_local
    assert optim_mod.ZipSRBundle is builder_mod.ZipSRBundle
    assert optim_mod.build_zipsr_adamw is builder_mod.build_zipsr_adamw
    assert optim_mod.migrate_v1_state_dict is schema_mod.migrate_v1_state_dict
    assert optim_mod._apply_cautious_block128 is step_cpu_mod.apply_cautious_block128
    assert hasattr(core_mod, "serialize_state_dict")
    assert hasattr(core_mod, "deserialize_load_state_dict")

    for name in (
        "BackendProfile",
        "DEFAULT_BLOCKS_PER_PROGRAM",
        "TRITON_ZIPSR_AVAILABLE",
        "build_zipsr_v3_l1_tables",
        "resolve_backend_profile",
        "triton_launch_kwargs",
        "validate_triton_kernel_dtypes",
        "launch_zipsr_single_step",
        "launch_zipsr_multitensor_step",
    ):
        assert hasattr(kernels_mod, name), f"missing kernels.{name}"
        assert hasattr(tv3_mod, name), f"missing triton_v3.{name}"

    assert tv3_mod._BACKEND_PROFILE_CACHE is backend_mod._BACKEND_PROFILE_CACHE
    assert tv3_mod._WARNED_MAXNREG_DEVICES is backend_mod._WARNED_MAXNREG_DEVICES
    assert tv3_mod._philox4x32_scalar_hi is philox_mod._philox4x32_scalar_hi
    assert moe3d_mod._philox4x32_scalar_hi is philox_mod._philox4x32_scalar_hi
    assert muon_k_mod._philox4x32_scalar_hi is philox_mod._philox4x32_scalar_hi
    assert rlvr_mod._philox4x32_scalar_hi is philox_mod._philox4x32_scalar_hi
    assert tv3_mod._quant_zipsr_dyn4_l1_nodiv is quant_dev_mod._quant_zipsr_dyn4_l1_nodiv

    for name in (
        "_build_meta",
        "_validate_meta",
        "_validate_state_tensor_dtypes",
        "_writeback_bf16_policy",
        "_step_fp32_state_param",
        "_step_quant_cpu_or_eager",
        "_flush_fp32_foreach_bucket",
        "_build_or_get_mt_bucket",
        "_should_use_fp32_state",
    ):
        assert callable(getattr(optim_mod.ZipSRAdamW, name)), f"missing ZipSRAdamW.{name}"


def test_isolated_lazy_imports_and_14dep_poison_probe() -> None:
    probe = r"""
import sys, importlib.abc

BLOCKED = {
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes",
    "trl", "verl", "torchao", "infinity", "megatrain",
    "wandb", "opentelemetry", "prometheus_client", "transformer_engine",
    "torchtitan",
}

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED:
            raise ImportError(f"blocked optional dep: {fullname}")
        return None

sys.meta_path[:0] = [Blocker()]
sys.path[:0] = [sys.argv[1]]

import zipsr_adamw
assert zipsr_adamw.__version__ == "0.2.5", zipsr_adamw.__version__
bare_mods = sorted(m for m in sys.modules if m == "zipsr_adamw" or m.startswith("zipsr_adamw."))
assert len(bare_mods) == 1, f"Expected bare import=1, got {bare_mods}"
assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}, len(zipsr_adamw.__all__)

import zipsr_adamw.kernels
triton_submods = sorted(m for m in sys.modules if m.startswith("zipsr_adamw.kernels.triton_"))
assert triton_submods == [], f"kernels/__init__.py eagerly loaded: {triton_submods}"
loaded_blocked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
assert loaded_blocked == [], f"Blocked deps loaded: {loaded_blocked}"
print("LAZY_PROBE_OK", len(bare_mods), len(zipsr_adamw.__all__), triton_submods)
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAZY_PROBE_OK 1" in proc.stdout


def test_calculator_html_sync_and_drift_detection(tmp_path: Path) -> None:
    calc_script = REPO_ROOT / "src" / "zipsr_adamw" / "cli" / "calc.py"
    build_script = REPO_ROOT / "scripts" / "build_calculator_html.py"

    ok_calc = subprocess.run(
        [sys.executable, "-B", str(calc_script), "--check-html-sync"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_calc.returncode == 0, ok_calc.stderr

    ok_build = subprocess.run(
        [sys.executable, "-B", str(build_script), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_build.returncode == 0, ok_build.stderr

    drifted = tmp_path / "drifted.html"
    orig = (REPO_ROOT / "docs" / "calculator" / "index.html").read_text(encoding="utf-8")
    drifted.write_text(orig.replace("91.9", "99.9", 1), encoding="utf-8")
    bad_calc = subprocess.run(
        [sys.executable, "-B", str(calc_script), "--check-html-sync", "--html-path", str(drifted)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_calc.returncode != 0
    assert "build_calculator_html.py" in bad_calc.stderr


def test_fp32_state_decision_cache_temp_view_guard_and_invariants() -> None:
    from zipsr_adamw.integrations.muon import MuonWithZipSRAux
    from zipsr_adamw.optim import ZipSRAdamW

    p_reg = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p_reg], lr=1e-3, use_triton=False, warn_untagged_params=False)
    grp = opt.param_groups[0]

    assert opt._should_use_fp32_state(p_reg, grp) is False
    assert id(p_reg) in opt._fp32_state_decision_cache

    p_temp = torch.randn(64, 64, dtype=torch.bfloat16)
    assert opt._should_use_fp32_state(p_temp, grp) is False
    assert id(p_temp) not in opt._fp32_state_decision_cache

    lp_src = (SRC_ROOT / "distributed" / "layer_pager.py").read_text(encoding="utf-8")
    mt_src = (SRC_ROOT / "integrations" / "megatrain.py").read_text(encoding="utf-8")
    assert "_fp32_state_decision_cache.pop(id(d_w), None)" in lp_src
    assert "_fp32_state_decision_cache.pop(id(d_w), None)" in mt_src

    # NEG-MM-01: zero 4-bit Muon momentum.
    m_lin = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    try:
        MuonWithZipSRAux(
            m_lin,
            muon_lr=1e-3,
            aux_lr=1e-3,
            muon_momentum_mode="4bit",  # type: ignore[arg-type]
            use_triton=False,
        )
        raise AssertionError("NEG-MM-01 violated: 4bit Muon momentum accepted")
    except ValueError:
        pass

    # GINV-01: zero banned orthogonalized-momentum variants in src/.
    banned = ["polar" + "_express", "cautious" + "_muon", "muon" + "_4bit"]
    hits = []
    for path in SRC_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        txt = path.read_text(encoding="utf-8").lower()
        for tok in banned:
            if tok in txt:
                hits.append(f"{path.name}:{tok}")
    assert not hits, f"GINV-01/NEG-MM-01 token hits: {hits}"
