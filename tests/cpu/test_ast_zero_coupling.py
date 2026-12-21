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
"""AST and text guard asserting zero internal coupling or hard `numpy`/`triton` deps."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"

# Assembled via concatenation so this guard file itself stays free of raw internal tokens.
_FORBIDDEN_IMPORTS = (
    "cl2_" + "2b",
    "novel_" + "arch",
    "zipsr_" + "cleanroom",
    "unified_scale_dyn_" + "adamw",
    "run_" + "rocm",
    "usl" + "_",
    "numpy",
)

_FORBIDDEN_STRINGS = (
    "setup_" + "forge",
    "scratch" + "pad",
    "loop_" + "gates",
    "rul" + "ing",
    "DDPAware" + "NovelArch",
    "Opt" + "N2b",
    "sys.path." + "insert",
)


_FORBIDDEN_TOPLEVEL_OPTIONAL_DEPS = (
    "axolotl",
    "vllm",
    "sglang",
    "safetensors",
    "bitsandbytes",
    "trl",
    "verl",
    "torchao",
    "infinity",
    "megatrain",
    "wandb",
    "opentelemetry",
    "prometheus_client",
    "transformer_engine",
    "torchtitan",
    "diffusers",
    "lerobot",
    "draccus",
    "swift",
    "llamafactory",
    "zstandard",
    "peft",
    "liger_kernel",
)


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _iter_text_files(root: Path) -> list[Path]:
    exts = {".py", ".md", ".html", ".yaml", ".yml"}
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() in exts
    )


def test_core_ast_zero_forbidden_imports_or_sys_path() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in _FORBIDDEN_IMPORTS:
                        if alias.name == bad or alias.name.startswith(bad):
                            violations.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in _FORBIDDEN_IMPORTS:
                    if node.module == bad or node.module.startswith(bad):
                        violations.append(f"{path}:{node.lineno}: from {node.module}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "insert"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "path"
                ):
                    violations.append(f"{path}:{node.lineno}: forbidden path.insert call")
    assert not violations, f"Forbidden AST imports/calls: {violations}"


def test_core_ast_zero_eager_optional_framework_imports() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for stmt in tree.body:
            # Top-level imports and module-level try/except imports must stay lazy.
            nodes_to_check: list[ast.stmt] = [stmt]
            if isinstance(stmt, ast.Try):
                nodes_to_check.extend(stmt.body)
                nodes_to_check.extend(stmt.orelse)
            for node in nodes_to_check:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in _FORBIDDEN_TOPLEVEL_OPTIONAL_DEPS:
                            violations.append(
                                f"{path}:{node.lineno}: eager top-level import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in _FORBIDDEN_TOPLEVEL_OPTIONAL_DEPS:
                        violations.append(
                            f"{path}:{node.lineno}: eager top-level from {node.module}"
                        )
    assert not violations, f"Forbidden eager optional framework imports: {violations}"


def test_repo_zero_internal_tokens() -> None:
    violations: list[str] = []
    scan_roots = [
        SRC_ROOT,
        REPO_ROOT / "examples",
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "tests",
        REPO_ROOT / "docs",
    ]
    for root in scan_roots:
        if not root.exists():
            continue
        for path in _iter_text_files(root):
            text = path.read_text(encoding="utf-8")
            for tok in _FORBIDDEN_STRINGS:
                if tok in text:
                    violations.append(f"{path}: contains {tok!r}")
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        rtext = readme.read_text(encoding="utf-8")
        for tok in _FORBIDDEN_STRINGS:
            if tok in rtext:
                violations.append(f"{readme}: contains {tok!r}")
    assert not violations, f"Forbidden internal tokens: {violations}"
