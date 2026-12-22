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
"""AST guard enforcing unidirectional 6-layer DAG boundaries and `core` LOC ceiling."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"

_CORE_TOP_LEVEL_FILES = frozenset(
    {
        "_device.py",
        "_dtensor.py",
        "grouping.py",
        "optim.py",
        "presets.py",
        "quant.py",
        "seed.py",
    }
)

_RUNTIME_TOP_LEVEL_FILES = frozenset(
    {
        "anchor.py",
        "controller.py",
        "ema.py",
        "fast_full_ft.py",
        "monitor.py",
    }
)

_ALLOWED_LAYER_DEPS: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "losses": frozenset({"core", "losses"}),
    "delta": frozenset({"core", "delta"}),
    "runtime": frozenset({"core", "losses", "delta", "runtime"}),
    "integrations": frozenset({"core", "losses", "delta", "runtime", "integrations"}),
    "cli": frozenset({"core", "losses", "delta", "runtime", "integrations", "cli"}),
}

# Wave 0 temporary ratchet keyed by (source_relpath, target_relpath) so line shifts
# from type fixes never churn the allowlist. Wave 1 clears every entry below.
_WAVE0_LEGACY_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("core/builder.py", "controller.py"),
        ("core/builder.py", "distributed/ddp_controller.py"),
        ("core/schema.py", "distributed/state_subclass.py"),
        ("core/step_dispatch.py", "distributed/state_subclass.py"),
        ("core/step_dispatch.py", "monitor.py"),
        ("delta/apply.py", "distributed/state_subclass.py"),
        ("optim.py", "controller.py"),
        ("optim.py", "monitor.py"),
        ("presets.py", "anchor.py"),
        ("presets.py", "ema.py"),
        ("presets.py", "integrations/target_ema.py"),
    }
)

# Wave 0 ratchet ceiling; tighten to < 8000 in Wave 3 after R1/R3/R5 complete.
_WAVE0_CORE_LOC_MAX = 15000


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _classify_layer(rel: str) -> str:
    if rel.startswith(("core/", "kernels/")) or rel in _CORE_TOP_LEVEL_FILES:
        return "core"
    if rel.startswith("losses/"):
        return "losses"
    if rel.startswith("delta/"):
        return "delta"
    if rel.startswith("distributed/") or rel in _RUNTIME_TOP_LEVEL_FILES:
        return "runtime"
    if rel.startswith("integrations/"):
        return "integrations"
    if rel.startswith("cli/"):
        return "cli"
    raise AssertionError(f"Unclassified source file in layer DAG: {rel}")


def _module_to_relpath(module_name: str) -> str | None:
    if not module_name.startswith("zipsr_adamw."):
        return None
    parts = module_name.split(".")[1:]
    cand = SRC_ROOT.joinpath(*parts)
    py_file = cand.with_suffix(".py")
    if py_file.is_file():
        return py_file.relative_to(SRC_ROOT).as_posix()
    pkg_init = cand / "__init__.py"
    if pkg_init.is_file():
        return pkg_init.relative_to(SRC_ROOT).as_posix()
    return None


def _resolve_relative_module(cur_rel: str, level: int, module: str | None) -> str | None:
    pkg_parts = list(Path(cur_rel).parts[:-1])
    if level > 1:
        trim = level - 1
        if trim > len(pkg_parts):
            return None
        pkg_parts = pkg_parts[: len(pkg_parts) - trim]
    segments = ["zipsr_adamw", *pkg_parts]
    if module:
        segments.append(module)
    return _module_to_relpath(".".join(segments))


def _resolve_internal_import_targets(cur_rel: str, node: ast.AST) -> set[str]:
    targets: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            hit = _module_to_relpath(alias.name)
            if hit is not None:
                targets.add(hit)
    elif isinstance(node, ast.ImportFrom):
        if node.level >= 1:
            if node.module:
                base_hit = _resolve_relative_module(cur_rel, node.level, node.module)
                if base_hit is not None:
                    targets.add(base_hit)
                for alias in node.names:
                    sub_hit = _resolve_relative_module(
                        cur_rel, node.level, f"{node.module}.{alias.name}"
                    )
                    if sub_hit is not None:
                        targets.add(sub_hit)
            else:
                for alias in node.names:
                    sub_hit = _resolve_relative_module(cur_rel, node.level, alias.name)
                    if sub_hit is not None:
                        targets.add(sub_hit)
        elif node.module and node.module.startswith("zipsr_adamw."):
            base_hit = _module_to_relpath(node.module)
            if base_hit is not None:
                targets.add(base_hit)
            for alias in node.names:
                sub_hit = _module_to_relpath(f"{node.module}.{alias.name}")
                if sub_hit is not None:
                    targets.add(sub_hit)
    targets.discard("__init__.py")
    return targets


def test_ast_unidirectional_layer_boundaries_and_core_loc() -> None:
    actual_upward: set[tuple[str, str]] = set()
    edge_details: list[str] = []
    core_loc = 0

    for path in _iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel == "__init__.py":
            continue
        src_layer = _classify_layer(rel)
        text = path.read_text(encoding="utf-8")
        if src_layer == "core":
            core_loc += len(text.splitlines())
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            for tgt in _resolve_internal_import_targets(rel, node):
                tgt_layer = _classify_layer(tgt)
                if tgt_layer not in _ALLOWED_LAYER_DEPS[src_layer]:
                    edge = (rel, tgt)
                    actual_upward.add(edge)
                    lineno = getattr(node, "lineno", 0)
                    edge_details.append(f"{rel}:{lineno} [{src_layer}] -> {tgt} [{tgt_layer}]")

    unexpected = sorted(actual_upward - _WAVE0_LEGACY_ALLOWLIST)
    stale = sorted(_WAVE0_LEGACY_ALLOWLIST - actual_upward)
    assert not unexpected, (
        f"New upward layer-boundary violation(s): {unexpected}\n"
        f"All observed upward edges:\n" + "\n".join(sorted(edge_details))
    )
    assert not stale, f"Stale entries in _WAVE0_LEGACY_ALLOWLIST (remove resolved edges): {stale}"
    assert core_loc <= _WAVE0_CORE_LOC_MAX, (
        f"core layer exceeded Wave 0 LOC ratchet ({_WAVE0_CORE_LOC_MAX}): {core_loc}"
    )
