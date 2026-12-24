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
        "presets.py",
    }
)

_ALLOWED_LAYER_DEPS: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "losses": frozenset({"core", "losses"}),
    "delta": frozenset({"core", "delta"}),
    "runtime": frozenset({"core", "losses", "delta", "runtime"}),
    "integrations": frozenset({"core", "losses", "delta", "runtime", "integrations"}),
    "cli": frozenset({"core", "losses", "delta", "runtime", "integrations", "cli"}),
    "testing": frozenset({"core", "losses", "delta", "runtime", "integrations", "cli", "testing"}),
}

# Wave 1 R3 burned every legacy upward edge down to zero.
_WAVE0_LEGACY_ALLOWLIST: frozenset[tuple[str, str]] = frozenset()

# Wave 3 R1 tightened ceilings: non-kernel core < 8,000, total core (incl. core/kernels + kernels) <= 13,000.
_CORE_NON_KERNELS_LOC_MAX = 8000
_CORE_TOTAL_LOC_MAX = 13000


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _classify_layer(rel: str) -> str:
    if rel.startswith(("core/", "kernels/")) or rel in _CORE_TOP_LEVEL_FILES:
        return "core"
    if rel.startswith("losses/"):
        return "losses"
    if rel.startswith("delta/"):
        return "delta"
    if rel.startswith(("distributed/", "runtime/")) or rel in _RUNTIME_TOP_LEVEL_FILES:
        return "runtime"
    if rel.startswith("integrations/"):
        return "integrations"
    if rel.startswith("cli/"):
        return "cli"
    if rel.startswith("testing/"):
        return "testing"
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
    core_non_kernels_loc = 0
    core_total_loc = 0

    for path in _iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel == "__init__.py":
            continue
        src_layer = _classify_layer(rel)
        text = path.read_text(encoding="utf-8")
        if src_layer == "core":
            n_lines = len(text.splitlines())
            core_total_loc += n_lines
            if not rel.startswith(("kernels/", "core/kernels/")):
                core_non_kernels_loc += n_lines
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
    assert core_non_kernels_loc < _CORE_NON_KERNELS_LOC_MAX, (
        f"core (excluding kernels/ and core/kernels/) exceeded LOC ceiling "
        f"({_CORE_NON_KERNELS_LOC_MAX}): {core_non_kernels_loc}"
    )
    assert core_total_loc <= _CORE_TOTAL_LOC_MAX, (
        f"core total (including kernels/ and core/kernels/) exceeded LOC ceiling "
        f"({_CORE_TOTAL_LOC_MAX}): {core_total_loc}"
    )


def test_ast_single_triton_adamw_core() -> None:
    """Assert exactly one `@triton.jit` function in `src/` implements 4-bit AdamW moment updates."""
    fourbit_helpers = frozenset(
        {
            "_dequant_nf4_reg",
            "_dequant_dyn4_reg",
            "_quant_nf4_rtn_reg_mul",
            "_quant_nf4_sr_l1_mul",
            "_quant_nf4_sr_reg_mul",
            "_quant_zipsr_dyn4_l1_nodiv",
            "_quant_zipsr_dyn4_reg_nodiv",
        }
    )
    moment_ema_markers = frozenset(
        {"m_new", "m_prev", "v_pos", "sqrt_v_bc2", "m_next", "v_row_new"}
    )
    allowed_4bit_core = {("core/kernels/step_device.py", "_zipsr_adamw_block_step_device")}
    allowed_moment_non4bit = {
        ("runtime/kernels/triton_emb_rowv.py", "_emb_row_v_fp32_m_int8_kernel")
    }

    found_4bit: set[tuple[str, str]] = set()
    found_moment: set[tuple[str, str]] = set()

    for path in _iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_jit = False
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == "_triton_jit":
                    is_jit = True
                elif isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    is_jit = True
            if not is_jit:
                continue
            names_in_fn = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {
                n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
            }
            arg_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
            all_syms = names_in_fn | arg_names
            if rel != "kernels/quant_device.py" and (all_syms & fourbit_helpers):
                found_4bit.add((rel, node.name))
            has_ema_vars = bool(all_syms & moment_ema_markers)
            if has_ema_vars and (
                {"one_m_b1", "one_m_b2"} <= all_syms or {"one_m_beta1", "one_m_beta2"} <= all_syms
            ):
                if (rel, node.name) not in allowed_4bit_core:
                    found_moment.add((rel, node.name))

    assert found_4bit == allowed_4bit_core, (
        f"Expected exactly one @triton.jit 4-bit AdamW core {sorted(allowed_4bit_core)}, "
        f"got {sorted(found_4bit)}"
    )
    assert found_moment == allowed_moment_non4bit, (
        f"Unexpected @triton.jit AdamW moment-update function(s): {sorted(found_moment)} "
        f"(allowed non-4-bit row-v/INT8-m kernel: {sorted(allowed_moment_non4bit)})"
    )


def _const_str_bindings(tree: ast.AST) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if (
                isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and node.value.value.startswith("_zipsr_")
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        out[tgt.id] = node.value.value
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and node.value.value.startswith("_zipsr_")
            ):
                out[node.target.id] = node.value.value
    return out


def test_ast_zero_zipsr_attr_writes_and_zero_method_type() -> None:
    violations: list[str] = []
    allowed_owned = {("integrations/trl.py", "_zipsr_cfg")}

    for path in _iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)
        zipsr_consts = _const_str_bindings(tree)

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_zipsr_")
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                if (rel, node.attr) in allowed_owned:
                    continue
                violations.append(f"{rel}:{node.lineno}: attr write/del .{node.attr}")
            elif isinstance(node, ast.Call):
                fn = node.func
                if (
                    isinstance(fn, ast.Name)
                    and fn.id in ("setattr", "delattr")
                    and len(node.args) >= 2
                ):
                    attr_arg = node.args[1]
                    attr_name: str | None = None
                    if (
                        isinstance(attr_arg, ast.Constant)
                        and isinstance(attr_arg.value, str)
                        and attr_arg.value.startswith("_zipsr_")
                    ):
                        attr_name = attr_arg.value
                    elif isinstance(attr_arg, ast.Name) and attr_arg.id in zipsr_consts:
                        attr_name = zipsr_consts[attr_arg.id]
                    if attr_name is not None and (rel, attr_name) not in allowed_owned:
                        violations.append(f"{rel}:{node.lineno}: {fn.id}(..., {attr_name!r})")
                if (isinstance(fn, ast.Attribute) and fn.attr == "MethodType") or (
                    isinstance(fn, ast.Name) and fn.id == "MethodType"
                ):
                    violations.append(f"{rel}:{node.lineno}: MethodType call forbidden")

    assert not violations, "Forbidden _zipsr_* attribute write(s) / MethodType:\n" + "\n".join(
        sorted(violations)
    )


def test_ast_no_raw_pin_or_cuda_streams() -> None:
    """Forbid raw `.pin_memory(`, `pin_memory=True` kwargs, and `.Stream(`/`.Event(` outside `runtime/host_dma.py`."""
    allowlist = frozenset({"runtime/host_dma.py"})
    violations: list[str] = []

    for path in _iter_python_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel in allowlist:
            continue
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if isinstance(fn, ast.Attribute):
                if fn.attr == "pin_memory":
                    violations.append(f"{rel}:{node.lineno}: raw .pin_memory() call")
                elif fn.attr in {"Stream", "Event"}:
                    is_threading_event = (
                        fn.attr == "Event"
                        and isinstance(fn.value, ast.Name)
                        and fn.value.id == "threading"
                    )
                    if not is_threading_event:
                        violations.append(
                            f"{rel}:{node.lineno}: raw .{fn.attr}() call outside runtime/host_dma.py"
                        )
            for kw in node.keywords:
                if (
                    kw.arg == "pin_memory"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    violations.append(f"{rel}:{node.lineno}: raw pin_memory=True kwarg")

    assert not violations, (
        "Raw pinning / stream / event outside runtime/host_dma.py:\n"
        + "\n".join(sorted(violations))
    )
