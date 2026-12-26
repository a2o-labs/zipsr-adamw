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
"""High-level `export_delta`, `apply_delta`, and `merge_delta` checkpoint APIs."""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .formats import (
    SUPPORTED_DELTA_FORMATS,
    VLLM_MAX_LORA_RANKS,
    build_peft_adapter_config,
    decode_bitdelta,
    decode_lora_sparse,
    encode_bitdelta,
    encode_lora_sparse,
    format_lora_keys,
    pack_ulp_diff_bytes,
    strip_weight_suffix,
    unpack_ulp_diff_bytes,
    validate_vllm_rank,
)
from .svd import classify_energy_severity, randomized_svd_lowrank

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


_PT_TENSORS_KEY = "__zipsr_tensors__"
_PT_METADATA_KEY = "__zipsr_metadata__"
_DEFAULT_EXCLUDED_PEFT_LEAVES: frozenset[str] = frozenset({"embed_tokens", "lm_head"})


def _reject_symlink(path: Path, role: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {role} path: {path}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_torch_save(obj: Any, path: Path) -> None:
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _load_pt_safe(path: Path, *, allow_unsafe_pickle: bool = False) -> Any:
    """Load local `.pt` checkpoint fail-closed under `weights_only=True` (`P0-1`)."""
    _reject_symlink(path, "input")
    if allow_unsafe_pickle:
        warnings.warn(
            f"Loading {path} with weights_only=False because allow_unsafe_pickle=True was "
            "explicitly requested. Only load checkpoints from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        return torch.load(str(path), map_location="cpu", weights_only=False)  # nosec B614 -- explicit allow_unsafe_pickle opt-in
    safe_ctx = getattr(torch.serialization, "safe_globals", None)
    try:
        from ..core.state_subclass import ZipSRState4Bit

        get_sg = getattr(torch.serialization, "get_safe_globals", None)
        already_safe = callable(get_sg) and ZipSRState4Bit in get_sg()
        if not already_safe and callable(safe_ctx):
            with safe_ctx([ZipSRState4Bit]):
                return torch.load(str(path), map_location="cpu", weights_only=True)
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Refused unsafe pickle load for {path} under weights_only=True: {exc}. "
            "Pass allow_unsafe_pickle=True / --allow-unsafe-pickle only for trusted checkpoints."
        ) from exc


def _load_safetensors_file(path: Path) -> dict[str, torch.Tensor]:
    _reject_symlink(path, "input")
    try:
        from safetensors.torch import load_file as st_load_file
    except ImportError as exc:
        raise ImportError("Loading .safetensors requires optional package 'safetensors'.") from exc
    return dict(st_load_file(str(path), device="cpu"))


def _save_safetensors_file(
    tensors: Mapping[str, torch.Tensor],
    path: Path,
    metadata: Mapping[str, str] | None = None,
) -> None:
    _reject_symlink(path, "output")
    try:
        from safetensors.torch import save_file as st_save_file
    except ImportError as exc:
        raise ImportError("Saving .safetensors requires optional package 'safetensors'.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    os.close(fd)
    try:
        st_save_file(clean, tmp_name, metadata=dict(metadata or {"format": "pt"}))
        with open(tmp_name, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _resolve_shard_path(root: Path, shard_name: str) -> Path:
    if not shard_name or "\x00" in shard_name:
        raise ValueError(f"Invalid shard name in weight_map: {shard_name!r}")
    rel = Path(shard_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe shard path in weight_map: {shard_name!r}")
    if rel.suffix != ".safetensors":
        raise ValueError(f"Non-.safetensors shard rejected in weight_map: {shard_name!r}")
    candidate = root / rel
    _reject_symlink(candidate, "shard")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Shard path escapes checkpoint directory: {shard_name!r}")
    return resolved


def load_state_dict_source(
    source: Mapping[str, torch.Tensor] | str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> dict[str, torch.Tensor]:
    """Load a tensor dict from a mapping, `.safetensors`/`.pt` file, or sharded directory."""
    if isinstance(source, Mapping):
        return {str(k): v for k, v in source.items() if isinstance(v, torch.Tensor)}
    p = Path(source)
    _reject_symlink(p, "input")
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    if p.is_dir():
        root = p.resolve(strict=True)
        idx_path = root / "model.safetensors.index.json"
        if idx_path.is_file():
            _reject_symlink(idx_path, "index")
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map", {})
            if not isinstance(weight_map, Mapping):
                raise ValueError(f"Invalid weight_map in {idx_path}")
            out: dict[str, torch.Tensor] = {}
            for shard_name in sorted(set(str(v) for v in weight_map.values())):
                shard_p = _resolve_shard_path(root, shard_name)
                out.update(_load_safetensors_file(shard_p))
            return out
        st_path = root / "model.safetensors"
        if st_path.is_file():
            return _load_safetensors_file(st_path)
        pt_path = root / "model.pt"
        if pt_path.is_file():
            obj = _load_pt_safe(pt_path, allow_unsafe_pickle=allow_unsafe_pickle)
            if isinstance(obj, Mapping):
                return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}
        raise FileNotFoundError(f"No model.safetensors / index.json / model.pt found in {p}")
    if p.suffix == ".safetensors":
        return _load_safetensors_file(p)
    obj = _load_pt_safe(p, allow_unsafe_pickle=allow_unsafe_pickle)
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    raise TypeError(f"Expected mapping state_dict in {p}, got {type(obj).__name__}")


def _matches_targets(key: str, target_modules: Sequence[str] | None) -> bool:
    if not target_modules:
        return True
    mod_name = strip_weight_suffix(key)
    leaf = mod_name.rsplit(".", 1)[-1]
    for pat in target_modules:
        if pat == "all-linear" or mod_name == pat or leaf == pat or mod_name.endswith(f".{pat}"):
            return True
    return False


def _save_tensor_bundle(
    tensors: dict[str, torch.Tensor],
    out_path: Path,
    metadata: dict[str, str],
) -> Path:
    if out_path.suffix == ".pt":
        clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        payload = {
            _PT_TENSORS_KEY: clean,
            _PT_METADATA_KEY: {str(k): str(v) for k, v in metadata.items()},
        }
        _atomic_torch_save(payload, out_path)
        return out_path
    _save_safetensors_file(tensors, out_path, metadata=metadata)
    return out_path


def _load_tensor_bundle(
    path: Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    _reject_symlink(path, "input")
    if path.suffix == ".pt":
        raw = _load_pt_safe(path, allow_unsafe_pickle=allow_unsafe_pickle)
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected mapping in {path}, got {type(raw).__name__}")
        if _PT_TENSORS_KEY in raw and _PT_METADATA_KEY in raw:
            t_map = raw[_PT_TENSORS_KEY]
            m_map = raw[_PT_METADATA_KEY]
            if isinstance(t_map, Mapping) and isinstance(m_map, Mapping):
                return (
                    {str(k): v for k, v in t_map.items() if isinstance(v, torch.Tensor)},
                    {str(k): str(v) for k, v in m_map.items()},
                )
        return {str(k): v for k, v in raw.items() if isinstance(v, torch.Tensor)}, {}
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("Loading .safetensors requires optional package 'safetensors'.") from exc
    with safe_open(str(path), framework="pt", device="cpu") as f:
        md = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return tensors, md


def _aggregate_energy_metrics(
    entries: Sequence[tuple[str, float, float, float, float]],
    *,
    layer_stats: Mapping[str, Mapping[str, Any]] | None = None,
    warn_energy_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute Frobenius-squared weighted global energy and worst-layer spectrum diagnostics."""
    if not entries:
        return {
            "global_energy_captured": 1.0,
            "rho_r_global": 1.0,
            "eps_r_global": 0.0,
            "rho_r_min": 1.0,
            "rho_r_p10": 1.0,
            "rho_r_median": 1.0,
            "min_layer_energy_captured": 1.0,
            "min_layer_energy_key": "",
            "worst_layers_top5": [],
            "energy_severity": "PASS",
        }
    min_key, min_cap, _, _, _ = min(entries, key=lambda item: (item[1], item[0]))
    all_finite_sq = all(math.isfinite(ke) and math.isfinite(te) for _, _, ke, te, _ in entries)
    sum_te = sum(te for _, _, _, te, _ in entries)
    if all_finite_sq and sum_te > 0.0 and math.isfinite(sum_te):
        global_e = min(1.0, max(0.0, sum(ke for _, _, ke, _, _ in entries) / sum_te))
    else:
        if any(not math.isfinite(fn) for _, _, _, _, fn in entries):
            weights = [1.0 if not math.isfinite(fn) else 0.0 for _, _, _, _, fn in entries]
            w_sum = sum(weights)
            global_e = (
                min(
                    1.0,
                    max(
                        0.0,
                        sum(w * ec for w, (_, ec, _, _, _) in zip(weights, entries, strict=True))
                        / w_sum,
                    ),
                )
                if w_sum > 0.0
                else 1.0
            )
        else:
            max_fro = max(fn for _, _, _, _, fn in entries)
            if max_fro == 0.0:
                global_e = 1.0
            else:
                weights = [(fn / max_fro) ** 2 for _, _, _, _, fn in entries]
                w_sum = sum(weights)
                global_e = (
                    min(
                        1.0,
                        max(
                            0.0,
                            sum(
                                w * ec for w, (_, ec, _, _, _) in zip(weights, entries, strict=True)
                            )
                            / w_sum,
                        ),
                    )
                    if w_sum > 0.0
                    else 1.0
                )
    sorted_rhos = sorted(float(ec) for _, ec, _, _, _ in entries)
    n_e = len(sorted_rhos)
    p10 = sorted_rhos[min(n_e - 1, max(0, int(math.floor(0.10 * (n_e - 1)))))]
    med = sorted_rhos[n_e // 2] if (n_e % 2 == 1) else 0.5 * (sorted_rhos[n_e // 2 - 1] + sorted_rhos[n_e // 2])  # fmt: skip
    worst_5 = []
    for k, ec, _, _, _ in sorted(entries, key=lambda it: (it[1], it[0]))[:5]:
        ls = (layer_stats or {}).get(k, {})
        worst_5.append({
            "key": str(k),
            "rho_r": float(ec),
            "eps_r": float(ls.get("eps_r", math.sqrt(max(0.0, 1.0 - float(ec))))),
            "stable_rank": float(ls.get("stable_rank", 0.0)),
            "severity": str(ls.get("severity", classify_energy_severity(ec, warn_threshold=warn_energy_threshold))),
        })  # fmt: skip
    return {
        "global_energy_captured": float(global_e),
        "rho_r_global": float(global_e),
        "eps_r_global": math.sqrt(max(0.0, 1.0 - float(global_e))),
        "rho_r_min": float(min_cap),
        "rho_r_p10": float(p10),
        "rho_r_median": float(med),
        "min_layer_energy_captured": float(min_cap),
        "min_layer_energy_key": str(min_key),
        "worst_layers_top5": worst_5,
        "energy_severity": classify_energy_severity(global_e, warn_threshold=warn_energy_threshold),
    }


class _TensorSourceView:
    """Zero-copy streaming view over safetensors files/shards or an in-memory tensor mapping."""

    def __init__(self, key_to_handle: Mapping[str, Any], handles: Mapping[str, Any] | None) -> None:
        self._map = key_to_handle
        self._handles = handles

    def keys(self) -> list[str]:
        return list(self._map.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._map

    def get_shape(self, key: str) -> tuple[int, ...]:
        if self._handles is None:
            return tuple(int(d) for d in self._map[key].shape)
        return tuple(int(d) for d in self._handles[self._map[key]].get_slice(key).get_shape())

    def get_tensor(self, key: str) -> torch.Tensor:
        if self._handles is None:
            return self._map[key]
        return self._handles[self._map[key]].get_tensor(key)


@contextlib.contextmanager
def _open_streaming_source(
    source: Mapping[str, torch.Tensor] | str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> Any:
    """Open safetensors lazily via `safe_open` (1 tensor at a time) to prevent Colab OOM."""
    if isinstance(source, Mapping):
        yield _TensorSourceView(
            {str(k): v for k, v in source.items() if isinstance(v, torch.Tensor)}, None
        )
        return
    p = Path(source)
    _reject_symlink(p, "input")
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    st_files: list[Path] = []
    if p.is_dir():
        root = p.resolve(strict=True)
        idx_path = root / "model.safetensors.index.json"
        if idx_path.is_file():
            _reject_symlink(idx_path, "index")
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map", {})
            if not isinstance(weight_map, Mapping):
                raise ValueError(f"Invalid weight_map in {idx_path}")
            st_files = [
                _resolve_shard_path(root, s) for s in sorted(set(map(str, weight_map.values())))
            ]
        elif (root / "model.safetensors").is_file():
            st_files = [root / "model.safetensors"]
    elif p.suffix == ".safetensors":
        st_files = [p]
    if not st_files:
        yield _TensorSourceView(
            load_state_dict_source(source, allow_unsafe_pickle=allow_unsafe_pickle), None
        )
        return
    from safetensors import safe_open

    with contextlib.ExitStack() as stack:
        handles: dict[str, Any] = {}
        key_map: dict[str, str] = {}
        for sf in st_files:
            _reject_symlink(sf, "safetensors shard")
            h = stack.enter_context(safe_open(str(sf), framework="pt", device="cpu"))
            tag = str(sf)
            handles[tag] = h
            for k in h.keys():
                key_map[str(k)] = tag
        yield _TensorSourceView(key_map, handles)


def export_delta(
    base_source: Mapping[str, torch.Tensor] | str | Path,
    ft_source: Mapping[str, torch.Tensor] | str | Path,
    out_path: str | Path,
    *,
    fmt: str = "peft-lora",
    rank: int = 64,
    energy_threshold: float | None = None,
    sparse_ratio: float = 0.01,
    arch_prefix: str = "flux",
    base_model_name_or_path: str = "",
    task_type: str = "CAUSAL_LM",
    target_modules: Sequence[str] | None = None,
    allow_non_vllm_rank: bool = False,
    snap_vllm_rank: bool = False,
    compression: str = "auto",
    dtype: str = "bf16",
    seed: int = 0,
    n_iter: int = 2,
    per_row_bitdelta: bool = True,
    allow_unsafe_pickle: bool = False,
    warn_energy_threshold: float = 0.85,
) -> dict[str, Any]:
    """Export the difference `(ft_source - base_source)` into one of 6 supported delta formats."""
    norm_fmt = str(fmt).strip().lower()
    if norm_fmt not in SUPPORTED_DELTA_FORMATS:
        raise ValueError(
            f"Unsupported delta format={fmt!r}; expected one of {SUPPORTED_DELTA_FORMATS}"
        )
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype={dtype!r}; expected one of {tuple(_DTYPE_MAP)}")
    out_dtype = _DTYPE_MAP[dtype]
    out_p = Path(out_path)
    _reject_symlink(out_p, "output")

    if norm_fmt == "ulp-diff":
        base_sd = load_state_dict_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle)
        ft_sd = load_state_dict_source(ft_source, allow_unsafe_pickle=allow_unsafe_pickle)
        blob, stats = pack_ulp_diff_bytes(base_sd, ft_sd, compression=compression)
        _atomic_write_bytes(out_p, blob)
        stats["out_path"] = str(out_p)
        return stats

    if norm_fmt == "peft-lora":
        eff_global_rank = validate_vllm_rank(
            rank,
            allow_non_vllm_rank=allow_non_vllm_rank,
            snap_vllm_rank=snap_vllm_rank,
        )
    else:
        if int(rank) <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        eff_global_rank = int(rank)

    with (
        _open_streaming_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle) as base_src,
        _open_streaming_source(ft_source, allow_unsafe_pickle=allow_unsafe_pickle) as ft_src,
    ):
        return _export_delta_from_sources(
            base_src,
            ft_src,
            out_p,
            norm_fmt=norm_fmt,
            eff_global_rank=eff_global_rank,
            energy_threshold=energy_threshold,
            sparse_ratio=sparse_ratio,
            arch_prefix=arch_prefix,
            base_model_name_or_path=base_model_name_or_path,
            task_type=task_type,
            target_modules=target_modules,
            allow_non_vllm_rank=allow_non_vllm_rank,
            dtype=dtype,
            out_dtype=out_dtype,
            seed=seed,
            n_iter=n_iter,
            per_row_bitdelta=per_row_bitdelta,
            warn_energy_threshold=warn_energy_threshold,
        )


def _export_delta_from_sources(
    base_sd: _TensorSourceView,
    ft_sd: _TensorSourceView,
    out_p: Path,
    *,
    norm_fmt: str,
    eff_global_rank: int,
    energy_threshold: float | None,
    sparse_ratio: float,
    arch_prefix: str,
    base_model_name_or_path: str,
    task_type: str,
    target_modules: Sequence[str] | None,
    allow_non_vllm_rank: bool,
    dtype: str,
    out_dtype: torch.dtype,
    seed: int,
    n_iter: int,
    per_row_bitdelta: bool,
    warn_energy_threshold: float = 0.85,
) -> dict[str, Any]:
    common_keys = sorted(k for k in ft_sd.keys() if k in base_sd)
    if not common_keys:
        raise ValueError("export_delta found 0 matching keys between base and ft sources.")

    snap_ranks = (
        VLLM_MAX_LORA_RANKS if (norm_fmt == "peft-lora" and not allow_non_vllm_rank) else None
    )
    out_tensors: dict[str, torch.Tensor] = {}
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, int] = {}
    matched_leaves: list[str] = []
    key_map_meta: dict[str, str] = {}
    layer_stats: dict[str, Any] = {}
    base_bytes = 0
    rel_errors: list[float] = []
    energy_entries: list[tuple[str, float, float, float, float]] = []

    if norm_fmt in ("peft-lora", "diffusers-lora", "comfyui-lora"):
        explicit_targets = set(target_modules) if target_modules else set()
        matched_fqns: list[str] = []
        for key in common_keys:
            if len(base_sd.get_shape(key)) != 2 or not _matches_targets(key, target_modules):
                continue
            mod_fqn = strip_weight_suffix(key)
            leaf_name = mod_fqn.rsplit(".", 1)[-1]
            # RT2-18: exclude embed_tokens/lm_head from PEFT LoRA unless explicitly targeted.
            if (
                norm_fmt == "peft-lora"
                and leaf_name in _DEFAULT_EXCLUDED_PEFT_LEAVES
                and leaf_name not in explicit_targets
                and mod_fqn not in explicit_targets
            ):
                continue
            w0 = base_sd.get_tensor(key)
            if not w0.is_floating_point():
                del w0
                continue
            w_ft = ft_sd.get_tensor(key)
            if w0.shape != w_ft.shape:
                raise ValueError(
                    f"Shape mismatch for {key!r}: {tuple(w0.shape)} vs {tuple(w_ft.shape)}"
                )
            delta_w = w_ft.detach().to(dtype=torch.float32) - w0.detach().to(dtype=torch.float32)
            base_bytes += int(w_ft.numel() * w_ft.element_size())
            del w0, w_ft
            a_t, b_t, st = randomized_svd_lowrank(
                delta_w,
                rank=eff_global_rank,
                seed=seed,
                n_iter=n_iter,
                energy_threshold=energy_threshold,
                snap_ranks=snap_ranks,
                out_dtype=out_dtype,
                warn_energy_threshold=warn_energy_threshold,
            )
            del delta_w
            k_a, k_b, k_alpha = format_lora_keys(key, norm_fmt, arch_prefix=arch_prefix)
            out_tensors[k_a] = a_t
            out_tensors[k_b] = b_t
            r_layer = int(st["rank"])
            if k_alpha is not None:
                out_tensors[k_alpha] = torch.tensor(float(r_layer), dtype=torch.float32)
            if r_layer != eff_global_rank:
                rank_pattern[mod_fqn] = r_layer
                alpha_pattern[mod_fqn] = r_layer
            matched_fqns.append(mod_fqn)
            matched_leaves.append(leaf_name)
            key_map_meta[k_a] = key
            layer_stats[key] = st
            rel_errors.append(float(st["rel_fro_error"]))
            energy_entries.append(
                (
                    key,
                    float(st["energy_captured"]),
                    float(st["kept_energy"]),
                    float(st["total_energy"]),
                    float(st["fro_norm"]),
                )
            )

        if not out_tensors:
            raise ValueError("export_delta matched 0 2D layers for LoRA export.")
        energy_metrics = _aggregate_energy_metrics(
            energy_entries, layer_stats=layer_stats, warn_energy_threshold=warn_energy_threshold
        )

        def _json_safe(obj: Any) -> Any:
            if isinstance(obj, float):
                return obj if math.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: _json_safe(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_json_safe(v) for v in obj]
            return obj

        if norm_fmt == "peft-lora":
            # Preserve unique non-colliding module suffixes when leaf names collide across branches.
            all_2d_leaves: dict[str, set[str]] = {}
            for k_all in common_keys:
                if len(base_sd.get_shape(k_all)) == 2:
                    fqn_all = strip_weight_suffix(k_all)
                    all_2d_leaves.setdefault(fqn_all.rsplit(".", 1)[-1], set()).add(fqn_all)
            target_names: list[str] = []
            for fqn_m in matched_fqns:
                lf = fqn_m.rsplit(".", 1)[-1]
                target_names.append(lf if len(all_2d_leaves.get(lf, set())) <= 1 else fqn_m)

            out_p.mkdir(parents=True, exist_ok=True)
            adapter_path = out_p / "adapter_model.safetensors"
            _save_tensor_bundle(
                out_tensors,
                adapter_path,
                metadata={"format": "pt", "zipsr_delta_format": norm_fmt},
            )
            cfg = build_peft_adapter_config(
                rank=eff_global_rank,
                target_modules=target_names,
                base_model_name_or_path=base_model_name_or_path,
                task_type=task_type,
                rank_pattern=rank_pattern,
                alpha_pattern=alpha_pattern,
            )
            _atomic_write_bytes(
                out_p / "adapter_config.json", json.dumps(cfg, indent=2).encode("utf-8")
            )
            delta_bytes = int(adapter_path.stat().st_size)
            manifest: dict[str, Any] = {
                "format": norm_fmt,
                "n_tensors": len(layer_stats),
                "rank": eff_global_rank,
                "lora_alpha": eff_global_rank,
                "base_bytes": base_bytes,
                "delta_bytes": delta_bytes,
                "compression_ratio": (delta_bytes / base_bytes) if base_bytes > 0 else 1.0,
                "mean_rel_fro_error": sum(rel_errors) / len(rel_errors),
                **energy_metrics,
                "rank_pattern": rank_pattern,
                "layers": layer_stats,
                "out_path": str(out_p),
            }
            _atomic_write_bytes(
                out_p / "delta_manifest.json",
                json.dumps(_json_safe(manifest), indent=2, allow_nan=False).encode("utf-8"),
            )
            return manifest

        saved = _save_tensor_bundle(
            out_tensors,
            out_p,
            metadata={
                "format": "pt",
                "zipsr_delta_format": norm_fmt,
                "arch_prefix": str(arch_prefix),
                "rank": str(eff_global_rank),
                "key_map": json.dumps(key_map_meta, sort_keys=True),
            },
        )
        delta_bytes = int(saved.stat().st_size)
        summary_out = {
            "format": norm_fmt,
            "arch_prefix": str(arch_prefix),
            "n_tensors": len(layer_stats),
            "rank": eff_global_rank,
            "base_bytes": base_bytes,
            "delta_bytes": delta_bytes,
            "compression_ratio": (delta_bytes / base_bytes) if base_bytes > 0 else 1.0,
            "mean_rel_fro_error": sum(rel_errors) / len(rel_errors),
            **energy_metrics,
            "layers": layer_stats,
            "out_path": str(saved),
        }

        _atomic_write_bytes(
            saved.with_suffix(saved.suffix + ".spectrum.json"),
            json.dumps(_json_safe(summary_out), indent=2, allow_nan=False).encode("utf-8"),
        )
        return summary_out

    if norm_fmt == "bitdelta":
        meta_keys: dict[str, dict[str, Any]] = {}
        for key in common_keys:
            if not _matches_targets(key, target_modules):
                continue
            w0 = base_sd.get_tensor(key)
            if not w0.is_floating_point():
                del w0
                continue
            w_ft = ft_sd.get_tensor(key)
            if w0.shape != w_ft.shape:
                raise ValueError(f"Shape mismatch for {key!r}")
            delta_w = w_ft.detach().to(dtype=torch.float32) - w0.detach().to(dtype=torch.float32)
            base_bytes += int(w_ft.numel() * w_ft.element_size())
            sh_ft = [int(d) for d in w_ft.shape]
            del w0, w_ft
            enc = encode_bitdelta(delta_w, per_row=per_row_bitdelta)
            del delta_w
            out_tensors[f"{key}.bitdelta_packed"] = enc["packed"]
            out_tensors[f"{key}.bitdelta_alpha"] = enc["alpha"]
            meta_keys[key] = {
                "shape": sh_ft,
                "dtype": dtype,
                "per_row": bool(per_row_bitdelta),
            }
        if not meta_keys:
            raise ValueError("bitdelta matched 0 tensors.")
        saved = _save_tensor_bundle(
            out_tensors,
            out_p,
            metadata={
                "format": "pt",
                "zipsr_delta_format": norm_fmt,
                "bitdelta_meta": json.dumps(meta_keys, sort_keys=True),
            },
        )
        delta_bytes = int(saved.stat().st_size)
        return {
            "format": norm_fmt,
            "n_tensors": len(meta_keys),
            "base_bytes": base_bytes,
            "delta_bytes": delta_bytes,
            "compression_ratio": (delta_bytes / base_bytes) if base_bytes > 0 else 1.0,
            "out_path": str(saved),
        }

    # lora-sparse
    meta_ls: dict[str, Any] = {}
    for key in common_keys:
        if len(base_sd.get_shape(key)) != 2 or not _matches_targets(key, target_modules):
            continue
        w0 = base_sd.get_tensor(key)
        if not w0.is_floating_point():
            del w0
            continue
        w_ft = ft_sd.get_tensor(key)
        if w0.shape != w_ft.shape:
            raise ValueError(f"Shape mismatch for {key!r}")
        delta_w = w_ft.detach().to(dtype=torch.float32) - w0.detach().to(dtype=torch.float32)
        base_bytes += int(w_ft.numel() * w_ft.element_size())
        sh_ft = [int(d) for d in w_ft.shape]
        del w0, w_ft
        enc_ls, st_ls = encode_lora_sparse(
            delta_w,
            rank=eff_global_rank,
            sparse_ratio=sparse_ratio,
            seed=seed,
            n_iter=n_iter,
            out_dtype=out_dtype,
        )
        del delta_w
        out_tensors[f"{key}.lora_A"] = enc_ls["lora_A"]
        out_tensors[f"{key}.lora_B"] = enc_ls["lora_B"]
        out_tensors[f"{key}.sparse_idx"] = enc_ls["sparse_idx"]
        out_tensors[f"{key}.sparse_val"] = enc_ls["sparse_val"]
        meta_ls[key] = {"shape": sh_ft, "dtype": dtype, "stats": st_ls}
        rel_errors.append(float(st_ls["rel_fro_error"]))
        energy_entries.append(
            (
                key,
                float(st_ls["energy_captured"]),
                float(st_ls["kept_energy"]),
                float(st_ls["total_energy"]),
                float(st_ls["fro_norm"]),
            )
        )
    if not meta_ls:
        raise ValueError("lora-sparse matched 0 2D tensors.")
    energy_metrics = _aggregate_energy_metrics(energy_entries)
    saved = _save_tensor_bundle(
        out_tensors,
        out_p,
        metadata={
            "format": "pt",
            "zipsr_delta_format": norm_fmt,
            "lora_sparse_meta": json.dumps(meta_ls, sort_keys=True),
        },
    )
    delta_bytes = int(saved.stat().st_size)
    return {
        "format": norm_fmt,
        "n_tensors": len(meta_ls),
        "rank": eff_global_rank,
        "sparse_ratio": float(sparse_ratio),
        "base_bytes": base_bytes,
        "delta_bytes": delta_bytes,
        "compression_ratio": (delta_bytes / base_bytes) if base_bytes > 0 else 1.0,
        "mean_rel_fro_error": sum(rel_errors) / len(rel_errors),
        **energy_metrics,
        "out_path": str(saved),
    }


def apply_delta(
    base_source: Mapping[str, torch.Tensor] | str | Path,
    delta_path: str | Path,
    *,
    out_path: str | Path | None = None,
    alpha: float = 1.0,
    verify: bool = True,
    allow_unsafe_pickle: bool = False,
) -> dict[str, torch.Tensor]:
    """Apply an exported delta back onto `base_source` (optionally saving merged weights)."""
    base_sd = load_state_dict_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle)
    merged: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in base_sd.items()}
    dp = Path(delta_path)
    _reject_symlink(dp, "delta")
    if not dp.exists():
        raise FileNotFoundError(f"Delta path does not exist: {dp}")

    if dp.is_dir():
        adapter_path = dp / "adapter_model.safetensors"
        cfg_path = dp / "adapter_config.json"
        if not adapter_path.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(f"PEFT adapter directory missing files: {dp}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tensors, _ = _load_tensor_bundle(adapter_path, allow_unsafe_pickle=allow_unsafe_pickle)
        global_r = float(cfg["r"])
        global_alpha = float(cfg["lora_alpha"])
        r_pat = dict(cfg.get("rank_pattern") or {})
        a_pat = dict(cfg.get("alpha_pattern") or {})
        for key in list(merged.keys()):
            mod_fqn = strip_weight_suffix(key)
            k_a = f"base_model.model.{mod_fqn}.lora_A.weight"
            k_b = f"base_model.model.{mod_fqn}.lora_B.weight"
            if k_a in tensors and k_b in tensors:
                r_i = float(r_pat.get(mod_fqn, global_r))
                a_i = float(a_pat.get(mod_fqn, global_alpha))
                scale = float(alpha) * (a_i / r_i)
                delta = tensors[k_b].to(torch.float32) @ tensors[k_a].to(torch.float32)
                merged[key] = (merged[key].to(torch.float32) + scale * delta).to(merged[key].dtype)
    elif dp.suffix == ".zdelta":
        recon = unpack_ulp_diff_bytes(base_sd, dp.read_bytes(), verify=verify)
        if float(alpha) == 1.0:
            merged.update(recon)
        else:
            for k, w_ft in recon.items():
                w0 = merged[k].to(torch.float32)
                merged[k] = (w0 + float(alpha) * (w_ft.to(torch.float32) - w0)).to(merged[k].dtype)
    else:
        tensors, md = _load_tensor_bundle(dp, allow_unsafe_pickle=allow_unsafe_pickle)
        fmt = md.get("zipsr_delta_format", "")
        if fmt == "bitdelta":
            bmeta = json.loads(md["bitdelta_meta"])
            for key, info in bmeta.items():
                if key not in merged:
                    continue
                delta = decode_bitdelta(
                    tensors[f"{key}.bitdelta_packed"],
                    tensors[f"{key}.bitdelta_alpha"],
                    info["shape"],
                    out_dtype=torch.float32,
                )
                merged[key] = (merged[key].to(torch.float32) + float(alpha) * delta).to(
                    merged[key].dtype
                )
        elif fmt == "lora-sparse":
            lmeta = json.loads(md["lora_sparse_meta"])
            for key in lmeta:
                if key not in merged:
                    continue
                delta = decode_lora_sparse(
                    tensors[f"{key}.lora_A"],
                    tensors[f"{key}.lora_B"],
                    tensors[f"{key}.sparse_idx"],
                    tensors[f"{key}.sparse_val"],
                    out_dtype=torch.float32,
                )
                merged[key] = (merged[key].to(torch.float32) + float(alpha) * delta).to(
                    merged[key].dtype
                )
        elif fmt in ("diffusers-lora", "comfyui-lora"):
            kmap = json.loads(md.get("key_map", "{}"))
            for k_a, orig_key in kmap.items():
                if orig_key not in merged:
                    continue
                if fmt == "diffusers-lora":
                    k_b = k_a.replace(".lora_A.weight", ".lora_B.weight")
                    scale = float(alpha)
                else:
                    k_b = k_a.replace(".lora_down.weight", ".lora_up.weight")
                    k_al = k_a.replace(".lora_down.weight", ".alpha")
                    r_val = float(tensors[k_a].shape[0])
                    al_val = float(tensors[k_al].item()) if k_al in tensors else r_val
                    scale = float(alpha) * (al_val / r_val)
                delta = tensors[k_b].to(torch.float32) @ tensors[k_a].to(torch.float32)
                merged[orig_key] = (merged[orig_key].to(torch.float32) + scale * delta).to(
                    merged[orig_key].dtype
                )
        else:
            raise ValueError(f"Unrecognized zipsr_delta_format={fmt!r} in {dp}")

    if out_path is not None:
        out_p = Path(out_path)
        _reject_symlink(out_p, "output")
        if out_p.suffix == ".pt":
            _atomic_torch_save(merged, out_p)
        else:
            target_file = out_p / "model.safetensors" if out_p.suffix == "" else out_p
            _save_safetensors_file(merged, target_file, metadata={"format": "pt"})
    return merged


merge_delta = apply_delta
