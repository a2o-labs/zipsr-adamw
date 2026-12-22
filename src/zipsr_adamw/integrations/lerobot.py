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
"""Zero-dep `lerobot` integration: `ZipSRLeRobotOptimizer`, `LeRobotHostEMA`, and lazy registry.

Zero top-level imports of `lerobot`, `draccus`, or `safetensors`.
`ZipSRLeRobotOptimizer` coerces non-tensor metadata inside `state_dict()` (`step`, `param_shape`,
`ema_world_size`, and top-level `zipsr_meta`) into pure `torch.Tensor`s plus JSON inside
`param_groups[0]["_zipsr_meta_json"]` so `safetensors.torch.save_file(flatten_dict(state), ...)`
succeeds without `TypeError`, while preserving full Schema v2 validation on `load_state_dict()`.
"""

from __future__ import annotations

import copy
import importlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..core.runtime_meta import get_staged_param_tags
from ..ema import HostPolyakEMA
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _build_groups_from_named_params,
    match_exempt_cautious_names,
    split_zipsr_named_params,
    tag_zipsr_param_groups,
)
from ..optim import ZipSRAdamW
from ..runtime.builder import build_zipsr_adamw, unfreeze_module_for_zipsr

_REGISTERED_LEROBOT_CLS: type[Any] | None = None
_META_JSON_KEY = "_zipsr_meta_json"
_TUPLE_KEYS_KEY = "_zipsr_tuple_keys"
_SCALAR_KEYS_KEY = "_zipsr_scalar_keys"
_FLOAT_KEYS_KEY = "_zipsr_float_keys"


def tag_lerobot_policy_for_zipsr(policy: nn.Module) -> int:
    """Stage non-persistent ZipSR safety tags for every parameter of `policy`."""
    from .verl import tag_verl_model_for_zipsr

    return tag_verl_model_for_zipsr(policy)


def _is_safetensors_state_dict(sd: dict[str, Any]) -> bool:
    pgs = sd.get("param_groups")
    return bool(pgs and isinstance(pgs[0], dict) and _META_JSON_KEY in pgs[0])


def _pack_state_dict_for_safetensors(sd: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `sd` where every entry inside `state[pid]` is a pure `torch.Tensor`."""
    out = dict(sd)
    pgs = [copy.deepcopy(g) for g in sd.get("param_groups", [])]
    if not pgs:
        return out
    meta = out.pop("zipsr_meta", None)
    packed_meta: dict[str, Any] = copy.deepcopy(meta) if isinstance(meta, dict) else {}

    tuple_keys_map: dict[str, list[str]] = {}
    scalar_keys_map: dict[str, list[str]] = {}
    float_keys_map: dict[str, list[str]] = {}
    new_state: dict[Any, dict[str, torch.Tensor]] = {}

    for pid, st in sd.get("state", {}).items():
        if not isinstance(st, dict):
            continue
        pid_key = str(pid)
        st_out: dict[str, torch.Tensor] = {}
        t_keys: list[str] = []
        s_keys: list[str] = []
        f_keys: list[str] = []
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                # RT2-14: safetensors cannot serialize ZipSRState4Bit subclasses or DTensors.
                from ..core.state_subclass import ZipSRState4Bit

                if isinstance(v, ZipSRState4Bit) or hasattr(v, "to_local"):
                    raise TypeError(
                        f"Cannot pack {type(v).__name__} for key {k!r} into safetensors; "
                        "use state_format='packed' and local CPU tensors."
                    )
                st_out[k] = v
            elif isinstance(v, bool):
                st_out[k] = torch.tensor(int(v), dtype=torch.int64)
                s_keys.append(k)
            elif isinstance(v, int):
                st_out[k] = torch.tensor(int(v), dtype=torch.int64)
                s_keys.append(k)
            elif isinstance(v, float):
                st_out[k] = torch.tensor(float(v), dtype=torch.float32)
                f_keys.append(k)
            elif isinstance(v, (tuple, list)):
                st_out[k] = torch.tensor([int(x) for x in v], dtype=torch.int64)
                t_keys.append(k)
            else:
                raise TypeError(
                    f"Unsupported non-tensor state field {pid}[{k!r}]={type(v).__name__} "
                    "for safetensors_compat serialization."
                )
        if t_keys:
            tuple_keys_map[pid_key] = t_keys
        if s_keys:
            scalar_keys_map[pid_key] = s_keys
        if f_keys:
            float_keys_map[pid_key] = f_keys
        new_state[pid] = st_out

    # Fold dynamic key maps inside the always-present `_zipsr_meta_json` envelope so
    # strict recursive key checks (e.g. LeRobot's deserialize_json_into_object) see
    # identical `param_groups` keys before and after `step()`.
    if tuple_keys_map:
        packed_meta[_TUPLE_KEYS_KEY] = tuple_keys_map
    if scalar_keys_map:
        packed_meta[_SCALAR_KEYS_KEY] = scalar_keys_map
    if float_keys_map:
        packed_meta[_FLOAT_KEYS_KEY] = float_keys_map
    pgs[0][_META_JSON_KEY] = json.dumps(packed_meta, sort_keys=True)

    out["param_groups"] = pgs
    out["state"] = new_state
    return out


def _unpack_state_dict_from_safetensors(sd: dict[str, Any]) -> dict[str, Any]:
    """Restore `zipsr_meta`, scalar Python ints/floats, and `param_shape` tuples from tensors."""
    out = dict(sd)
    pgs = [copy.deepcopy(g) for g in sd.get("param_groups", [])]
    if not pgs:
        return out
    g0 = pgs[0]
    meta_json = g0.pop(_META_JSON_KEY, None)
    parsed: dict[str, Any] = {}
    if meta_json is not None:
        raw_parsed = json.loads(meta_json) if isinstance(meta_json, str) else meta_json
        if isinstance(raw_parsed, dict):
            parsed = dict(raw_parsed)
    # Read folded key maps from `_zipsr_meta_json` first, falling back to legacy v0.2.3-v0.2.5
    # top-level `param_groups[0]` keys for backward-compatible checkpoint resume.
    env_tuple = parsed.pop(_TUPLE_KEYS_KEY, None)
    env_scalar = parsed.pop(_SCALAR_KEYS_KEY, None)
    env_float = parsed.pop(_FLOAT_KEYS_KEY, None)
    leg_tuple = g0.pop(_TUPLE_KEYS_KEY, None)
    leg_scalar = g0.pop(_SCALAR_KEYS_KEY, None)
    leg_float = g0.pop(_FLOAT_KEYS_KEY, None)
    tuple_keys_map: dict[str, list[str]] = dict(
        (env_tuple if env_tuple is not None else leg_tuple) or {}
    )
    scalar_keys_map: dict[str, list[str]] = dict(
        (env_scalar if env_scalar is not None else leg_scalar) or {}
    )
    float_keys_map: dict[str, list[str]] = dict(
        (env_float if env_float is not None else leg_float) or {}
    )
    if parsed:
        out["zipsr_meta"] = parsed

    new_state: dict[Any, dict[str, Any]] = {}
    for pid, st in sd.get("state", {}).items():
        if not isinstance(st, dict):
            new_state[pid] = st
            continue
        pid_key = str(pid)
        t_keys = set(tuple_keys_map.get(pid_key, ()))
        s_keys = set(scalar_keys_map.get(pid_key, ()))
        f_keys = set(float_keys_map.get(pid_key, ()))
        st_out: dict[str, Any] = {}
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and k in t_keys:
                st_out[k] = tuple(int(x) for x in v.reshape(-1).tolist())
            elif isinstance(v, torch.Tensor) and k == "param_shape" and v.ndim == 1:
                st_out[k] = tuple(int(x) for x in v.tolist())
            elif isinstance(v, torch.Tensor) and k in s_keys and v.ndim == 0:
                st_out[k] = int(v.item())
            elif isinstance(v, torch.Tensor) and k in f_keys and v.ndim == 0:
                st_out[k] = float(v.item())
            elif isinstance(v, torch.Tensor) and k in ("ema_world_size",) and v.ndim == 0:
                st_out[k] = int(v.item())
            elif (
                isinstance(v, torch.Tensor)
                and k == "step"
                and v.ndim == 0
                and v.dtype == torch.int64
            ):
                st_out[k] = int(v.item())
            else:
                st_out[k] = v
        new_state[pid] = st_out

    out["param_groups"] = pgs
    out["state"] = new_state
    return out


class ZipSRLeRobotOptimizer(ZipSRAdamW):
    """`ZipSRAdamW` subclass providing `safetensors`-compatible pure-tensor `state_dict()`."""

    def __init__(
        self,
        params: Any,
        *,
        safetensors_compat: bool = True,
        **kwargs: Any,
    ) -> None:
        self.safetensors_compat = bool(safetensors_compat)
        super().__init__(params, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        if not self.safetensors_compat:
            return sd
        return _pack_state_dict_for_safetensors(sd)

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
        allow_dcp_stripped: bool = True,
        _map_device: torch.device | None = None,
    ) -> None:
        unpacked = (
            _unpack_state_dict_from_safetensors(state_dict)
            if _is_safetensors_state_dict(state_dict)
            else state_dict
        )
        super().load_state_dict(
            unpacked,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=_map_device,
        )


def _groups_from_tagged_params(
    params: list[torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    conv_fp32_max_numel: int | None,
    lr_rules: dict[str, dict[str, float]] | None = None,
    emb_state_mode: str | None = None,
) -> list[dict[str, Any]]:
    named: list[tuple[str, torch.Tensor]] = []
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    conv_ids: set[int] = set()
    moe_grouped_ids: dict[int, bool] = {}
    for idx, p in enumerate(params):
        tags = get_staged_param_tags(p)
        name = tags.name if tags is not None else f"param_{idx}"
        named.append((name, p))
        if tags is not None:
            if tags.is_emb:
                emb_ids.add(id(p))
            if tags.is_norm:
                norm_ids.add(id(p))
            if tags.is_conv:
                conv_ids.add(id(p))
            if tags.is_moe_grouped:
                moe_grouped_ids[id(p)] = True
    exempt_names = match_exempt_cautious_names(
        [nm for nm, _p in named], DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
    )
    exempt_ids = {id(p) for nm, p in named if nm in exempt_names}
    from ..grouping import _coerce_override_rules

    override_rules = _coerce_override_rules(lr_rules, None) if lr_rules else None
    q_groups, f_groups = _build_groups_from_named_params(
        named,
        emb_ids,
        norm_ids,
        exempt_ids,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        emb_state_fp32=False,
        emb_state_mode=emb_state_mode,
        pats=DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        no_decay_1d=True,
        param_module_map={},
        conv_ids=conv_ids,
        moe_grouped_ids=moe_grouped_ids or None,
        conv_fp32_max_numel=conv_fp32_max_numel,
        override_rules=override_rules,
    )
    return q_groups + f_groups


def _build_lerobot_optimizer_from_params(
    params: Any,
    *,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    mode: str = "bf16_int8_kahan",
    use_cautious: bool = True,
    conv_fp32_max_numel: int | None = 65536,
    vlm_lr_scale: float = 0.1,
    safetensors_compat: bool = True,
    model: nn.Module | None = None,
    **kwargs: Any,
) -> ZipSRLeRobotOptimizer:
    lr_rules: dict[str, dict[str, float]] = {
        "vision_tower": {"lr_scale": float(vlm_lr_scale)},
        "visual": {"lr_scale": float(vlm_lr_scale)},
        "language_model": {"lr_scale": float(vlm_lr_scale)},
        "vlm": {"lr_scale": float(vlm_lr_scale)},
    }
    if isinstance(params, Mapping):
        named_items = [(str(k), v) for k, v in params.items()]
        q_groups, f_groups, _e, _n = split_zipsr_named_params(
            named_items,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            conv_fp32_max_numel=conv_fp32_max_numel,
            lr_rules=lr_rules,
        )
        return ZipSRLeRobotOptimizer(
            q_groups + f_groups,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            mode=mode,
            use_cautious=use_cautious,
            safetensors_compat=safetensors_compat,
            warn_untagged_params=False,
            **kwargs,
        )

    items = list(params)
    if items and isinstance(items[0], dict) and "params" in items[0]:
        if model is not None:
            grouped = tag_zipsr_param_groups(model, items, conv_fp32_max_numel=conv_fp32_max_numel)
            return ZipSRLeRobotOptimizer(
                grouped,
                lr=float(lr),
                weight_decay=float(weight_decay),
                betas=betas,
                eps=float(eps),
                mode=mode,
                use_cautious=use_cautious,
                safetensors_compat=safetensors_compat,
                warn_untagged_params=False,
                **kwargs,
            )
        return ZipSRLeRobotOptimizer(
            items,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            mode=mode,
            use_cautious=use_cautious,
            safetensors_compat=safetensors_compat,
            **kwargs,
        )

    if items and all(get_staged_param_tags(p) is not None for p in items):
        grouped = _groups_from_tagged_params(
            items,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            conv_fp32_max_numel=conv_fp32_max_numel,
            lr_rules=lr_rules,
            emb_state_mode=kwargs.get("emb_state_mode"),
        )
        return ZipSRLeRobotOptimizer(
            grouped,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            mode=mode,
            use_cautious=use_cautious,
            safetensors_compat=safetensors_compat,
            warn_untagged_params=False,
            **kwargs,
        )

    return ZipSRLeRobotOptimizer(
        items,
        lr=float(lr),
        weight_decay=float(weight_decay),
        betas=betas,
        eps=float(eps),
        mode=mode,
        use_cautious=use_cautious,
        safetensors_compat=safetensors_compat,
        warn_untagged_params=False,
        **kwargs,
    )


def register_lerobot_zipsr_optimizer() -> type[Any]:
    """Lazily register `ZipSROptimizerConfig` (`--optimizer.type=zipsr`) with `lerobot` (idempotent)."""
    global _REGISTERED_LEROBOT_CLS
    if _REGISTERED_LEROBOT_CLS is not None:
        return _REGISTERED_LEROBOT_CLS
    opt_mod = importlib.import_module("lerobot.optim.optimizers")
    opt_cfg_base = opt_mod.OptimizerConfig

    @opt_cfg_base.register_subclass("zipsr")
    @dataclass
    class ZipSROptimizerConfig(opt_cfg_base):  # type: ignore[valid-type, misc]
        lr: float = 1e-4
        weight_decay: float = 1e-2
        grad_clip_norm: float = 10.0
        betas: tuple[float, float] = (0.9, 0.95)
        eps: float = 1e-8
        mode: str = "bf16_int8_kahan"
        use_cautious: bool = True
        conv_fp32_max_numel: int = 65536
        vlm_lr_scale: float = 0.1
        safetensors_compat: bool = True

        def build(self, params: Any) -> ZipSRLeRobotOptimizer:
            return _build_lerobot_optimizer_from_params(
                params,
                lr=self.lr,
                weight_decay=self.weight_decay,
                betas=self.betas,
                eps=self.eps,
                mode=self.mode,
                use_cautious=self.use_cautious,
                conv_fp32_max_numel=self.conv_fp32_max_numel,
                vlm_lr_scale=self.vlm_lr_scale,
                safetensors_compat=self.safetensors_compat,
            )

    _REGISTERED_LEROBOT_CLS = ZipSROptimizerConfig
    return ZipSROptimizerConfig


class LeRobotHostEMA:
    """`0 B` GPU VRAM drop-in duck-typing `lerobot.optim.ema.EMA` backed by `HostPolyakEMA`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        mode: str = "ema",
        decay: float = 0.995,
        decay_schedule: str = "diffusers_power",
        sigma_rel: float | None = None,
        inv_gamma: float = 1.0,
        power: float = 0.75,
        min_decay: float = 0.0,
        update_every: int = 1,
        update_after_step: int = 0,
        async_cpu_thread: bool = False,
    ) -> None:
        self.model = model
        kwargs: dict[str, Any] = {
            "mode": mode,
            "decay": float(decay),
            "decay_schedule": decay_schedule,
            "inv_gamma": float(inv_gamma),
            "power": float(power),
            "min_decay": float(min_decay),
            "update_every": int(update_every),
            "update_after_step": int(update_after_step),
            "async_cpu_thread": bool(async_cpu_thread),
        }
        if sigma_rel is not None:
            kwargs["sigma_rel"] = float(sigma_rel)
        if mode == "edm2_power":
            kwargs["decay_schedule"] = "edm2_power"
        self._ema = HostPolyakEMA(model, **kwargs)

    def update(self, step: int | None = None) -> bool:
        return self._ema.update(step=step)

    def swap_for_eval(self) -> Any:
        return self._ema.swap_for_eval()

    def copy_to_model(self) -> None:
        self._ema.copy_to_model()

    def state_dict(self) -> dict[str, Any]:
        return self._ema.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._ema.load_state_dict(state_dict)

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "zipsr_host_ema.pt"
        torch.save(self.state_dict(), ckpt_path)
        return ckpt_path

    @classmethod
    def from_pretrained(
        cls, load_directory: str | Path, model: nn.Module, **kwargs: Any
    ) -> LeRobotHostEMA:
        in_dir = Path(load_directory)
        ckpt_path = in_dir / "zipsr_host_ema.pt" if in_dir.is_dir() else in_dir
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        inst = cls(
            model,
            mode=str(sd.get("mode", "ema")),
            decay=float(sd.get("decay", 0.995)),
            decay_schedule=str(sd.get("decay_schedule", "diffusers_power")),
            sigma_rel=sd.get("sigma_rel"),
            inv_gamma=float(sd.get("inv_gamma", 1.0)),
            power=float(sd.get("power", 0.75)),
            min_decay=float(sd.get("min_decay", 0.0)),
            update_every=int(sd.get("update_every", 1)),
            update_after_step=int(sd.get("update_after_step", 0)),
            **kwargs,
        )
        inst.load_state_dict(sd)
        return inst

    def report_memory_bytes(self) -> dict[str, int]:
        return self._ema.report_memory_bytes()

    def close(self) -> None:
        self._ema.close()


def unfreeze_lerobot_stage(
    model: nn.Module,
    module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: ZipSRAdamW,
    *,
    lr: float | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Convenience wrapper delegating staged policy unfreezing to `unfreeze_module_for_zipsr`."""
    return unfreeze_module_for_zipsr(model, module_or_prefix, optimizer, lr=lr, **kwargs)


def build_lerobot_zipsr_bundle(policy: nn.Module, **kwargs: Any) -> Any:
    """Direct `build_zipsr_adamw` helper for custom `lerobot` scripts."""
    return build_zipsr_adamw(policy, **kwargs)


__all__ = [
    "LeRobotHostEMA",
    "ZipSRLeRobotOptimizer",
    "build_lerobot_zipsr_bundle",
    "register_lerobot_zipsr_optimizer",
    "tag_lerobot_policy_for_zipsr",
    "unfreeze_lerobot_stage",
]
