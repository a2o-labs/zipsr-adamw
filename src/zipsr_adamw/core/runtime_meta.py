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
"""Canonical parameter-policy metadata helpers & ephemeral runtime attachment registry.

Policy metadata (`param_names`, `zipsr_emb`, `zipsr_norm`, `fp32_state`, `cautious_exempt`,
`is_moe_grouped`) lives inside `optimizer.param_groups` so it survives `state_dict()`, DCP,
FSDP2, `torch.compile`, and `copy.deepcopy()`.

Ephemeral non-serialized attachments (pagers, host weight slabs, logical shapes, FP8 caches,
step providers, and pre-init `verl` handoff tags) live in `RuntimeAttachmentRegistry` keyed
by `id(obj)` with `weakref.finalize` cleanup — avoiding `nn.Parameter`/`nn.Module` attribute
mutation AND avoiding `Tensor.__eq__` hazards inside `WeakKeyDictionary`.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class StagedParamTags:
    """Ephemeral pre-construction handoff tags materialized into `param_groups` on init."""

    name: str
    is_emb: bool = False
    is_norm: bool = False
    is_conv: bool = False
    is_moe_grouped: bool = False


class _IdentityWeakMap:
    """O(1) identity-keyed weak map immune to `torch.Tensor.__eq__` ambiguity."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ref[Any], Any]] = {}

    def _evict(self, obj_id: int, dead_ref: weakref.ref[Any]) -> None:
        cur = self._entries.get(obj_id)
        if cur is not None and cur[0] is dead_ref:
            self._entries.pop(obj_id, None)

    def set(self, obj: Any, value: Any) -> None:
        oid = id(obj)

        def _cb(r: weakref.ref[Any], k: int = oid) -> None:
            self._evict(k, r)

        ref = weakref.ref(obj, _cb)
        self._entries[oid] = (ref, value)

    def get(self, obj: Any, default: Any = None) -> Any:
        entry = self._entries.get(id(obj))
        if entry is None:
            return default
        ref, val = entry
        if ref() is not obj:
            return default
        return val

    def pop(self, obj: Any, default: Any = None) -> Any:
        entry = self._entries.get(id(obj))
        if entry is None:
            return default
        ref, val = entry
        if ref() is not obj:
            return default
        self._entries.pop(id(obj), None)
        return val


def _fallback_attr(obj: Any, attr_name: str, default: Any = None) -> Any:
    """Read-only fallback for external legacy stubs (never writes attributes)."""
    return getattr(obj, attr_name, default)


class RuntimeAttachmentRegistry:
    """Process-local ephemeral attachment store (strictly outside `torch.compile`)."""

    def __init__(self) -> None:
        self._host_weights = _IdentityWeakMap()
        self._logical_shapes = _IdentityWeakMap()
        self._layer_pagers = _IdentityWeakMap()
        self._expert_pagers = _IdentityWeakMap()
        self._cached_fp8 = _IdentityWeakMap()
        self._step_providers = _IdentityWeakMap()
        self._staged_tags = _IdentityWeakMap()

    def set_host_weight(self, param: Any, host_weight: Any) -> None:
        if host_weight is None:
            self._host_weights.pop(param, None)
        else:
            self._host_weights.set(param, host_weight)

    def get_host_weight(self, param: Any, default: Any = None) -> Any:
        val = self._host_weights.get(param, None)
        if val is not None:
            return val
        return _fallback_attr(param, "_zipsr_" + "host_weight", default)

    def clear_host_weight(self, param: Any) -> None:
        self._host_weights.pop(param, None)

    def set_logical_shape(self, param: Any, shape: tuple[int, ...] | None) -> None:
        if shape is None:
            self._logical_shapes.pop(param, None)
        else:
            self._logical_shapes.set(param, tuple(int(d) for d in shape))

    def get_logical_shape(self, param: Any, default: Any = None) -> tuple[int, ...] | None:
        val = self._logical_shapes.get(param, None)
        if val is not None:
            return tuple(int(d) for d in val)
        raw = _fallback_attr(param, "_zipsr_" + "logical_shape", default)
        if raw is None:
            return None
        return tuple(int(d) for d in raw)

    def clear_logical_shape(self, param: Any) -> None:
        self._logical_shapes.pop(param, None)

    def set_layer_pager(self, model: Any, pager: Any) -> None:
        if pager is None:
            self._layer_pagers.pop(model, None)
        else:
            self._layer_pagers.set(model, pager)

    def get_layer_pager(self, model: Any, default: Any = None) -> Any:
        val = self._layer_pagers.get(model, None)
        if val is not None:
            return val
        return _fallback_attr(model, "_zipsr_" + "layer_pager", default)

    def clear_layer_pager(self, model: Any, expected: Any = None) -> None:
        if expected is not None:
            cur = self._layer_pagers.get(model, None)
            if cur is not expected:
                return
        self._layer_pagers.pop(model, None)

    def set_expert_pager(self, model: Any, pager: Any) -> None:
        if pager is None:
            self._expert_pagers.pop(model, None)
        else:
            self._expert_pagers.set(model, pager)

    def get_expert_pager(self, model: Any, default: Any = None) -> Any:
        val = self._expert_pagers.get(model, None)
        if val is not None:
            return val
        return _fallback_attr(model, "_zipsr_" + "expert_pager", default)

    def clear_expert_pager(self, model: Any, expected: Any = None) -> None:
        if expected is not None:
            cur = self._expert_pagers.get(model, None)
            if cur is not expected:
                return
        self._expert_pagers.pop(model, None)

    def set_cached_fp8(self, module: Any, pair: tuple[Any, Any] | None) -> None:
        if pair is None:
            self._cached_fp8.pop(module, None)
        else:
            self._cached_fp8.set(module, pair)

    def get_cached_fp8(self, module: Any, default: Any = None) -> Any:
        val = self._cached_fp8.get(module, None)
        if val is not None:
            return val
        return _fallback_attr(module, "_zipsr_" + "cached_fp8", default)

    def clear_cached_fp8(self, module: Any) -> None:
        self._cached_fp8.pop(module, None)

    def set_step_provider(self, tensor: Any, fn: Callable[[], int] | None) -> None:
        if fn is None:
            self._step_providers.pop(tensor, None)
        else:
            self._step_providers.set(tensor, fn)

    def get_step_provider(self, tensor: Any) -> Callable[[], int] | None:
        val = self._step_providers.get(tensor, None)
        if val is not None:
            return val
        return _fallback_attr(tensor, "_zipsr_" + "get_step", None)

    def clear_step_provider(self, tensor: Any) -> None:
        self._step_providers.pop(tensor, None)

    def stage_param_tags(self, param: Any, tags: StagedParamTags) -> None:
        self._staged_tags.set(param, tags)

    def get_staged_param_tags(self, param: Any) -> StagedParamTags | None:
        val = self._staged_tags.get(param, None)
        if isinstance(val, StagedParamTags):
            return val
        legacy_name = _fallback_attr(param, "_zipsr_" + "param_name", None)
        if legacy_name is not None:
            return StagedParamTags(
                name=str(legacy_name),
                is_emb=bool(_fallback_attr(param, "_zipsr_" + "is_emb", False)),
                is_norm=bool(_fallback_attr(param, "_zipsr_" + "is_norm", False)),
                is_conv=bool(_fallback_attr(param, "_zipsr_" + "is_conv", False)),
                is_moe_grouped=bool(_fallback_attr(param, "_zipsr_" + "is_moe_grouped", False)),
            )
        return None

    def clear_staged_param_tags(self, param: Any) -> None:
        self._staged_tags.pop(param, None)


_REGISTRY = RuntimeAttachmentRegistry()

set_host_weight = _REGISTRY.set_host_weight
get_host_weight = _REGISTRY.get_host_weight
clear_host_weight = _REGISTRY.clear_host_weight
set_logical_shape = _REGISTRY.set_logical_shape
get_logical_shape = _REGISTRY.get_logical_shape
clear_logical_shape = _REGISTRY.clear_logical_shape
set_layer_pager = _REGISTRY.set_layer_pager
get_layer_pager = _REGISTRY.get_layer_pager
clear_layer_pager = _REGISTRY.clear_layer_pager
set_expert_pager = _REGISTRY.set_expert_pager
get_expert_pager = _REGISTRY.get_expert_pager
clear_expert_pager = _REGISTRY.clear_expert_pager
set_cached_fp8 = _REGISTRY.set_cached_fp8
get_cached_fp8 = _REGISTRY.get_cached_fp8
clear_cached_fp8 = _REGISTRY.clear_cached_fp8
set_step_provider = _REGISTRY.set_step_provider
get_step_provider = _REGISTRY.get_step_provider
clear_step_provider = _REGISTRY.clear_step_provider
stage_param_tags = _REGISTRY.stage_param_tags
get_staged_param_tags = _REGISTRY.get_staged_param_tags
clear_staged_param_tags = _REGISTRY.clear_staged_param_tags


def register_param_names_in_groups(
    param_groups: Iterable[dict[str, Any]],
    id_to_name: Mapping[int, str] | None = None,
) -> int:
    """Populate `param_names` aligned with `group['params']` inside `param_groups`."""
    total = 0
    lookup = id_to_name or {}
    for group in param_groups:
        params = list(group.get("params", ()))
        existing = list(group.get("param_names", ()))
        if len(existing) == len(params):
            names = [
                str(existing[i]) if existing[i] else str(lookup.get(id(p), ""))
                for i, p in enumerate(params)
            ]
        else:
            names = [str(lookup.get(id(p), "")) for p in params]
        group["param_names"] = names
        total += sum(1 for nm in names if nm)
    return total


def _iter_groups(opt_or_group: Any) -> Iterable[Mapping[str, Any]]:
    if opt_or_group is None:
        return ()
    if isinstance(opt_or_group, Mapping):
        return (opt_or_group,)
    pgs = getattr(opt_or_group, "param_groups", None)
    if pgs is None:
        return ()
    return pgs


def get_param_name(param: Any, opt_or_group: Any = None) -> str:
    """Resolve canonical parameter FQN from `param_groups`, falling back read-only."""
    pid = id(param)
    for grp in _iter_groups(opt_or_group):
        params = grp.get("params", ())
        names = grp.get("param_names")
        if names is None:
            continue
        for p, nm in zip(params, names, strict=False):
            if p is param or id(p) == pid:
                if nm:
                    return str(nm)
                break
    staged = get_staged_param_tags(param)
    if staged is not None and staged.name:
        return staged.name
    legacy = _fallback_attr(param, "_zipsr_" + "name", "")
    return str(legacy) if legacy else ""


def get_param_role_flags(param: Any, opt_or_group: Any = None) -> dict[str, bool]:
    """Read immutable policy role flags for `param` from its owning `param_group`."""
    pid = id(param)
    for grp in _iter_groups(opt_or_group):
        for p in grp.get("params", ()):
            if p is param or id(p) == pid:
                return {
                    "zipsr_emb": bool(grp.get("zipsr_emb", False)),
                    "zipsr_norm": bool(grp.get("zipsr_norm", False)),
                    "fp32_state": bool(grp.get("fp32_state", False)),
                    "cautious_exempt": bool(grp.get("cautious_exempt", False)),
                    "is_moe_grouped": bool(grp.get("is_moe_grouped", False)),
                }
    staged = get_staged_param_tags(param)
    if staged is not None:
        return {
            "zipsr_emb": bool(staged.is_emb),
            "zipsr_norm": bool(staged.is_norm),
            "fp32_state": bool(staged.is_emb or staged.is_norm or staged.is_conv),
            "cautious_exempt": bool(staged.is_emb or staged.is_norm or staged.is_conv),
            "is_moe_grouped": bool(staged.is_moe_grouped),
        }
    return {
        "zipsr_emb": False,
        "zipsr_norm": False,
        "fp32_state": False,
        "cautious_exempt": False,
        "is_moe_grouped": False,
    }


__all__ = [
    "RuntimeAttachmentRegistry",
    "StagedParamTags",
    "clear_cached_fp8",
    "clear_expert_pager",
    "clear_host_weight",
    "clear_layer_pager",
    "clear_logical_shape",
    "clear_staged_param_tags",
    "clear_step_provider",
    "get_cached_fp8",
    "get_expert_pager",
    "get_host_weight",
    "get_layer_pager",
    "get_logical_shape",
    "get_param_name",
    "get_param_role_flags",
    "get_staged_param_tags",
    "get_step_provider",
    "register_param_names_in_groups",
    "set_cached_fp8",
    "set_expert_pager",
    "set_host_weight",
    "set_layer_pager",
    "set_logical_shape",
    "set_step_provider",
    "stage_param_tags",
]
