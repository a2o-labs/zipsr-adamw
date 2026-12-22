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
"""CPU unit tests for LlamaFactory v1 dict-like `PluginConfig` and legacy HF args."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.llamafactory import (
    build_llamafactory_zipsr_optimizer,
    register_llamafactory_v1_plugin,
    unfreeze_llamafactory_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TinyVLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = nn.Linear(128, 128, bias=False)
        self.mm_projector = nn.Linear(128, 128, bias=False)
        self.lm_layer = nn.Linear(128, 128, bias=False)


def _group_lr_for(opt: Any, target: nn.Parameter) -> float:
    for grp in opt.param_groups:
        if any(p is target for p in grp["params"]):
            return float(grp["lr"])
    raise AssertionError("Parameter not found in optimizer.param_groups")


def test_llamafactory_v1_plugin_config_mapping_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: dict[str, Any] = {}

    class _FakeOptimizerPlugin:
        def __init__(self, name: str) -> None:
            self.name = name

        def register(self) -> Any:
            def _decorator(fn: Any) -> Any:
                registry[self.name] = fn
                return fn

            return _decorator

    lf_pkg = types.ModuleType("llamafactory")
    lf_v1 = types.ModuleType("llamafactory.v1")
    lf_plugins = types.ModuleType("llamafactory.v1.plugins")
    lf_tplugins = types.ModuleType("llamafactory.v1.plugins.trainer_plugins")
    lf_opts = types.ModuleType("llamafactory.v1.plugins.trainer_plugins.optimizers")
    lf_opt_mod = types.ModuleType("llamafactory.v1.plugins.trainer_plugins.optimizers.optimizer")
    lf_opt_mod.OptimizerPlugin = _FakeOptimizerPlugin  # type: ignore[attr-defined]
    for mod_name, mod_obj in (
        ("llamafactory", lf_pkg),
        ("llamafactory.v1", lf_v1),
        ("llamafactory.v1.plugins", lf_plugins),
        ("llamafactory.v1.plugins.trainer_plugins", lf_tplugins),
        ("llamafactory.v1.plugins.trainer_plugins.optimizers", lf_opts),
        ("llamafactory.v1.plugins.trainer_plugins.optimizers.optimizer", lf_opt_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    builder = register_llamafactory_v1_plugin("zipsr_adamw")
    assert registry["zipsr_adamw"] is builder

    model = _TinyVLM().to(dtype=torch.bfloat16)
    opt_default = builder(model, {})
    assert not hasattr(opt_default, "_zipsr_dynamic_resolution")
    assert _group_lr_for(opt_default, model.lm_layer.weight) == pytest.approx(1e-3)
    assert opt_default.defaults["betas"] == (0.9, 0.999)
    assert opt_default.defaults["capturable"] is False

    opt_cfg = builder(
        model,
        {
            "optimizer": "zipsr_adamw",
            "name": "zipsr_adamw",
            "lr": 3e-4,
            "weight_decay": 0.05,
            "betas": (0.85, 0.98),
            "eps": 1e-7,
            "vision_tower_lr": 1e-5,
            "mm_projector_lr": 5e-5,
            "mode": "bf16_int8_kahan",
            "use_cautious": False,
        },
    )
    assert _group_lr_for(opt_cfg, model.lm_layer.weight) == pytest.approx(3e-4)
    assert _group_lr_for(opt_cfg, model.vision_tower.weight) == pytest.approx(1e-5)
    assert _group_lr_for(opt_cfg, model.mm_projector.weight) == pytest.approx(5e-5)
    assert opt_cfg.defaults["weight_decay"] == pytest.approx(0.05)
    assert opt_cfg.defaults["betas"] == (0.85, 0.98)
    assert opt_cfg.defaults["eps"] == pytest.approx(1e-7)
    assert opt_cfg.mode == "bf16_int8_kahan"
    assert opt_cfg.use_cautious is False

    # Confirm explicit dynamic_resolution=False allows capturable=True override.
    opt_cap = build_llamafactory_zipsr_optimizer(
        model,
        {"lr": 2e-4, "dynamic_resolution": False},
        capturable=True,
    )
    assert opt_cap.defaults["capturable"] is True


def test_llamafactory_legacy_training_args_and_unfreeze_iterable() -> None:
    model = _TinyVLM().to(dtype=torch.bfloat16)
    model.vision_tower.weight.requires_grad_(False)
    args = SimpleNamespace(
        learning_rate=4e-5,
        weight_decay=0.02,
        adam_beta1=0.91,
        adam_beta2=0.97,
        adam_epsilon=1e-6,
        gradient_accumulation_steps=2,
    )
    opt = build_llamafactory_zipsr_optimizer(model, args, mm_projector_lr=8e-5)
    assert not hasattr(opt, "_zipsr_dynamic_resolution")
    assert _group_lr_for(opt, model.lm_layer.weight) == pytest.approx(4e-5)
    assert _group_lr_for(opt, model.mm_projector.weight) == pytest.approx(8e-5)
    assert opt.defaults["betas"] == (0.91, 0.97)
    assert opt.defaults["eps"] == pytest.approx(1e-6)

    added = unfreeze_llamafactory_stage(
        model,
        [model.vision_tower.weight],
        opt,
        lr=1.5e-5,
    )
    assert len(added) == 1
    assert model.vision_tower.weight.requires_grad is True
    assert _group_lr_for(opt, model.vision_tower.weight) == pytest.approx(1.5e-5)


def test_llamafactory_zero_eager_import() -> None:
    probe = (
        "import sys;"
        f"sys.path[:0] = [{str(REPO_ROOT / 'src')!r}];"
        "import zipsr_adamw.integrations.llamafactory as lf;"
        "assert 'llamafactory' not in sys.modules;"
        "assert callable(lf.register_llamafactory_v1_plugin);"
        "print('LF_LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LF_LAZY_OK" in proc.stdout
