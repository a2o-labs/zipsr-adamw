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
"""CPU unit tests for v0.2.3 Wave 3 (5 presets + RLVR champion, 4 adapters, 20-dep probe)."""

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw import PRESET_CONFIGS, build_zipsr_preset
from zipsr_adamw.integrations import (
    DiffusersHostEMAAdapter,
    LeRobotHostEMA,
    ZipSRLeRobotOptimizer,
    ZipSRMultimodalOptimizerCallback,
    build_diffusers_zipsr_bundle,
    build_llamafactory_zipsr_optimizer,
    tag_lerobot_policy_for_zipsr,
    unfreeze_llamafactory_stage,
)
from zipsr_adamw.integrations.lerobot import _build_lerobot_optimizer_from_params
from zipsr_adamw.integrations.llamafactory import register_llamafactory_v1_plugin
from zipsr_adamw.integrations.ms_swift import register_ms_swift_optimizer


class _MiniVLA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = nn.Linear(128, 128, bias=False)
        self.language_model = nn.Linear(128, 128, bias=False)
        self.action_in_proj = nn.Linear(7, 128, bias=False)
        self.action_out_proj = nn.Linear(128, 7, bias=False)


class _MiniVLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = nn.Linear(64, 64, bias=False)
        self.multi_modal_projector = nn.Linear(64, 64, bias=False)
        self.embed_tokens = nn.Embedding(256, 64)
        self.language_model = nn.Linear(64, 64, bias=False)


def test_wave3_exports_and_all_five_presets_plus_rlvr_champion() -> None:
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    assert "PRESET_CONFIGS" in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, "PRESET_CONFIGS")
    assert "build_zipsr_preset" in zipsr_adamw.__all__
    assert set(PRESET_CONFIGS.keys()) == {
        "vla_finetune",
        "diffusion_flow",
        "looped_tied",
        "world_model_jepa",
        "vlm_multistage",
        "llm_rlvr",
        "sft_low_forget",
        "moe_agent_posttrain",
    }

    # Champion RLVR defaults preserved verbatim on llm_rlvr and "rlvr" alias.
    for name in ("llm_rlvr", "rlvr"):
        m = nn.Sequential(nn.Embedding(128, 128), nn.Linear(128, 128, bias=False))
        b = build_zipsr_preset(m, name, lr=1e-4, cast_2d_to_bf16=False, use_triton=False)
        assert b.optimizer.mode == "bf16_int8_kahan"
        assert b.optimizer.use_cautious is False
        assert b.optimizer.emb_state_mode == "row_v_int8_m"
        assert b.ema is None
        assert b.target_ema_handle is None

    # All rowv aliases accepted directly without NotImplementedError.
    for alias in ("row_v_int8_m", "row_v_fp32_m_int8", "row_fp32_v_int8_m"):
        m_a = nn.Sequential(nn.Embedding(128, 128), nn.Linear(128, 128, bias=False))
        b_a = build_zipsr_preset(
            m_a, "vla_finetune", emb_state_mode=alias, cast_2d_to_bf16=False, use_triton=False
        )
        assert b_a.optimizer.emb_state_mode == "row_v_int8_m"
        if b_a.ema is not None:
            b_a.ema.close()

    # vla_finetune: differential 0.1x LR + diffusers_power HostPolyakEMA.
    vla = _MiniVLA()
    bv = build_zipsr_preset(
        vla,
        "vla_finetune",
        lr=1e-4,
        cast_2d_to_bf16=False,
        use_triton=False,
        ema_kwargs={"async_cpu_thread": False},
    )
    assert bv.optimizer.mode == "bf16_int8_kahan"
    assert bv.ema is not None and bv.ema.decay_schedule == "diffusers_power"
    vt_lrs = {
        g["lr"]
        for g in bv.optimizer.param_groups
        if id(vla.vision_tower.weight) in {id(p) for p in g["params"]}
    }
    act_lrs = {
        g["lr"]
        for g in bv.optimizer.param_groups
        if id(vla.action_out_proj.weight) in {id(p) for p in g["params"]}
    }
    assert len(vt_lrs) == 1 and next(iter(vt_lrs)) == pytest.approx(1e-5)
    assert len(act_lrs) == 1 and next(iter(act_lrs)) == pytest.approx(1e-4)
    bv.ema.close()

    # world_model_jepa: attaches Target-Encoder EMA epilogue when target_encoder given.
    stu = nn.Sequential(nn.Linear(64, 64, bias=False).to(torch.bfloat16))
    tgt = copy.deepcopy(stu)
    for p in tgt.parameters():
        p.requires_grad_(False)
    bw = build_zipsr_preset(
        stu, "world_model_jepa", target_encoder=tgt, lr=1e-4, cast_2d_to_bf16=False
    )
    assert bw.optimizer.mode == "bf16_sr_noeco"
    assert bw.target_ema_handle is not None
    assert bw.target_ema_handle.get_tau() == pytest.approx(0.996)
    bw.target_ema_handle.detach()

    # vlm_multistage: optional EMA + differential LR.
    vlm = _MiniVLM()
    bl = build_zipsr_preset(
        vlm,
        "vlm_multistage",
        lr=1e-4,
        enable_ema=True,
        cast_2d_to_bf16=False,
        use_triton=False,
        ema_kwargs={"async_cpu_thread": False},
    )
    assert bl.optimizer.mode == "bf16_sr_noeco"
    assert bl.ema is not None and bl.ema.decay == pytest.approx(0.999)
    bl.ema.close()

    with pytest.raises(ValueError, match="Unsupported preset"):
        build_zipsr_preset(vlm, "unknown_preset")


def test_diffusers_bundle_and_ema_adapter_store_copy_restore() -> None:
    transformer = nn.Sequential(nn.Linear(32, 32, bias=False))
    frozen_bad = nn.Linear(8, 8)
    with pytest.raises(ValueError, match="frozen_modules"):
        build_diffusers_zipsr_bundle(transformer, frozen_modules=(frozen_bad,))

    frozen_ok = nn.Linear(8, 8)
    frozen_ok.requires_grad_(False)
    with torch.no_grad():
        transformer[0].weight.fill_(1.0)
    db = build_diffusers_zipsr_bundle(
        transformer,
        frozen_modules=(frozen_ok,),
        lr=1e-4,
        update_every=1,
        cast_2d_to_bf16=False,
        use_triton=False,
        ema_kwargs={"async_cpu_thread": False},
    )
    assert isinstance(db.ema, DiffusersHostEMAAdapter)
    assert db.ema.report_memory_bytes()["gpu_persistent_bytes"] == 0
    for _ in range(3):
        with torch.no_grad():
            transformer[0].weight.add_(1.0)
        db.ema.step()
    live_val = float(transformer[0].weight[0, 0].item())
    db.ema.store()
    db.ema.copy_to()
    ema_val = float(transformer[0].weight[0, 0].item())
    assert ema_val < live_val
    db.ema.restore()
    assert float(transformer[0].weight[0, 0].item()) == pytest.approx(live_val)
    db.ema.close()


def test_lerobot_safetensors_pure_tensor_state_dict_and_host_ema(tmp_path: Path) -> None:
    policy = _MiniVLA()
    tagged = tag_lerobot_policy_for_zipsr(policy)
    assert tagged == 4
    named_dict = dict(policy.named_parameters())
    opt = _build_lerobot_optimizer_from_params(
        named_dict, lr=1e-4, mode="bf16_int8_kahan", vlm_lr_scale=0.1, use_triton=False
    )
    assert isinstance(opt, ZipSRLeRobotOptimizer)
    for p in policy.parameters():
        p.grad = torch.randn_like(p)
    opt.step()

    sd = opt.state_dict()
    assert "zipsr_meta" not in sd
    assert "_zipsr_meta_json" in sd["param_groups"][0]
    # Every value inside state[pid] MUST be a pure torch.Tensor (safetensors safe!).
    assert sd["state"]
    for pid, st in sd["state"].items():
        for k, v in st.items():
            assert isinstance(v, torch.Tensor), (
                f"state[{pid}][{k}] is {type(v).__name__}, not Tensor"
            )

    # Full reload round-trip preserves Schema v2 validation and tensor state.
    opt_fresh = _build_lerobot_optimizer_from_params(
        dict(policy.named_parameters()),
        lr=1e-4,
        mode="bf16_int8_kahan",
        vlm_lr_scale=0.1,
        use_triton=False,
    )
    opt_fresh.load_state_dict(sd)
    assert "_zipsr_meta_json" not in opt_fresh.param_groups[0]
    assert len(opt_fresh.state) == len(opt.state)

    # LeRobotHostEMA save_pretrained / from_pretrained round-trip (weights_only=True).
    ema = LeRobotHostEMA(policy, mode="edm2_power", sigma_rel=0.10, update_every=1)
    ema.update(step=1)
    saved_dir = tmp_path / "lerobot_ema"
    ema.save_pretrained(saved_dir)
    ema2 = LeRobotHostEMA.from_pretrained(saved_dir, policy)
    assert ema2.report_memory_bytes()["gpu_persistent_bytes"] == 0
    assert ema2._ema.sigma_rel == pytest.approx(0.10)
    ema2.close()


def _assert_recursive_dict_keys_equal(target: Any, source: Any) -> None:
    """Mirror LeRobot's strict recursive key check in deserialize_json_into_object."""
    if isinstance(target, dict) and isinstance(source, dict):
        assert set(target.keys()) == set(source.keys()), (
            f"Dictionary keys do not match: {sorted(target.keys())} vs {sorted(source.keys())}"
        )
        for k in target:
            _assert_recursive_dict_keys_equal(target[k], source[k])


@pytest.mark.parametrize("mode", ["bf16_sr_noeco", "bf16_int8_kahan"])
def test_lerobot_strict_param_group_keys_and_legacy_v025_resume(mode: str) -> None:
    def _make_pair() -> tuple[_MiniVLA, ZipSRLeRobotOptimizer]:
        torch.manual_seed(17)
        m = _MiniVLA()
        tag_lerobot_policy_for_zipsr(m)
        o = _build_lerobot_optimizer_from_params(
            dict(m.named_parameters()),
            lr=1e-4,
            mode=mode,
            vlm_lr_scale=0.1,
            use_triton=False,
        )
        assert isinstance(o, ZipSRLeRobotOptimizer)
        return m, o

    policy, opt = _make_pair()
    fresh_policy, opt_fresh = _make_pair()
    fresh_sd = opt_fresh.state_dict()

    for p in policy.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    stepped_sd = opt.state_dict()

    # Dynamic key maps must stay folded inside `_zipsr_meta_json`, never added to param_groups[0].
    for g in stepped_sd["param_groups"]:
        assert "_zipsr_tuple_keys" not in g
        assert "_zipsr_scalar_keys" not in g
        assert "_zipsr_float_keys" not in g
    assert "_zipsr_meta_json" in fresh_sd["param_groups"][0]
    assert "_zipsr_meta_json" in stepped_sd["param_groups"][0]
    _assert_recursive_dict_keys_equal(
        {"param_groups": fresh_sd["param_groups"]},
        {"param_groups": stepped_sd["param_groups"]},
    )

    opt_fresh.load_state_dict(stepped_sd)
    with torch.no_grad():
        for p_dst, p_src in zip(fresh_policy.parameters(), policy.parameters(), strict=True):
            p_dst.copy_(p_src)
    # Identical next step after resume.
    grads = [torch.randn_like(p) for p in policy.parameters()]
    for p, fp, g in zip(policy.parameters(), fresh_policy.parameters(), grads, strict=True):
        p.grad = g.clone()
        fp.grad = g.clone()
    opt.step()
    opt_fresh.step()
    for p, fp in zip(policy.parameters(), fresh_policy.parameters(), strict=True):
        assert torch.equal(p, fp)

    # Backward compatibility: accept legacy v0.2.3-v0.2.5 top-level key maps on param_groups[0].
    import copy
    import json

    legacy_sd = copy.deepcopy(stepped_sd)
    env = json.loads(legacy_sd["param_groups"][0]["_zipsr_meta_json"])
    for key in ("_zipsr_tuple_keys", "_zipsr_scalar_keys", "_zipsr_float_keys"):
        if key in env:
            legacy_sd["param_groups"][0][key] = env.pop(key)
    legacy_sd["param_groups"][0]["_zipsr_meta_json"] = json.dumps(env, sort_keys=True)
    _, opt_legacy = _make_pair()
    opt_legacy.load_state_dict(legacy_sd)
    assert len(opt_legacy.state) == len(opt.state)
    assert "_zipsr_scalar_keys" not in opt_legacy.param_groups[0]
    assert "_zipsr_tuple_keys" not in opt_legacy.param_groups[0]
    assert "_zipsr_float_keys" not in opt_legacy.param_groups[0]


def test_llamafactory_and_ms_swift_adapters_with_peft_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vlm = _MiniVLM()
    vlm.vision_tower.requires_grad_(False)
    args = types.SimpleNamespace(
        learning_rate=1e-4,
        weight_decay=0.01,
        gradient_accumulation_steps=1,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        vit_lr=1e-5,
        aligner_lr=5e-5,
    )
    opt_lf = build_llamafactory_zipsr_optimizer(
        vlm,
        args,
        vision_tower_lr=2e-5,
        mm_projector_lr=5e-5,
        dynamic_resolution=True,
        cast_2d_to_bf16=False,
        use_triton=False,
    )
    assert not hasattr(opt_lf, "_zipsr_dynamic_resolution")
    assert opt_lf.defaults["capturable"] is False
    proj_lrs = {
        g["lr"]
        for g in opt_lf.param_groups
        if id(vlm.multi_modal_projector.weight) in {id(p) for p in g["params"]}
    }
    assert len(proj_lrs) == 1 and next(iter(proj_lrs)) == pytest.approx(5e-5)

    new_groups = unfreeze_llamafactory_stage(
        vlm, "vision_tower", opt_lf, lr=2e-5, cast_2d_to_bf16=False
    )
    assert new_groups and vlm.vision_tower.weight.requires_grad

    # Lazy LLaMA-Factory v1 plugin registration via mocked module (no hard dep).
    registered: dict[str, Any] = {}

    class _FakePlugin:
        def __init__(self, name: str) -> None:
            self.name = name

        def register(self) -> Any:
            def _dec(fn: Any) -> Any:
                registered[self.name] = fn
                return fn

            return _dec

    fake_lf_mod = types.ModuleType("llamafactory.v1.plugins.trainer_plugins.optimizers.optimizer")
    fake_lf_mod.OptimizerPlugin = _FakePlugin  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "llamafactory.v1.plugins.trainer_plugins.optimizers.optimizer", fake_lf_mod
    )
    register_llamafactory_v1_plugin("zipsr")
    assert "zipsr" in registered

    # ms-swift callback with PEFT base_model.model. prefix & model_meta.model_arch.
    class _PeftVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = _MiniVLM()
            self.model_meta = types.SimpleNamespace(
                model_arch=types.SimpleNamespace(
                    vision_tower=["vision_tower"], aligner=["multi_modal_projector"]
                )
            )

    pvlm = _PeftVLM()
    cb = ZipSRMultimodalOptimizerCallback(args, cast_2d_to_bf16=False, use_triton=False)
    opt_sw = cb.create_optimizer(pvlm)
    sw_vit_lrs = {
        g["lr"]
        for g in opt_sw.param_groups
        if id(pvlm.base_model.model.vision_tower.weight) in {id(p) for p in g["params"]}
    }
    sw_al_lrs = {
        g["lr"]
        for g in opt_sw.param_groups
        if id(pvlm.base_model.model.multi_modal_projector.weight) in {id(p) for p in g["params"]}
    }
    assert len(sw_vit_lrs) == 1 and next(iter(sw_vit_lrs)) == pytest.approx(1e-5)
    assert len(sw_al_lrs) == 1 and next(iter(sw_al_lrs)) == pytest.approx(5e-5)

    fake_swift_mod = types.ModuleType("swift.optimizers.mapping")
    fake_swift_mod.optimizers_map = {}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swift.optimizers.mapping", fake_swift_mod)
    register_ms_swift_optimizer("zipsr")
    assert fake_swift_mod.optimizers_map["zipsr"] is ZipSRMultimodalOptimizerCallback


def test_lerobot_tagged_params_build_and_map_device_roundtrip() -> None:
    policy = _MiniVLA()
    tag_lerobot_policy_for_zipsr(policy)
    opt = _build_lerobot_optimizer_from_params(policy.parameters(), lr=1e-4, use_triton=False)
    for p in policy.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    sd = opt.state_dict()
    opt.load_state_dict(sd, _map_device=torch.device("cpu"))
    assert len(opt.state) > 0
