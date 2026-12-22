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
"""Focused Wave 1 (R3) unit tests for `ZipSRPlugin`, `GradPipeline`, and zero monkey-patches."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.anchor import HostAnchorW0
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.core.plugin import (
    ParamStepStats,
    StepContext,
    StepControllerProtocol,
    ZipSRPlugin,
)
from zipsr_adamw.core.runtime_meta import get_param_name, get_param_role_flags
from zipsr_adamw.distributed.ddp_controller import DDPTransientFP32GradController
from zipsr_adamw.distributed.replica_patrol import HSDPReplicaHashPatrol
from zipsr_adamw.ema import HostPolyakEMA
from zipsr_adamw.integrations.verl import tag_verl_model_for_zipsr
from zipsr_adamw.monitor import ZipSRMonitor
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime.fp8_cache import FP8EpilogueTarget
from zipsr_adamw.runtime.grad_pipeline import GradPipeline
from zipsr_adamw.runtime.target_ema import attach_target_encoder_ema_epilogue


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 32)
        self.norm = nn.LayerNorm(32)
        self.proj = nn.Linear(32, 32, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(self.embed_tokens(ids)))


class _RecordingPlugin:
    def __init__(self, name: str = "recorder") -> None:
        self.name = name
        self.events: list[tuple[str, int | None]] = []
        self.count = 0

    def on_attach(self, optimizer: Any) -> None:
        del optimizer
        self.events.append(("attach", None))

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer
        self.events.append(("pre", step_ctx.step))

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats
        self.events.append(("param", None))

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer
        self.count += 1
        self.events.append(("post", step_ctx.step))

    def state_dict(self) -> dict[str, Any]:
        return {"count": self.count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.count = int(state["count"])

    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        self.events.append(("detach", None))


def test_public_all_invariant_and_compat_exports() -> None:
    assert len(zipsr_adamw.__all__) == 14
    assert zipsr_adamw.ZipSRPlugin is ZipSRPlugin
    assert zipsr_adamw.GradPipeline is GradPipeline


def test_plugin_lifecycle_replacement_and_type_guard() -> None:
    model = _TinyModel()
    opt = ZipSRAdamW(model, lr=1e-3, use_triton=False)

    with pytest.raises(TypeError, match="ZipSRPlugin"):
        opt.register_plugin(object())  # type: ignore[arg-type]

    p1 = _RecordingPlugin("recorder")
    p2 = _RecordingPlugin("recorder")
    opt.register_plugin(p1)
    assert opt.get_plugin("recorder") is p1

    ids = torch.randint(0, 32, (2, 4))
    loss = model(ids).pow(2).mean()
    loss.backward()
    opt.step()

    assert p1.events == [("attach", None), ("pre", 1), ("post", 1)]
    sd = p1.state_dict()
    assert sd == {"count": 1}
    p2.load_state_dict(sd)
    assert p2.count == 1

    # Replacing same name detaches previous plugin before attaching replacement.
    opt.register_plugin(p2)
    assert ("detach", None) in p1.events
    assert opt.get_plugin("recorder") is p2

    removed = opt.unregister_plugin("recorder")
    assert removed is p2
    assert opt.get_plugin("recorder") is None
    assert p2.events == [("attach", None), ("detach", None)]


def test_all_six_runtime_extensions_satisfy_zipsr_plugin() -> None:
    student = _TinyModel()
    target = copy.deepcopy(student)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = ZipSRAdamW(student, lr=1e-3, use_triton=False)

    anchor = HostAnchorW0(student, pull_every=2, anchor_2d_only=True)
    ema = HostPolyakEMA(student, update_every=1, async_cpu_thread=False)
    patrol = HSDPReplicaHashPatrol(patrol_interval=2)
    monitor = ZipSRMonitor(device="cpu", flush_every=2)
    fp8_tgt = FP8EpilogueTarget(param=student.proj.weight, mode="mxfp8_ue8m0_rowwise")
    tgt_ema = attach_target_encoder_ema_epilogue(student, target, opt, tau=0.99)

    try:
        for ext in (anchor, ema, patrol, monitor, fp8_tgt, tgt_ema):
            assert isinstance(ext, ZipSRPlugin), f"{type(ext).__name__} failed ZipSRPlugin check"
            sd = ext.state_dict()
            assert isinstance(sd, dict)
            ext.load_state_dict(sd)
            opt.register_plugin(ext)
            assert opt.get_plugin(ext.name) is ext

        # Smoke one full eager step across all 6 plugins.
        ids = torch.randint(0, 32, (2, 4))
        student(ids).pow(2).mean().backward()
        opt.step()

        for ext in (anchor, ema, patrol, monitor, fp8_tgt, tgt_ema):
            opt.unregister_plugin(ext.name)
    finally:
        anchor.close()
        ema.close()
        patrol.close()
        tgt_ema.detach()


def test_grad_pipeline_dispatch_conflicts_and_context_cleanup() -> None:
    # Invalid combinations and arguments.
    m0 = _TinyModel()
    o0 = ZipSRAdamW(m0, lr=1e-3, use_triton=False)
    with pytest.raises(ValueError, match="accum_mode"):
        GradPipeline(m0, o0, accum_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dist_mode"):
        GradPipeline(m0, o0, dist_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grad_accum_steps"):
        GradPipeline(m0, o0, grad_accum_steps=0)
    with pytest.raises(ValueError, match="incompatible with dist_mode='ddp'"):
        GradPipeline(m0, o0, accum_mode="step_in_backward", dist_mode="ddp", max_grad_norm=None)
    with pytest.raises(ValueError, match="not supported for dist_mode='fsdp2'"):
        GradPipeline(m0, o0, accum_mode="transient_fp32", dist_mode="fsdp2")
    with pytest.raises(ValueError, match="global max_grad_norm"):
        GradPipeline(m0, o0, accum_mode="step_in_backward", dist_mode="single", max_grad_norm=1.0)

    # Single-device dispatch modes.
    for accum_mode, want_transient, want_sib in (
        ("native", False, False),
        ("transient_fp32", True, False),
        ("step_in_backward", False, True),
    ):
        m = _TinyModel()
        o = ZipSRAdamW(m, lr=1e-3, use_triton=False)
        max_gn = None if want_sib else 1.0
        pp_clip = 1.0 if want_sib else None
        with GradPipeline(
            m,
            o,
            accum_mode=accum_mode,  # type: ignore[arg-type]
            dist_mode="single",
            grad_accum_steps=2,
            max_grad_norm=max_gn,
            per_param_clip_norm=pp_clip,
        ) as gp:
            assert isinstance(gp, StepControllerProtocol)
            assert isinstance(gp.backend, ZipsrEmb32StepController)
            assert gp.backend.use_transient_fp32_grad is want_transient
            assert gp.backend.step_in_backward is want_sib
            with pytest.raises(ValueError, match="_step_controller"):
                GradPipeline(m, o, accum_mode="native", dist_mode="single")
            calls: list[int] = []

            def _on_grad(_t: torch.Tensor, _c: list[int] = calls) -> None:
                _c.append(1)

            gp.register_post_accumulate_grad_hook(m.proj.weight, _on_grad)
            with gp.microstep_context(0):
                m(torch.randint(0, 32, (1, 4))).pow(2).mean().backward()
            assert len(calls) == 1
            gp.step()
        assert gp.detached is True
        assert o._step_controller is None
        # Hook must be detached after exiting context manager.
        m(torch.randint(0, 32, (1, 4))).pow(2).mean().backward()
        assert len(calls) == 1

    # DDP dispatch mode (duck-typed nn.Module without process group).
    m_ddp = _TinyModel()
    o_ddp = ZipSRAdamW(m_ddp, lr=1e-3, use_triton=False)
    with GradPipeline(
        m_ddp,
        o_ddp,
        accum_mode="transient_fp32",
        dist_mode="ddp",
        grad_accum_steps=2,
    ) as gp_ddp:
        assert isinstance(gp_ddp.backend, DDPTransientFP32GradController)
        assert o_ddp._step_controller is gp_ddp
    assert o_ddp._step_controller is None

    # FSDP2 native dispatch mode.
    m_f2 = _TinyModel()
    o_f2 = ZipSRAdamW(m_f2, lr=1e-3, use_triton=False)
    with GradPipeline(m_f2, o_f2, accum_mode="native", dist_mode="fsdp2") as gp_f2:
        assert isinstance(gp_f2.backend, ZipsrEmb32StepController)
    assert o_f2._step_controller is None


def test_zero_zipsr_attrs_and_metadata_survives_deepcopy_and_safetensors(tmp_path: Path) -> None:
    safetensors_torch = pytest.importorskip("safetensors.torch")

    model = _TinyModel()
    tag_verl_model_for_zipsr(model)

    for m in model.modules():
        assert not [k for k in vars(m) if k.startswith("_zipsr_")]
    for p in model.parameters():
        assert not [k for k in vars(p) if k.startswith("_zipsr_")]

    opt = ZipSRAdamW(model, lr=1e-3, use_triton=False)
    assert get_param_name(model.proj.weight, opt) == "proj.weight"
    assert get_param_role_flags(model.embed_tokens.weight, opt)["zipsr_emb"] is True
    assert get_param_role_flags(model.norm.weight, opt)["zipsr_norm"] is True

    # copy.deepcopy preserves param_groups policy metadata.
    pg_copy = copy.deepcopy(opt.param_groups)
    assert any("proj.weight" in g.get("param_names", []) for g in pg_copy)

    # One step + state_dict + safetensors save/load check: zero leaked _zipsr_* keys.
    ids = torch.randint(0, 32, (2, 4))
    model(ids).pow(2).mean().backward()
    opt.step()

    sd = opt.state_dict()
    for p_state in sd["state"].values():
        assert not [k for k in p_state if str(k).startswith("_zipsr_")]

    flat_tensors = {
        f"p{pid}.{k}": v.contiguous()
        for pid, p_state in sd["state"].items()
        for k, v in p_state.items()
        if isinstance(v, torch.Tensor)
    }
    st_path = tmp_path / "opt_state.safetensors"
    safetensors_torch.save_file(flat_tensors, str(st_path))
    reloaded = safetensors_torch.load_file(str(st_path))
    assert set(reloaded.keys()) == set(flat_tensors.keys())
    assert not [k for k in reloaded if "_zipsr_" in k]
