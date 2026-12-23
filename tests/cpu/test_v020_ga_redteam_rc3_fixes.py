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
"""CPU regression suite for all `v0.2.0` GA red-team blockers (`RT20RC3-01..03`, `05..10`)."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import zipsr_adamw
from zipsr_adamw.cli.calc import main as calc_main
from zipsr_adamw.cli.convert import _dequantize_zipsr_state_entry
from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.distributed.cpu_offload import CPUOffloadZipSR
from zipsr_adamw.distributed.expert_pager import ExpertPagedZipSR
from zipsr_adamw.distributed.layer_pager import LayerPagedZipSR
from zipsr_adamw.distributed.state_subclass import ZipSRState4Bit
from zipsr_adamw.integrations.axolotl import ZipSRAxolotlPlugin
from zipsr_adamw.integrations.megatrain import ZipSRHostOptimizer, attach_zipsr_to_megatrain
from zipsr_adamw.integrations.rlvr_sync import ZipSRWeightSync
from zipsr_adamw.integrations.trl import ZipSRTRLConfig, _create_zipsr_optimizer_for_trainer
from zipsr_adamw.runtime.builder import build_zipsr_adamw

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Block(nn.Module):
    def __init__(self, d_model: int = 64, ffn_dim: int = 128) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.q_proj(self.norm1(x))
        return x + self.down_proj(F.silu(self.gate_proj(x)))


class _MiniLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_Block(d_model, d_model * 2) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(ids)
        for lyr in self.layers:
            x = lyr(x)
        x = self.router(self.norm(x))
        return self.lm_head(x)


class _MiniMoEModule(nn.Module):
    def __init__(self, num_e: int = 4, d_model: int = 64, ffn_dim: int = 64) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(
            torch.randn(num_e, ffn_dim * 2, d_model, dtype=torch.bfloat16) * 0.02
        )
        self.down_proj = nn.Parameter(
            torch.randn(num_e, d_model, ffn_dim, dtype=torch.bfloat16) * 0.02
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return hidden_states


class _MiniMoEModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 64)
        self.layers = nn.ModuleList([_MiniMoEModule()])
        self.lm_head = nn.Linear(64, 32, bias=False)


def test_rt20rc3_01_sentinel_param_shape_roundtrip_and_convert(tmp_path: Path) -> None:
    torch.manual_seed(0)
    # 1. LayerPagedZipSR state_dict() / load_state_dict() / step() with (0,) sentinels.
    model = _MiniLM(vocab=64, d_model=64, n_layers=2)
    pager = LayerPagedZipSR(model, lr=1e-3, weight_decay=0.01, pin_memory=False, use_triton=False)
    ids = torch.randint(0, 64, (2, 4))
    model(ids).sum().backward()
    pager.step()

    opt_sd = pager.state_dict()
    for st in opt_sd["state"].values():
        if "param_shape" in st:
            assert tuple(st["param_shape"]) != (0,)
            assert all(int(d) > 0 for d in st["param_shape"])

    pager.load_state_dict(copy.deepcopy(opt_sd))
    model(ids).sum().backward()
    pager.step()

    # 2. convert.py treats (0,) sentinel as empty and falls back to --model-state (or raises without it).
    fake_m_q = torch.zeros(4096 // 2, dtype=torch.uint8)
    fake_m_sc = torch.ones(4096 // 128, dtype=torch.float32)
    sentinel_entry = {
        "step": 1,
        "param_shape": (0,),
        "m_q": fake_m_q,
        "m_scale": fake_m_sc,
        "v_q": fake_m_q,
        "v_scale": fake_m_sc,
    }
    with pytest.raises(ValueError, match="model-state"):
        _dequantize_zipsr_state_entry(sentinel_entry, fallback_shape=None)
    m_f32, v_f32, step, _k = _dequantize_zipsr_state_entry(sentinel_entry, fallback_shape=(64, 64))
    assert tuple(m_f32.shape) == (64, 64)
    assert tuple(v_f32.shape) == (64, 64)
    assert step == 1

    # 3. Full zipsr-convert to-adamw -> torch.optim.AdamW.step() on LayerPagedZipSR checkpoint.
    opt_pt = tmp_path / "layer_paged_opt.pt"
    out_pt = tmp_path / "adamw_opt.pt"
    model_pt = tmp_path / "model_sd.pt"
    torch.save(opt_sd, opt_pt)
    torch.save(model.state_dict(), model_pt)
    rc = convert_main(
        ["to-adamw", "--in", str(opt_pt), "--out", str(out_pt), "--model-state", str(model_pt)]
    )
    assert rc == 0
    adamw_sd = torch.load(out_pt, weights_only=False)
    model_live = _MiniLM(vocab=64, d_model=64, n_layers=2)
    named_live = dict(model_live.named_parameters())
    live_groups = [
        {
            "params": [named_live[nm] for nm in g["param_names"]],
            "lr": g["lr"],
            "weight_decay": g["weight_decay"],
        }
        for g in adamw_sd["param_groups"]
    ]
    adamw = torch.optim.AdamW(live_groups, lr=1e-3)
    adamw.load_state_dict(adamw_sd)
    model_live(ids).sum().backward()
    adamw.step()
    pager.detach_layer_hooks()

    # 4. ExpertPagedZipSR(weights_and_states) state_dict() / load_state_dict() roundtrip.
    moe = _MiniMoEModel()
    bundle = build_zipsr_adamw(
        moe,
        lr=1e-3,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        create_step_controller=False,
    )
    ep = ExpertPagedZipSR(
        bundle.optimizer, model=moe, page_mode="weights_and_states", pin_memory=False
    )
    ep._ensure_moe_host_state(moe.layers[0].gate_up_proj)
    ep_sd = ep.state_dict()
    for st in ep_sd["state"].values():
        if "param_shape" in st:
            assert tuple(st["param_shape"]) != (0,)
    ep.load_state_dict(copy.deepcopy(ep_sd))
    ep.detach_moe_hooks()


def test_rt20rc3_02_rlvr_sync_reads_layer_pager_host_weights_and_fails_closed() -> None:
    torch.manual_seed(1)
    model = _MiniLM(vocab=64, d_model=64, n_layers=2)
    pager = LayerPagedZipSR(model, lr=1e-3, pin_memory=False, use_triton=False)

    pushed: list[tuple[str, torch.Tensor]] = []

    class _MockEngine:
        def update_weights_from_tensor(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
            for k, t in named_tensors:
                pushed.append((k, t.detach().clone()))

    sync = ZipSRWeightSync(
        model,
        _MockEngine(),
        backend="sglang",
        transport="colocate_ipc",
        target_dtype=torch.bfloat16,
    )
    stats = sync.push_weights()
    assert stats["bytes_pushed"] > 0
    assert len(pushed) > 0
    pushed_map = dict(pushed)
    for name, p in model.named_parameters():
        if p in pager.host_weights:
            assert name in pushed_map
            hw = pager.host_weights[p]
            assert pushed_map[name].shape == hw.shape
            assert pushed_map[name].numel() > 0
            assert torch.equal(pushed_map[name], hw.to(torch.bfloat16))
        else:
            assert pushed_map[name].numel() > 0

    # Fail closed if a sentinel parameter is missing from host_weights.
    orphan = model.layers[0].q_proj.weight
    saved_hw = pager.host_weights.pop(orphan)
    try:
        with pytest.raises(RuntimeError, match="0-element sentinel"):
            sync.push_weights()
    finally:
        pager.host_weights[orphan] = saved_hw
    pager.detach_layer_hooks()


def test_rt20rc3_03_megatrain_protection_unnamed_guard_shared_storage_and_kahan() -> None:
    torch.manual_seed(2)
    model = _MiniLM(vocab=64, d_model=64, n_layers=2)
    decay_group = {
        "params": [
            model.embed_tokens.weight,
            model.lm_head.weight,
            model.router.weight,
            model.layers[0].q_proj.weight,
        ],
        "weight_decay": 0.1,
        "lr": 2e-3,
    }
    nodecay_group = {
        "params": [model.norm.weight, model.norm.bias],
        "weight_decay": 0.0,
        "lr": 1e-3,
    }
    opt = ZipSRHostOptimizer(
        [decay_group, nodecay_group], model=model, pin_memory=False, use_triton=False
    )
    # Emb32, lm_head, router stay FP32 with fp32_master & disable_cautious_mask flags.
    for protected in (model.embed_tokens.weight, model.lm_head.weight, model.router.weight):
        assert protected.dtype == torch.float32
        grp = next(g for g in opt.param_groups if any(p is protected for p in g["params"]))
        assert grp.get("fp32_master") is True
        assert grp.get("disable_cautious_mask") is True
    # Eligible trunk linear demoted to BF16.
    assert model.layers[0].q_proj.weight.dtype == torch.bfloat16

    # add_param_group respects protection rules too.
    extra_router = model.layers[1].q_proj.weight
    opt.add_param_group({"params": [extra_router], "weight_decay": 0.05})
    assert extra_router.dtype == torch.bfloat16

    # Unnamed bare parameters without model= emit UserWarning and refuse silent BF16 demotion.
    raw_p = nn.Parameter(torch.randn(64, 64, dtype=torch.float32))
    with pytest.warns(UserWarning, match="unnamed"):
        opt_unnamed = ZipSRHostOptimizer([raw_p], lr=1e-3, pin_memory=False, use_triton=False)
    assert raw_p.dtype == torch.float32
    assert len(opt_unnamed._demoted_ids) == 0

    # Shared flat CPU master buffer storage skips detachment with UserWarning.
    flat = torch.randn(64 * 128, dtype=torch.float32)
    view_p = nn.Parameter(flat[: 64 * 64].view(64, 64))
    with pytest.warns(UserWarning, match="shared|storage"):
        opt_shared = ZipSRHostOptimizer(
            [("layers.0.q_proj.weight", view_p)], pin_memory=False, use_triton=False
        )
    assert view_p.dtype == torch.float32
    assert view_p.untyped_storage().data_ptr() == flat.untyped_storage().data_ptr()
    assert len(opt_shared._demoted_ids) == 0

    # Newly created inner state key (`kahan_i8`) is copied back in `_step_param_on_accelerator`.
    import contextlib

    import zipsr_adamw.integrations.megatrain as mt_mod
    from zipsr_adamw.distributed.cpu_offload import _AlignedSlabSlot

    pk = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_k = ZipSRHostOptimizer(
        [("layers.0.q_proj.weight", pk)],
        mode="bf16_int8_kahan",
        lr=1e-3,
        pin_memory=False,
        use_triton=False,
    )
    opt_k.exec_device = torch.device("cpu")
    orig_pool = opt_k._slab_pool

    class _FakeEvt:
        def record(self, _s: object) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _FakeStream:
        def wait_event(self, _e: object) -> None:
            pass

    class _FakeMod:
        Event = _FakeEvt

        @staticmethod
        def current_stream(_d: object) -> _FakeStream:
            return _FakeStream()

        @staticmethod
        def stream(_s: object) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

    class _FakePool:
        n_slots = 2

        def estimate_packed_bytes(self, specs: list[tuple[torch.dtype, torch.Size]]) -> int:
            return orig_pool.estimate_packed_bytes(specs)

        def acquire_slot(
            self, _d: object, need_bytes: int, **_kw: object
        ) -> tuple[int, _AlignedSlabSlot, _AlignedSlabSlot]:
            return (
                0,
                _AlignedSlabSlot(need_bytes, torch.device("cpu")),
                _AlignedSlabSlot(need_bytes, torch.device("cpu")),
            )

    orig_step_one = opt_k.base_optimizer._step_one_param

    def _inject_kahan(
        d_w: torch.Tensor, grp: dict[str, object], li: int, gi: int, **kw: object
    ) -> None:
        orig_step_one(d_w, grp, li, gi, **kw)  # type: ignore[arg-type]
        opt_k.base_optimizer.state[d_w]["kahan_i8"] = torch.full(
            (d_w.numel(),), 7, dtype=torch.int8
        )

    # Seed state without `kahan_i8` so it is strictly newly created inside `_step_one_param`.
    use_fp32_k = opt_k.base_optimizer._should_use_fp32_state(pk, opt_k.param_groups[0])
    init_st_k = opt_k.base_optimizer._init_param_state(
        pk, opt_k.param_groups[0], use_fp32_state=use_fp32_k, capturable=False
    )
    init_st_k.pop("kahan_i8", None)
    opt_k.base_optimizer.state[pk] = init_st_k

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(mt_mod, "get_device_module", lambda _d: _FakeMod)
        mp.setattr(opt_k, "_get_copy_streams", lambda _d: [_FakeStream()])
        mp.setattr(opt_k, "_slab_pool", _FakePool())
        mp.setattr(opt_k.base_optimizer, "_step_one_param", _inject_kahan)
        with torch.no_grad():
            opt_k._step_param_on_accelerator(pk, torch.ones_like(pk), opt_k.param_groups[0], 0, 0)
    finally:
        mp.undo()
    assert "kahan_i8" in opt_k.state[pk]
    assert int(opt_k.state[pk]["kahan_i8"][0].item()) == 7

    # Also verify attach_zipsr_to_megatrain accepts named_parameters + protects Emb32/lm_head/router.
    opt_att = attach_zipsr_to_megatrain(model, lr=1e-3, pin_memory=False, use_triton=False)
    assert model.embed_tokens.weight.dtype == torch.float32
    assert model.lm_head.weight.dtype == torch.float32
    assert model.router.weight.dtype == torch.float32
    assert opt_att is not None


def test_rt20rc3_05_auto_checkpoint_grad_accum_and_shared_layer_detach() -> None:
    torch.manual_seed(3)
    # 1. auto_checkpoint=True retains <= 1 layer weight bytes in saved_tensors_hooks.
    model = _MiniLM(vocab=64, d_model=64, n_layers=3)
    pager = LayerPagedZipSR(
        model, lr=1e-3, auto_checkpoint=True, pin_memory=False, use_triton=False
    )
    one_layer_bytes = sum(
        int(pager.host_weights[p].numel() * pager.host_weights[p].element_size())
        for p in pager.host_weights
        if any(p is q for q in model.layers[0].parameters())
    )
    # Inspect saved weight tensors via saved_tensors_hooks across 3 auto-checkpointed layers.
    saved_tensors: list[torch.Tensor] = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved_tensors.append(t.detach()) or len(saved_tensors) - 1,
        lambda idx: saved_tensors[idx],
    ):
        loss = model(torch.randint(0, 64, (2, 4))).sum()
    retained_big_weight_bytes = sum(
        int(t.numel() * t.element_size())
        for t in saved_tensors
        if t.ndim == 2 and t.numel() >= 4096 and t.dtype == torch.bfloat16
    )
    assert retained_big_weight_bytes <= one_layer_bytes
    loss.backward()
    pager.step()
    pager.detach_layer_hooks()

    # 2. grad_accum=2 WITHOUT checkpointing produces bwd_pin_hits == 0 (plus warns once).
    model_nc = _MiniLM(vocab=64, d_model=64, n_layers=2)
    with pytest.warns(UserWarning, match="without activation checkpointing"):
        pager_nc = LayerPagedZipSR(
            model_nc, lr=1e-3, auto_checkpoint=False, pin_memory=False, use_triton=False
        )
        for _ in range(2):
            model_nc(torch.randint(0, 64, (2, 4))).sum().backward()
    assert pager_nc.bwd_pin_hits == 0
    pager_nc.detach_layer_hooks()

    # 3. Duplicate ModuleList([blk, blk]) deduplicates cleanly and unwraps in reverse order.
    shared_blk = _Block(64, 128)
    orig_fwd = shared_blk.forward
    shared_m = nn.Module()
    shared_m.layers = nn.ModuleList([shared_blk, shared_blk])  # type: ignore[attr-defined]
    pager_sh = LayerPagedZipSR(shared_m, lr=1e-3, pin_memory=False, use_triton=False)
    assert len(pager_sh._layer_records) == 1
    pager_sh.detach_layer_hooks()
    assert shared_blk.forward == orig_fwd


def test_rt20rc3_06_subclass_state_dtensor_guard_and_dtype_sync() -> None:
    torch.manual_seed(4)
    # 1. state_format="subclass" keeps ZipSRState4Bit compact across LayerPagedZipSR & ZipSRHostOptimizer.
    model = _MiniLM(vocab=64, d_model=64, n_layers=2)
    pager = LayerPagedZipSR(
        model, lr=1e-3, state_format="subclass", pin_memory=False, use_triton=False
    )
    model(torch.randint(0, 64, (2, 4))).sum().backward()
    pager.step()
    sub_p = model.layers[0].q_proj.weight
    st_sub = pager.host_state[sub_p]
    assert isinstance(st_sub["exp_avg"], ZipSRState4Bit)
    assert isinstance(st_sub["exp_avg_sq"], ZipSRState4Bit)
    pager.detach_layer_hooks()

    # 2. model.to(dtype) syncs hw.dtype when demote_to_bf16=False and detach preserves hw.dtype.
    m_fp = _MiniLM(vocab=64, d_model=64, n_layers=1)
    pager_fp = LayerPagedZipSR(
        m_fp, lr=1e-3, demote_to_bf16=False, pin_memory=False, use_triton=False
    )
    m_fp.to(torch.bfloat16)
    with torch.no_grad():
        _ = m_fp(torch.randint(0, 64, (1, 4)))
    assert pager_fp.host_weights[m_fp.layers[0].q_proj.weight].dtype == torch.bfloat16
    pager_fp.detach_layer_hooks()
    assert m_fp.layers[0].q_proj.weight.dtype == torch.bfloat16

    # 3. Fail-closed on FSDP2 / DTensor parameters inside LayerPagedZipSR.
    class _FakeDTensor(nn.Parameter):
        pass

    m_dt = _MiniLM(vocab=32, d_model=64, n_layers=1)
    mp = pytest.MonkeyPatch()
    try:
        import torch.distributed.tensor as tdt

        mp.setattr(tdt, "DTensor", _FakeDTensor)
        m_dt.layers[0].q_proj.weight = _FakeDTensor(torch.randn(64, 64))
        with pytest.raises(RuntimeError, match="DTensor"):
            LayerPagedZipSR(m_dt, pin_memory=False, use_triton=False)
    finally:
        mp.undo()


def test_rt20rc3_07_08_clip_grad_norm_lr_scale_and_byte_accounting() -> None:
    torch.manual_seed(5)
    # 1. LayerPagedZipSR clip_grad_norm_ + ZipsrEmb32StepController NaN skip.
    model = _MiniLM(vocab=64, d_model=64, n_layers=2)
    pager = LayerPagedZipSR(model, lr=1e-2, pin_memory=False, use_triton=False)
    model(torch.randint(0, 64, (2, 4))).sum().backward()
    assert len(pager._pending_grads) > 0
    for _p, g in pager._pending_grads.items():
        g.fill_(10.0)
    norm_before = pager.clip_grad_norm_(1.0)
    assert float(norm_before.item()) > 10.0
    sq = sum(float(g.norm(2).item()) ** 2 for g in pager._pending_grads.values())
    sq += sum(
        float(p.grad.norm(2).item()) ** 2
        for p in model.parameters()
        if p.grad is not None and p not in pager._pending_grads
    )
    assert (sq**0.5) == pytest.approx(1.0, rel=1e-4)

    # Inject NaN into staged host grad -> controller must skip step with finite weights.
    p0 = next(iter(pager._pending_grads.keys()))
    w_snap = pager.host_weights[p0].clone()
    pager._pending_grads[p0].fill_(float("nan"))
    ctl = ZipsrEmb32StepController(model, pager, max_grad_norm=1.0, use_transient_fp32_grad=False)
    info = ctl.step()
    assert not torch.isfinite(torch.tensor(info["grad_norm"]))
    assert torch.equal(pager.host_weights[p0], w_snap)

    # RT20RC3-08 byte accounting on CPU-only run.
    rep = pager.report_host_vs_device_bytes()
    assert rep["device_resident_bytes"] == 0
    assert rep["states_initialized"] is False
    model(torch.randint(0, 64, (2, 4))).sum().backward()
    pager.step()
    rep2 = pager.report_host_vs_device_bytes()
    assert rep2["states_initialized"] is True
    assert rep2["device_resident_bytes"] == 0
    expected_state_bytes = sum(
        int(v.numel() * v.element_size())
        for st in pager.host_state.values()
        for k, v in st.items()
        if k not in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size")
        and isinstance(v, torch.Tensor)
    )
    assert rep2["host_state_bytes"] == expected_state_bytes
    pager.detach_layer_hooks()

    # 2. ExpertPagedZipSR clip_grad_norm_ + lr_scale=0.0.
    moe = _MiniMoEModel()
    b_moe = build_zipsr_adamw(
        moe,
        lr=1e-2,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        create_step_controller=False,
    )
    ep = ExpertPagedZipSR(
        b_moe.optimizer, model=moe, page_mode="weights_and_states", pin_memory=False
    )
    gu_p = moe.layers[0].gate_up_proj
    ep._pending_sparse_grads[gu_p] = {0: torch.full((128, 64), 5.0, dtype=torch.float32)}
    n_sp = ep.clip_grad_norm_(1.0)
    assert float(n_sp.item()) > 10.0
    assert float(ep._pending_sparse_grads[gu_p][0].norm(2).item()) == pytest.approx(1.0, rel=1e-4)
    ep.step(lr_scale=0.0)
    assert len(ep._pending_sparse_grads) == 0
    ep.detach_moe_hooks()

    # 3. CPUOffloadZipSR.step(lr_scale=0.0) & ZipSRHostOptimizer.step(lr_scale=0.0).
    p_c = nn.Parameter(torch.randn(64, 64))
    w_c = p_c.data.clone()
    co = CPUOffloadZipSR([p_c], lr=1e-2, pin_memory=False, use_triton=False)
    p_c.grad = torch.ones_like(p_c)
    co.step(lr_scale=0.0)
    assert torch.equal(p_c.data, w_c)

    p_h = nn.Parameter(torch.randn(64, 64))
    ho = ZipSRHostOptimizer(
        [("layers.0.q_proj.weight", p_h)], lr=1e-2, pin_memory=False, use_triton=False
    )
    w_h = p_h.data.clone()
    p_h.grad = torch.ones_like(p_h)
    ho.step(lr_scale=0.0)
    assert torch.equal(p_h.data, w_h)


def test_rt20rc3_09_trl_axolotl_calc_dual_page_wiring(capsys: pytest.CaptureFixture[str]) -> None:
    rc_trl = calc_main(["--model", "qwen3-30b-a3b", "--gpu", "24", "--format", "trl"])
    assert rc_trl == 0
    trl_out = capsys.readouterr().out
    assert 'page_mode="weights_and_states"' in trl_out
    assert "hot_cache_experts=0" in trl_out

    rc_ax = calc_main(["--model", "qwen3-30b-a3b", "--gpu", "24", "--format", "axolotl"])
    assert rc_ax == 0
    ax_out = capsys.readouterr().out
    assert "zipsr_page_mode: weights_and_states" in ax_out
    assert "zipsr_hot_cache_experts: 0" in ax_out

    # Instantiate TRL dual-paged MoE optimizer.
    moe1 = _MiniMoEModel()
    zcfg = ZipSRTRLConfig(
        cpu_offload=True,
        expert_paged=True,
        page_mode="weights_and_states",
        hot_cache_experts=2,
        zipsr_kwargs={"expert_chunked_3d": True, "lazy_expert_step": True, "use_triton": False},
    )
    trainer1 = SimpleNamespace(
        model=moe1,
        optimizer=None,
        args=SimpleNamespace(
            learning_rate=1e-4,
            weight_decay=0.01,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            gradient_accumulation_steps=1,
        ),
    )
    opt1 = _create_zipsr_optimizer_for_trainer(trainer1, zcfg)
    assert isinstance(opt1, ExpertPagedZipSR)
    assert opt1.page_mode == "weights_and_states"
    assert len(opt1.host_weights) > 0
    opt1.detach_moe_hooks()

    # Instantiate Axolotl dual-paged MoE optimizer.
    moe2 = _MiniMoEModel()
    plugin = ZipSRAxolotlPlugin()
    cfg2 = {
        "optimizer": "adamw_torch",
        "zipsr_cpu_offload": True,
        "zipsr_expert_chunked_3d": True,
        "zipsr_expert_paged": True,
        "zipsr_page_mode": "weights_and_states",
        "zipsr_hot_cache_experts": 2,
        "optimizer_kwargs": {"use_triton": False},
    }
    trainer2 = SimpleNamespace(
        model=moe2,
        optimizer=None,
        args=SimpleNamespace(
            learning_rate=1e-4,
            weight_decay=0.01,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            gradient_accumulation_steps=1,
        ),
    )
    opt2 = plugin.create_optimizer(cfg2, trainer2)
    assert isinstance(opt2, ExpertPagedZipSR)
    assert opt2.page_mode == "weights_and_states"
    assert len(opt2.host_weights) > 0
    opt2.detach_moe_hooks()


def test_rt20rc3_10_ga_version_and_zero_stale_markers() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    pat = re.compile(r"0\.2\.0rc|PENDING LIVE G4 JSON|zipsr-adamw==0\.1\.3")
    scan_targets = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "README.md",
        REPO_ROOT / "src",
        REPO_ROOT / "docs",
        REPO_ROOT / "tests",
    ]
    hits: list[str] = []
    for target in scan_targets:
        files = [target] if target.is_file() else sorted(target.rglob("*"))
        for f in files:
            if not f.is_file() or "__pycache__" in f.parts or "egg-info" in str(f):
                continue
            if f.name == Path(__file__).name:
                continue
            if f.suffix.lower() not in {".py", ".md", ".toml", ".html", ".yaml", ".yml"}:
                continue
            txt = f.read_text(encoding="utf-8")
            if pat.search(txt):
                hits.append(str(f.relative_to(REPO_ROOT)))
    assert not hits, f"Found stale rc/pending/0.1.3 markers in: {hits}"


def test_fp32_state_decision_cache_ignores_temporary_views() -> None:
    """Unregistered temporary slab views (d_w) must never poison _fp32_state_decision_cache."""
    from zipsr_adamw.optim import ZipSRAdamW

    p_quant = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p_fp32 = nn.Parameter(torch.randn(64, 64, dtype=torch.float32))
    zopt = ZipSRAdamW(
        [
            {"params": [p_quant], "fp32_state": False},
            {"params": [p_fp32], "fp32_state": True},
        ],
        lr=1e-3,
        min_numel=4096,
        use_triton=False,
    )
    zopt._fp32_state_decision_cache.clear()
    # Temporary unregistered slab views must not populate cache.
    tmp_a = torch.randn(64, 64, dtype=torch.bfloat16)
    tmp_b = torch.randn(64, 64, dtype=torch.float32)
    assert zopt._should_use_fp32_state(tmp_a, zopt.param_groups[0]) is False
    assert id(tmp_a) not in zopt._fp32_state_decision_cache
    assert zopt._should_use_fp32_state(tmp_b, zopt.param_groups[1]) is True
    assert id(tmp_b) not in zopt._fp32_state_decision_cache

    # Even if a recycled tensor id previously cached False, an unregistered view recomputes True.
    tmp_c = torch.randn(64, 64, dtype=torch.float32)
    zopt._fp32_state_decision_cache[id(tmp_c)] = False
    assert zopt._should_use_fp32_state(tmp_c, zopt.param_groups[1]) is True

    # Stepping a 4-bit param followed by an FP32-state param via temporary views never raises KeyError.
    tmp_q = p_quant.detach().clone()
    tmp_q.grad = torch.ones_like(tmp_q)
    zopt._step_one_param(tmp_q, zopt.param_groups[0], 0, 0, grad_override=tmp_q.grad)
    zopt.state.pop(tmp_q, None)
    del tmp_q
    tmp_f = p_fp32.detach().clone()
    tmp_f.grad = torch.ones_like(tmp_f)
    zopt._step_one_param(
        tmp_f,
        zopt.param_groups[1],
        0,
        1,
        grad_override=tmp_f.grad,
        lr_scale=torch.tensor(0.5, dtype=torch.float32),
    )
    assert "exp_avg" in zopt.state[tmp_f]
    zopt.state.pop(tmp_f, None)
    assert zopt._should_use_fp32_state(p_quant, zopt.param_groups[0]) is False
    assert id(p_quant) in zopt._fp32_state_decision_cache
