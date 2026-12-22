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
"""Wave 2 CPU tests for R5 `GroupingPolicy`/`ArchProfile` and R2 `runtime.host_dma`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import (
    ArchProfile,
    GroupingPolicy,
    HostAnchorW0,
    HostMemoryBudget,
    HostPolyakEMA,
    LayerPagedZipSR,
    PinnedSlabArena,
    ZipSRAdamW,
    ZipsrEmb32StepController,
    get_arch_profile,
    list_arch_profiles,
    register_arch_profile,
    split_zipsr_param_groups,
)
from zipsr_adamw.core import grouping_policy as gp_mod
from zipsr_adamw.runtime import host_dma

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(self.norm(x))


class _TinyPagedLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.embed(idx)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def _clone_model(seed: int = 7) -> _TinyPagedLM:
    torch.manual_seed(seed)
    m = _TinyPagedLM()
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim >= 2:
                p.copy_(p.to(torch.bfloat16))
    return m


def _all_live_params(model: nn.Module, opt: object) -> dict[str, torch.Tensor]:
    hw_map = getattr(opt, "host_weights", {})
    out: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        hw = hw_map.get(p) if isinstance(hw_map, dict) else None
        t = hw if isinstance(hw, torch.Tensor) and hw.numel() > 0 else p
        out[name] = t.detach().clone().cpu().float()
    return out


def test_custom_arch_profile_registration_and_from_json(tmp_path: Path) -> None:
    prof_name = "wave2_custom_sensor_net"
    orig_profiles = dict(gp_mod._PROFILE_REGISTRY)
    try:
        # <= 5-line custom profile registration.
        custom = ArchProfile(
            name=prof_name,
            modality_fp32_tokens=("sensor_proj",),
            cautious_exempt_tokens=("sensor_proj",),
        )
        register_arch_profile(custom)
        assert prof_name in list_arch_profiles()
        assert get_arch_profile(prof_name) == custom

        # from_json accepts mapping, JSON string, and file path.
        payload = {
            "name": "wave2_json_profile",
            "modality_fp32_tokens": ["lidar_head"],
            "default_conv_fp32_max_numel": 16384,
        }
        p_map = ArchProfile.from_json(payload)
        p_str = ArchProfile.from_json(json.dumps(payload))
        jpath = tmp_path / "arch.json"
        jpath.write_text(json.dumps(payload), encoding="utf-8")
        p_file = ArchProfile.from_json(jpath)
        assert p_map == p_str == p_file
        assert p_map.default_conv_fp32_max_numel == 16384

        class _SensorNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sensor_proj = nn.Linear(64, 64, bias=False)
                self.backbone = nn.Linear(64, 64, bias=False)

        net = _SensorNet()
        policy = GroupingPolicy(profile=custom)
        q_grps, f_grps, _e, _n = policy.split_model(net, lr=1e-3, weight_decay=0.01)
        q_ids = {id(p) for g in q_grps for p in g["params"]}
        f_ids = {id(p) for g in f_grps for p in g["params"]}
        assert id(net.sensor_proj.weight) in f_ids
        assert id(net.backbone.weight) in q_ids
    finally:
        gp_mod._PROFILE_REGISTRY.clear()
        gp_mod._PROFILE_REGISTRY.update(orig_profiles)


def test_host_memory_budget_simulated_meminfo_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 20480 kB\nMemAvailable: 10000 kB\n", encoding="utf-8")
    avail_bytes = 10000 * 1024
    expected_limit = int(avail_bytes * 0.80)

    budget = HostMemoryBudget(meminfo_path=str(meminfo))
    assert budget.hard_limit_bytes == expected_limit

    tok1 = budget.try_reserve("ema", 4 * 1024 * 1024, pinned=True)
    tok2 = budget.try_reserve("anchor", 3 * 1024 * 1024, pinned=False)
    snap = budget.snapshot()
    assert snap["live_bytes"] == 7 * 1024 * 1024
    assert snap["pinned_bytes"] == 4 * 1024 * 1024
    assert snap["pageable_bytes"] == 3 * 1024 * 1024
    assert snap["owner:ema"] == 4 * 1024 * 1024
    assert snap["owner:anchor"] == 3 * 1024 * 1024
    assert snap["active_leases"] == 2

    with pytest.raises(MemoryError, match="HostMemoryBudget refused"):
        budget.try_reserve("pager", 2 * 1024 * 1024, pinned=True)
    # Failed reservation must not leak accounting.
    assert budget.live_bytes == 7 * 1024 * 1024

    # Double release is idempotent and must not drive counters negative.
    budget.release(tok1)
    budget.release(tok1)
    assert budget.live_bytes == 3 * 1024 * 1024
    budget.release(tok2)
    assert budget.live_bytes == 0
    assert budget.snapshot()["active_leases"] == 0

    # Also verify monkeypatching module-level reader works for fresh ledgers.
    monkeypatch.setattr(host_dma, "read_proc_mem_available_bytes", lambda _p="/proc/meminfo": 10000)
    b_mock = HostMemoryBudget(meminfo_path=str(tmp_path / "missing_meminfo"))
    assert b_mock.hard_limit_bytes == 8000
    tok = b_mock.try_reserve("unit", 5000, pinned=True)
    with pytest.raises(MemoryError):
        b_mock.try_reserve("unit", 4000, pinned=True)
    b_mock.release(tok)
    assert b_mock.live_bytes == 0


def test_pinned_slab_arena_alignment_reuse_and_double_free_safety() -> None:
    budget = HostMemoryBudget(hard_limit_bytes=16 * 1024 * 1024)
    arena = PinnedSlabArena(
        slab_bytes=4096,
        num_slabs=2,
        align_bytes=4096,
        device=torch.device("cpu"),
        budget=budget,
        owner="arena_test",
        use_pinned_mem=True,
    )
    l0 = arena.acquire(2048)
    l1 = arena.acquire(2048)
    assert l0.host_slot.is_pinned is False
    assert l0.tensor.data_ptr() % 4096 == 0
    assert l1.tensor.data_ptr() % 4096 == 0
    assert l0.slot_idx != l1.slot_idx

    # Double release is safe and slot is reused on subsequent acquire.
    arena.release(l0)
    arena.release(l0)
    arena.release(l1)
    l2 = arena.acquire(1024)
    assert l2.tensor.data_ptr() % 4096 == 0
    arena.release(l2)

    # Double close is idempotent and returns all reserved bytes to HostMemoryBudget.
    arena.close()
    arena.close()
    assert budget.live_bytes == 0
    assert budget.snapshot()["active_leases"] == 0

    # Direct aligned allocator also guarantees 4KB alignment on CPU.
    t_aligned, _raw = host_dma.allocate_aligned_host_tensor(
        torch.zeros(128, dtype=torch.float32), pin_memory=False
    )
    assert t_aligned.data_ptr() % 4096 == 0


def test_host_dma_import_has_zero_cuda_side_effects() -> None:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import torch; "
        "import zipsr_adamw.runtime.host_dma as hd; "
        "assert not torch.cuda.is_initialized(), 'CUDA initialized on import'; "
        "assert hd.SLAB_ALIGNMENT_BYTES == 4096"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


def test_composability_layer_paged_with_ema_and_anchor_cpu_exact() -> None:
    torch.manual_seed(123)
    batches = [torch.randint(0, 32, (2, 4)) for _ in range(3)]
    lp_kw: dict[str, object] = {
        "lr": 1e-2,
        "betas": (0.9, 0.95),
        "weight_decay": 0.01,
        "mode": "bf16_sr_noeco",
        "pin_memory": False,
        "prefetch_depth": 1,
        "min_numel": 128,
        "demote_to_bf16": False,
        "emb_state_fp32": False,
        "promote_dtypes": False,
        "use_triton": False,
        "global_seed": 42,
    }

    # --- Reference: LayerPagedZipSR + manual HostPolyakEMA.update() ---
    ref_m = _clone_model(seed=11)
    ref_opt = LayerPagedZipSR(ref_m, layers=ref_m.layers, **lp_kw)  # type: ignore[arg-type]
    ref_ema = HostPolyakEMA(ref_m, mode="ema", decay=0.5, update_every=1, async_cpu_thread=False)

    # --- Composed: LayerPagedZipSR + HostPolyakEMA via ZipSRPlugin ---
    pg_m = _clone_model(seed=11)
    pg_opt = LayerPagedZipSR(pg_m, layers=pg_m.layers, **lp_kw)  # type: ignore[arg-type]
    pg_ema = HostPolyakEMA(pg_m, mode="ema", decay=0.5, update_every=1, async_cpu_thread=False)
    pg_opt.base_optimizer.register_plugin(pg_ema)

    try:
        for step_idx, idx in enumerate(batches, start=1):
            ref_opt.zero_grad(set_to_none=True)
            ref_loss = ref_m(idx).float().pow(2).mean()
            ref_loss.backward()
            ref_opt.step()
            ref_ema.update(step=step_idx)

            pg_opt.zero_grad(set_to_none=True)
            pg_loss = pg_m(idx).float().pow(2).mean()
            pg_loss.backward()
            pg_opt.step()

        ref_p = _all_live_params(ref_m, ref_opt)
        pg_p = _all_live_params(pg_m, pg_opt)
        for name in ref_p:
            diff = (ref_p[name] - pg_p[name]).abs().max().item()
            assert diff == 0.0, f"LayerPaged+EMA weight diff on {name}: {diff}"
            s_diff = (ref_ema.get_shadow(name) - pg_ema.get_shadow(name)).abs().max().item()
            assert s_diff == 0.0, f"LayerPaged+EMA shadow diff on {name}: {s_diff}"
    finally:
        pg_ema.close()
        ref_ema.close()
        pg_opt.detach_layer_hooks()
        ref_opt.detach_layer_hooks()

    # --- Reference: LayerPagedZipSR + manual HostAnchorW0.apply_pull() ---
    ref_m2 = _clone_model(seed=17)
    ref_opt2 = LayerPagedZipSR(ref_m2, layers=ref_m2.layers, **lp_kw)  # type: ignore[arg-type]
    ref_anc = HostAnchorW0(ref_m2, anchor_decay=0.1, pull_every=1, sr_seed=99)

    # --- Composed: LayerPagedZipSR + HostAnchorW0 via ZipSRPlugin ---
    pg_m2 = _clone_model(seed=17)
    pg_opt2 = LayerPagedZipSR(pg_m2, layers=pg_m2.layers, **lp_kw)  # type: ignore[arg-type]
    pg_anc = HostAnchorW0(pg_m2, anchor_decay=0.1, pull_every=1, sr_seed=99)
    pg_opt2.base_optimizer.register_plugin(pg_anc)

    try:
        for idx in batches:
            ref_opt2.zero_grad(set_to_none=True)
            ref_loss = ref_m2(idx).float().pow(2).mean()
            ref_loss.backward()
            ref_opt2.step()
            ref_anc.apply_pull(ref_opt2, force=True)

            pg_opt2.zero_grad(set_to_none=True)
            pg_loss = pg_m2(idx).float().pow(2).mean()
            pg_loss.backward()
            pg_opt2.step()

        ref_p2 = _all_live_params(ref_m2, ref_opt2)
        pg_p2 = _all_live_params(pg_m2, pg_opt2)
        for name in ref_p2:
            diff = (ref_p2[name] - pg_p2[name]).abs().max().item()
            assert diff == 0.0, f"LayerPaged+Anchor weight diff on {name}: {diff}"
    finally:
        pg_anc.close()
        ref_anc.close()
        pg_opt2.detach_layer_hooks()
        ref_opt2.detach_layer_hooks()


def test_composability_step_in_backward_with_anchor_cpu_exact() -> None:
    torch.manual_seed(29)
    batches = [torch.randint(0, 32, (2, 4)) for _ in range(3)]

    ref_m = _clone_model(seed=23)
    rq, rf, _re, _rn = split_zipsr_param_groups(
        ref_m,
        lr=1e-2,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        emb_state_fp32=False,
        promote_dtypes=False,
    )
    ref_opt = ZipSRAdamW(
        [*rq, *rf],
        mode="bf16_sr_noeco",
        min_numel=128,
        use_triton=False,
        global_seed=42,
    )
    ref_ctl = ZipsrEmb32StepController(ref_m, ref_opt, step_in_backward=True, grad_accum=1)
    ref_anc = HostAnchorW0(ref_m, anchor_decay=0.1, pull_every=1, sr_seed=77)

    sib_m = _clone_model(seed=23)
    sq, sf, _se, _sn = split_zipsr_param_groups(
        sib_m,
        lr=1e-2,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        emb_state_fp32=False,
        promote_dtypes=False,
    )
    sib_opt = ZipSRAdamW(
        [*sq, *sf],
        mode="bf16_sr_noeco",
        min_numel=128,
        use_triton=False,
        global_seed=42,
    )
    sib_ctl = ZipsrEmb32StepController(sib_m, sib_opt, step_in_backward=True, grad_accum=1)
    sib_anc = HostAnchorW0(sib_m, anchor_decay=0.1, pull_every=1, sr_seed=77)
    sib_opt.register_plugin(sib_anc)

    try:
        for idx in batches:
            ref_opt.zero_grad(set_to_none=True)
            ref_loss = ref_m(idx).float().pow(2).mean()
            ref_loss.backward()
            ref_ctl.step()
            ref_anc.apply_pull(ref_opt, force=True)

            sib_opt.zero_grad(set_to_none=True)
            sib_loss = sib_m(idx).float().pow(2).mean()
            sib_loss.backward()
            sib_ctl.step()

        for (name, p_ref), (_, p_sib) in zip(
            ref_m.named_parameters(), sib_m.named_parameters(), strict=True
        ):
            diff = (p_ref.detach().float() - p_sib.detach().float()).abs().max().item()
            assert diff == 0.0, f"StepInBackward+Anchor diff on {name}: {diff}"
    finally:
        sib_anc.close()
        ref_anc.close()
        sib_ctl.remove_hooks()
        ref_ctl.remove_hooks()
        sib_ctl.release_transient_grads(clear_native_grads=True)
        ref_ctl.release_transient_grads(clear_native_grads=True)
