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
"""CPU + 2-rank `gloo` tests for Direction #3: FSDP2 `step_in_backward`, AGC, and 10 guards."""

from __future__ import annotations

import os
import socket
import types
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw.distributed import CPUOffloadZipSR
from zipsr_adamw.distributed.fsdp2_controller import (
    FSDP2StepInBackwardController,
    ZeroSyncInBackwardClipper,
)
from zipsr_adamw.optim import ZipSRAdamW


class _FakeFSDP2Module(nn.Module):
    """Minimal module exposing FSDP2 `set_requires_gradient_sync` / `set_post_optim_event`."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.grad_sync_flags: list[bool] = []
        self.post_optim_events: list[Any] = []

    def set_requires_gradient_sync(self, val: bool) -> None:
        self.grad_sync_flags.append(bool(val))

    def set_post_optim_event(self, ev: Any) -> None:
        self.post_optim_events.append(ev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x)


class _FakePlacement:
    def __init__(self, name: str, dim: int = 0) -> None:
        self._name = name
        self.dim = dim


_FakeShard = type("Shard", (_FakePlacement,), {})
_FakePartial = type("Partial", (_FakePlacement,), {})


class _FakeDTensorParam(nn.Parameter):
    """Lightweight DTensor-like Parameter subclass for CPU guard unit tests."""

    def __new__(cls, data: torch.Tensor, placements: tuple[Any, ...]) -> _FakeDTensorParam:
        obj = super().__new__(cls, data, requires_grad=True)
        obj.device_mesh = "fake_mesh"  # type: ignore[attr-defined]
        obj.placements = placements  # type: ignore[attr-defined]
        return obj

    def to_local(self) -> torch.Tensor:
        return self.as_subclass(torch.Tensor)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_agc_row_shard0_invariance_even_and_uneven_zero_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clipper = ZeroSyncInBackwardClipper(clip_mode="agc_row", agc_clip_factor=0.02, agc_eps=1e-3)

    # Forbid `.item()` during clipping to prove zero host sync.
    orig_item = torch.Tensor.item

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("ZeroSyncInBackwardClipper called .item()!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    try:
        for rows in (192, 191):
            split = 96
            torch.manual_seed(7)
            w = torch.randn(rows, 128, dtype=torch.float32)
            g = torch.randn(rows, 128, dtype=torch.float32) * 5.0
            full_c, fin_full = clipper.clip(w, g)
            s0_c, fin0 = clipper.clip(w[:split], g[:split])
            s1_c, fin1 = clipper.clip(w[split:], g[split:])
            cat_c = torch.cat([s0_c, s1_c], dim=0)
            assert torch.equal(full_c, cat_c), f"max_diff={(full_c - cat_c).abs().max()}"
            assert (
                fin_full.dtype == torch.bool
                and fin0.dtype == torch.bool
                and fin1.dtype == torch.bool
            )
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)


def test_ema_norm_warmup_spike_clamp_and_nan_fuse(monkeypatch: pytest.MonkeyPatch) -> None:
    clipper = ZeroSyncInBackwardClipper(
        clip_mode="ema_norm",
        ema_beta=0.9,
        ema_clip_mult=3.0,
        ema_warmup_steps=5,
        ema_min_norm=1e-3,
    )
    w = torch.randn(64, 64, dtype=torch.bfloat16)
    opt_state: dict[str, Any] = {}

    orig_item = torch.Tensor.item

    def _forbid_item(self: torch.Tensor) -> Any:
        raise AssertionError("clip() called .item()!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    try:
        for _ in range(10):
            g = torch.randn(64, 64, dtype=torch.bfloat16) * 0.1
            _, is_fin = clipper.clip(w, g, opt_state=opt_state)
            assert is_fin.shape == ()
        ema_before_spike = opt_state["ema_grad_norm"].clone()
        # Inject 1000x spike at step 11.
        g_spike = torch.randn(64, 64, dtype=torch.bfloat16) * 100.0
        clipped_spike, fin_spike = clipper.clip(w, g_spike, opt_state=opt_state)
        ema_after_spike = opt_state["ema_grad_norm"].clone()
        # Inject NaN at step 12.
        g_nan = torch.full((64, 64), float("nan"), dtype=torch.bfloat16)
        clipped_nan, fin_nan = clipper.clip(w, g_nan, opt_state=opt_state)
        ema_after_nan = opt_state["ema_grad_norm"].clone()
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert bool(fin_spike.item()) is True
    assert (
        float(torch.linalg.vector_norm(clipped_spike.float()).item())
        <= 3.0 * float(ema_before_spike.item()) + 1e-2
    )
    assert float(ema_after_spike.item()) < 1.5 * float(ema_before_spike.item())
    assert bool(fin_nan.item()) is False
    assert torch.count_nonzero(clipped_nan) == 0
    assert torch.equal(ema_after_nan, ema_after_spike)


def test_all_10_fail_closed_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    lin = nn.Linear(64, 64, bias=False)
    fsdp_m = _FakeFSDP2Module(lin)
    opt = ZipSRAdamW(fsdp_m.parameters(), lr=1e-3, use_triton=False, state_format="subclass")

    # Guard 1: torch.compile / OptimizedModule / compiled_autograd
    monkeypatch.setattr(torch._dynamo.config, "compiled_autograd", True, raising=False)
    with pytest.raises(RuntimeError, match="compiled_autograd"):
        FSDP2StepInBackwardController(fsdp_m, opt)
    monkeypatch.setattr(torch._dynamo.config, "compiled_autograd", False, raising=False)

    fake_opt_mod_cls = type("FakeOptMod", (nn.Module,), {})
    monkeypatch.setattr(torch._dynamo.eval_frame, "OptimizedModule", fake_opt_mod_cls)
    fake_compiled = fake_opt_mod_cls()
    with pytest.raises(RuntimeError, match="torch.compile"):
        FSDP2StepInBackwardController(fake_compiled, opt)
    monkeypatch.undo()

    # Guard 2: Enabled GradScaler (argument and attached _grad_scaler)
    fake_scaler = types.SimpleNamespace(is_enabled=lambda: True)
    with pytest.raises(ValueError, match="GradScaler"):
        FSDP2StepInBackwardController(fsdp_m, opt, scaler=fake_scaler)
    opt._grad_scaler = fake_scaler  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="GradScaler"):
        FSDP2StepInBackwardController(fsdp_m, opt)
    delattr(opt, "_grad_scaler")

    # Guard 3: global_max_grad_norm
    with pytest.raises(ValueError, match="max_grad_norm"):
        FSDP2StepInBackwardController(fsdp_m, opt, global_max_grad_norm=1.0)

    # Guard 4: DDP
    fake_ddp_cls = type("FakeDDP", (nn.Module,), {})
    monkeypatch.setattr(nn.parallel, "DistributedDataParallel", fake_ddp_cls)
    with pytest.raises(ValueError, match="DDP"):
        FSDP2StepInBackwardController(fake_ddp_cls(), opt)
    monkeypatch.undo()

    # Guard 5: Non-FSDP2 module
    with pytest.raises(TypeError, match="FSDP2"):
        FSDP2StepInBackwardController(nn.Linear(8, 8), opt)

    # Guard 6: Double CPU offload conflict (+ warning on CPU params alone)
    off = CPUOffloadZipSR(opt, pin_memory=False)
    with pytest.raises(ValueError, match="CPUOffloadPolicy"):
        FSDP2StepInBackwardController(fsdp_m, off)
    with pytest.warns(UserWarning, match="non_blocking=False"):
        FSDP2StepInBackwardController(fsdp_m, opt)

    # Guard 7: Partial DTensor grad placement inside hook
    class _DTModel(nn.Module):
        def __init__(self, placements: tuple[Any, ...]) -> None:
            super().__init__()
            self.w = _FakeDTensorParam(torch.randn(64, 64, dtype=torch.bfloat16), placements)

    dtm0 = _FakeFSDP2Module(_DTModel((_FakeShard("Shard", 0),)))
    opt_dt = ZipSRAdamW(dtm0.parameters(), lr=1e-3, use_triton=False, state_format="subclass")
    with pytest.warns(UserWarning, match="non_blocking=False"):
        ctl_dt = FSDP2StepInBackwardController(dtm0, opt_dt)
    bad_grad = torch.randn(64, 64, dtype=torch.bfloat16)
    bad_grad.device_mesh = "fake_mesh"  # type: ignore[attr-defined]
    bad_grad.placements = (_FakePartial("Partial", 0),)  # type: ignore[attr-defined]
    dtm0.inner.w.grad = bad_grad  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="Partial DTensor"):
        ctl_dt._step_one_sharded_param(dtm0.inner.w)

    # Guard 8: Non-Shard(0) placement under agc_row
    dtm1 = _FakeFSDP2Module(_DTModel((_FakeShard("Shard", 1),)))
    opt_dt1 = ZipSRAdamW(dtm1.parameters(), lr=1e-3, use_triton=False, state_format="subclass")
    with pytest.raises(ValueError, match="Shard\\(1\\)"):
        FSDP2StepInBackwardController(
            dtm1, opt_dt1, clip_mode="agc_row", strict_shard_invariant=True
        )
    with pytest.warns(UserWarning, match="ema_norm"):
        ctl_fb = FSDP2StepInBackwardController(
            dtm1, opt_dt1, clip_mode="agc_row", strict_shard_invariant=False
        )
    assert ctl_fb._param_clip_mode[id(dtm1.inner.w)] == "ema_norm"

    # Guard 9: Tied weights auto-deferred to finish_step()
    class _TiedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 64)
            self.head = nn.Linear(64, 64, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.emb(x)).sum()

    tied_m = _FakeFSDP2Module(_TiedMod())
    opt_tied = ZipSRAdamW(tied_m.parameters(), lr=1e-3, use_triton=False, state_format="packed")
    ctl_tied = FSDP2StepInBackwardController(tied_m, opt_tied, clip_mode="agc_row")
    assert id(tied_m.inner.emb.weight) in ctl_tied._tied_param_ids
    assert len(ctl_tied._hook_handles) == 0
    with ctl_tied.microstep_context(0):
        loss = tied_m(torch.randint(0, 64, (2, 4)))
        loss.backward()
    assert tied_m.inner.emb.weight.grad is not None  # deferred, NOT stepped in backward!
    metrics = ctl_tied.finish_step()
    assert metrics["deferred_params"] == 1
    assert tied_m.inner.emb.weight.grad is None
    assert opt_tied.state[tied_m.inner.emb.weight]["step"] == 1

    # Guard 10: state_format="flat" or "packed" rejected on DTensor
    opt_packed_dt = ZipSRAdamW(dtm0.parameters(), lr=1e-3, use_triton=False, state_format="packed")
    with pytest.raises(ValueError, match="ZipSRState4Bit"):
        FSDP2StepInBackwardController(dtm0, opt_packed_dt)
    opt_packed_dt.state_format = "flat"
    with pytest.raises(ValueError, match="ZipSRState4Bit"):
        FSDP2StepInBackwardController(dtm0, opt_packed_dt)


def test_fsdp2_controller_ema_state_preserved_and_nan_skips_weight_decay() -> None:
    lin = nn.Linear(64, 64, bias=False)
    fsdp_m = _FakeFSDP2Module(lin)
    opt = ZipSRAdamW(fsdp_m.parameters(), lr=1e-2, weight_decay=0.5, use_triton=False)
    ctl = FSDP2StepInBackwardController(fsdp_m, opt, clip_mode="ema_norm", on_nonfinite="raise")

    # Step 1 finite: initializes both ema_grad_norm and ZipSR state cleanly.
    with ctl.microstep_context(0):
        loss = fsdp_m(torch.randn(2, 64)).pow(2).sum()
        loss.backward()
    m1 = ctl.finish_step()
    assert m1["stepped_params"] == 1 and m1["nonfinite_shards"] == 0
    assert "ema_grad_norm" in opt.state[lin.weight]
    assert "step" in opt.state[lin.weight]

    # Step 2 NaN: weight & moments untouched (no weight decay on skipped NaN shard!), finish_step raises.
    w_before = lin.weight.detach().clone()
    with ctl.microstep_context(0):
        lin.weight.grad = torch.full_like(lin.weight, float("nan"))
        ctl._step_one_sharded_param(lin.weight)
    with pytest.raises(RuntimeError, match="Non-finite"):
        ctl.finish_step()
    assert torch.equal(lin.weight.detach(), w_before)


def _gloo_worker(rank: int, world_size: int, port: int, out_queue: Any) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        lin = nn.Linear(64, 64, bias=False)
        fsdp_m = _FakeFSDP2Module(lin)
        opt = ZipSRAdamW(fsdp_m.parameters(), lr=1e-3, use_triton=False)
        ctl = FSDP2StepInBackwardController(fsdp_m, opt, clip_mode="agc_row", on_nonfinite="raise")
        with ctl.microstep_context(0):
            if rank == 0:
                lin.weight.grad = torch.full_like(lin.weight, float("nan"))
            else:
                lin.weight.grad = torch.randn_like(lin.weight)
            ctl._step_one_sharded_param(lin.weight)
        try:
            ctl.finish_step()
            out_queue.put((rank, "no_raise"))
        except RuntimeError as exc:
            out_queue.put((rank, f"raised:{exc}"))
    finally:
        dist.destroy_process_group()


def test_fsdp2_gloo_2rank_cross_rank_nonfinite_detection() -> None:
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_gloo_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"gloo worker failed with exitcode={p.exitcode}"
    results = dict([q.get(timeout=5), q.get(timeout=5)])
    assert results[0].startswith("raised:Non-finite")
    assert results[1].startswith("raised:Non-finite")
