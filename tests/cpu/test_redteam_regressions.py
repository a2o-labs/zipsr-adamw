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
"""CPU regression tests covering all 21 red-team OSS findings (P0-01..07, P1-01..08, P2-01..06)."""

from __future__ import annotations

import math
import os
import socket
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.nn.parallel import DistributedDataParallel as DDP

from zipsr_adamw import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    DYN4_LEVELS_TUPLE,
    ZIPSR_STATE_SCHEMA_VERSION,
    DDPTransientFP32GradController,
    ZipSRAdamW,
    ZipSRState4Bit,
    build_zipsr_adamw,
    chunked_linear_cross_entropy,
    compute_ddp_sr_step_seed,
    dyn4_sr_prob_and_quant_nodiv,
    match_exempt_cautious_param_names,
    migrate_v1_state_dict,
    promote_embeddings_and_norms_to_fp32,
)
from zipsr_adamw.integrations import (
    AccelerateZipSRBridge,
    ZipSROptimizerFactory,
    ZipSRTitanConfig,
    make_zipsr_factory,
)
from zipsr_adamw.integrations.torchtitan import match_titan_param_group
from zipsr_adamw.kernels import triton_v3
from zipsr_adamw.quant import philox4x32

_PKG_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_p0_01_capturable_sr_unbiased_and_parity() -> None:
    torch.manual_seed(0)
    p_nc = nn.Parameter(torch.ones(4096, dtype=torch.bfloat16))
    p_c = nn.Parameter(torch.ones(4096, dtype=torch.bfloat16))
    opt_nc = ZipSRAdamW(
        [p_nc], lr=1e-3, weight_decay=0.0, use_cautious=False, capturable=False, use_triton=False
    )
    opt_c = ZipSRAdamW(
        [p_c],
        lr=torch.tensor(1e-3),
        weight_decay=0.0,
        use_cautious=False,
        capturable=True,
        use_triton=False,
    )
    g = torch.full((4096,), 0.5, dtype=torch.bfloat16)
    for _ in range(200):
        p_nc.grad = g.clone()
        opt_nc.step()
        p_c.grad = g.clone()
        opt_c.step()

    assert torch.equal(p_nc, p_c)
    mean_c = float(p_c.float().mean().item())
    frozen_c = int((p_c.float() == 1.0).sum().item())
    assert abs(mean_c - 0.800) < 0.015
    assert frozen_c < 100


def test_p0_02_capturable_triton_no_float_sync_on_0d_tensors() -> None:
    class _StreamCaptureGuardTensor(torch.Tensor):
        def __float__(self) -> float:
            raise RuntimeError("forbidden float() host sync during capture")

    p = torch.ones(4096, dtype=torch.bfloat16)
    g = torch.ones(4096, dtype=torch.bfloat16)
    m_q = torch.full((2048,), 0x77, dtype=torch.uint8)
    m_s = torch.full((32,), 1e-12, dtype=torch.float32)
    v_q = torch.zeros(2048, dtype=torch.uint8)
    v_s = torch.full((32,), 1e-12, dtype=torch.float32)
    inv_bc1 = torch.tensor(10.0).as_subclass(_StreamCaptureGuardTensor)
    bc1 = torch.tensor(0.1).as_subclass(_StreamCaptureGuardTensor)
    inv_sbc2 = torch.tensor(31.6).as_subclass(_StreamCaptureGuardTensor)

    with patch.object(triton_v3, "TRITON_ZIPSR_AVAILABLE", True):
        with pytest.raises(ValueError, match="requires 0-D Tensor step_t"):
            triton_v3.launch_zipsr_single_step(
                p,
                g,
                m_q,
                m_s,
                v_q,
                v_s,
                None,
                lr=1e-3,
                beta1=0.9,
                beta2=0.999,
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sbc2,
                eps=1e-8,
                weight_decay=0.1,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
                base_seed=123,
            )

    shells_src = (
        Path(__file__).resolve().parents[2] / "src/zipsr_adamw/core/kernels/shells.py"
    ).read_text(encoding="utf-8")
    assert "tl.load(lr_ptr)" in shells_src
    assert "tl.load(step_ptr)" in shells_src
    assert "tl.int64" in shells_src  # P0-07


def test_p0_03_controller_auto_hooks_bf16_override_and_moe_flush() -> None:
    torch.manual_seed(0)
    m1 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    w_init = m1.weight.detach().clone()
    b1 = build_zipsr_adamw(m1, lr=1e-2, step_in_backward=True, use_triton=False)
    assert b1.controller is not None and len(b1.controller._hook_handles) > 0
    for _ in range(5):
        m1(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).mean().backward()
        b1.controller.step()
    assert float((m1.weight - w_init).abs().max().item()) > 0.0

    # ga=5 auto-installs hooks and allocates transient FP32 buffer
    m2 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    b2 = build_zipsr_adamw(
        m2, lr=1e-2, grad_accum=5, use_transient_fp32_grad="auto", use_triton=False
    )
    assert b2.controller is not None
    for idx in range(5):
        with b2.controller.microstep_context(idx):
            (m2(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).mean() / 5.0).backward()
    assert b2.controller.active_transient_bytes == 64 * 64 * 4

    # step_in_backward + ga=5 on BF16 must NOT crash assigning FP32 grad to BF16 t.grad
    m3 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    w3_init = m3.weight.detach().clone()
    b3 = build_zipsr_adamw(
        m3,
        lr=1e-2,
        grad_accum=5,
        use_transient_fp32_grad="auto",
        step_in_backward=True,
        use_triton=False,
    )
    assert b3.controller is not None
    for idx in range(5):
        with b3.controller.microstep_context(idx):
            (m3(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).mean() / 5.0).backward()
    b3.controller.step()
    assert float((m3.weight - w3_init).abs().max().item()) > 0.0

    # Conditional MoE expert A used in microstep 0, unused in microstep 1 -> flushed in step()
    m4_a = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    m4_b = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    mod4 = nn.ModuleList([m4_a, m4_b])
    w4a_init = m4_a.weight.detach().clone()
    b4 = build_zipsr_adamw(mod4, lr=1e-2, grad_accum=2, step_in_backward=True, use_triton=False)
    assert b4.controller is not None
    with b4.controller.microstep_context(0):
        (m4_a(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).mean() * 0.5).backward()
    with b4.controller.microstep_context(1):
        (m4_b(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).mean() * 0.5).backward()
    res4 = b4.controller.step()
    assert res4["flushed_params"] == 1
    assert float((m4_a.weight - w4a_init).abs().max().item()) > 0.0

    # Removing hooks manually fails closed in step()
    b4.controller.remove_hooks()
    with pytest.raises(RuntimeError, match="requires backward hooks"):
        b4.controller.step()


def test_p0_04_fp32_mantissa_preserved_and_cast_2d_option() -> None:
    lin = nn.Linear(64, 64, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0 + 1e-5)
    b = build_zipsr_adamw(
        lin,
        mode="bf16_sr_noeco",
        lr=1e-6,
        weight_decay=0.0,
        cast_2d_to_bf16=False,
        use_triton=False,
    )
    lin(torch.ones(2, 64)).sum().backward()
    b.optimizer.step()
    bits_after = lin.weight.detach().view(torch.int32) & 0xFFFF
    assert lin.weight.dtype is torch.float32
    assert int((bits_after != 0).sum().item()) == 4096
    assert float((lin.weight - (1.0 + 1e-5)).abs().max().item()) < 1e-5

    # Default cast_2d_to_bf16=True casts 2D non-embedding weight to BF16
    lin2 = nn.Linear(64, 64, bias=False)
    build_zipsr_adamw(lin2, mode="bf16_sr_noeco", use_triton=False)
    assert lin2.weight.dtype is torch.bfloat16

    # No kahan_i8 allocation on FP32 parameter even in bf16_int8_kahan mode
    p_fp32 = nn.Parameter(torch.randn(64, 64, dtype=torch.float32))
    opt_k = ZipSRAdamW([p_fp32], mode="bf16_int8_kahan", use_triton=False)
    p_fp32.grad = torch.randn_like(p_fp32)
    opt_k.step()
    assert "kahan_i8" not in opt_k.state[p_fp32]


def test_p0_05_accelerate_bridge_sync_step_clip_and_multiproc_guard() -> None:
    m = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    b = build_zipsr_adamw(
        m,
        lr=1e-2,
        weight_decay=0.0,
        use_cautious=False,
        grad_accum=5,
        use_transient_fp32_grad="auto",
        use_triton=False,
    )
    assert b.controller is not None
    acc = SimpleNamespace(
        sync_gradients=False, num_processes=1, clip_grad_norm_=torch.nn.utils.clip_grad_norm_
    )
    bridge = AccelerateZipSRBridge(acc, m, b.optimizer, b.controller, max_grad_norm=0.1)
    for _ in range(4):
        acc.sync_gradients = False
        m.weight.grad = torch.zeros_like(m.weight)
        bridge.after_backward()
        assert bridge.step() is False
    w_before = m.weight.float().clone()
    acc.sync_gradients = True
    m.weight.grad = torch.full_like(m.weight, 100.0)
    bridge.after_backward()
    assert bridge.step() is True
    assert float((m.weight.float() - w_before).abs().max().item()) > 0.0

    # Clipping must clip BF16 _transient_grad_overrides in-place
    m2 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    b2 = build_zipsr_adamw(
        m2,
        lr=1.0,
        weight_decay=0.0,
        use_cautious=False,
        grad_accum=5,
        use_transient_fp32_grad="auto",
        use_triton=False,
    )
    assert b2.controller is not None
    acc2 = SimpleNamespace(
        sync_gradients=False, num_processes=1, clip_grad_norm_=torch.nn.utils.clip_grad_norm_
    )
    bridge2 = AccelerateZipSRBridge(acc2, m2, b2.optimizer, b2.controller, max_grad_norm=0.1)
    for _ in range(4):
        m2.weight.grad = torch.full_like(m2.weight, 100.0)
        bridge2.after_backward()
    acc2.sync_gradients = True
    m2.weight.grad = torch.full_like(m2.weight, 1e-4)
    b2.controller.sync_transient_to_params()
    bridge2.clip_grad_norm_(max_norm=0.1)
    ov_norm = float(
        torch.linalg.vector_norm(b2.optimizer._transient_grad_overrides[id(m2.weight)]).item()
    )
    assert ov_norm == pytest.approx(0.1, rel=1e-3)

    # Multi-process without DDPTransientFP32GradController must fail closed
    acc_mp = SimpleNamespace(
        sync_gradients=False, num_processes=2, clip_grad_norm_=torch.nn.utils.clip_grad_norm_
    )
    bridge_mp = AccelerateZipSRBridge(acc_mp, m2, b2.optimizer, b2.controller)
    with pytest.raises(RuntimeError, match="num_processes > 1"):
        bridge_mp.after_backward()


def test_p0_06_hf_titan_protection_and_1d_bf16_sr() -> None:
    class _ToyHF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(128, 64)
            self.norm = nn.RMSNorm(64)
            self.fc = nn.Linear(64, 64, bias=False)
            self.lm_head = nn.Linear(64, 128, bias=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make_zipsr_factory(model=None, lr=1e-3)
    assert any("does not pass model/param_names" in str(w.message) for w in caught)

    with pytest.raises(TypeError, match="nn.Module"):
        ZipSROptimizerFactory(use_triton=False)([{"params": []}])

    # 1D BF16 RMSNorm (even untagged) goes to FP32 state and updates via BF16 SR
    norm_1d = nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
    big_norm_1d = nn.Parameter(torch.ones(4096, dtype=torch.bfloat16))
    opt = ZipSRAdamW([norm_1d, big_norm_1d], lr=1e-3, weight_decay=0.0, use_triton=False)
    for _ in range(50):
        norm_1d.grad = torch.full_like(norm_1d, 1e-4)
        big_norm_1d.grad = torch.full_like(big_norm_1d, 1e-4)
        opt.step()
    assert "exp_avg" in opt.state[norm_1d]
    assert "exp_avg" in opt.state[big_norm_1d]
    assert float((norm_1d - 1.0).abs().max().item()) > 0.0

    # TorchTitan match_titan_param_group splits groups cleanly
    m_tt = _ToyHF().to(torch.bfloat16)
    cfg = ZipSRTitanConfig(pattern=".*", weight_decay=0.1, use_triton=False)
    groups = match_titan_param_group(m_tt, cfg)
    assert isinstance(groups, list) and len(groups) >= 3
    opt_tt = cfg.build(params=groups)
    norm_grp = next(
        g for g in opt_tt.param_groups if any(p is m_tt.norm.weight for p in g["params"])
    )
    head_grp = next(
        g for g in opt_tt.param_groups if any(p is m_tt.lm_head.weight for p in g["params"])
    )
    assert norm_grp["weight_decay"] == 0.0
    assert head_grp["cautious_exempt"] is True
    assert opt_tt._should_apply_cautious(m_tt.lm_head.weight, head_grp) is False


def test_p1_01_chunked_ce_legacy_signature_and_mt_foreach_wiring() -> None:
    h = torch.randn(2, 8, 32, requires_grad=True)
    head = nn.Linear(32, 64, bias=False)
    targets = torch.randint(0, 64, (2, 8))
    loss = chunked_linear_cross_entropy(h, head.weight, targets, chunk_tokens=4)
    loss.backward()
    assert torch.isfinite(loss) and h.grad is not None and head.weight.grad is not None

    # Verify multi-tensor wiring + _foreach_addcdiv_ usage via CPU-safe mocks
    p1 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    n1 = nn.Parameter(torch.randn(64, dtype=torch.float32))
    n2 = nn.Parameter(torch.randn(64, dtype=torch.float32))
    opt = ZipSRAdamW([p1, p2, n1, n2], lr=1e-3, use_triton=True)
    for p in (p1, p2, n1, n2):
        p.grad = torch.randn_like(p)
    mt_calls: list[int] = []
    with (
        patch("zipsr_adamw.optim.TRITON_ZIPSR_AVAILABLE", True),
        patch("zipsr_adamw.optim.is_triton_device", return_value=True),
        patch.object(torch.Tensor, "is_cuda", new=True),
        patch(
            "zipsr_adamw.optim.launch_zipsr_multitensor_step",
            side_effect=lambda b, **kw: mt_calls.append(b["n_tensors"]),
        ),
        patch.object(torch, "_foreach_addcdiv_", wraps=torch._foreach_addcdiv_) as spy_fe,
    ):
        opt.step()
    assert mt_calls == [2]
    assert spy_fe.call_count == 1
    assert len(opt._mt_cache) == 1


def test_p1_02_chunked_ce_zero_graph_breaks_zero_item_and_wrapped_head() -> None:
    torch.manual_seed(0)
    h = torch.randn(2, 8, 32, requires_grad=True)
    head = nn.Linear(32, 64, bias=False)
    targets = torch.randint(0, 64, (2, 8))

    # Zero .item() calls in forward + backward
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected .item()")):
        loss = chunked_linear_cross_entropy(h, head, targets, chunk_size=4)
        loss.backward()

    # Zero Dynamo graph breaks + fullgraph=True compile
    torch._dynamo.reset()
    exp = torch._dynamo.explain(
        lambda a, b: chunked_linear_cross_entropy(a, head, b, chunk_size=4)
    )(h.detach(), targets)
    assert exp.graph_break_count == 0
    torch._dynamo.reset()
    fn_comp = torch.compile(
        lambda a, b: chunked_linear_cross_entropy(a, head, b, chunk_size=4),
        backend="eager",
        fullgraph=True,
    )
    out_comp = fn_comp(h.detach(), targets)
    assert torch.allclose(out_comp, loss.detach(), atol=1e-5)

    # Wrapped FP32 head: all-ignored + BF16 hidden
    class _WrappedFP32Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = nn.Linear(32, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x)

    whead = _WrappedFP32Head()
    all_ign = torch.full((2, 8), -100)
    h_ign = h.detach().clone().requires_grad_(True)
    loss_ign = chunked_linear_cross_entropy(h_ign, whead, all_ign, chunk_size=4)
    assert loss_ign.requires_grad is True
    loss_ign.backward()
    assert h_ign.grad is not None and torch.count_nonzero(h_ign.grad).item() == 0

    h_bf16 = h.detach().to(torch.bfloat16).requires_grad_(True)
    loss_mixed = chunked_linear_cross_entropy(h_bf16, whead, targets, chunk_size=4)
    loss_mixed.backward()
    assert torch.isfinite(loss_mixed)


def _ddp_p1_03_worker(rank: int, world_size: int, port: int, q: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        torch.manual_seed(123)

        class _TwoExpertNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.shared = nn.Linear(64, 64, bias=False)
                self.unused_always = nn.Linear(64, 64, bias=False)
                self.expert_a = nn.Linear(64, 64, bias=False)

            def forward(self, x: torch.Tensor, use_a: bool = False) -> torch.Tensor:
                out = self.shared(x)
                if use_a:
                    out = out + self.expert_a(x)
                return out

        # Case A: unused parameter packed into shared bucket (gradient_as_bucket_view=True)
        m2 = _TwoExpertNet()
        u2_init = m2.unused_always.weight.detach().clone()
        ddp_m2 = DDP(m2, find_unused_parameters=True, gradient_as_bucket_view=True)
        opt2 = ZipSRAdamW(ddp_m2.parameters(), lr=1e-1, weight_decay=0.1, use_triton=False)
        ctl2 = DDPTransientFP32GradController(ddp_m2, opt2, grad_accum=1)
        ddp_m2(torch.full((2, 64), 1.0), use_a=False).sum().backward()
        ctl2.step_and_release(set_to_none=True)
        unused_delta = float((m2.unused_always.weight - u2_init).abs().max().item())
        unused_has_state = m2.unused_always.weight in opt2.state

        # Case B: rank 0 runs expert_a only in no_sync() -> active_flags consensus keeps ranks synced
        m = _TwoExpertNet()
        ddp_m = DDP(m, find_unused_parameters=True, bucket_cap_mb=0.001)
        opt = ZipSRAdamW(ddp_m.parameters(), lr=1e-1, weight_decay=0.1, use_triton=False)
        ctl = DDPTransientFP32GradController(ddp_m, opt, grad_accum=2)
        with ddp_m.no_sync():
            (ddp_m(torch.full((2, 64), float(rank + 1)), use_a=(rank == 0)).sum() * 0.5).backward()
        (ddp_m(torch.full((2, 64), 1.0), use_a=False).sum() * 0.5).backward()
        ctl.step_and_release(set_to_none=True)
        expert_sum = float(m.expert_a.weight.abs().sum().item())

        # Case C: explicit missing-bucket guard fails closed if a touched param skipped _handle_bucket
        ctl_miss = DDPTransientFP32GradController(ddp_m, opt, grad_accum=1, register_hooks=False)
        ctl_miss._comm_hook_registered = True
        ctl_miss._touched_ids.add(id(m.expert_a.weight))
        ctl_miss._fp32_grads[id(m.expert_a.weight)] = torch.ones_like(m.expert_a.weight)
        raised_sync_err = False
        try:
            ctl_miss.step_and_release(set_to_none=True)
        except RuntimeError as e:
            raised_sync_err = "DDP rank-sync violation" in str(e)

        q.put((rank, unused_delta, unused_has_state, expert_sum, raised_sync_err))
    finally:
        dist.destroy_process_group()


def test_p1_03_ddp_unused_no_decay_and_missing_bucket_fail_closed() -> None:
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_p1_03_worker, args=(2, port, q), nprocs=2, join=True)
    r0, r1 = sorted([q.get(timeout=15) for _ in range(2)])
    assert r0[1] == 0.0 and r1[1] == 0.0
    assert r0[2] is False and r1[2] is False
    assert r0[3] == pytest.approx(r1[3], abs=1e-6)
    assert r0[4] is True and r1[4] is True


def _dtensor_p1_04_worker(rank: int, world_size: int, port: int, q: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        full_w = torch.randn(190, 128, dtype=torch.bfloat16)
        dt_uneven = nn.Parameter(distribute_tensor(full_w, mesh, [Shard(0)]))
        cfg = ZipSRTitanConfig(use_triton=False)
        assert cfg.state_format == "auto"
        opt_u = cfg.build(params=[dt_uneven])
        assert opt_u.state_format == "subclass"
        dt_uneven.grad = distribute_tensor(torch.randn_like(full_w), mesh, [Shard(0)])
        probe = opt_u.step_with_probe()
        st = opt_u.state[dt_uneven]
        local_type = type(st["exp_avg"].to_local()).__name__
        bpp = probe["state_bytes"] / float(dt_uneven.to_local().numel())
        q.put(
            (
                rank,
                local_type,
                probe["num_quantized_params"],
                probe["num_fp32_params"],
                round(bpp, 4),
            )
        )
    finally:
        dist.destroy_process_group()


def test_p1_04_fsdp_uneven_shard_and_subclass_ops() -> None:
    s = ZipSRState4Bit.zeros((32, 128), kind="nf4", dtype=torch.bfloat16)
    sv = s.view(-1)
    s_back = sv.view(32, 128)
    assert tuple(s_back.shape) == (32, 128)
    assert isinstance(torch.empty_like(s), ZipSRState4Bit)
    assert isinstance(s.new_empty((32, 128)), ZipSRState4Bit)
    assert type(s.new_empty((10,))) is torch.Tensor
    cat0 = torch.cat([s, s], dim=0)
    assert isinstance(cat0, ZipSRState4Bit) and tuple(cat0.shape) == (64, 128)
    sl_dim1 = s[:, :64]
    assert isinstance(sl_dim1, ZipSRState4Bit) and tuple(sl_dim1.shape) == (32, 64)

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_dtensor_p1_04_worker, args=(3, port, q), nprocs=3, join=True)
    rows = sorted([q.get(timeout=15) for _ in range(3)])
    for _r, ltype, nq, nf, bpp in rows:
        assert ltype == "ZipSRState4Bit"
        assert nq == 1 and nf == 0
        assert bpp == pytest.approx(1.0625, abs=1e-3)


@pytest.mark.parametrize("mode", ["bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"])
def test_p1_05_fallback_bf16_non_multiple_no_rtn_stagnation(mode: str) -> None:
    conv = nn.Conv2d(3, 64, kernel_size=7, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        conv.weight.fill_(1.0)
    opt = ZipSRAdamW(
        conv.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        mode=mode,
        use_cautious=False,
        use_triton=False,
    )
    for _ in range(100):
        conv.weight.grad = torch.full_like(conv.weight, 0.1)
        opt.step()
    assert float((conv.weight.float() - 1.0).abs().mean().item()) > 0.05


def test_p1_06_grouping_segments_pos_embed_3d_moe_and_eco_guard() -> None:
    assert "router" in DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
    assert "mlp.gate" in DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
    assert "gate" in DEFAULT_EXEMPT_CAUTIOUS_PATTERNS

    class _MoEToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pos_embed = nn.Parameter(torch.randn(1, 64, 64, dtype=torch.bfloat16))
            self.cls_token = nn.Parameter(torch.randn(1, 1, 64, dtype=torch.bfloat16))
            self.router = nn.Linear(64, 64, bias=False)
            self.gate_proj = nn.Linear(64, 128, bias=False)
            self.experts_w1 = nn.Parameter(torch.randn(4, 64, 64, dtype=torch.bfloat16))

    moe = _MoEToy().to(torch.bfloat16)
    assert match_exempt_cautious_param_names(moe) == {"router.weight"}
    assert match_exempt_cautious_param_names(moe, patterns=("gate",)) == set()
    promote_embeddings_and_norms_to_fp32(moe)
    assert moe.pos_embed.dtype is torch.float32
    assert moe.cls_token.dtype is torch.float32
    b = build_zipsr_adamw(moe, use_triton=False)
    assert b.optimizer.eco_ef_cap == pytest.approx(0.15)
    assert b.optimizer._should_apply_cautious(moe.experts_w1, b.optimizer.param_groups[0]) is True
    assert (
        b.optimizer._should_apply_cautious(moe.router.weight, b.optimizer.param_groups[0]) is False
    )

    # DIFF-1 guard
    with pytest.raises(ValueError, match="bf16_sr_noeco"):
        ZipSRAdamW(
            [nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))],
            mode="bf16_sr_noeco",
            eco_ef_gain=0.5,
        )


def test_p1_07_and_p1_08_defaults_mixin_and_packaging() -> None:
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    assert ZipSRAdamW([p], use_triton=False).emb_state_fp32 is False
    assert ZipSRTitanConfig().emb_state_fp32 is False

    pyproject_txt = (_PKG_ROOT / "pyproject.toml").read_text()
    assert "triton>=3.0" in pyproject_txt
    assert "https://github.com/a2o-labs/zipsr-adamw" in pyproject_txt
    assert "github.com/example" not in pyproject_txt
    codeowners_txt = (_PKG_ROOT / "CODEOWNERS").read_text()
    assert "placeholder" not in codeowners_txt.lower()
    assert "zipsr-adamw-maintainers" not in codeowners_txt
    assert any(ln.strip().startswith("*") and "@" in ln for ln in codeowners_txt.splitlines())
    readme_txt = (_PKG_ROOT / "README.md").read_text()
    assert "pytorch-triton-rocm" in readme_txt
    assert "triton-xpu" in readme_txt

    # Validate LLaMA-Factory Trainer mixin signature `create_optimizer(self)`
    import importlib.util

    hook_path = _PKG_ROOT / "examples" / "llamafactory_zipsr_hook.py"
    spec = importlib.util.spec_from_file_location("lf_hook", hook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeTrainer(mod.ZipSRTrainerMixin):  # type: ignore[misc]
        def __init__(self) -> None:
            self.model = nn.Linear(64, 64, bias=False)
            self.args = SimpleNamespace(
                learning_rate=1e-4,
                weight_decay=0.01,
                gradient_accumulation_steps=1,
                adam_beta1=0.9,
                adam_beta2=0.95,
                adam_epsilon=1e-8,
            )
            self.optimizer = None
            self.zipsr_optimizer_overrides = {"use_triton": False}

    tr = _FakeTrainer()
    opt = tr.create_optimizer()
    assert isinstance(opt, ZipSRAdamW) and tr.optimizer is opt


def test_p2_01_p2_02_p2_03_p2_04_p2_05_p2_06() -> None:
    # P2-01: Finite BF16 2e19 gradient must NOT poison block 0 to NaN
    p_inf = nn.Parameter(torch.ones(4096, dtype=torch.bfloat16))
    opt_inf = ZipSRAdamW([p_inf], lr=1e-3, use_triton=False)
    g_fin = torch.ones(4096, dtype=torch.bfloat16) * 0.01
    g_fin[0] = torch.tensor(2e19, dtype=torch.bfloat16)
    p_inf.grad = g_fin
    opt_inf.step()
    p_inf.grad = torch.ones(4096, dtype=torch.bfloat16) * 0.01
    opt_inf.step()
    assert int(torch.isnan(p_inf).sum().item()) == 0

    # P2-02: Exact Dyn4 grid points have prob_left == 0.0 across all 70 pairs
    inv_sbc2 = 1.0 / math.sqrt(0.05)
    for s_val in (0.0125, 0.037, 0.19, 0.73, 1.37):
        v_sc = torch.tensor([s_val], dtype=torch.float32)
        levels = torch.tensor(DYN4_LEVELS_TUPLE[1:15], dtype=torch.float32)
        v_pos = levels * v_sc
        inv_v_sc = 1.0 / v_sc
        sqrt_v_bc2 = torch.sqrt(v_pos) * inv_sbc2
        inv_den = 1.0 / (sqrt_v_bc2 + 1e-8)
        scale_sqrt_bc2 = torch.sqrt(v_sc) * inv_sbc2
        q_lo, p_left = dyn4_sr_prob_and_quant_nodiv(
            v_pos,
            sqrt_v_bc2,
            inv_den,
            inv_v_sc,
            scale_sqrt_bc2,
            1.0 / scale_sqrt_bc2,
            1e-8,
            torch.zeros_like(v_pos),
        )
        q_hi, _ = dyn4_sr_prob_and_quant_nodiv(
            v_pos,
            sqrt_v_bc2,
            inv_den,
            inv_v_sc,
            scale_sqrt_bc2,
            1.0 / scale_sqrt_bc2,
            1e-8,
            torch.full_like(v_pos, 1.0 - 1e-7),
        )
        expected_codes = torch.arange(1, 15, dtype=torch.uint8)
        assert torch.equal(q_lo, expected_codes)
        assert torch.equal(q_hi, expected_codes)
        assert torch.all((p_left == 0.0) | (p_left == 1.0))

    # P2-03: Titan init_optim_state(capturable=True) keeps step==0.0, group capturable load, migrate v1->v2
    p_t = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    cfg_t = ZipSRTitanConfig(capturable=True, use_triton=False)
    opt_t = cfg_t.build(params=[{"params": [p_t], "param_names": ["w"]}])
    opt_t.init_optim_state()
    assert float(opt_t.state[p_t]["step"].item()) == 0.0

    p_g = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_save = ZipSRAdamW([p_g], capturable=False, use_triton=False)
    p_g.grad = torch.randn_like(p_g)
    opt_save.step()
    sd = opt_save.state_dict()
    opt_load = ZipSRAdamW(
        [{"params": [p_g], "capturable": True}], capturable=False, use_triton=False
    )
    opt_load.load_state_dict(sd, load_hparams=False)
    assert isinstance(opt_load.state[p_g]["step"], torch.Tensor)

    v1_sd = {
        "state": {0: {"step": 3, "m": torch.zeros(16), "v": torch.ones(16)}},
        "param_groups": [
            {"params": [0], "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
        ],
        "zipsr_meta": {"schema_version": 1, "mode": "bf16_sr_noeco", "block_size": 128},
    }
    v2_sd = migrate_v1_state_dict(v1_sd)
    assert v2_sd["zipsr_meta"]["schema_version"] == ZIPSR_STATE_SCHEMA_VERSION == 2
    assert "exp_avg" in v2_sd["state"][0] and "exp_avg_sq" in v2_sd["state"][0]

    # P2-04: O(1) param cache + microstep_context restore
    p_extra = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_load.add_param_group({"params": [p_extra]})
    assert id(p_extra) in opt_load._param_index_cache
    m_c = nn.Linear(64, 64, bias=False)
    b_c = build_zipsr_adamw(m_c, grad_accum=2, use_triton=False)
    assert b_c.controller is not None
    with b_c.controller.microstep_context(1):
        assert b_c.controller._microstep_idx == 1
    assert b_c.controller._microstep_idx == 0

    # P2-05: maxnreg does NOT bypass torch.ops.zipsr_adamw.step_single
    with (
        patch.object(triton_v3, "TRITON_ZIPSR_AVAILABLE", True),
        patch.object(triton_v3, "_TRITON_OP_MODE", "triton_op"),
        patch.object(
            triton_v3,
            "triton_launch_kwargs",
            return_value={"num_warps": 1, "num_stages": 2, "maxnreg": 64},
        ),
        patch.object(torch.ops.zipsr_adamw, "step_single") as spy_op,
    ):
        triton_v3.launch_zipsr_single_step(
            torch.ones(4096, dtype=torch.bfloat16),
            torch.ones(4096, dtype=torch.bfloat16),
            torch.full((2048,), 0x77, dtype=torch.uint8),
            torch.full((32,), 1e-12, dtype=torch.float32),
            torch.zeros(2048, dtype=torch.uint8),
            torch.full((32,), 1e-12, dtype=torch.float32),
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=10.0,
            bc1=0.1,
            inv_sqrt_bc2=31.6,
            eps=1e-8,
            weight_decay=0.1,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            base_seed=1 << 40,
            maxnreg=64,
        )
    assert spy_op.call_count == 1
    # Trailing args after eff_maxnreg: (eff_cache_mod, eff_wpe, m_codebook_id).
    assert spy_op.call_args.args[-4] == 64

    # P2-06: full 64-bit seed (k1 != 0, 0 collisions in 112k draws) & Philox upper key/offset sensitivity
    seeds: set[int] = set()
    nonzero_hi = 0
    for step in range(1, 201):
        for pidx in range(560):
            s = compute_ddp_sr_step_seed(step, pidx)
            if (s >> 32) != 0:
                nonzero_hi += 1
            assert s not in seeds
            seeds.add(s)
    assert nonzero_hi > 110_000
    offs = torch.arange(8, dtype=torch.int64)
    a0, _, _, _ = philox4x32(1, offs)
    b0, _, _, _ = philox4x32(1 | (1 << 40), offs)
    c0, _, _, _ = philox4x32(1, offs | (1 << 35))
    assert not torch.equal(a0, b0)
    assert not torch.equal(a0, c0)
