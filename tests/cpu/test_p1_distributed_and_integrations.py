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
"""CPU tests for P1-4 ecosystem modules (`ZipSRState4Bit`, HSDP seed, async DDP, integrations)."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from zipsr_adamw import (
    DDPTransientFP32GradController,
    ZipSRAdamW,
    ZipSRState4Bit,
    build_zipsr_adamw,
    derive_hsdp_sr_seed,
    extract_dtensor_shard_coord,
)
from zipsr_adamw.integrations import (
    AccelerateZipSRBridge,
    ZipSROptimizerFactory,
    ZipSRTitanConfig,
    ZipSRTitanOptimizer,
    make_zipsr_factory,
)
from zipsr_adamw.integrations.torchtitan import match_titan_param_group


def test_zipsr_state_4bit_ops_slice_hash_and_weights_only(tmp_path: Path) -> None:
    torch.manual_seed(42)
    src = torch.randn(32, 128, dtype=torch.bfloat16)
    s = ZipSRState4Bit.from_float(src, kind="nf4", block_size=128, dtype=torch.bfloat16)

    # Deterministic process-independent blake2b hash
    h1 = s._stable_hash_for_caching()
    h2 = s._stable_hash_for_caching()
    assert h1 == h2 and len(h1) == 32

    # Flatten / unflatten roundtrip
    names, attrs = s.__tensor_flatten__()
    assert names == ["codes", "scale"]
    s2 = ZipSRState4Bit.__tensor_unflatten__({"codes": s.codes, "scale": s.scale}, attrs)
    assert torch.equal(s, s2)

    # view preserves facade dtype (fixes upstream leak to float32)
    sv = s.view(-1)
    assert sv.dtype is torch.bfloat16
    assert tuple(sv.shape) == (32 * 128,)

    # is_pinned check
    assert s.is_pinned() is False

    # slice.Tensor with negative index & sys.maxsize clamp
    sl = s[0:16]
    assert tuple(sl.shape) == (16, 128)
    assert sl.dtype is torch.bfloat16
    sl_tail = s[-8 : sys.maxsize]
    assert tuple(sl_tail.shape) == (8, 128)
    assert torch.allclose(sl_tail.dequantize().float(), s.dequantize().float()[-8:], atol=1e-6)

    # Unaligned slice fails closed (row_stride=64, 1*64 % 128 != 0)
    s_unaligned = ZipSRState4Bit.zeros((64, 64), kind="dyn4", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not aligned"):
        _ = s_unaligned[1:3]

    # copy_ and lerp.Scalar
    s_dst = ZipSRState4Bit.zeros((32, 128), kind="nf4", dtype=torch.bfloat16)
    s_dst.copy_(s)
    assert torch.equal(s_dst, s)
    lerped = torch.lerp(s.dequantize(), s_dst.dequantize(), 0.5)
    lerped_sub = torch.ops.aten.lerp.Scalar(s, s_dst, 0.5)
    assert lerped_sub.dtype is torch.bfloat16
    assert torch.allclose(lerped.float(), lerped_sub.float(), atol=1e-6)

    # weights_only=True checkpoint roundtrip
    ckpt = tmp_path / "state_sub.pt"
    torch.save({"s": s}, ckpt)
    loaded = torch.load(ckpt, weights_only=True)["s"]
    assert isinstance(loaded, ZipSRState4Bit)
    assert torch.equal(loaded, s)

    # End-to-end optimizer state_format="subclass"
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p], lr=1e-3, use_triton=False, state_format="subclass")
    p.grad = torch.randn_like(p)
    opt.step()
    assert isinstance(opt.state[p]["exp_avg"], ZipSRState4Bit)
    assert isinstance(opt.state[p]["exp_avg_sq"], ZipSRState4Bit)


def test_hsdp_seed_replicas_identical_shards_distinct_and_strided_shard() -> None:
    s_rep0 = derive_hsdp_sr_seed(77, 5, "layers.0.mlp.w1", (0, 1))
    s_rep1 = derive_hsdp_sr_seed(77, 5, "layers.0.mlp.w1", (0, 1))
    s_shard2 = derive_hsdp_sr_seed(77, 5, "layers.0.mlp.w1", (0, 2))
    s_other_fqn = derive_hsdp_sr_seed(77, 5, "layers.0.mlp.w2", (0, 1))
    assert s_rep0 == s_rep1
    assert s_rep0 != s_shard2
    assert s_rep0 != s_other_fqn

    class _FakePlacement:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def is_replicate(self) -> bool:
            return self.kind == "rep"

        def is_shard(self) -> bool:
            return self.kind in ("shard", "strided_shard")

        def is_partial(self) -> bool:
            return self.kind == "partial"

    class _FakeMesh:
        def __init__(self, ranks: list[int]) -> None:
            self.ranks = ranks

        def get_local_rank(self, dim: int) -> int:
            return self.ranks[dim]

    p_r0 = SimpleNamespace(
        device_mesh=_FakeMesh([0, 2]),
        placements=[_FakePlacement("rep"), _FakePlacement("strided_shard")],
    )
    p_r1 = SimpleNamespace(
        device_mesh=_FakeMesh([1, 2]),
        placements=[_FakePlacement("rep"), _FakePlacement("strided_shard")],
    )
    p_s3 = SimpleNamespace(
        device_mesh=_FakeMesh([0, 3]),
        placements=[_FakePlacement("rep"), _FakePlacement("strided_shard")],
    )
    assert extract_dtensor_shard_coord(p_r0) == (0, 2)
    assert extract_dtensor_shard_coord(p_r1) == (0, 2)
    assert extract_dtensor_shard_coord(p_s3) == (0, 3)

    p_partial = SimpleNamespace(device_mesh=_FakeMesh([0]), placements=[_FakePlacement("partial")])
    with pytest.raises(RuntimeError, match="Partial placement"):
        extract_dtensor_shard_coord(p_partial)


def test_capturable_zero_item_cpu() -> None:
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    lr_t = torch.tensor(1e-3, dtype=torch.float32)
    opt = ZipSRAdamW([p], lr=lr_t, capturable=True, use_triton=False)
    p.grad = torch.randn_like(p)
    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected .item()")):
        opt.step()
        opt.step()
    assert isinstance(opt.state[p]["step"], torch.Tensor)
    assert float(opt.state[p]["step"].item()) == 2.0


def test_torchtitan_accelerate_hf_and_axolotl_adapters() -> None:
    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 64)
            self.fc = nn.Linear(64, 64, bias=False)
            self.fc.weight.data = self.fc.weight.data.to(dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.embed_tokens(x).to(dtype=torch.bfloat16)).float()

    m = _Toy()
    cfg = ZipSRTitanConfig(pattern=".*", lr=5e-4, weight_decay=0.05, use_triton=False)
    groups = match_titan_param_group(m, cfg)
    assert isinstance(groups, list) and len(groups) >= 2
    opt = cfg.build(params=groups)
    assert isinstance(opt, ZipSRTitanOptimizer)
    assert "param_names" in opt.param_groups[0]
    assert "capturable" in opt.param_groups[0]

    w_before = m.fc.weight.detach().clone()
    opt.init_optim_state()
    assert torch.equal(m.fc.weight, w_before)
    assert opt.state[m.fc.weight]["step"] == 0

    # Flat DCP dict (no zipsr_meta) with #6663 load_hparams=False
    flat_sd = opt.state_dict()
    flat_sd.pop("zipsr_meta")
    opt.param_groups[0]["lr"] = 1e-4
    opt.load_state_dict(flat_sd)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)

    # Accelerate bridge respects sync_gradients
    acc = SimpleNamespace(sync_gradients=False, clip_grad_norm_=torch.nn.utils.clip_grad_norm_)
    m2 = _Toy()
    b2 = build_zipsr_adamw(m2, grad_accum=5, use_transient_fp32_grad="auto", use_triton=False)
    bridge = AccelerateZipSRBridge(acc, m2, b2.optimizer, b2.controller, max_grad_norm=1.0)
    m2(torch.randint(0, 64, (2, 4))).pow(2).mean().backward()
    bridge.after_backward()
    assert bridge.step() is False
    acc.sync_gradients = True
    m2(torch.randint(0, 64, (2, 4))).pow(2).mean().backward()
    assert bridge.step() is True

    # HF Trainer tuple + Axolotl double-call factory + param_groups stability
    cls, kw = make_zipsr_factory(lr=2e-5)  # type: ignore[misc]
    assert cls is ZipSRAdamW and kw["lr"] == pytest.approx(2e-5)
    t_args = SimpleNamespace(
        learning_rate=3e-5,
        weight_decay=0.02,
        gradient_accumulation_steps=2,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
    )
    opt_axo = ZipSROptimizerFactory(use_triton=False)(m2, t_args)
    n_groups = len(opt_axo.param_groups)
    sd_axo = opt_axo.state_dict()
    opt_axo.load_state_dict(sd_axo)
    assert len(opt_axo.param_groups) == n_groups


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, result_q: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1234)

        class _FrozenDDPNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(64, 64, bias=False)
                self.frozen = nn.Linear(64, 64, bias=False)
                self.unused = nn.Linear(64, 64, bias=False)
                self.frozen.weight.requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc1(x)

        base = _FrozenDDPNet()
        ddp_m = DDP(base, find_unused_parameters=True)
        opt = ZipSRAdamW(
            [p for p in ddp_m.parameters() if p.requires_grad], lr=1e-3, use_triton=False
        )
        ctl = DDPTransientFP32GradController(
            ddp_m,
            opt,
            grad_accum=2,
            scale_grads_by_inv_ga=False,
            async_comm=True,
            max_grad_norm=1.0,
        )
        # Microstep 0: no_sync()
        x0 = torch.full((2, 64), float(rank + 1))
        with ddp_m.no_sync():
            (ddp_m(x0).sum() * 0.5).backward()
        # Microstep 1: sync with async FP32 all_reduce
        x1 = torch.full((2, 64), float(rank + 2))
        (ddp_m(x1).sum() * 0.5).backward()
        stats = ctl.step_and_release(set_to_none=True)

        assert ctl.active_transient_bytes == 0
        assert base.fc1.weight.grad is None
        assert base.unused.weight.grad is None
        assert base.frozen.weight.grad is None
        result_q.put((rank, stats["touched_params"], float(base.fc1.weight.abs().sum().item())))
    finally:
        dist.destroy_process_group()


def test_2rank_cpu_gloo_ddp_async_hook_and_frozen_params() -> None:
    world_size = 2
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_worker, args=(world_size, port, q), nprocs=world_size, join=True)
    rows = [q.get(timeout=15) for _ in range(world_size)]
    rows.sort()
    assert len(rows) == 2
    # DDP with find_unused_parameters=True packs fc1 + unused (excludes frozen requires_grad=False).
    assert rows[0][1] in (1, 2) and rows[0][1] == rows[1][1]
    assert rows[0][2] == pytest.approx(rows[1][2], abs=1e-6)
