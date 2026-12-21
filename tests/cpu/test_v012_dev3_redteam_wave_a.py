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
"""Wave A regression tests (FIND-07, FIND-11, FIND-12, FIND-13, FIND-16, FIND-17, FIND-17b, FIND-20)."""

from __future__ import annotations

import gc
import inspect
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import (
    CPUOffloadZipSR,
    ZipSRAdamW,
    build_zipsr_adamw,
)
from zipsr_adamw.integrations.verl import ZipSRVerlAdamW, tag_verl_model_for_zipsr
from zipsr_adamw.kernels import WEIGHT_MODE_BF16_SR_NOECO

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_gloo_script(code: str, *, world_size: int) -> str:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(_free_port())
    env["PYTHONPATH"] = _SRC_DIR + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(textwrap.dedent(code))
        script_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-B", script_path, str(world_size)],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    finally:
        Path(script_path).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"gloo subprocess (ws={world_size}) failed rc={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def test_find16_ddp_rejected_for_step_in_backward_2rank_gloo() -> None:
    out = _run_gloo_script(
        """
        import os, sys, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        from zipsr_adamw import ZipSRAdamW, ZipsrEmb32StepController

        def worker(rank, ws, port):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                m = nn.parallel.DistributedDataParallel(nn.Linear(64, 64, bias=False))
                opt = ZipSRAdamW(m, lr=1e-3, use_triton=False)
                raised = False
                try:
                    ZipsrEmb32StepController(m, opt, step_in_backward=True)
                except ValueError as exc:
                    raised = "DistributedDataParallel" in str(exc) or "DDP" in str(exc)
                assert raised, "Expected ValueError rejecting DDP with step_in_backward=True"
                # Also reject multi-rank non-DTensor module even without DDP wrapper.
                raw_m = nn.Linear(64, 64, bias=False)
                raw_opt = ZipSRAdamW(raw_m, lr=1e-3, use_triton=False)
                raised_raw = False
                try:
                    ZipsrEmb32StepController(raw_m, raw_opt, step_in_backward=True)
                except ValueError:
                    raised_raw = True
                assert raised_raw, "Expected ValueError rejecting multi-rank non-DTensor step_in_backward=True"
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"])), nprocs=ws, join=True)
            print("FIND16_OK")
        """,
        world_size=2,
    )
    assert "FIND16_OK" in out


def test_find20_controller_state_dict_nan_warning_and_consecutive_final_guard() -> None:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False))
    bundle = build_zipsr_adamw(
        m,
        lr=1e-2,
        use_triton=False,
        step_in_backward=True,
        max_grad_norm=0.5,
        lagged_global_clip=True,
        cast_2d_to_bf16=False,
    )
    ctl = bundle.controller
    assert ctl is not None

    x = torch.randn(4, 64)
    with ctl.microstep_context(0):
        (m(x) * 10.0).sum().backward()
    info0 = ctl.step()
    assert info0["nonfinite_detected"] is False
    assert float(ctl._lagged_lr_scale_t.tolist()) < 1.0  # type: ignore[union-attr]
    saved_scale = float(ctl._lagged_lr_scale_t.tolist())  # type: ignore[union-attr]
    sd = ctl.state_dict()

    # Roundtrip into a fresh controller preserves lagged clip scale < 1.0.
    m2 = nn.Sequential(nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False))
    b2 = build_zipsr_adamw(
        m2,
        lr=1e-2,
        use_triton=False,
        step_in_backward=True,
        max_grad_norm=0.5,
        lagged_global_clip=True,
        cast_2d_to_bf16=False,
    )
    assert b2.controller is not None
    b2.controller.load_state_dict(sd)
    assert float(b2.controller._lagged_lr_scale_t.tolist()) == pytest.approx(saved_scale, rel=1e-6)  # type: ignore[union-attr]

    # Consecutive final microsteps without controller.step() fail closed with RuntimeError.
    with ctl.microstep_context(0):
        m(x).sum().backward()
    with pytest.raises(RuntimeError, match="step\\(\\)"):
        with ctl.microstep_context(0):
            m(x).sum().backward()
    ctl.step()

    # NaN gradient emits RuntimeWarning and reports nonfinite_detected=True.
    def _inject_nan(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out.view(-1)[0] = float("nan")
        return out

    h = m[0].weight.register_hook(_inject_nan)
    try:
        with ctl.microstep_context(0):
            m(x).sum().backward()
        with pytest.warns(RuntimeWarning, match="[Nn]on-finite|NaN"):
            info_nan = ctl.step()
        assert info_nan["nonfinite_detected"] is True
    finally:
        h.remove()


def test_find11_cpu_offload_load_state_dict_cpu_only_and_exception_cleanup() -> None:
    torch.manual_seed(0)
    m = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    base = ZipSRAdamW(m, lr=1e-3, use_triton=False)
    opt = CPUOffloadZipSR(base, pin_memory=False)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    m(x).sum().backward()
    opt.step()
    sd = opt.state_dict()

    seen_devices: list[torch.device] = []
    orig_to = torch.Tensor.to

    def _tracking_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        dev = kwargs.get("device")
        if dev is None and args and isinstance(args[0], (str, torch.device)):
            dev = args[0]
        if dev is not None:
            seen_devices.append(torch.device(dev))
        return orig_to(self, *args, **kwargs)  # type: ignore[arg-type]

    m2 = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    base2 = ZipSRAdamW(m2, lr=1e-3, use_triton=False)
    opt2 = CPUOffloadZipSR(base2, pin_memory=False)
    with patch.object(torch.Tensor, "to", _tracking_to):
        opt2.load_state_dict(sd)
    assert all(d.type == "cpu" for d in seen_devices), f"Non-CPU materialize: {seen_devices}"

    # Mid-step exception clears _mt_cache / propagates cleanly.
    m2.weight.grad = torch.randn_like(m2.weight)
    with patch.object(base2, "_step_one_param", side_effect=RuntimeError("boom_mid_step")):
        with pytest.raises(RuntimeError, match="boom_mid_step"):
            opt2.step()
    assert len(base2._mt_cache) == 0


def test_find12_verl_linear_bias_bf16_and_conv_not_moe() -> None:
    class _MiniVerl(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(64, 64, bias=True, dtype=torch.bfloat16)
            self.patch_embed = nn.Conv2d(
                3, 32, kernel_size=8, stride=8, bias=False, dtype=torch.bfloat16
            )

    vm = _MiniVerl()
    tag_verl_model_for_zipsr(vm)
    extra_kw: dict[str, object] = {}
    if "expert_chunked_3d" in inspect.signature(ZipSRAdamW.__init__).parameters:
        extra_kw["expert_chunked_3d"] = True
    opt = ZipSRVerlAdamW(
        vm.parameters(),
        lr=1e-3,
        mode="bf16_sr_noeco",
        use_triton=False,
        **extra_kw,
    )
    assert vm.q_proj.bias.dtype is torch.bfloat16
    assert vm.q_proj.weight.dtype is torch.bfloat16
    # Non-autocast forward MUST succeed (previously crashed Float != BFloat16).
    y = vm.q_proj(torch.randn(2, 64, dtype=torch.bfloat16))
    assert y.dtype is torch.bfloat16
    c = vm.patch_embed(torch.randn(1, 3, 16, 16, dtype=torch.bfloat16))
    assert c.dtype is torch.bfloat16
    if hasattr(opt, "_should_use_moe3d"):
        for grp in opt.param_groups:
            names = grp.get("param_names") or []
            if "patch_embed.weight" in names:
                assert grp.get("is_moe_grouped") is False
                p = grp["params"][names.index("patch_embed.weight")]
                assert opt._should_use_moe3d(p, grp) is False
                assert grp.get("fp32_state") is True


def test_find13_frozen_lora_base_weights_untouched_and_warning_on_mixed() -> None:
    class _FakeNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight

    class _MiniLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 64, dtype=torch.bfloat16)
            self.norm = _FakeNorm(64)
            self.q_proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
            self.lora_a = nn.Parameter(torch.randn(8, 64, dtype=torch.bfloat16) * 0.01)
            self.lora_b = nn.Parameter(torch.randn(64, 8, dtype=torch.bfloat16) * 0.01)
            self.embed_tokens.weight.requires_grad = False
            self.norm.weight.requires_grad = False
            self.q_proj.weight.requires_grad = False

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            x = self.norm(self.embed_tokens(idx))
            return self.q_proj(x) + (x @ self.lora_a.t()) @ self.lora_b.t()

    m = _MiniLoRA()
    build_zipsr_adamw(m, lr=1e-3, use_triton=False, cast_2d_to_bf16=True)
    assert m.embed_tokens.weight.dtype is torch.bfloat16
    assert m.norm.weight.dtype is torch.bfloat16
    # Non-autocast forward passes!
    out = m(torch.randint(0, 32, (2, 4)))
    assert out.dtype is torch.bfloat16

    # Mixed warning fires when trainable FP32 emb/norm coexists with already-BF16 linear.
    class _MixedBF16(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 64, dtype=torch.bfloat16)
            self.proj = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)

    mm = _MixedBF16()
    with pytest.warns(UserWarning, match="autocast"):
        build_zipsr_adamw(mm, lr=1e-3, use_triton=False, cast_2d_to_bf16=True)


def test_find17_fsdp2_unshard_backward_skipped_gc_and_find17b_combined_ctx() -> None:
    out = _run_gloo_script(
        """
        import gc, os, sys, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        from torch.distributed.fsdp import fully_shard
        from zipsr_adamw.losses import (
            ZipSRFSDP2LMHead,
            chunked_linear_cross_entropy,
            chunked_per_token_logps_and_entropy,
        )

        def worker(rank, ws, port):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
                    torch.manual_seed(42)
                    B, T, H, V = 2, 16, 64, 128
                    base_w = torch.randn(V, H, dtype=dt)
                    base_b = torch.randn(V, dtype=dt)
                    x_ref = torch.randn(B, T, H, dtype=dt)
                    y = torch.randint(0, V, (B, T))

                    # Dense ref
                    h_r = x_ref.clone().requires_grad_(True)
                    w_r = base_w.clone().requires_grad_(True)
                    b_r = base_b.clone().requires_grad_(True)
                    logits_r = torch.nn.functional.linear(h_r, w_r, b_r).float()
                    loss_r = torch.nn.functional.cross_entropy(logits_r[:, :-1].reshape(-1, V), y[:, 1:].reshape(-1))
                    lp_all = torch.nn.functional.log_softmax(logits_r[:, -9:-1], dim=-1)
                    lp_r = lp_all.gather(-1, y[:, -8:].unsqueeze(-1)).squeeze(-1)
                    ent_r = -(lp_all.exp() * lp_all).sum(dim=-1)
                    (loss_r + 0.1 * (lp_r.mean() + ent_r.mean())).backward()

                    # Standalone fsdp2_unshard=True CE + logps backward (FIND-17)
                    for fn_name in ("ce", "logps"):
                        lm = nn.Linear(H, V, bias=True, dtype=dt)
                        with torch.no_grad():
                            lm.weight.copy_(base_w)
                            lm.bias.copy_(base_b)
                        fully_shard(lm)
                        h = x_ref.clone().requires_grad_(True)
                        if fn_name == "ce":
                            out_v = chunked_linear_cross_entropy(h, lm, y, shift_labels=True, chunk_size=8, fsdp2_unshard=True)
                            out_v.backward()
                        else:
                            lp, ent = chunked_per_token_logps_and_entropy(
                                h, lm, y, logits_to_keep=8, shift_inputs=True, compute_entropy=True, chunk_size=8, fsdp2_unshard=True
                            )
                            (lp.mean() + ent.mean()).backward()
                        assert lm.weight.grad is not None, f"{fn_name} w.grad None"
                        assert hasattr(lm.weight, "placements")

                    # Exact Kaggle Suite 2 FIND-17b repro: combined unsharded_context() + 1 backward
                    lm_ctx = nn.Linear(H, V, bias=True, dtype=dt)
                    with torch.no_grad():
                        lm_ctx.weight.copy_(base_w)
                        lm_ctx.bias.copy_(base_b)
                    fully_shard(lm_ctx)
                    unshard_cnt = [0]
                    reshard_cnt = [0]
                    orig_u, orig_r = lm_ctx.unshard, lm_ctx.reshard
                    def _u(*a, **k):
                        unshard_cnt[0] += 1
                        return orig_u(*a, **k)
                    def _r(*a, **k):
                        reshard_cnt[0] += 1
                        return orig_r(*a, **k)
                    lm_ctx.unshard = _u
                    lm_ctx.reshard = _r
                    head_ctx = ZipSRFSDP2LMHead(lm_ctx, default_chunk_size=8)
                    h_c = x_ref.clone().requires_grad_(True)
                    orig_item = torch.Tensor.item
                    item_cnt = [0]
                    def _item(self):
                        item_cnt[0] += 1
                        return orig_item(self)
                    torch.Tensor.item = _item
                    try:
                        with head_ctx.unsharded_context():
                            loss_c = head_ctx.chunked_loss(h_c, y, shift_labels=True)
                            lp_c, ent_c = head_ctx.chunked_logps_and_entropy(
                                h_c, y, logits_to_keep=8, shift_inputs=True, compute_entropy=True
                            )
                            (loss_c + 0.1 * (lp_c.mean() + ent_c.mean())).backward()
                    finally:
                        torch.Tensor.item = orig_item
                    assert item_cnt[0] == 0, f"Unexpected .item() calls: {item_cnt[0]}"
                    assert unshard_cnt[0] == 1 and reshard_cnt[0] == 1, f"counts={(unshard_cnt[0], reshard_cnt[0])}"
                    assert lm_ctx.weight.grad is not None, f"combined FIND-17b w.grad None ({dt})"
                    assert float((loss_c.detach().float() - loss_r.detach().float()).abs().tolist()) < tol
                    assert float((lp_c.detach().float() - lp_r.detach().float()).abs().max().tolist()) < tol
                    assert float((ent_c.detach().float() - ent_r.detach().float()).abs().max().tolist()) < tol

                    # Skipped backward reshards cleanly on GC without leaking hooks
                    lm_skip = nn.Linear(H, V, bias=True, dtype=dt)
                    fully_shard(lm_skip)
                    head_skip = ZipSRFSDP2LMHead(lm_skip, default_chunk_size=8)
                    loss_s = head_skip.chunked_loss(x_ref.clone().requires_grad_(True), y, shift_labels=True)
                    del loss_s
                    gc.collect()
                    assert head_skip._active_owners == 0, f"Leaked _active_owners={head_skip._active_owners}"

                    # Sequential separate backward calls inside one unsharded_context()
                    lm_seq = nn.Linear(H, V, bias=True, dtype=dt)
                    fully_shard(lm_seq)
                    head_seq = ZipSRFSDP2LMHead(lm_seq, default_chunk_size=8)
                    with head_seq.unsharded_context():
                        l1 = head_seq.chunked_loss(x_ref.clone().requires_grad_(True), y, shift_labels=True)
                        l1.backward()
                        lp2, ent2 = head_seq.chunked_logps_and_entropy(
                            x_ref.clone().requires_grad_(True), y, logits_to_keep=8, shift_inputs=True, compute_entropy=True
                        )
                        (lp2.mean() + ent2.mean()).backward()
                    assert lm_seq.weight.grad is not None
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"])), nprocs=ws, join=True)
            print("FIND17_17B_OK")
        """,
        world_size=2,
    )
    assert "FIND17_17B_OK" in out


def test_find17_hsdp_4rank_preserves_shard_mesh_size_2() -> None:
    out = _run_gloo_script(
        """
        import os, sys, torch, torch.nn as nn, torch.distributed as dist, torch.multiprocessing as mp
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        from zipsr_adamw.losses import ZipSRFSDP2LMHead

        def worker(rank, ws, port):
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(port)
            dist.init_process_group("gloo", rank=rank, world_size=ws)
            try:
                mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "shard"))
                lm = nn.Linear(64, 128, bias=True, dtype=torch.float32)
                fully_shard(lm, mesh=mesh, reshard_after_forward=2)
                pg = lm._get_fsdp_state()._fsdp_param_group
                before = pg.post_forward_mesh_info.shard_mesh_size
                assert before == 2, f"Expected shard_mesh_size=2, got {before}"
                head = ZipSRFSDP2LMHead(lm, default_chunk_size=8)
                x = torch.randn(2, 16, 64, requires_grad=True)
                y = torch.randint(0, 128, (2, 16))
                with head.unsharded_context():
                    loss = head.chunked_loss(x, y, shift_labels=True)
                    loss.backward()
                after = pg.post_forward_mesh_info.shard_mesh_size
                assert after == 2, f"HSDP shard_mesh_size corrupted: {before} -> {after}"
            finally:
                dist.destroy_process_group()

        if __name__ == "__main__":
            ws = int(sys.argv[1])
            mp.spawn(worker, args=(ws, int(os.environ["MASTER_PORT"])), nprocs=ws, join=True)
            print("FIND17_HSDP_OK")
        """,
        world_size=4,
    )
    assert "FIND17_HSDP_OK" in out


def test_find07_mt_flushes_before_bf16_fp32_state_and_batched_sr_parity() -> None:
    # Parity: batched BF16-SR fp32_state matches single-param _step_fp32_state_param bit-for-bit.
    torch.manual_seed(0)
    p1 = nn.Parameter(torch.randn(128, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(127, dtype=torch.bfloat16))  # odd length exercises slice path
    r1 = nn.Parameter(p1.detach().clone())
    r2 = nn.Parameter(p2.detach().clone())
    g1 = torch.randn_like(p1)
    g2 = torch.randn_like(p2)

    opt_b = ZipSRAdamW(
        [{"params": [p1, p2], "fp32_state": True, "cautious_exempt": True}],
        lr=1e-2,
        weight_decay=0.01,
        mode="bf16_sr_noeco",
        use_triton=False,
    )
    opt_r = ZipSRAdamW(
        [{"params": [r1, r2], "fp32_state": True, "cautious_exempt": True}],
        lr=1e-2,
        weight_decay=0.01,
        mode="bf16_sr_noeco",
        use_triton=False,
    )
    for _ in range(3):
        p1.grad, p2.grad = g1.clone(), g2.clone()
        r1.grad, r2.grad = g1.clone(), g2.clone()
        opt_b.step()
        # Run reference sequentially via single-param path.
        with torch.no_grad():
            for li, pr in enumerate((r1, r2)):
                st = opt_r.state.setdefault(
                    pr,
                    opt_r._init_param_state(
                        pr, opt_r.param_groups[0], use_fp32_state=True, capturable=False
                    ),
                )
                opt_r._step_fp32_state_param(
                    pr,
                    pr.grad,
                    st,
                    lr=1e-2,
                    b1=0.9,
                    b2=0.999,
                    eps=1e-8,
                    wd=0.01,
                    capturable=False,
                    use_cautious=False,
                    base_seed=opt_r._derive_seed(pr, opt_r.param_groups[0], li, li, 0),
                )
    assert torch.equal(p1, r1)
    assert torch.equal(p2, r2)

    # Flush order: mt_buckets launch precedes BF16 fp32_state fallback.
    events: list[str] = []
    q_p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    fb_p = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    opt_ord = ZipSRAdamW(
        [
            {"params": [fb_p], "fp32_state": True, "cautious_exempt": True},
            {"params": [q_p], "fp32_state": False},
        ],
        lr=1e-3,
        mode="bf16_int8_kahan",
        use_triton=True,
    )
    fb_p.grad = torch.randn_like(fb_p)
    q_p.grad = torch.randn_like(q_p)
    orig_fb = opt_ord._step_fp32_state_param

    def _rec_fb(*args: object, **kwargs: object) -> None:
        events.append("fp32_fallback")
        return orig_fb(*args, **kwargs)  # type: ignore[arg-type]

    def _rec_mt(*args: object, **kwargs: object) -> None:
        events.append("mt_launch")

    with (
        patch("zipsr_adamw.optim.TRITON_ZIPSR_AVAILABLE", True),
        patch("zipsr_adamw.optim.is_triton_device", return_value=True),
        patch("zipsr_adamw.optim.validate_triton_kernel_dtypes", return_value=True),
        patch("zipsr_adamw.optim.launch_zipsr_single_step", side_effect=_rec_mt),
        patch.object(opt_ord, "_step_fp32_state_param", side_effect=_rec_fb),
    ):
        opt_ord.step()
    assert events == ["mt_launch", "fp32_fallback"], f"Unexpected flush order: {events}"
    assert WEIGHT_MODE_BF16_SR_NOECO == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gc.collect()
