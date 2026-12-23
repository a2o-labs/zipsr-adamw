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
"""CPU regression tests for `v0.2.0` (`LayerPagedZipSR` & `ZipSRHostOptimizer` MegaTrain plugin)."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import zipsr_adamw
from zipsr_adamw.distributed import LayerPagedZipSR, estimate_megatrain_vs_zipsr_host_ram
from zipsr_adamw.integrations import ZipSRHostOptimizer, attach_zipsr_to_megatrain


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int = 64, ffn_dim: int = 128) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.o_proj(F.silu(self.q_proj(h)))
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)))
        return x


class _ToyTransformer(nn.Module):
    def __init__(
        self,
        vocab: int = 128,
        d_model: int = 64,
        n_layers: int = 4,
        ffn_dim: int = 128,
        *,
        use_ckpt: bool = False,
        use_reentrant: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_ToyBlock(d_model, ffn_dim) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.use_ckpt = use_ckpt
        self.use_reentrant = use_reentrant

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            if self.use_ckpt:
                x = checkpoint(layer, x, use_reentrant=self.use_reentrant)
            else:
                x = layer(x)
        return self.lm_head(self.norm_f(x))


class _MockCPUMasterModel:
    """Duck-typed subset of MegaTrain `CPUMasterModel` (`get_parameters`, `cpu_layers`, `_sync_params_to_gpu`)."""

    def __init__(self, d_model: int = 128, ffn_dim: int = 512, vocab: int = 64) -> None:
        self.embed = nn.Embedding(vocab, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.block = nn.Sequential()
        self.block.add_module("fc1", nn.Linear(d_model, ffn_dim, bias=False))
        self.block.add_module("fc2", nn.Linear(ffn_dim, d_model, bias=False))
        self.cpu_layers = [self.block]
        self.sync_calls = 0

    def get_parameters(self) -> list[tuple[str, nn.Parameter]]:
        items: list[tuple[str, nn.Parameter]] = [
            ("embed_tokens.weight", self.embed.weight),
            ("input_layernorm.weight", self.norm.weight),
            ("input_layernorm.bias", self.norm.bias),
            ("layers.0.mlp.gate_proj.weight", self.block.fc1.weight),
            ("layers.0.mlp.down_proj.weight", self.block.fc2.weight),
        ]
        return items

    def _sync_params_to_gpu(self) -> None:
        self.sync_calls += 1


def test_top_level_lazy_exports_and_version() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    assert "LayerPagedZipSR" in zipsr_adamw.__all__
    assert zipsr_adamw.LayerPagedZipSR is not None
    for name in (
        "ZipSRHostOptimizer",
        "attach_zipsr_to_megatrain",
    ):
        assert name in zipsr_adamw._COMPAT_EXPORTS
        assert hasattr(zipsr_adamw, name)
        assert getattr(zipsr_adamw, name) is not None
    assert "estimate_megatrain_vs_zipsr_host_ram" in zipsr_adamw._COMPAT_EXPORTS
    assert zipsr_adamw.estimate_megatrain_vs_zipsr_host_ram is not None


def test_estimate_megatrain_vs_zipsr_host_ram_crossover() -> None:
    r14 = estimate_megatrain_vs_zipsr_host_ram(
        14.0, host_ram_gb=176.0, gpu_vram_gb=96.0, emb_share=0.02, pinned_overhead_gb=6.0
    )
    r145 = estimate_megatrain_vs_zipsr_host_ram(
        14.5, host_ram_gb=176.0, gpu_vram_gb=96.0, emb_share=0.02, pinned_overhead_gb=6.0
    )
    r50 = estimate_megatrain_vs_zipsr_host_ram(
        50.0, host_ram_gb=176.0, gpu_vram_gb=96.0, emb_share=0.02, pinned_overhead_gb=6.0
    )
    r_trunk = estimate_megatrain_vs_zipsr_host_ram(
        50.0, host_ram_gb=176.0, emb_share=0.0, pinned_overhead_gb=6.0
    )

    expected_keys = {
        "num_params_b",
        "host_ram_gb",
        "gpu_vram_gb",
        "usable_host_ram_gb",
        "megatrain_fp32_gb",
        "zipsr_host_gb",
        "fits_megatrain",
        "fits_zipsr",
        "compression_ratio",
        "max_params_b_megatrain",
        "max_params_b_zipsr",
    }
    assert set(r14.keys()) == expected_keys
    assert r14["usable_host_ram_gb"] == pytest.approx(170.0)
    assert r14["fits_megatrain"] is True
    assert r145["fits_megatrain"] is False
    assert r145["fits_zipsr"] is True
    assert r50["fits_megatrain"] is False
    assert r50["fits_zipsr"] is True
    assert r14["max_params_b_megatrain"] == pytest.approx(170.0 / 12.0, rel=1e-4)
    assert r50["max_params_b_zipsr"] == pytest.approx(52.4489, rel=1e-3)
    assert r50["compression_ratio"] >= 3.6
    assert r_trunk["compression_ratio"] == pytest.approx(12.0 / 3.0625, rel=1e-4)

    with pytest.raises(ValueError):
        estimate_megatrain_vs_zipsr_host_ram(0.0)
    with pytest.raises(ValueError):
        estimate_megatrain_vs_zipsr_host_ram(10.0, emb_share=1.5)


def test_layer_paged_zipsr_convergence_sentinels_and_detach() -> None:
    torch.manual_seed(0)
    model = _ToyTransformer(vocab=64, d_model=64, n_layers=4, ffn_dim=128)
    orig_shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    orig_dtypes = {n: p.dtype for n, p in model.named_parameters()}

    from zipsr_adamw.core.runtime_meta import get_layer_pager

    pager = LayerPagedZipSR(model, lr=3e-3, weight_decay=0.01, pin_memory=False, use_triton=False)
    assert not hasattr(model, "_zipsr_layer_pager")
    assert get_layer_pager(model) is pager
    # Eligible 2D trunk weights replaced with 0-element sentinels; Emb32/LN32 stay live FP32.
    assert model.embed_tokens.weight.numel() == 64 * 64
    assert model.embed_tokens.weight.dtype == torch.float32
    assert model.layers[0].norm1.weight.numel() == 64
    assert model.layers[0].norm1.weight.dtype == torch.float32
    for layer in model.layers:
        assert layer.q_proj.weight.numel() == 0
        assert layer.gate_proj.weight.numel() == 0

    ids = torch.randint(0, 64, (2, 8))
    tgt = torch.randint(0, 64, (2, 8))
    losses: list[float] = []
    for _ in range(12):
        pager.zero_grad()
        logits = model(ids)
        loss = F.cross_entropy(logits.view(-1, 64), tgt.view(-1))
        losses.append(float(loss.item()))
        loss.backward()
        pager.step()
    assert losses[-1] < losses[0], f"Expected loss descent, got {losses}"

    rep = pager.report_host_vs_device_bytes()
    assert set(rep.keys()) == {
        "host_weight_bytes",
        "host_state_bytes",
        "slab_host_bytes",
        "host_total_bytes",
        "cpu_resident_param_bytes",
        "device_resident_bytes",
        "total_host_bpp",
        "megatrain_fp32_equiv_bytes",
        "host_compression_ratio",
        "num_paged_layers",
        "num_paged_params",
        "states_initialized",
    }
    assert rep["num_paged_layers"] == 4
    assert rep["device_resident_bytes"] == 0
    assert rep["states_initialized"] is True
    assert rep["total_host_bpp"] == pytest.approx(3.0625, rel=1e-3)
    assert rep["host_compression_ratio"] > 3.8

    # Detach restores full live tensors on current devices and host-slab dtypes (`BF16` when demoted).
    paged_names = {n for n, p in model.named_parameters() if p in pager.host_weights}
    pager.detach_layer_hooks()
    assert not hasattr(model, "_zipsr_layer_pager")
    assert get_layer_pager(model) is None
    for n, p in model.named_parameters():
        assert tuple(p.shape) == orig_shapes[n]
        expected_dt = torch.bfloat16 if n in paged_names else orig_dtypes[n]
        assert p.dtype == expected_dt
        assert p.numel() > 0


def test_layer_paged_zipsr_autograd_grad_no_mutation_and_lr_scale_zero() -> None:
    torch.manual_seed(1)
    block = _ToyBlock(d_model=64, ffn_dim=128)
    wrapper = nn.Module()
    wrapper.layers = nn.ModuleList([block])  # type: ignore[attr-defined]
    pager = LayerPagedZipSR(wrapper, lr=1e-2, weight_decay=0.1, pin_memory=False, use_triton=False)

    w_before = {p: pager.host_weights[p].clone() for p in pager.host_weights}
    x = torch.randn(2, 4, 64, requires_grad=True)
    y = wrapper.layers[0](x)
    gx = torch.autograd.grad(y.sum(), x)[0]
    assert torch.isfinite(gx).all()
    assert len(pager._pending_grads) == 0
    for p, wb in w_before.items():
        assert torch.equal(pager.host_weights[p], wb)
    assert len(pager.host_state) == 0

    # Even stepping right after autograd.grad must remain a complete no-op.
    pager.step()
    assert len(pager.host_state) == 0
    for p, wb in w_before.items():
        assert torch.equal(pager.host_weights[p], wb)

    # Normal backward followed by lr_scale=0.0 skips weight and state mutations.
    y2 = wrapper.layers[0](x.detach())
    y2.sum().backward()
    assert len(pager._pending_grads) > 0
    pager.step(lr_scale=0.0)
    assert len(pager._pending_grads) == 0
    for p, wb in w_before.items():
        assert torch.equal(pager.host_weights[p], wb)
    assert len(pager.host_state) == 0
    pager.detach_layer_hooks()


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_layer_paged_zipsr_checkpoint_and_eval_safety(use_reentrant: bool) -> None:
    torch.manual_seed(2)
    model = _ToyTransformer(
        vocab=64, d_model=64, n_layers=3, ffn_dim=128, use_ckpt=True, use_reentrant=use_reentrant
    )
    pager = LayerPagedZipSR(model, lr=1e-3, weight_decay=0.01, pin_memory=False, use_triton=False)

    # Eval under torch.no_grad() must never poison checkpoint or pending caches.
    ids_eval = torch.randint(0, 64, (1, 4))
    with torch.no_grad():
        out_eval = model(ids_eval)
    assert torch.isfinite(out_eval).all()
    assert len(pager._ckpt_layers) == 0
    assert len(pager._fwd_seen_layers) == 0
    assert len(pager._bwd_weight_pin) == 0
    assert len(pager._staged_grads) == 0
    assert len(pager._pending_grads) == 0

    # Checkpointed forward + backward + step.
    ids = torch.randint(0, 64, (2, 6))
    tgt = torch.randint(0, 64, (2, 6))
    loss1 = F.cross_entropy(model(ids).view(-1, 64), tgt.view(-1))
    loss1.backward()
    assert pager.max_pinned_layers_seen <= 1
    if not use_reentrant:
        assert pager.bwd_pin_hits >= 1
    assert len(pager._pending_grads) > 0
    pager.step()
    assert len(pager._ckpt_layers) == 0
    assert len(pager._fwd_seen_layers) == 0
    assert len(pager._bwd_weight_pin) == 0
    assert len(pager._pending_grads) == 0

    # Post-step eval remains clean.
    with torch.no_grad():
        out_eval2 = model(ids_eval)
    assert torch.isfinite(out_eval2).all()
    assert len(pager._ckpt_layers) == 0
    pager.detach_layer_hooks()


def test_layer_paged_zipsr_state_dict_load_assign_and_ddp_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(3)
    model = _ToyTransformer(vocab=64, d_model=64, n_layers=2, ffn_dim=128)
    pager = LayerPagedZipSR(model, lr=1e-3, weight_decay=0.01, pin_memory=False, use_triton=False)

    sd = model.state_dict()
    assert sd["layers.0.q_proj.weight"].shape == (64, 64)
    assert sd["layers.1.gate_proj.weight"].shape == (128, 64)

    # Queue pending grads, then load_state_dict -> must refresh host weights & clear pending grads.
    ids = torch.randint(0, 64, (2, 4))
    model(ids).sum().backward()
    assert len(pager._pending_grads) > 0

    sd_mod = {k: v.clone() for k, v in sd.items()}
    sd_mod["layers.0.q_proj.weight"] = torch.full_like(sd["layers.0.q_proj.weight"], 0.25)
    model.load_state_dict(sd_mod, strict=True, assign=False)
    assert len(pager._pending_grads) == 0
    assert torch.allclose(
        pager.host_weights[model.layers[0].q_proj.weight],
        torch.full((64, 64), 0.25, dtype=torch.bfloat16),
    )

    with pytest.raises(RuntimeError, match="assign=True"):
        model.load_state_dict(sd_mod, strict=True, assign=True)

    # zero_grad clears pending grads.
    model(ids).sum().backward()
    assert len(pager._pending_grads) > 0
    pager.zero_grad()
    assert len(pager._pending_grads) == 0
    assert len(pager._staged_grads) == 0
    pager.detach_layer_hooks()

    # Fail closed on DistributedDataParallel wrapper.
    class _FakeDDP(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.module = mod

    monkeypatch.setattr(nn.parallel, "DistributedDataParallel", _FakeDDP)
    fake_ddp = _FakeDDP(_ToyTransformer(vocab=32, d_model=64, n_layers=1, ffn_dim=128))
    with pytest.raises(RuntimeError, match="DistributedDataParallel"):
        LayerPagedZipSR(fake_ddp, layers=fake_ddp.module.layers, pin_memory=False, use_triton=False)


def test_megatrain_host_optimizer_mock_sync_demotion_nan_guard_and_roundtrip() -> None:
    torch.manual_seed(7)
    master = _MockCPUMasterModel(d_model=128, ffn_dim=512, vocab=64)
    opt = attach_zipsr_to_megatrain(
        master,
        lr=1e-2,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        sync_on_step=True,
        pin_memory=False,
        use_triton=False,
    )
    assert isinstance(opt, ZipSRHostOptimizer)
    # Eligible 2D weights demoted to BF16; Emb32/LN32 retained in FP32.
    assert master.block.fc1.weight.dtype == torch.bfloat16
    assert master.block.fc2.weight.dtype == torch.bfloat16
    assert master.embed.weight.dtype == torch.float32
    assert master.norm.weight.dtype == torch.float32
    assert master.norm.bias.dtype == torch.float32

    x_idx = torch.randint(0, 64, (4, 8))
    target = torch.randn(4, 8, 128)
    losses: list[float] = []
    for _ in range(10):
        opt.zero_grad()
        h = master.norm(master.embed(x_idx)).to(torch.bfloat16)
        h = master.block.fc2(F.silu(master.block.fc1(h))).to(torch.float32)
        loss = F.mse_loss(h, target)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
    assert losses[-1] < losses[0], f"Expected descent over 10 steps, got {losses}"
    assert master.sync_calls == 10

    rep = opt.report_host_memory_bytes()
    assert set(rep.keys()) == {
        "host_weight_bytes",
        "host_state_bytes",
        "host_total_bytes",
        "total_host_bpp",
        "fp32_adamw_equiv_bytes",
        "host_compression_ratio",
        "demoted_bf16_params",
        "retained_fp32_params",
    }
    assert rep["demoted_bf16_params"] == 2
    assert rep["retained_fp32_params"] == 3
    # Exact analytical host RAM matches 3.0625 B/p trunk + 12.0 B/p Emb32/LN32 (131072 vs 8448 params -> 3.33x).
    expected_bytes = int(131072 * 3.0625 + 8448 * 12)
    assert rep["host_total_bytes"] == expected_bytes
    assert rep["host_compression_ratio"] == pytest.approx((139520 * 12) / expected_bytes, rel=1e-4)

    # Pure trunk-only layer hits ~3.92x exact!
    trunk_p = nn.Parameter(torch.randn(512, 512))
    trunk_opt = ZipSRHostOptimizer(
        [("layers.0.q_proj.weight", trunk_p)],
        lr=1e-3,
        weight_decay=0.01,
        pin_memory=False,
        use_triton=False,
    )
    trunk_p.grad = torch.randn_like(trunk_p)
    trunk_opt.step()
    trunk_rep = trunk_opt.report_host_memory_bytes()
    assert trunk_rep["total_host_bpp"] == pytest.approx(3.0625, rel=1e-3)
    assert trunk_rep["host_compression_ratio"] == pytest.approx(12.0 / 3.0625, rel=1e-3)

    # lr=0.0, wd=0.0 with NaN grad leaves weights & state completely untouched.
    p_nan = nn.Parameter(torch.randn(64, 64))
    opt_nan = ZipSRHostOptimizer(
        [("layers.0.q_proj.weight", p_nan)],
        lr=0.0,
        weight_decay=0.0,
        pin_memory=False,
        use_triton=False,
    )
    w_snap = p_nan.data.clone()
    p_nan.grad = torch.full((64, 64), float("nan"), dtype=p_nan.dtype)
    opt_nan.step()
    assert torch.equal(p_nan.data, w_snap)
    assert len(opt_nan.state) == 0

    # state_dict() / load_state_dict() exact step parity.
    saved_master_w = {k: v.data.clone() for k, v in master.get_parameters()}
    saved_sd = copy.deepcopy(opt.state_dict())

    grad_probe = {k: torch.randn_like(v) for k, v in master.get_parameters()}
    for k, v in master.get_parameters():
        v.grad = grad_probe[k].clone()
    opt.sync_on_step = False
    opt.step()
    ref_after = {k: v.data.clone() for k, v in master.get_parameters()}
    assert master.sync_calls == 10  # sync_on_step=False honored

    for k, v in master.get_parameters():
        v.data.copy_(saved_master_w[k])
    opt.load_state_dict(saved_sd)
    for k, v in master.get_parameters():
        v.grad = grad_probe[k].clone()
    opt.step()
    for k, v in master.get_parameters():
        assert torch.equal(v.data, ref_after[k]), f"Mismatch after state_dict roundtrip on {k}"


def test_zero_eager_infinity_or_megatrain_imports() -> None:
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    script = (
        "import sys\n"
        f"sys.path = [{repo_src!r}] + sys.path\n"
        "import zipsr_adamw\n"
        "loaded_bare = [m for m in sys.modules if m == 'zipsr_adamw' or m.startswith('zipsr_adamw.')]\n"
        "assert loaded_bare == ['zipsr_adamw'], loaded_bare\n"
        "assert 'infinity' not in sys.modules and 'megatrain' not in sys.modules\n"
        "from zipsr_adamw.distributed import LayerPagedZipSR, estimate_megatrain_vs_zipsr_host_ram\n"
        "from zipsr_adamw.integrations import ZipSRHostOptimizer, attach_zipsr_to_megatrain\n"
        "assert 'infinity' not in sys.modules and 'megatrain' not in sys.modules\n"
        "print('ZERO_MEGATRAIN_COUPLING_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "ZERO_MEGATRAIN_COUPLING_OK" in res.stdout


def test_layer_paged_zipsr_cuda_staging_resident_and_lr_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    import zipsr_adamw.distributed.layer_pager as lp_mod
    from zipsr_adamw.distributed.cpu_offload import _AlignedSlabSlot

    torch.manual_seed(11)
    model = _ToyTransformer(vocab=64, d_model=64, n_layers=2, ffn_dim=128)
    pager = LayerPagedZipSR(model, lr=3e-3, weight_decay=0.01, pin_memory=False, use_triton=False)
    fake_dev = torch.device("cuda", 0)

    # 1. Verify _step_resident_param stages every state tensor + tensor lr_scale onto p.device
    #    and leaves zero orphaned entries in base_optimizer.state afterwards.
    res_p = model.embed_tokens.weight
    group0 = next(g for g in pager.param_groups if any(p is res_p for p in g["params"]))
    pager.host_state[res_p] = {
        "step": torch.tensor(1.0, dtype=torch.float32),
        "exp_avg": torch.zeros_like(res_p, device="cpu"),
        "exp_avg_sq": torch.zeros_like(res_p, device="cpu"),
    }

    class _FakeDevProxy:
        def __init__(self, inner: torch.Tensor, device: torch.device) -> None:
            self._inner = inner
            self.device = device
            self.dtype = inner.dtype
            self.shape = inner.shape
            self.grad = inner.grad

        def to(self, *args: object, **kwargs: object) -> _FakeDevProxy:
            tgt = kwargs.get("device", args[0] if args else self.device)
            return _FakeDevProxy(self._inner, torch.device(tgt))  # type: ignore[arg-type]

    seen_res: dict[str, object] = {}
    orig_to_dev = lp_mod._state_dict_to_device
    orig_to_host = lp_mod._state_dict_to_host

    def _spy_to_dev(
        host_st: dict[str, object], device: torch.device, *, capturable: bool
    ) -> dict[str, object]:
        seen_res["to_dev_device"] = device
        # Validate real staging helper logic on CPU, then tag tensor values as residing on fake_dev.
        cpu_st = orig_to_dev(host_st, torch.device("cpu"), capturable=capturable)
        return {
            k: (_FakeDevProxy(v, device) if isinstance(v, torch.Tensor) else v)
            for k, v in cpu_st.items()
        }

    def _spy_to_host(
        st: dict[str, object], *, use_pin_memory: bool, target_device: torch.device | None = None
    ) -> dict[str, object]:
        seen_res["to_host_target_device"] = target_device
        seen_res["to_host_pin"] = use_pin_memory
        unwrapped = {k: (v._inner if isinstance(v, _FakeDevProxy) else v) for k, v in st.items()}
        return orig_to_host(unwrapped, use_pin_memory=use_pin_memory, target_device=None)

    def _spy_step_one_res(
        param: object,
        grp: dict[str, object],
        li: int,
        gi: int,
        *,
        grad_override: object = None,
        lr_scale: object = None,
    ) -> None:
        st_cur = pager.base_optimizer.state[param]  # type: ignore[index]
        seen_res["param_device"] = getattr(param, "device", None)
        seen_res["state_devices"] = {
            k: getattr(v, "device", None)
            for k, v in st_cur.items()
            if isinstance(v, (torch.Tensor, _FakeDevProxy))
        }
        seen_res["lr_scale_device"] = getattr(lr_scale, "device", None)
        assert all(d == fake_dev for d in seen_res["state_devices"].values())  # type: ignore[union-attr]
        assert seen_res["lr_scale_device"] == fake_dev

    fake_res_p = _FakeDevProxy(res_p, fake_dev)

    # Ensure isinstance(lr_scale, torch.Tensor) passes via Tensor subclass for _step_resident_param.
    class _CpuScaleTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, val: float) -> _CpuScaleTensor:
            return torch.Tensor._make_subclass(cls, torch.tensor(val, dtype=torch.float32))

        def to(self, *args: object, **kwargs: object) -> _FakeDevProxy:  # type: ignore[override]
            tgt = kwargs.get("device", args[0] if args else self.device)
            seen_res["lr_scale_to_called"] = torch.device(tgt)  # type: ignore[arg-type]
            return _FakeDevProxy(
                torch.tensor(float(self.item()), dtype=torch.float32), torch.device(tgt)
            )  # type: ignore[arg-type]

    monkeypatch.setattr(lp_mod, "_state_dict_to_device", _spy_to_dev)
    monkeypatch.setattr(lp_mod, "_state_dict_to_host", _spy_to_host)
    monkeypatch.setattr(pager.base_optimizer, "_step_one_param", _spy_step_one_res)
    pager.host_state[fake_res_p] = pager.host_state[res_p]  # type: ignore[index]
    pager._step_resident_param(fake_res_p, group0, 0, 0, lr_scale=_CpuScaleTensor(0.5))  # type: ignore[arg-type]

    assert seen_res["to_dev_device"] == fake_dev
    assert seen_res["to_host_target_device"] == fake_dev
    assert seen_res["param_device"] == fake_dev
    assert seen_res["lr_scale_to_called"] == fake_dev
    assert seen_res["lr_scale_device"] == fake_dev
    assert set(seen_res["state_devices"].keys()) == {"step", "exp_avg", "exp_avg_sq"}  # type: ignore[arg-type]
    assert fake_res_p not in pager.base_optimizer.state
    assert all(
        v.device.type == "cpu"
        for v in pager.host_state[fake_res_p].values()  # type: ignore[index]
        if isinstance(v, torch.Tensor)
    )

    # 2. Verify _step_paged_param moves tensor lr_scale onto target_dev before _step_one_param.
    paged_p = model.layers[0].q_proj.weight
    paged_grp = next(g for g in pager.param_groups if any(p is paged_p for p in g["params"]))
    hw = pager.host_weights[paged_p]
    orig_meta_saved = pager._orig_meta[paged_p]
    pager._orig_meta[paged_p] = (fake_dev, torch.float32, tuple(hw.shape))
    pager._sync_host_weight_pin = lambda p, _dev: pager.host_weights[p]  # type: ignore[method-assign]

    class _FakeEvent:
        def record(self, _stream: object) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _FakeStream:
        def wait_event(self, _ev: object) -> None:
            pass

    class _FakeDevMod:
        Event = _FakeEvent

        @staticmethod
        def current_stream(_dev: object) -> _FakeStream:
            return _FakeStream()

        @staticmethod
        def stream(_s: object) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

    orig_slab_pool = pager._slab_pool

    class _FakeSlabPool:
        def estimate_packed_bytes(self, specs: list[tuple[torch.dtype, torch.Size]]) -> int:
            return orig_slab_pool.estimate_packed_bytes(specs)

        def acquire_slot(
            self, _dev: object, need_bytes: int, **_kw: object
        ) -> tuple[int, _AlignedSlabSlot, _AlignedSlabSlot]:
            return (
                0,
                _AlignedSlabSlot(need_bytes, torch.device("cpu")),
                _AlignedSlabSlot(need_bytes, torch.device("cpu")),
            )

    seen_paged: dict[str, object] = {}

    class _PagedScaleTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, val: float) -> _PagedScaleTensor:
            return torch.Tensor._make_subclass(cls, torch.tensor(val, dtype=torch.float32))

        def to(self, *args: object, **kwargs: object) -> _FakeDevProxy:  # type: ignore[override]
            tgt = kwargs.get("device", args[0] if args else self.device)
            seen_paged["lr_scale_to_called"] = torch.device(tgt)  # type: ignore[arg-type]
            return _FakeDevProxy(
                torch.tensor(float(self.item()), dtype=torch.float32), torch.device(tgt)
            )  # type: ignore[arg-type]

    def _spy_step_one_paged(
        param: object,
        grp: dict[str, object],
        li: int,
        gi: int,
        *,
        grad_override: object = None,
        lr_scale: object = None,
    ) -> None:
        seen_paged["lr_scale_device"] = getattr(lr_scale, "device", None)

    monkeypatch.setattr(lp_mod, "get_device_module", lambda _d: _FakeDevMod)
    monkeypatch.setattr(pager, "_get_copy_streams", lambda _d: [_FakeStream()])
    monkeypatch.setattr(pager, "_slab_pool", _FakeSlabPool())
    monkeypatch.setattr(pager.base_optimizer, "_step_one_param", _spy_step_one_paged)
    pager._step_paged_param(
        paged_p,
        torch.ones(hw.shape, dtype=torch.float32),
        paged_grp,
        0,
        0,
        lr_scale=_PagedScaleTensor(0.5),
        scale_val=0.5,
    )
    assert seen_paged["lr_scale_to_called"] == fake_dev
    assert seen_paged["lr_scale_device"] == fake_dev

    # 3. End-to-end CPU convergence check with step(lr_scale=0.5).
    pager._orig_meta[paged_p] = orig_meta_saved
    monkeypatch.undo()
    pager.detach_layer_hooks()
    model2 = _ToyTransformer(vocab=64, d_model=64, n_layers=2, ffn_dim=128)
    pager2 = LayerPagedZipSR(model2, lr=5e-3, weight_decay=0.01, pin_memory=False, use_triton=False)
    ids = torch.randint(0, 64, (2, 8))
    tgt = torch.randint(0, 64, (2, 8))
    losses: list[float] = []
    for _ in range(8):
        pager2.zero_grad()
        loss = F.cross_entropy(model2(ids).view(-1, 64), tgt.view(-1))
        losses.append(float(loss.item()))
        loss.backward()
        pager2.step(lr_scale=0.5)
    assert losses[-1] < losses[0], f"Expected descent with lr_scale=0.5, got {losses}"
    pager2.detach_layer_hooks()
