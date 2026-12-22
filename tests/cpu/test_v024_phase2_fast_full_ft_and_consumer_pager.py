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
"""CPU unit tests for Phase 2 (`enable_fast_full_ft` + `LayerPagedZipSR.for_consumer_gpu`)."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import zipsr_adamw
from zipsr_adamw import (
    FastFullFTBundle,
    HostAnchorW0,
    HostPolyakEMA,
    LayerPagedZipSR,
    activation_offload_context,
    enable_fast_full_ft,
)


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.proj_in = nn.Linear(d, d, bias=False)
        self.proj_out = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.proj_in(self.norm(x)))
        return x + self.proj_out(h)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.ckpt_calls: list[Any] = []

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        self.ckpt_calls.append(kwargs)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(idx)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


def _install_mock_liger(monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]) -> None:
    pkg = types.ModuleType("liger_kernel")
    tf_mod = types.ModuleType("liger_kernel.transformers")
    mp_mod = types.ModuleType("liger_kernel.transformers.monkey_patch")

    def _apply_liger_kernel_to_instance(
        model: nn.Module,
        *,
        rope: bool = False,
        rms_norm: bool = False,
        swiglu: bool = False,
        cross_entropy: bool = True,
        fused_linear_cross_entropy: bool = True,
    ) -> None:
        calls.append(
            {
                "model": model,
                "rope": rope,
                "rms_norm": rms_norm,
                "swiglu": swiglu,
                "cross_entropy": cross_entropy,
                "fused_linear_cross_entropy": fused_linear_cross_entropy,
            }
        )

    mp_mod._apply_liger_kernel_to_instance = _apply_liger_kernel_to_instance  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "liger_kernel", pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", tf_mod)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.monkey_patch", mp_mod)


def test_phase2_lazy_exports_and_no_eager_liger_import() -> None:
    assert "enable_fast_full_ft" in zipsr_adamw.__all__
    for name in ("FastFullFTBundle", "activation_offload_context"):
        assert name in zipsr_adamw._COMPAT_EXPORTS
        assert hasattr(zipsr_adamw, name)
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    repo_src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import sys;"
        f"sys.path[:0] = [{str(repo_src)!r}];"
        "import zipsr_adamw;"
        "assert 'liger_kernel' not in sys.modules;"
        "assert hasattr(zipsr_adamw, 'enable_fast_full_ft');"
        "assert 'liger_kernel' not in sys.modules;"
        "print('P2_LAZY_OK', len(zipsr_adamw.__all__))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    assert f"P2_LAZY_OK {len(zipsr_adamw.__all__)}" in proc.stdout


def test_liger_conflict_guard_zipsr_vs_liger_lm_head(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    _install_mock_liger(monkeypatch, calls)

    m1 = _TinyLM()
    b1 = enable_fast_full_ft(m1, use_liger=True, lm_head_backend="zipsr")
    assert b1.liger_applied is True
    assert len(calls) == 1
    assert calls[0]["cross_entropy"] is False
    assert calls[0]["fused_linear_cross_entropy"] is False
    assert calls[0]["rope"] is True
    assert calls[0]["rms_norm"] is True
    assert calls[0]["swiglu"] is True
    b1.detach()

    m2 = _TinyLM()
    b2 = enable_fast_full_ft(m2, use_liger=True, lm_head_backend="standard")
    assert b2.liger_applied is True
    assert calls[1]["cross_entropy"] is False
    assert calls[1]["fused_linear_cross_entropy"] is False
    b2.detach()

    m3 = _TinyLM()
    b3 = enable_fast_full_ft(m3, use_liger=True, lm_head_backend="liger")
    assert b3.liger_applied is True
    assert calls[2]["cross_entropy"] is False
    assert calls[2]["fused_linear_cross_entropy"] is True
    b3.detach()

    m4 = _TinyLM()
    b4 = enable_fast_full_ft(m4, use_liger=False, lm_head_backend="zipsr")
    assert b4.liger_applied is False
    assert len(calls) == 3
    b4.detach()


def test_activation_offload_context_exact_grad_parity_and_min_bytes() -> None:
    torch.manual_seed(0)
    m_ref = _TinyLM(vocab=64, d=64, n_layers=2)
    m_off = _TinyLM(vocab=64, d=64, n_layers=2)
    m_off.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 64, (4, 32))
    loss_ref = m_ref(idx).pow(2).mean()
    loss_ref.backward()

    with activation_offload_context(enabled=True, pin_memory=False, min_bytes=128, model=m_off):
        loss_off = m_off(idx).pow(2).mean()
    loss_off.backward()

    assert torch.equal(loss_ref.detach(), loss_off.detach())
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_off.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.equal(p1.grad, p2.grad), f"grad mismatch on {n1}"

    m_noop = _TinyLM(vocab=64, d=64, n_layers=2)
    m_noop.load_state_dict(m_ref.state_dict())
    with activation_offload_context(enabled=False, min_bytes=0):
        loss_noop = m_noop(idx).pow(2).mean()
    loss_noop.backward()
    assert torch.equal(loss_ref.detach(), loss_noop.detach())

    # Threshold higher than any activation tensor still preserves exact parity.
    m_hi = _TinyLM(vocab=64, d=64, n_layers=2)
    m_hi.load_state_dict(m_ref.state_dict())
    with activation_offload_context(enabled=True, min_bytes=10**9, model=m_hi):
        loss_hi = m_hi(idx).pow(2).mean()
    loss_hi.backward()
    assert torch.equal(loss_ref.detach(), loss_hi.detach())

    with pytest.raises(ValueError, match="min_bytes"):
        activation_offload_context(enabled=True, min_bytes=-1)


def test_enable_fast_full_ft_full_bundle_and_detach() -> None:
    torch.manual_seed(7)
    model = _TinyLM(vocab=64, d=64, n_layers=2)
    bundle = enable_fast_full_ft(
        model,
        lr=1e-4,
        preset="sft_low_forget",
        use_liger=False,
        packing="auto",
        activation_offload=True,
        activation_offload_min_bytes=128,
        pin_memory=False,
        anchor_decay=0.05,
        use_ema=True,
    )
    assert isinstance(bundle, FastFullFTBundle)
    assert bundle.liger_applied is False
    assert bundle.packing_backend in ("flash_varlen", "flex_attention", "sdpa", "none")
    assert isinstance(bundle.anchor, HostAnchorW0)
    assert isinstance(bundle.ema, HostPolyakEMA)
    assert bundle.estimated_vram_gb > 0.0

    idx = torch.randint(0, 64, (2, 16))
    with bundle.activation_offload_ctx(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss = model(idx).float().pow(2).mean()
    loss.backward()
    bundle.optimizer.step()
    bundle.ema.update()
    bundle.optimizer.zero_grad(set_to_none=True)

    bundle.detach()
    # Idempotent second detach.
    bundle.detach()

    # Wave 2 R2+R3: Consumer-GPU paged branch now composes cleanly with Anchor and EMA plugins.
    paged_model_anc = _TinyLM(vocab=64, d=64, n_layers=2)
    paged_anc_bundle = enable_fast_full_ft(
        paged_model_anc,
        lr=1e-4,
        use_liger=False,
        consumer_vram_gb=16.0,
        check_host_ram=False,
        pin_memory=False,
        anchor_decay=0.05,
    )
    assert isinstance(paged_anc_bundle.optimizer, LayerPagedZipSR)
    assert paged_anc_bundle.anchor is not None
    paged_anc_bundle.detach()

    paged_model_ema = _TinyLM(vocab=64, d=64, n_layers=2)
    paged_ema_bundle = enable_fast_full_ft(
        paged_model_ema,
        lr=1e-4,
        use_liger=False,
        consumer_vram_gb=16.0,
        check_host_ram=False,
        pin_memory=False,
        use_ema=True,
    )
    assert isinstance(paged_ema_bundle.optimizer, LayerPagedZipSR)
    assert paged_ema_bundle.ema is not None
    paged_ema_bundle.detach()

    paged_model = _TinyLM(vocab=64, d=64, n_layers=2)
    paged_bundle = enable_fast_full_ft(
        paged_model,
        lr=1e-4,
        use_liger=False,
        consumer_vram_gb=16.0,
        check_host_ram=False,
        pin_memory=False,
    )
    assert isinstance(paged_bundle.optimizer, LayerPagedZipSR)
    assert paged_bundle.anchor is None
    assert paged_bundle.ema is None
    assert paged_bundle.estimated_vram_gb >= 0.0
    paged_bundle.detach()

    with pytest.raises(ValueError, match="lm_head_backend"):
        enable_fast_full_ft(_TinyLM(), lm_head_backend="invalid")  # type: ignore[arg-type]


def test_layer_paged_for_consumer_gpu_presets_and_meminfo_guard(tmp_path: Path) -> None:
    # 16.0 GB & 24.0 GB presets succeed with ample MemAvailable.
    ok_mem = tmp_path / "meminfo_ok"
    ok_mem.write_text(
        "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\n", encoding="utf-8"
    )

    m16 = _TinyLM(vocab=64, d=64, n_layers=2)
    opt16 = LayerPagedZipSR.for_consumer_gpu(
        m16,
        vram_gb=16.0,
        lr=1e-5,
        pin_memory=False,
        check_host_ram=True,
        meminfo_path=str(ok_mem),
    )
    assert opt16.prefetch_depth == 2
    assert opt16.auto_checkpoint is True
    assert len(m16.ckpt_calls) == 1
    assert opt16.base_optimizer.emb_state_mode == "row_v_int8_m"
    opt16.detach_layer_hooks()

    m24 = _TinyLM(vocab=64, d=64, n_layers=2)
    opt24 = LayerPagedZipSR.for_consumer_gpu(
        m24,
        vram_gb=24.0,
        lr=1e-5,
        pin_memory=False,
        check_host_ram=True,
        meminfo_path=str(ok_mem),
    )
    assert opt24.prefetch_depth == 2
    opt24.detach_layer_hooks()

    m8 = _TinyLM(vocab=64, d=64, n_layers=2)
    opt8 = LayerPagedZipSR.for_consumer_gpu(
        m8,
        vram_gb=8.0,
        lr=1e-5,
        pin_memory=False,
        check_host_ram=True,
        meminfo_path=str(ok_mem),
    )
    assert opt8.prefetch_depth == 1
    opt8.detach_layer_hooks()

    # Fail-closed MemoryError when MemAvailable is smaller than required host pool / 0.85.
    low_mem = tmp_path / "meminfo_low"
    low_mem.write_text("MemTotal:       1024 kB\nMemAvailable:   64 kB\n", encoding="utf-8")
    m_fail = _TinyLM(vocab=64, d=64, n_layers=2)
    with pytest.raises(MemoryError, match="85%"):
        LayerPagedZipSR.for_consumer_gpu(
            m_fail,
            vram_gb=16.0,
            pin_memory=False,
            check_host_ram=True,
            meminfo_path=str(low_mem),
        )

    # check_host_ram=False bypasses the meminfo guard cleanly.
    opt_bypass = LayerPagedZipSR.for_consumer_gpu(
        m_fail,
        vram_gb=16.0,
        pin_memory=False,
        check_host_ram=False,
        meminfo_path=str(low_mem),
    )
    opt_bypass.detach_layer_hooks()

    with pytest.raises(ValueError, match="vram_gb"):
        LayerPagedZipSR.for_consumer_gpu(_TinyLM(), vram_gb=0.0, check_host_ram=False)
