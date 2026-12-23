"""CPU tests for `ZipSRKernelBackend` protocol, lazy entry_points, and conformance suite."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from zipsr_adamw.core.kernels.step_device import EPILOGUE_NONE
from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_SR_NOECO
from zipsr_adamw.kernels.plugin_api import (
    ENV_KERNEL_BACKEND,
    ZipSRKernelBackend,
    discover_kernel_backends,
    register_kernel_backend,
    reset_kernel_backend_discovery,
    resolve_kernel_backend,
    unregister_kernel_backend,
)
from zipsr_adamw.quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from zipsr_adamw.testing import verify_backend_conformance


class _MockRefBackend:
    """Valid CPU plugin using independent PRNG salt (tests statistical, not bitwise, parity)."""

    def __init__(self, name: str = "mock_good", priority: int = 50, bias: float = 0.0) -> None:
        self.name = name
        self.priority = priority
        self.bias = bias

    def supports(
        self,
        *,
        device: torch.device | str,
        cc: tuple[int, int] | None,
        weight_mode: int,
        epilogue: int,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        m_codebook: str = "nf4",
    ) -> bool:
        del cc, m_codebook
        return (
            torch.device(device).type == "cpu"
            and int(weight_mode) == WEIGHT_MODE_BF16_SR_NOECO
            and int(epilogue) == EPILOGUE_NONE
            and param_dtype == torch.bfloat16
            and grad_dtype == torch.bfloat16
        )

    def step_single(
        self,
        *,
        param: torch.Tensor,
        grad: torch.Tensor,
        m_q: torch.Tensor,
        v_q: torch.Tensor,
        m_scale: torch.Tensor,
        v_scale: torch.Tensor,
        kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: torch.Tensor,
        param_id: int,
        weight_mode: int,
        epilogue: int,
        epilogue_buffers: Any | None,
        stream: Any | None,
    ) -> None:
        del inv_bc1_t, inv_bc2_t, epilogue, epilogue_buffers, stream
        if param.numel() % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError("numel must be divisible by 128")
        st: dict[str, Any] = {
            "step": step_t.clone(),
            "m_q": m_q,
            "v_q": v_q,
            "m_scale": m_scale,
            "v_scale": v_scale,
        }
        if kahan_i8 is not None:
            st["kahan_i8"] = kahan_i8
        step_quant_cpu_or_eager(
            param,
            grad,
            st,
            lr=lr_t,
            b1=beta1,
            b2=beta2,
            eps=eps,
            wd=wd,
            base_seed=(int(seed_u64) + int(param_id) * 17) ^ 0xA5A5,
            capturable=True,
            use_cautious=True,
            eff_mode=weight_mode,
            state_format="packed",
            block_size=ADAMW4BIT_BLOCK_SIZE,
            philox_rounds=DEFAULT_PHILOX_ROUNDS,
            m_nf4_sr=False,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
        )
        if self.bias != 0.0:
            param.add_(self.bias)


def test_bare_import_triggers_zero_entry_points_calls() -> None:
    code = (
        "import importlib.metadata\n"
        "calls = 0\n"
        "orig = importlib.metadata.entry_points\n"
        "def spy(*a, **kw):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    return orig(*a, **kw)\n"
        "importlib.metadata.entry_points = spy\n"
        "import zipsr_adamw\n"
        "assert calls == 0, f'entry_points called {calls}x on import zipsr_adamw'\n"
        "print('ZERO_EP_ON_IMPORT=OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_EP_ON_IMPORT=OK" in res.stdout


def test_priority_env_gating_fault_isolation_and_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_kernel_backend_discovery()
    low = _MockRefBackend(name="mock_low", priority=10)
    high = _MockRefBackend(name="mock_high", priority=100)
    register_kernel_backend(low)
    register_kernel_backend(high)
    try:
        assert isinstance(low, ZipSRKernelBackend)
        monkeypatch.delenv(ENV_KERNEL_BACKEND, raising=False)
        picked = resolve_kernel_backend(device="cpu")
        assert picked is high

        # Env var gating: "none" disables; explicit name picks exact backend.
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "none")
        assert resolve_kernel_backend(device="cpu") is None
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "mock_low")
        assert resolve_kernel_backend(device="cpu") is low
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "nonexistent_backend")
        assert resolve_kernel_backend(device="cpu") is None
        with pytest.raises(LookupError):
            resolve_kernel_backend(device="cpu", strict=True)

        # Broken entry point is isolated via warning without crashing discovery.
        bad_ep = MagicMock()
        bad_ep.name = "broken_plugin"
        bad_ep.load.side_effect = RuntimeError("kaboom")
        with (
            patch.object(importlib.metadata, "entry_points", return_value=[bad_ep]),
            pytest.warns(UserWarning, match="Ignoring broken ZipSR kernel backend"),
        ):
            found = discover_kernel_backends(force_rescan=True)
        assert [b.name for b in found[:2]] == ["mock_high", "mock_low"]
    finally:
        unregister_kernel_backend("mock_low")
        unregister_kernel_backend("mock_high")
        reset_kernel_backend_discovery()


def test_conformance_accepts_valid_statistical_plugin_and_rejects_biased_plugin() -> None:
    good = _MockRefBackend(name="stat_good", priority=20, bias=0.0)
    rep_ok = verify_backend_conformance(good, device="cpu", n_elements=2048, n_steps=3, n_trials=20)
    assert rep_ok.passed, f"Expected pass, got failures={rep_ok.failures} metrics={rep_ok.metrics}"
    assert rep_ok.checks["zero_host_sync"] is True
    assert rep_ok.checks["ieee754_edges"] is True
    assert rep_ok.checks["non128_tail"] is True

    bad = _MockRefBackend(name="stat_biased", priority=20, bias=0.05)
    rep_bad = verify_backend_conformance(bad, device="cpu", n_elements=2048, n_steps=3, n_trials=12)
    assert not rep_bad.passed
    assert not rep_bad.checks["statistical_unbiasedness"]
