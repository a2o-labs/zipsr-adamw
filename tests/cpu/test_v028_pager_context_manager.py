"""CPU tests for idempotent `.close()` and `with` context managers on pagers (v0.2.8 A1)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ExpertPagedZipSR, LayerPagedZipSR


class _Block(nn.Module):
    def __init__(self, d: int = 128) -> None:
        super().__init__()
        self.w = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x)


class _TinyLM(nn.Module):
    def __init__(self, n_layers: int = 2, d: int = 128) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(d) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _TinyMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.randn(4, 256, 128) * 0.02)
        self.experts.down_proj = nn.Parameter(torch.randn(4, 128, 128) * 0.02)

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            return x @ self.experts.down_proj[0]

        self.experts.forward = _fwd  # type: ignore[method-assign]
        self.dense = nn.Linear(128, 128, bias=False)


def _count_module_hooks(mod: nn.Module) -> int:
    total = 0
    for m in mod.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
        total += len(getattr(m, "_backward_hooks", {}))
        total += len(getattr(m, "_backward_pre_hooks", {}))
        total += len(getattr(m, "_state_dict_pre_hooks", {}))
        total += len(getattr(m, "_state_dict_hooks", {}))
        total += len(getattr(m, "_load_state_dict_pre_hooks", {}))
        total += len(getattr(m, "_load_state_dict_post_hooks", {}))
    for p in mod.parameters():
        bh = getattr(p, "_backward_hooks", None)
        if bh:
            total += len(bh)
    return total


def test_layer_pager_close_idempotent_and_context_exception_safe() -> None:
    model = _TinyLM(n_layers=2, d=128).to(dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="boom"):
        with LayerPagedZipSR(model, lr=1e-3, pin_memory=False) as pager:
            assert pager is not None
            x = torch.randn(2, 128, dtype=torch.bfloat16)
            model(x).float().sum().backward()
            pager.step()
            raise RuntimeError("boom")
    # Repeated close() must be strictly idempotent.
    pager.close()
    pager.close()
    assert pager._detached is True
    assert pager._slab_pool.host_bytes() == 0
    assert pager._slab_pool.device_bytes() == 0
    assert len(pager.host_weights) == 0
    assert len(pager._layer_records) == 0
    assert _count_module_hooks(model) == 0
    for p in model.parameters():
        assert p.numel() > 0


@pytest.mark.parametrize("page_mode", ("states_only", "weights_and_states"))
def test_expert_pager_close_idempotent_and_context_exception_safe(page_mode: str) -> None:
    model = _TinyMoE()
    with pytest.raises(ValueError, match="stop"):
        with ExpertPagedZipSR(
            model,
            lr=1e-3,
            page_mode=page_mode,  # type: ignore[arg-type]
            lazy_expert_step=True,
            pin_memory=False,
            use_triton=False,
        ) as ep:
            p_gu = model.experts.gate_up_proj
            if page_mode == "states_only":
                g = torch.zeros_like(p_gu)
                g[0].normal_()
                p_gu.grad = g
                model.dense.weight.grad = torch.randn_like(model.dense.weight)
            else:
                assert p_gu in ep.host_weights
                assert ep.host_weights[p_gu].shape == (4, 256, 128)
                model.dense.weight.grad = torch.randn_like(model.dense.weight)
            ep.step()
            raise ValueError("stop")
    ep.close()
    ep.close()
    assert ep._closed is True
    assert ep.moe_hook_handle is None
    assert ep._slab_pool.host_bytes() == 0
    assert ep._slab_pool.device_bytes() == 0
    assert len(ep.host_weights) == 0
    assert _count_module_hooks(model) == 0
    for p in model.parameters():
        assert p.numel() > 0
