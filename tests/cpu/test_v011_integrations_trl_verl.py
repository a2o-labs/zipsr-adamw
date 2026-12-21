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
"""CPU unit tests for Direction #2b: RLVR chunked logps/entropy + TRL/verl/Axolotl/LLaMA-Factory."""

from __future__ import annotations

import types
import warnings
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from zipsr_adamw.integrations import (
    ZipSRAxolotlPlugin,
    ZipSRTrainerMixin,
    ZipSRTRLConfig,
    ZipSRVerlAdamW,
    build_verl_tier0_config,
    compute_chunked_ce_loss,
    make_zipsr_grpo_trainer_cls,
    make_zipsr_sft_trainer_cls,
    patch_llamafactory_custom_trainer,
    resolve_base_and_lm_head,
    tag_verl_model_for_zipsr,
    verl_chunked_logps_entropy,
)
from zipsr_adamw.losses import chunked_per_token_logps_and_entropy


class _MiniCausalLM(nn.Module):
    def __init__(self, vocab: int = 37, dim: int = 32, *, softcap: float | None = None) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(final_logit_softcapping=softcap)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, dim)
        self.model.norm = nn.LayerNorm(dim)
        self.model.mlp = nn.Module()
        self.model.mlp.gate = nn.Linear(dim, 4, bias=False)
        self.model.mlp.gate_proj = nn.Linear(dim, 64, bias=False)

        def _backbone_fwd(
            input_ids: torch.Tensor, attention_mask: Any = None, use_cache: bool = False, **_kw: Any
        ) -> Any:
            _ = attention_mask, use_cache
            h = self.model.embed_tokens(input_ids)
            h = self.model.norm(h)
            return types.SimpleNamespace(last_hidden_state=h)

        self.model.forward = _backbone_fwd  # type: ignore[method-assign]
        self.lm_head = nn.Linear(dim, vocab, bias=True)

    def forward(
        self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_kw: Any
    ) -> Any:
        h = self.model(input_ids=input_ids, use_cache=False).last_hidden_state
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            )
        return types.SimpleNamespace(loss=loss, logits=logits)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compute_entropy", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_chunked_per_token_logps_and_entropy_parity(
    dtype: torch.dtype,
    compute_entropy: bool,
    temperature: float,
) -> None:
    torch.manual_seed(11)
    bsz, seq_len, dim, vocab = 2, 11, 24, 37
    h1 = torch.randn(bsz, seq_len, dim, dtype=dtype, requires_grad=True)
    w1 = torch.randn(vocab, dim, dtype=dtype, requires_grad=True)
    b1 = torch.randn(vocab, dtype=dtype, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    tgt = torch.randint(0, vocab, (bsz, seq_len))
    tgt[0, 3] = -100
    tgt[1, -1] = -100

    logits_to_keep = 6
    logp_c, ent_c = chunked_per_token_logps_and_entropy(
        h1,
        w1,
        tgt,
        lm_head_bias=b1,
        logits_to_keep=logits_to_keep,
        temperature=temperature,
        compute_entropy=compute_entropy,
        chunk_size=3,
    )

    h_keep = h2[:, -logits_to_keep - 1 : -1, :]
    y_keep = tgt[:, -logits_to_keep:]
    # Use identical 2D linear shape so BF16 CPU matmul matches the chunked 2D kernel rounding.
    z = (
        F.linear(h_keep.contiguous().reshape(-1, dim), w2, b2)
        .reshape(bsz, logits_to_keep, vocab)
        .float()
        / temperature
    )
    lse = torch.logsumexp(z, dim=-1)
    valid = y_keep != -100
    safe_y = torch.where(valid, y_keep, torch.zeros_like(y_keep))
    logp_r = torch.where(
        valid, z.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) - lse, torch.zeros_like(lse)
    )
    p = torch.exp(z - lse.unsqueeze(-1))
    ent_r = torch.where(valid, -(p * (z - lse.unsqueeze(-1))).sum(dim=-1), torch.zeros_like(lse))

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(logp_c, logp_r, atol=tol, rtol=tol)
    if compute_entropy:
        assert ent_c is not None
        assert torch.allclose(ent_c, ent_r, atol=tol, rtol=tol)
    else:
        assert ent_c is None

    g_lp = torch.randn_like(logp_c)
    loss_c = (logp_c * g_lp).sum()
    loss_r = (logp_r * g_lp).sum()
    if compute_entropy:
        assert ent_c is not None
        g_e = torch.randn_like(ent_c)
        loss_c = loss_c + (ent_c * g_e).sum()
        loss_r = loss_r + (ent_r * g_e).sum()
    loss_c.backward()
    loss_r.backward()

    assert h1.grad is not None and h2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert b1.grad is not None and b2.grad is not None
    assert torch.allclose(h1.grad, h2.grad, atol=tol, rtol=tol)
    assert torch.allclose(w1.grad, w2.grad, atol=tol, rtol=tol)
    assert torch.allclose(b1.grad, b2.grad, atol=tol, rtol=tol)


def test_resolve_base_and_compute_chunked_ce_loss_num_items() -> None:
    model = _MiniCausalLM(vocab=37, dim=16)
    assert resolve_base_and_lm_head(model) is not None

    # DDP-like `.module` and PEFT-like `get_base_model()` unwrap cleanly.
    ddp_wrap = types.SimpleNamespace(module=model)
    assert resolve_base_and_lm_head(ddp_wrap) is not None  # type: ignore[arg-type]
    peft_wrap = types.SimpleNamespace(get_base_model=lambda: model)
    assert resolve_base_and_lm_head(peft_wrap) is not None  # type: ignore[arg-type]

    # Softcap fails closed with warning.
    softcap_model = _MiniCausalLM(softcap=30.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve_base_and_lm_head(softcap_model) is None
    assert any("final_logit_softcapping" in str(w.message) for w in caught)

    # Exact parity with num_items_in_batch.
    ids = torch.randint(0, 37, (2, 7))
    labels = ids.clone()
    labels[0, 1] = -100
    n_items = float((labels[:, 1:] != -100).sum().item())
    loss_chunk = compute_chunked_ce_loss(
        model,
        {"input_ids": ids, "labels": labels},
        chunk_size=3,
        num_items_in_batch=n_items,
    )
    logits = model(input_ids=ids).logits
    loss_ref = F.cross_entropy(logits[:, :-1, :].reshape(-1, 37), labels[:, 1:].reshape(-1))
    assert loss_chunk is not None
    assert torch.allclose(loss_chunk, loss_ref, atol=1e-5, rtol=1e-5)


def test_trl_sft_and_grpo_stub_trainers() -> None:
    class _StubSFT:
        def __init__(self, model: nn.Module, args: Any, **_kw: Any) -> None:
            self.model = model
            self.args = args
            self.optimizer = None
            self.super_loss_called = 0

        def compute_loss(
            self,
            _model: Any,
            _inputs: Any,
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> str:
            _ = return_outputs, num_items_in_batch
            self.super_loss_called += 1
            return "super_loss"

    class _StubGRPO:
        def __init__(self, model: nn.Module, args: Any, **_kw: Any) -> None:
            self.model = model
            self.args = args
            self.optimizer = None
            self.temperature = 0.8
            self.super_called = 0

        def _get_per_token_logps_and_entropies(self, *_a: Any, **_kw: Any) -> tuple[str, None]:
            self.super_called += 1
            return "super_logps", None

    sft_cls = make_zipsr_sft_trainer_cls(_StubSFT)
    grpo_cls = make_zipsr_grpo_trainer_cls(_StubGRPO)
    args = types.SimpleNamespace(
        learning_rate=1e-4,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        gradient_accumulation_steps=1,
        use_liger_kernel=False,
    )
    model = _MiniCausalLM(vocab=37, dim=16)

    # Reject deprecated use_liger_kernel=True when chunked CE is enabled.
    bad_args = types.SimpleNamespace(**{**args.__dict__, "use_liger_kernel": True})
    with pytest.raises(ValueError, match="use_liger_kernel"):
        sft_cls(model, bad_args, zipsr_config=ZipSRTRLConfig(use_chunked_ce=True))

    sft = sft_cls(model, args, zipsr_config=ZipSRTRLConfig(chunk_size=3, cpu_offload=True))
    opt = sft.create_optimizer()
    assert opt.report_device_vs_host_bytes()["state_device_bytes"] == 0
    ids = torch.randint(0, 37, (2, 6))
    loss = sft.compute_loss(model, {"input_ids": ids, "labels": ids}, num_items_in_batch=10.0)
    assert isinstance(loss, torch.Tensor)
    assert (
        sft.compute_loss(model, {"input_ids": ids, "labels": ids}, return_outputs=True)
        == "super_loss"
    )
    assert sft.super_loss_called == 1

    grpo = grpo_cls(model, args, zipsr_config=ZipSRTRLConfig(chunk_size=3))
    lp, ent = grpo._get_per_token_logps_and_entropies(
        model, ids, None, logits_to_keep=4, batch_size=1, compute_entropy=True
    )
    assert lp.shape == (2, 4) and ent is not None and ent.shape == (2, 4)
    # Fail-closed fallback on multimodal / sampling_mask
    assert grpo._get_per_token_logps_and_entropies(
        model, ids, None, logits_to_keep=4, pixel_values=torch.zeros(1)
    ) == ("super_logps", None)
    assert grpo._get_per_token_logps_and_entropies(
        model, ids, None, logits_to_keep=4, sampling_mask=torch.ones(2, 4)
    ) == ("super_logps", None)
    assert grpo.super_called == 2


def test_verl_tier0_and_tier1_tagged_vs_untagged() -> None:
    cfg = build_verl_tier0_config(lr=5e-7)
    assert cfg["optimizer"] == "ZipSRAdamW"
    assert cfg["override_optimizer_config"]["use_cautious"] is False

    # Untagged fails closed when use_cautious=True (default).
    m_untagged = _MiniCausalLM(vocab=37, dim=16)
    with pytest.raises(ValueError, match="untagged parameters"):
        ZipSRVerlAdamW(m_untagged.parameters(), lr=1e-4, use_cautious=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt_safe = ZipSRVerlAdamW(
            m_untagged.parameters(),
            lr=1e-4,
            use_cautious=True,
            require_param_names_for_cautious=False,
        )
    assert opt_safe.use_cautious is False
    assert any("disabling Cautious" in str(w.message) for w in caught)

    # Tagged preserves Emb32 + dot-segment MoE gate exemption while keeping gate_proj masked.
    m_tagged = _MiniCausalLM(vocab=37, dim=16)
    n_tagged = tag_verl_model_for_zipsr(m_tagged)
    assert n_tagged > 0
    opt = ZipSRVerlAdamW(m_tagged.parameters(), lr=1e-4, use_cautious=True)
    assert m_tagged.model.embed_tokens.weight.dtype == torch.float32
    assert id(m_tagged.model.mlp.gate.weight) in opt.exempt_cautious_param_ids
    assert id(m_tagged.model.mlp.gate_proj.weight) not in opt.exempt_cautious_param_ids
    assert id(m_tagged.lm_head.weight) in opt.exempt_cautious_param_ids

    # Check verl (entropy, log_probs) return order.
    h = torch.randn(2, 6, 16)
    tgt = torch.randint(0, 37, (2, 6))
    ent, logp = verl_chunked_logps_entropy(
        h, m_tagged.lm_head.weight, tgt, lm_head_bias=m_tagged.lm_head.bias, chunk_size=2
    )
    lp_ref, ent_ref = chunked_per_token_logps_and_entropy(
        h,
        m_tagged.lm_head.weight,
        tgt,
        lm_head_bias=m_tagged.lm_head.bias,
        compute_entropy=True,
        chunk_size=2,
    )
    assert torch.equal(ent, ent_ref)
    assert torch.equal(logp, lp_ref)


def test_axolotl_plugin_and_llamafactory_patcher() -> None:
    plugin = ZipSRAxolotlPlugin()
    schema = plugin.get_input_args()
    assert "zipsr_chunked_ce" in schema

    model = _MiniCausalLM(vocab=37, dim=16)
    # Simulate LoRA: freeze backbone, keep head + gate_proj trainable.
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.mlp.gate_proj.weight.requires_grad_(True)
    model.lm_head.weight.requires_grad_(True)

    class _FakeTrainer:
        def __init__(self, m: nn.Module) -> None:
            self.model = m
            self.args = types.SimpleNamespace(
                learning_rate=1e-4,
                weight_decay=0.01,
                adam_beta1=0.9,
                adam_beta2=0.999,
                adam_epsilon=1e-8,
                gradient_accumulation_steps=1,
            )
            self.optimizer = None

        def compute_loss(self, *_a: Any, **_kw: Any) -> str:
            return "orig"

    tr = _FakeTrainer(model)
    cfg = {"optimizer": "zipsr_adamw_4bit", "zipsr_chunked_ce": True, "zipsr_chunk_size": 3}
    opt = plugin.create_optimizer(cfg, tr)
    assert opt is not None
    plugin.post_trainer_create(cfg, tr)
    ids = torch.randint(0, 37, (2, 5))
    loss = tr.compute_loss(model, {"input_ids": ids, "labels": ids})
    assert isinstance(loss, torch.Tensor)
    assert tr.compute_loss(model, {"input_ids": ids, "labels": ids}, return_outputs=True) == "orig"

    patched_cls = patch_llamafactory_custom_trainer(_FakeTrainer, use_chunked_ce=True, chunk_size=3)
    assert issubclass(patched_cls, ZipSRTrainerMixin)
    ptr = patched_cls(model)
    assert ptr.create_optimizer() is not None
    assert isinstance(ptr.compute_loss(model, {"input_ids": ids, "labels": ids}), torch.Tensor)
