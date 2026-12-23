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
"""CPU regression tests covering all 11 items of the `v0.1.1.dev1` single-wave fix."""

from __future__ import annotations

import inspect
import pathlib
import sys
import types
import warnings
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
import zipsr_adamw.distributed as zdist
from zipsr_adamw import _device
from zipsr_adamw.distributed.cpu_offload import CPUOffloadZipSR
from zipsr_adamw.distributed.fsdp2_controller import FSDP2StepInBackwardController
from zipsr_adamw.integrations import (
    ZipSRTrainerMixin,
    ZipSRTRLConfig,
    ZipSRVerlAdamW,
    compute_chunked_ce_loss,
    make_zipsr_grpo_trainer_cls,
    resolve_base_and_lm_head,
    tag_verl_model_for_zipsr,
)
from zipsr_adamw.integrations import trl as zipsr_trl
from zipsr_adamw.kernels import triton_v3
from zipsr_adamw.losses.chunked_ce import chunked_per_token_logps_and_entropy
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.quant import (
    DYN4_LEVELS_TUPLE,
    dyn4_sr_prob_and_quant_l1_nodiv_cpu,
    dyn4_sr_prob_and_quant_lut_ref,
)
from zipsr_adamw.runtime.builder import build_zipsr_adamw

_PKG_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_rt01_no_bare_str_constexpr_defaults_and_offline_hip_compile() -> None:
    """RT-01: no bare Python str default on LUT_CACHE_MOD across all 5 JIT functions."""
    jit_fns = (
        triton_v3._quant_nf4_sr_l1_mul,
        triton_v3._quant_zipsr_dyn4_l1_nodiv,
        triton_v3._zipsr_v3_tile_update,
        triton_v3.zipsr_adamw_4bit_single_v3_kernel,
        triton_v3.zipsr_adamw_4bit_multitensor_v3_kernel,
    )
    for fn in jit_fns:
        py_fn = getattr(fn, "fn", fn)
        sig = inspect.signature(py_fn)
        param = sig.parameters["LUT_CACHE_MOD"]
        assert not isinstance(param.default, str), f"{py_fn.__name__} still has bare str default"

    if not triton_v3.TRITON_ZIPSR_AVAILABLE:
        pytest.skip("triton not installed")

    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]
    from triton.backends.compiler import GPUTarget  # type: ignore[import-not-found]
    from triton.compiler import ASTSource  # type: ignore[import-not-found]

    @triton.jit
    def _rt01_probe_kernel(
        v_ptr,
        u_ptr,
        tbl_ptr,
        pair_ptr,
        out_ptr,
        v_sc,
        inv_sbc2,
        eps,
        LUT_CACHE_MOD: tl.constexpr,
    ):
        offs = tl.arange(0, 128)
        v = tl.load(v_ptr + offs)
        u = tl.load(u_ptr + offs)
        sv = tl.sqrt(tl.maximum(v, 0.0)) * inv_sbc2
        inv_d = 1.0 / (sv + eps)
        ssc = tl.sqrt(v_sc) * inv_sbc2
        q = triton_v3._quant_zipsr_dyn4_l1_nodiv(
            v,
            sv,
            inv_d,
            1.0 / v_sc,
            v_sc,
            ssc,
            1.0 / tl.maximum(ssc, 1e-30),
            eps,
            u,
            tbl_ptr,
            pair_ptr,
            LUT_CACHE_MOD=LUT_CACHE_MOD,
        )
        tl.store(out_ptr + offs, q)

    src = ASTSource(
        fn=_rt01_probe_kernel,
        signature={
            "v_ptr": "*fp32",
            "u_ptr": "*fp32",
            "tbl_ptr": "*fp32",
            "pair_ptr": "*u64",
            "out_ptr": "*u8",
            "v_sc": "fp32",
            "inv_sbc2": "fp32",
            "eps": "fp32",
        },
        constexprs={"LUT_CACHE_MOD": ".ca"},
    )
    compiled = triton.compile(src, target=GPUTarget("hip", "gfx1101", 32))
    assert compiled is not None


def test_rt02_emb_state_fp32_false_uncapped_mt_and_hip_waves_per_eu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RT-02: emb_state_fp32=False quantizes 2D embedding moments, mt_max_numel=-1, bpp wired."""

    class _GPT2Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(256, 64)
            self.wpe = nn.Embedding(64, 64)
            self.ln = nn.LayerNorm(64)
            self.c_attn = nn.Linear(64, 192, bias=False)
            self.c_proj = nn.Linear(64, 64, bias=False)

    m = _GPT2Stub()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b_quant = build_zipsr_adamw(
            m, emb_state_fp32=False, use_triton=False, create_step_controller=False
        )
    assert b_quant.optimizer.blocks_per_program is None

    def _grp_for(opt: ZipSRAdamW, target: nn.Parameter) -> dict[str, Any]:
        return next(g for g in opt.param_groups if any(p is target for p in g["params"]))

    assert (
        b_quant.optimizer._should_use_fp32_state(
            m.wte.weight, _grp_for(b_quant.optimizer, m.wte.weight)
        )
        is False
    )
    assert (
        b_quant.optimizer._should_use_fp32_state(
            m.wpe.weight, _grp_for(b_quant.optimizer, m.wpe.weight)
        )
        is False
    )
    assert (
        b_quant.optimizer._should_use_fp32_state(
            m.ln.weight, _grp_for(b_quant.optimizer, m.ln.weight)
        )
        is True
    )

    m2 = _GPT2Stub()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b_fp32 = build_zipsr_adamw(
            m2, emb_state_fp32=True, use_triton=False, create_step_controller=False
        )
    assert (
        b_fp32.optimizer._should_use_fp32_state(
            m2.wte.weight, _grp_for(b_fp32.optimizer, m2.wte.weight)
        )
        is True
    )

    # Ensure mt_max_numel=-1 actually enables MT for large 2D layers (raw_mt_cap < 0 -> None).
    p1 = nn.Parameter(torch.randn(512, 512, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(512, 512, dtype=torch.bfloat16))
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    opt = ZipSRAdamW([p1, p2], lr=1e-3, use_triton=True)
    mt_bpps: list[int] = []
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _d: types.SimpleNamespace(gcnArchName="gfx1101")
    )
    triton_v3._BACKEND_PROFILE_CACHE.clear()
    with (
        patch("zipsr_adamw.optim.TRITON_ZIPSR_AVAILABLE", True),
        patch("zipsr_adamw.optim.is_triton_device", return_value=True),
        patch(
            "zipsr_adamw.optim.launch_zipsr_multitensor_step",
            side_effect=lambda _b, **kw: mt_bpps.append(kw["blocks_per_program"]),
        ),
    ):
        opt.step()
    assert mt_bpps == [4]  # rdna34 blocks_per_program_mt

    # waves_per_eu is enabled strictly on IS_HIP (via **kwargs detection), never on XPU/CUDA.
    class _VarKwKernel:
        @staticmethod
        def run(*args: Any, **kwargs: Any) -> None:
            _ = args, kwargs

    with patch("zipsr_adamw.kernels.triton_v3.TRITON_ZIPSR_AVAILABLE", True):
        assert triton_v3._supports_hip_launch_kwarg(_VarKwKernel, "waves_per_eu") is True
        kw_hip = triton_v3.triton_launch_kwargs("cuda:0", kernel_fn=_VarKwKernel)
        assert kw_hip.get("waves_per_eu") == 2
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        triton_v3._BACKEND_PROFILE_CACHE.clear()
        kw_xpu = triton_v3.triton_launch_kwargs("xpu:0", kernel_fn=_VarKwKernel)
        assert "waves_per_eu" not in kw_xpu
        kw_cuda = triton_v3.triton_launch_kwargs("cuda:0", kernel_fn=_VarKwKernel)
        assert "waves_per_eu" not in kw_cuda
    triton_v3._BACKEND_PROFILE_CACHE.clear()


def test_rt03_zero_lr_nan_guard_step_sync_and_triton_lr_scale_wired() -> None:
    """RT-03: lr=0.0 + NaN leaves weights finite across 4-bit/FP32/foreach; lr_scale uses Triton."""
    for mode in ("bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050", "fp32_master"):
        p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
        opt = ZipSRAdamW([p], lr=1e-3, mode=mode, use_triton=False)
        p.grad = torch.randn_like(p)
        opt.step()
        p_ref = p.detach().clone()
        opt.param_groups[0]["lr"] = 0.0
        p.grad = torch.full_like(p, float("nan"))
        opt.step()
        assert torch.equal(p.detach(), p_ref), f"{mode} corrupted under lr=0.0 + NaN"

    # FP32 foreach path (2 params -> _flush_fp32_foreach_bucket)
    fp1 = nn.Parameter(torch.randn(32, dtype=torch.float32))
    fp2 = nn.Parameter(torch.randn(32, dtype=torch.float32))
    opt_f = ZipSRAdamW([fp1, fp2], lr=1e-3, use_triton=False)
    fp1.grad = torch.randn_like(fp1)
    fp2.grad = torch.randn_like(fp2)
    opt_f.step()
    f1_ref, f2_ref = fp1.detach().clone(), fp2.detach().clone()
    opt_f.param_groups[0]["lr"] = 0.0
    fp1.grad = torch.full_like(fp1, float("nan"))
    fp2.grad = torch.full_like(fp2, float("nan"))
    opt_f.step()
    assert torch.equal(fp1.detach(), f1_ref) and torch.equal(fp2.detach(), f2_ref)

    # st["step"] agreement after lr_scale=0.0 skip between capturable=False and capturable=True.
    p_nc = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p_c = nn.Parameter(p_nc.detach().clone())
    opt_nc = ZipSRAdamW([p_nc], lr=1e-3, use_triton=False, capturable=False)
    opt_c = ZipSRAdamW([p_c], lr=1e-3, use_triton=False, capturable=True)
    g0 = torch.randn_like(p_nc)
    opt_nc.step_single_param(p_nc, grad_override=g0, lr_scale=torch.tensor(1.0))
    opt_c.step_single_param(p_c, grad_override=g0, lr_scale=torch.tensor(1.0))
    opt_nc.step_single_param(
        p_nc, grad_override=torch.full_like(g0, float("nan")), lr_scale=torch.tensor(0.0)
    )
    opt_c.step_single_param(
        p_c, grad_override=torch.full_like(g0, float("nan")), lr_scale=torch.tensor(0.0)
    )
    assert float(opt_nc.state[p_nc]["step"]) == float(opt_c.state[p_c]["step"].item()) == 1.0

    # Verify Triton path is NOT bypassed when lr_scale is a Tensor.
    p_tr = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    seen_lr_scales: list[Any] = []
    opt_tr = ZipSRAdamW([p_tr], lr=1e-3, use_triton=True)
    with (
        patch("zipsr_adamw.optim.TRITON_ZIPSR_AVAILABLE", True),
        patch("zipsr_adamw.optim.is_triton_device", return_value=True),
        patch(
            "zipsr_adamw.optim.launch_zipsr_single_step",
            side_effect=lambda *a, **kw: seen_lr_scales.append(kw.get("lr_scale")),
        ),
    ):
        opt_tr.step_single_param(
            p_tr, grad_override=torch.randn_like(p_tr), lr_scale=torch.tensor(0.0)
        )
    assert len(seen_lr_scales) == 1 and seen_lr_scales[0] is not None


def test_rt04_llrd_40_groups_no_thrash_and_no_persistent_pinned_host() -> None:
    """RT-04: 40-group LLRD caches all 40 buckets cleanly with zero persistent g_ptrs_host."""
    groups = []
    for i in range(40):
        pa = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
        pb = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
        groups.append({"params": [pa, pb], "lr": 1e-4 * (0.98**i)})
    opt = ZipSRAdamW(groups, use_triton=True)
    assert opt._mt_cache_max_entries == 128
    with (
        patch("zipsr_adamw.optim.TRITON_ZIPSR_AVAILABLE", True),
        patch("zipsr_adamw.optim.is_triton_device", return_value=True),
        patch("zipsr_adamw.optim.launch_zipsr_multitensor_step"),
    ):
        for _step in range(3):
            for g in groups:
                for p in g["params"]:
                    p.grad = torch.randn_like(p)
            opt.step()
    assert opt._mt_cache_builds == 40
    assert len(opt._mt_cache) == 40
    for bucket in opt._mt_cache.values():
        assert "g_ptrs_host" not in bucket


def test_rt05_exact_dyn4_levels_u0_and_single_step_tail_guards() -> None:
    """RT-05: 0 exact-level mismatches across 7 scales at u=0; launch validates numel % 128."""
    levels = torch.tensor(DYN4_LEVELS_TUPLE, dtype=torch.float32)
    inv_sbc2 = 1.0 / (0.05**0.5)
    for sc in (1e-6, 1e-4, 0.0125, 0.19, 1.0, 1e2, 1e3):
        v_pos = levels * sc
        v_sc = torch.full((16,), sc, dtype=torch.float32)
        u0 = torch.zeros(16, dtype=torch.float32)
        q_ref, p_ref = dyn4_sr_prob_and_quant_lut_ref(v_pos, v_sc, inv_sbc2, 1e-8, u0)
        q_l1, p_l1 = dyn4_sr_prob_and_quant_l1_nodiv_cpu(v_pos, v_sc, inv_sbc2, 1e-8, u0)
        assert torch.equal(q_ref, torch.arange(16, dtype=torch.uint8))
        assert torch.equal(q_l1, q_ref)
        assert torch.equal(p_ref, p_l1)
        assert float(p_ref[15].item()) == 0.0 and float(p_l1[15].item()) == 0.0

    # Tail / shape validation in launch_zipsr_single_step (mock availability on CPU).
    with patch.object(triton_v3, "TRITON_ZIPSR_AVAILABLE", True):
        for bad_n in (0, 200):
            p_bad = torch.randn(bad_n, dtype=torch.bfloat16)
            g_bad = torch.randn(bad_n, dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="divisible by 128"):
                triton_v3.launch_zipsr_single_step(
                    p_bad,
                    g_bad,
                    torch.zeros(bad_n // 2, dtype=torch.uint8),
                    torch.ones(max(0, bad_n // 128), dtype=torch.float32),
                    torch.zeros(bad_n // 2, dtype=torch.uint8),
                    torch.ones(max(0, bad_n // 128), dtype=torch.float32),
                    None,
                    lr=1e-3,
                    beta1=0.9,
                    beta2=0.999,
                    inv_bc1=1.0,
                    bc1=1.0,
                    inv_sqrt_bc2=1.0,
                    eps=1e-8,
                    weight_decay=0.0,
                    eco_ef_gain=0.0,
                    eco_ef_cap=0.15,
                    base_seed=1,
                )
        with pytest.raises(ValueError, match="code buffer numel mismatch"):
            p_ok = torch.randn(256, dtype=torch.bfloat16)
            triton_v3.launch_zipsr_single_step(
                p_ok,
                torch.randn_like(p_ok),
                torch.zeros(64, dtype=torch.uint8),
                torch.ones(2, dtype=torch.float32),
                torch.zeros(128, dtype=torch.uint8),
                torch.ones(2, dtype=torch.float32),
                None,
                lr=1e-3,
                beta1=0.9,
                beta2=0.999,
                inv_bc1=1.0,
                bc1=1.0,
                inv_sqrt_bc2=1.0,
                eps=1e-8,
                weight_decay=0.0,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
                base_seed=1,
            )


def test_rt06_cpu_offload_zero_lr_and_xpu_probe_no_perm_latch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RT-06: CPUOffloadZipSR lr=0.0 init parity & _triton_xpu_probe_ok re-probes after False."""
    p_ref = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p_off = nn.Parameter(p_ref.detach().clone())
    opt_ref = ZipSRAdamW([p_ref], lr=0.0, use_triton=False)
    opt_off = CPUOffloadZipSR([p_off], lr=0.0, pin_memory=False, double_buffer=True)
    p_ref.grad = torch.randn_like(p_ref)
    p_off.grad = p_ref.grad.clone()
    opt_ref.step()
    opt_off.step()
    assert opt_ref.state[p_ref]["step"] == 0
    assert opt_off.host_state[p_off]["step"] == 0
    assert torch.equal(
        opt_off.host_state[p_off]["v_q"], torch.zeros_like(opt_off.host_state[p_off]["v_q"])
    )

    # _triton_xpu_probe_ok re-probes when prior False and XPU becomes available.
    calls = {"n": 0}
    monkeypatch.setattr(_device, "_XPU_TRITON_PROBE_RESULT", False)
    monkeypatch.setattr(_device, "is_xpu_available", lambda: True)

    class _FakeActive:
        @staticmethod
        def get_current_target() -> Any:
            calls["n"] += 1
            return types.SimpleNamespace(backend="xpu")

    fake_triton = sys.modules.get("triton") or types.ModuleType("triton")
    fake_runtime = sys.modules.get("triton.runtime") or types.ModuleType("triton.runtime")
    fake_drv = types.ModuleType("triton.runtime.driver")
    fake_drv.active = _FakeActive()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", fake_drv)
    monkeypatch.setattr(fake_triton, "runtime", fake_runtime, raising=False)
    monkeypatch.setattr(fake_runtime, "driver", fake_drv, raising=False)
    assert _device._triton_xpu_probe_ok() is True
    assert calls["n"] == 1
    assert _device._triton_xpu_probe_ok() is True
    assert calls["n"] == 1  # True is cached permanently


def test_rt07_verl_matches_build_zipsr_adamw_semantics() -> None:
    """RT-07: ZipSRVerlAdamW matches build_zipsr_adamw on embed/pos_embed/gate/gate_proj/lm_head."""

    class _MoEModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 64)
            self.pos_embed = nn.Parameter(torch.randn(16, 64))
            self.my_wte_adapter = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(64, 4, bias=False)
            self.mlp.gate_proj = nn.Linear(64, 64, bias=False)
            self.lm_head = nn.Linear(64, 64, bias=False)

    m_build = _MoEModel()
    m_verl = _MoEModel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b_opt = build_zipsr_adamw(
            m_build,
            lr=1e-4,
            weight_decay=0.1,
            emb_state_fp32=False,
            use_triton=False,
            create_step_controller=False,
        ).optimizer
        tag_verl_model_for_zipsr(m_verl)
        v_opt = ZipSRVerlAdamW(
            m_verl.parameters(), lr=1e-4, weight_decay=0.1, emb_state_fp32=False, use_triton=False
        )

    def _sig(opt: ZipSRAdamW) -> dict[str, tuple[Any, ...]]:
        out: dict[str, tuple[Any, ...]] = {}
        for g in opt.param_groups:
            for name, p in zip(g["param_names"], g["params"], strict=True):
                out[name] = (
                    p.dtype,
                    g["weight_decay"],
                    bool(g.get("zipsr_emb", False)),
                    bool(g.get("zipsr_norm", False)),
                    bool(g.get("fp32_state", False)),
                    bool(g.get("cautious_exempt", False)),
                )
        return out

    assert _sig(v_opt) == _sig(b_opt)
    assert _sig(v_opt)["pos_embed"][0] == torch.float32
    assert _sig(v_opt)["lm_head.weight"][0] == torch.bfloat16
    assert _sig(v_opt)["lm_head.weight"][2] is False  # untied lm_head not embedding
    assert _sig(v_opt)["lm_head.weight"][5] is True  # exempt from cautious
    assert _sig(v_opt)["my_wte_adapter.weight"][2] is False  # no raw substring match
    assert _sig(v_opt)["mlp.gate.weight"][5] is True
    assert _sig(v_opt)["mlp.gate_proj.weight"][5] is False


def test_rt08_chunked_ce_zero_items_lora_dtensor_and_logit_scale() -> None:
    """RT-08: num_items=0 returns 0.0 (not NaN); LoRA/DTensor/logit_scale heads fail closed."""

    class _LM(nn.Module):
        def __init__(self, head: nn.Module, cfg: Any = None) -> None:
            super().__init__()
            self.model = lambda input_ids, **_kw: types.SimpleNamespace(
                last_hidden_state=torch.randn(
                    input_ids.shape[0], input_ids.shape[1], 16, requires_grad=True
                )
            )
            self.lm_head = head
            if cfg is not None:
                self.config = cfg

    m = _LM(nn.Linear(16, 32, bias=False))
    ids = torch.randint(0, 32, (2, 5))
    labels = torch.full_like(ids, -100)
    loss = compute_chunked_ce_loss(
        m, {"input_ids": ids, "labels": labels}, num_items_in_batch=0, chunk_size=2
    )
    assert loss is not None and torch.isfinite(loss) and float(loss.item()) == 0.0

    # LoRA-wrapped lm_head fails closed
    class _FakeLoRAHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(16, 32, bias=False)

        @property
        def weight(self) -> torch.Tensor:
            return self.base.weight

    assert resolve_base_and_lm_head(_LM(_FakeLoRAHead())) is None

    # Non-unit logit_scale fails closed
    with pytest.warns(UserWarning, match="logit_scale"):
        assert (
            resolve_base_and_lm_head(
                _LM(nn.Linear(16, 32, bias=False), cfg=types.SimpleNamespace(logit_scale=2.0))
            )
            is None
        )

    # DTensor lm_head.weight fails closed
    dt_head = nn.Linear(16, 32, bias=False)
    dt_head.weight.device_mesh = "fake_mesh"  # type: ignore[attr-defined]
    dt_head.weight.placements = ()  # type: ignore[attr-defined]
    assert resolve_base_and_lm_head(_LM(dt_head)) is None

    # build_zipsr_adamw preserves FP32 on LoRA weights
    class _LoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.proj = nn.Linear(16, 16, bias=False)
            self.proj.lora_A = nn.Parameter(torch.randn(4, 16, dtype=torch.float32))
            self.proj.lora_B = nn.Parameter(torch.randn(16, 4, dtype=torch.float32))

    lm = _LoRAModel()
    with pytest.warns(UserWarning, match="autocast"):
        build_zipsr_adamw(
            lm,
            mode="bf16_sr_noeco",
            cast_2d_to_bf16=True,
            use_triton=False,
            create_step_controller=False,
        )
    assert lm.proj.lora_A.dtype == torch.float32
    assert lm.proj.lora_B.dtype == torch.float32
    assert lm.proj.weight.dtype == torch.bfloat16


def test_rt09_causal_shift_guard_k0_grad_and_trl_class_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RT-09: k == seq_len raises ValueError; k=0 keeps requires_grad; trl classes cached."""
    h = torch.randn(2, 6, 16, requires_grad=True)
    head = nn.Linear(16, 32, bias=False)
    ids = torch.randint(0, 32, (2, 6))

    with pytest.raises(ValueError, match="Causal shift"):
        chunked_per_token_logps_and_entropy(h, head, ids, logits_to_keep=6, shift_inputs=True)

    lp0, ent0 = chunked_per_token_logps_and_entropy(
        h, head, ids, logits_to_keep=0, compute_entropy=True
    )
    assert lp0.shape == (2, 0) and lp0.requires_grad is True
    assert ent0 is not None and ent0.shape == (2, 0) and ent0.requires_grad is True

    with pytest.raises(ValueError, match="requires passing the FSDP2-wrapped"):
        chunked_per_token_logps_and_entropy(h, head.weight, ids, fsdp2_unshard=True)

    # Module accepted even when fsdp2_unshard=False
    lp_m, _ = chunked_per_token_logps_and_entropy(
        h, head, ids, logits_to_keep=3, fsdp2_unshard=False
    )
    assert lp_m.shape == (2, 3)

    class _StubGRPO:
        def __init__(self, model: nn.Module, args: Any, **_kw: Any) -> None:
            self.model = model
            self.args = args
            self.optimizer = None

    class _FakeLLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = lambda input_ids, **_kw: types.SimpleNamespace(
                last_hidden_state=torch.randn(input_ids.shape[0], input_ids.shape[1], 16)
            )
            self.lm_head = nn.Linear(16, 32, bias=False)

    grpo = make_zipsr_grpo_trainer_cls(_StubGRPO)(
        _FakeLLM(),
        types.SimpleNamespace(
            learning_rate=1e-4,
            weight_decay=0.0,
            adam_beta1=0.9,
            adam_beta2=0.999,
            adam_epsilon=1e-8,
            gradient_accumulation_steps=1,
        ),
        zipsr_config=ZipSRTRLConfig(chunk_size=2),
    )
    with pytest.raises(ValueError, match="strictly less than"):
        grpo._get_per_token_logps_and_entropies(grpo.model, ids, None, logits_to_keep=6)

    # trl.__getattr__ caches class identity
    fake_trl = types.SimpleNamespace(SFTTrainer=_StubGRPO, GRPOTrainer=_StubGRPO)
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    zipsr_trl.__dict__.pop("ZipSRSFTTrainer", None)
    try:
        c1 = zipsr_trl.ZipSRSFTTrainer
        c2 = zipsr_trl.ZipSRSFTTrainer
        assert c1 is c2
    finally:
        zipsr_trl.__dict__.pop("ZipSRSFTTrainer", None)


def test_rt11_rt13_packaging_mixin_and_fsdp2_hardening() -> None:
    """RT-11 & RT-13/RT-10: version 0.1.3, org URLs, mixin safe default, Direction #3 graduated."""
    assert zipsr_adamw.__version__ == "0.2.8.post1"
    assert "FSDP2StepInBackwardController" in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, "FSDP2StepInBackwardController")
    assert "ZeroSyncInBackwardClipper" in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, "ZeroSyncInBackwardClipper")
    assert "FSDP2StepInBackwardController" in zdist.__all__
    assert "ZeroSyncInBackwardClipper" in zdist.__all__
    assert ZipSRTrainerMixin.zipsr_optimizer_overrides is None

    sec_txt = (_PKG_ROOT / "SECURITY.md").read_text()
    assert "https://github.com/a2o-labs/zipsr-adamw/security/advisories/new" in sec_txt
    assert "published at release time" not in sec_txt

    # RT-10: reject conflicting optimizer._step_controller (grad_accum=5 default bundle)
    class _FakeFSDP2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(64, 64, bias=False)
            self.sync_flags: list[bool] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x).sum()

        def set_requires_gradient_sync(self, flag: bool) -> None:
            self.sync_flags.append(bool(flag))

        def set_post_optim_event(self, _ev: Any) -> None:
            return None

    m_ga5 = _FakeFSDP2()
    bundle = build_zipsr_adamw(m_ga5, grad_accum=5, use_triton=False, create_step_controller=True)
    with pytest.raises(ValueError, match="_step_controller"):
        FSDP2StepInBackwardController(m_ga5, bundle.optimizer)

    # RT-10: reject global_max_grad_norm=0.0 & clean up state on mid-backward exception
    m_ok = _FakeFSDP2()
    opt_ok = ZipSRAdamW(m_ok.parameters(), lr=1e-3, use_triton=False)
    with pytest.raises(ValueError, match="max_grad_norm"):
        FSDP2StepInBackwardController(m_ok, opt_ok, global_max_grad_norm=0.0)
    ctl = FSDP2StepInBackwardController(m_ok, opt_ok, clip_mode="ema_norm", on_nonfinite="raise")
    with pytest.raises(RuntimeError, match="boom"):
        with ctl.microstep_context(0):
            ctl._get_nonfinite_counter(torch.device("cpu")).add_(1)
            raise RuntimeError("boom")
    assert m_ok.sync_flags[-1] is True
    assert ctl.finish_step()["nonfinite_shards"] == 0
