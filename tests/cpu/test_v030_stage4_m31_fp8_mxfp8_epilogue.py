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
"""CPU regression suite for `v0.3.0` Stage 4 (`M3.1` FP8 / MXFP8 epilogue)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.integrations.fp8_cache import (
    FP8EpilogueTarget,
    attach_te_fp8_epilogue,
    attach_torchao_fp8_epilogue,
    invalidate_te_fp8_targets,
    make_precomputed_fp8_weight_cls,
)
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime.kernels.triton_fp8_epilogue import (
    SUPPORTED_FP8_EPILOGUE_MODES,
    f32_to_e8m0_rceil_ref,
    launch_zipsr_fp8_epilogue_step,
    quantize_fp8_rowwise_ref,
    quantize_fp8_tensorwise_ref,
    quantize_mxfp8_ue8m0_dual_ref,
    quantize_mxfp8_ue8m0_rowwise_ref,
    validate_fp8_epilogue_shape,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"


def test_f32_to_e8m0_rceil_edge_cases() -> None:
    vals = torch.tensor(
        [
            0.0,
            -5.0,
            float("nan"),
            float("inf"),
            448.0,
            448.0 * 2.0,
            448.0 * 0.5,
            448.0 * (1.0 + 1e-6),
            448.0 * 1e-40,  # tiny subnormal underflow -> clamp to 0
            448.0 * (2.0**-127),  # exact boundary -> 0
            448.0 * (2.0**-126.5),  # subnormal (2^-127, 2^-126) -> 1
            1e38,  # ceil(log2(1e38 / 448)) + 127 == 118 + 127 == 245
            448.0 * (2.0**127),  # finite value -> +Inf in f32 -> clamped to 254
        ],
        dtype=torch.float32,
    )
    e8m0, rcp = f32_to_e8m0_rceil_ref(vals)
    assert e8m0.dtype == torch.uint8 and rcp.dtype == torch.float32
    got_e = e8m0.tolist()
    assert got_e[0] == 127 and float(rcp[0].item()) == 1.0
    assert got_e[1] == 127 and float(rcp[1].item()) == 1.0
    assert got_e[2] == 127 and float(rcp[2].item()) == 1.0
    assert got_e[3] == 254 and float(rcp[3].item()) == pytest.approx(2.0**-127, rel=0.0, abs=0.0)
    assert got_e[4] == 127 and float(rcp[4].item()) == 1.0
    assert got_e[5] == 128 and float(rcp[5].item()) == 0.5
    assert got_e[6] == 126 and float(rcp[6].item()) == 2.0
    assert got_e[7] == 128 and float(rcp[7].item()) == 0.5
    assert got_e[8] == 0 and float(rcp[8].item()) == 2.0**127
    assert got_e[9] == 0 and float(rcp[9].item()) == 2.0**127
    assert got_e[10] == 1 and float(rcp[10].item()) == 2.0**126
    assert got_e[11] == 245 and float(rcp[11].item()) == 2.0**-118
    assert got_e[12] == 254 and float(rcp[12].item()) == 2.0**-127


@pytest.mark.parametrize("mode", SUPPORTED_FP8_EPILOGUE_MODES)
@pytest.mark.parametrize("scale_is_inv", [False, True])
def test_all_four_epilogue_modes_post_sr_parity_and_delayed_lag(
    mode: str, scale_is_inv: bool
) -> None:
    if mode.startswith("mxfp8") and scale_is_inv:
        pytest.skip("UE8M0 MXFP8 uses fixed round-up exponent convention.")
    torch.manual_seed(11)
    r, c = 64, 256
    p = torch.randn(r, c, dtype=torch.bfloat16)
    g = torch.randn(r, c, dtype=torch.bfloat16)
    n = p.numel()
    st: dict[str, Any] = {
        "step": 0,
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8),
        "m_scale": torch.full((n // 128,), 1e-12, dtype=torch.float32),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8),
        "v_scale": torch.full((n // 128,), 1e-12, dtype=torch.float32),
    }

    r_data = torch.empty((r, c), dtype=torch.float8_e4m3fn)
    c_data = torch.empty((c, r), dtype=torch.float8_e4m3fn) if mode == "mxfp8_ue8m0_dual" else None
    c_scale = torch.empty((c, r // 32), dtype=torch.uint8) if mode == "mxfp8_ue8m0_dual" else None
    if mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        r_scale = torch.full((r, c // 32), 127, dtype=torch.uint8)
        amax_buf = None
    elif mode == "fp8_rowwise":
        r_scale = torch.linspace(0.5, 2.0, r, dtype=torch.float32)
        amax_buf = torch.zeros((r,), dtype=torch.float32)
    else:
        r_scale = torch.tensor([1.5], dtype=torch.float32)
        amax_buf = torch.zeros((1,), dtype=torch.float32)

    orig_scale = r_scale.clone()
    backend = launch_zipsr_fp8_epilogue_step(
        p,
        g,
        st,
        mode=mode,
        row_data=r_data,
        row_scale=r_scale,
        col_data=c_data,
        col_scale=c_scale,
        amax_buf=amax_buf,
        scale_is_inv=scale_is_inv,
        lr=2e-2,
        weight_mode=1,
        base_seed=7,
        use_triton=False,
    )
    assert backend == "cpu_ref_fp8_epilogue"

    # Strict post-SR consistency: re-quantizing updated BF16 `p` matches emitted FP8/MXFP8 0 mismatches!
    if mode == "mxfp8_ue8m0_rowwise":
        ref_rd, ref_rs = quantize_mxfp8_ue8m0_rowwise_ref(p)
        assert int((r_data.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
        assert int((r_scale != ref_rs).sum().item()) == 0
    elif mode == "mxfp8_ue8m0_dual":
        ref_rd, ref_rs, ref_cd, ref_cs = quantize_mxfp8_ue8m0_dual_ref(p)
        assert int((r_data.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
        assert int((r_scale != ref_rs).sum().item()) == 0
        assert c_data is not None and c_scale is not None
        assert tuple(c_data.shape) == (c, r) and tuple(c_scale.shape) == (c, r // 32)
        assert int((c_data.view(torch.uint8) != ref_cd.view(torch.uint8)).sum().item()) == 0
        assert int((c_scale != ref_cs).sum().item()) == 0
    elif mode == "fp8_rowwise":
        assert torch.equal(r_scale, orig_scale)  # 1-step delayed lag: scale unchanged in-step
        ref_rd, ref_amax = quantize_fp8_rowwise_ref(p, orig_scale, scale_is_inv=scale_is_inv)
        assert int((r_data.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
        assert amax_buf is not None and torch.equal(amax_buf, ref_amax)
    else:
        assert torch.equal(r_scale, orig_scale)  # 1-step delayed lag: scale unchanged in-step
        ref_rd, ref_amax = quantize_fp8_tensorwise_ref(p, orig_scale, scale_is_inv=scale_is_inv)
        assert int((r_data.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
        assert amax_buf is not None and torch.equal(amax_buf, ref_amax)


def test_shape_guards_and_optimizer_load_invalidation() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        validate_fp8_epilogue_shape("bad_mode", (32, 128))
    with pytest.raises(ValueError, match="C % 128"):
        validate_fp8_epilogue_shape("mxfp8_ue8m0_rowwise", (32, 96))
    with pytest.raises(ValueError, match="R % 32"):
        validate_fp8_epilogue_shape("mxfp8_ue8m0_dual", (16, 128))
    with pytest.raises(ValueError, match="C % 128"):
        validate_fp8_epilogue_shape("fp8_rowwise", (32, 64))

    torch.manual_seed(3)
    m = nn.Sequential(nn.Linear(128, 64, bias=False).to(torch.bfloat16))
    opt = ZipSRAdamW(m.parameters(), lr=1e-2, min_numel=128, use_triton=False)
    handle = attach_torchao_fp8_epilogue(
        m,
        opt,
        mode="mxfp8_ue8m0_rowwise",
        module_predicate=lambda mod: isinstance(mod, nn.Linear),
        allow_shadow_cache=True,
    )
    assert len(handle.targets) == 1
    tgt = handle.targets[0]
    assert not tgt.is_fresh(0)

    # Step 1 updates both BF16 weight and attached FP8 target buffers, bumping fresh_step.
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    loss = m(x).float().sum()
    loss.backward()
    opt.step()
    assert opt._global_step == 1
    assert tgt.is_fresh(1)
    ref_d, ref_s = quantize_mxfp8_ue8m0_rowwise_ref(m[0].weight)
    assert tgt.row_data is not None and tgt.row_scale is not None
    assert int((tgt.row_data.view(torch.uint8) != ref_d.view(torch.uint8)).sum().item()) == 0
    assert int((tgt.row_scale != ref_s).sum().item()) == 0

    from zipsr_adamw.core.runtime_meta import get_cached_fp8

    # Forward pre-hook exposes cached FP8 pair when fresh.
    _ = m(x)
    assert not hasattr(m[0], "_zipsr_cached_fp8")
    assert get_cached_fp8(m[0]) is not None

    # load_state_dict invalidates optimizer FP8 freshness tags automatically.
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    assert not tgt.is_fresh(1)
    _ = m(x)
    assert get_cached_fp8(m[0]) is None

    # Model load_state_dict also invalidates tags automatically.
    opt.zero_grad()
    m(x).float().sum().backward()
    opt.step()
    assert tgt.is_fresh(2)
    m.load_state_dict(m.state_dict())
    assert not tgt.is_fresh(2)

    handle.detach()
    assert len(opt._fp8_epilogue_targets) == 0


def test_mock_torchao_precomputed_subclass_contract() -> None:
    calls = {"super": 0}

    class _MockWeightWithDynamicFloat8CastTensor:
        def __init__(self) -> None:
            self._tensor = torch.zeros(32, 128, dtype=torch.bfloat16)

        def fsdp_pre_all_gather(self, mesh: Any) -> Any:
            calls["super"] += 1
            return ("fallback_data", mesh), ("fallback_scale",)

    cls = make_precomputed_fp8_weight_cls(_MockWeightWithDynamicFloat8CastTensor)
    w = cls()
    cur_step = {"v": 5}
    fake_d = torch.zeros(32, 128, dtype=torch.float8_e4m3fn)
    fake_s = torch.full((32, 4), 127, dtype=torch.uint8)
    w.attach_zipsr_cache(data=fake_d, scale=fake_s, get_step=lambda: cur_step["v"], step_tag=5)

    # Fresh tag skips super().fsdp_pre_all_gather completely.
    d_out, s_out = w.fsdp_pre_all_gather("mesh0")
    assert calls["super"] == 0
    assert d_out[0] is fake_d and s_out[0] is fake_s

    # Stale tag falls back cleanly to super().fsdp_pre_all_gather.
    cur_step["v"] = 6
    d_fb, _s_fb = w.fsdp_pre_all_gather("mesh0")
    assert calls["super"] == 1
    assert d_fb[0] == "fallback_data"


def test_mock_te_warmup_aware_workspace_hook() -> None:
    class _MockTELinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(32, 128, dtype=torch.bfloat16))
            self._fp8_workspaces: dict[str, Any] = {}
            self.seen_flags: list[Any] = []

        def forward(self, x: torch.Tensor, is_first_microbatch: bool | None = None) -> torch.Tensor:
            self.seen_flags.append(is_first_microbatch)
            if "weight" not in self._fp8_workspaces:
                self._fp8_workspaces["weight"] = SimpleNamespace(
                    _rowwise_data=torch.empty(32, 128, dtype=torch.float8_e4m3fn),
                    _rowwise_scale_inv=torch.full((32, 4), 127, dtype=torch.uint8),
                    _columnwise_data=torch.empty(128, 32, dtype=torch.float8_e4m3fn),
                    _columnwise_scale_inv=torch.full((128, 1), 127, dtype=torch.uint8),
                )
            return x @ self.weight.t()

    te_mod = _MockTELinear()
    opt = ZipSRAdamW(
        [te_mod.weight], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False
    )
    handle = attach_te_fp8_epilogue(te_mod, opt, mode="mxfp8_ue8m0_dual", scale_is_inv=True)
    x = torch.randn(2, 128, dtype=torch.bfloat16)

    # Step 0 warmup: leaves is_first_microbatch untouched so TE creates workspace.
    out0 = te_mod(x, is_first_microbatch=True)
    assert te_mod.seen_flags[-1] is True
    assert "weight" in te_mod._fp8_workspaces
    out0.float().sum().backward()
    opt.step()

    # After step 1, target binds to TE workspace tensors in-place and sets is_first_microbatch=False.
    assert handle.targets[0].is_fresh(1)
    assert isinstance(handle.targets[0], FP8EpilogueTarget)
    _ = te_mod(x, is_first_microbatch=True)
    assert te_mod.seen_flags[-1] is False

    # Re-run step 2 to populate newly bound workspace buffers in-place.
    opt.zero_grad()
    te_mod(x, is_first_microbatch=True).float().sum().backward()
    opt.step()
    ws = te_mod._fp8_workspaces["weight"]
    ref_rd, ref_rs, ref_cd, ref_cs = quantize_mxfp8_ue8m0_dual_ref(te_mod.weight)
    assert int((ws._rowwise_data.view(torch.uint8) != ref_rd.view(torch.uint8)).sum().item()) == 0
    assert int((ws._rowwise_scale_inv != ref_rs).sum().item()) == 0
    assert (
        int((ws._columnwise_data.view(torch.uint8) != ref_cd.view(torch.uint8)).sum().item()) == 0
    )
    assert int((ws._columnwise_scale_inv != ref_cs).sum().item()) == 0

    # invalidate_te_fp8_targets resets bypass so next forward passes through is_first_microbatch=True.
    invalidate_te_fp8_targets(handle)
    _ = te_mod(x, is_first_microbatch=True)
    assert te_mod.seen_flags[-1] is True
    handle.detach()


def test_stage4_invariants_and_lazy_imports() -> None:
    assert zipsr_adamw.__version__ == "0.2.8.3"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    optim_lines = sum(1 for _ in (SRC_ROOT / "optim.py").open(encoding="utf-8"))
    triton_lines = sum(1 for _ in (SRC_ROOT / "kernels" / "triton_v3.py").open(encoding="utf-8"))
    # Adjusted for v0.2.2 mechanical `ruff format` (841->1017 and 732->1163, 0 logic growth).
    assert optim_lines < 1050, optim_lines
    assert triton_lines < 1200, triton_lines

    dup_hits = [
        f"{p.name}:{lineno}"
        for p in sorted(SRC_ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"def (_unwrap_local|_is_dtensor|_unwrap_plain_tensor)\b", line)
    ]
    assert not dup_hits, dup_hits

    probe = r"""
import sys, importlib.abc
BLOCKED = {
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes",
    "trl", "verl", "torchao", "infinity", "megatrain",
    "wandb", "opentelemetry", "prometheus_client", "transformer_engine", "torchtitan",
}
class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked: {fullname}")
        return None
sys.meta_path[:0] = [Blocker()]
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw
assert zipsr_adamw.__version__ == "0.2.8.3"
bare = [m for m in sys.modules if m == "zipsr_adamw" or m.startswith("zipsr_adamw.")]
assert len(bare) == 1, bare
for attr in (
    "attach_te_fp8_epilogue",
    "attach_torchao_fp8_epilogue",
    "FP8EpilogueTarget",
    "SUPPORTED_FP8_EPILOGUE_MODES",
    "quantize_mxfp8_ue8m0_dual_ref",
    "quantize_mxfp8_ue8m0_rowwise_ref",
):
    assert attr in zipsr_adamw._COMPAT_EXPORTS
    assert hasattr(zipsr_adamw, attr)
    assert getattr(zipsr_adamw, attr) is not None
blocked_loaded = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
assert blocked_loaded == [], blocked_loaded
print("DEV4_LAZY_OK", len(bare), len(zipsr_adamw.__all__))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert f"DEV4_LAZY_OK 1 {len(zipsr_adamw.__all__)}" in proc.stdout

    m_lin = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    with pytest.raises(ValueError):
        MuonWithZipSRAux(
            m_lin,
            muon_lr=1e-3,
            aux_lr=1e-3,
            muon_momentum_mode="4bit",  # type: ignore[arg-type]
            use_triton=False,
        )
    banned = ("polar" + "_express", "cautious" + "_muon", "muon" + "_4bit")
    hits = [
        f"{p.name}:{tok}"
        for p in SRC_ROOT.rglob("*.py")
        if "__pycache__" not in p.parts
        for tok in banned
        if tok in p.read_text(encoding="utf-8").lower()
    ]
    assert not hits, hits
