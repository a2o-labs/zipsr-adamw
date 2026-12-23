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
"""GPU tests for v0.2.8 capturable multi-tensor fusion and CUDA Graph node reduction."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.kernels.shells import (
    _zipsr_mt_cap_prep_kernel,
    zipsr_multitensor_shell_kernel,
)
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


def _make_params_and_grads(
    shapes: list[tuple[int, ...]],
    device: torch.device,
    seed: int = 123,
) -> tuple[list[nn.Parameter], list[torch.Tensor]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    params = [
        nn.Parameter(torch.randn(s, device=device, dtype=torch.bfloat16, generator=gen))
        for s in shapes
    ]
    grads = [
        torch.randn(s, device=device, dtype=torch.bfloat16, generator=gen) * 0.1 for s in shapes
    ]
    for p, g in zip(params, grads, strict=True):
        p.grad = g
    return params, grads


def _count_capture_kernel_launches(fn) -> tuple[int, int]:
    """Return `(triton_module_launches, total_gpu_launches)` captured inside `fn()`."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
    counts = {e.key: int(e.count) for e in prof.key_averages()}
    mod_launches = counts.get("hipModuleLaunchKernel", 0) + counts.get("cuLaunchKernel", 0)
    # Subtract the 2 Philox RNG FillFunctor setup kernels emitted by torch.cuda.graph().
    runtime_launches = max(0, counts.get("hipLaunchKernel", 0) + counts.get("cudaLaunchKernel", 0))
    return mod_launches, mod_launches + runtime_launches


def _count_graph_kernel_nodes(graph: torch.cuda.CUDAGraph) -> int | None:
    """Return kernel node count from `CUDAGraph.debug_dump` DOT output if supported."""
    if not hasattr(graph, "debug_dump"):
        return None
    graph.enable_debug_mode()
    fd, tmp_path = tempfile.mkstemp(suffix=".dot")
    os.close(fd)
    try:
        graph.debug_dump(tmp_path)
        if not Path(tmp_path).exists():
            return None
        text = Path(tmp_path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    labels = re.findall(r'label="([^"]*)"', text)
    if not labels:
        return None
    kernel_labels = [
        lbl
        for lbl in labels
        if "KERNEL" in lbl.upper()
        or "zipsr" in lbl.lower()
        or "add_" in lbl.lower()
        or "aten::" in lbl.lower()
        or "vectorized_elementwise" in lbl.lower()
        or "elementwise_kernel" in lbl.lower()
    ]
    return len(kernel_labels) if kernel_labels else len(labels)


def _count_replay_gpu_kernels(graph: torch.cuda.CUDAGraph) -> list[str]:
    """Return list of GPU kernel names observed when replaying `graph`."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    names: list[str] = []
    for e in prof.key_averages():
        if e.device_type == torch.autograd.DeviceType.CUDA and getattr(e, "count", 0) > 0:
            names.append(f"{e.count}x {e.key}")
    return names


def _count_stale_g_refs(opt: ZipSRAdamW) -> int:
    stale = 0
    for bucket in opt._mt_cache.values():
        for entry in bucket.get("entries", []):
            if entry.get("g") is not None:
                stale += 1
    return stale


def test_capturable_mt_cudagraph_node_count_parity_and_replay_gpu(
    gpu_device: torch.device, assert_kernel_spills
) -> None:
    shapes = [(1024, 1024)] * 64
    p_mt, g_mt = _make_params_and_grads(shapes, gpu_device, seed=7)
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_mt]
    g_ref = [g.detach().clone() for g in g_mt]
    for p, g in zip(p_ref, g_ref, strict=True):
        p.grad = g

    lr_mt = torch.tensor(1e-3, device=gpu_device, dtype=torch.float32)
    lr_ref = torch.tensor(1e-3, device=gpu_device, dtype=torch.float32)

    # Warm up Triton compilation + cache on a throwaway optimizer with identical topology.
    p_wu, _ = _make_params_and_grads(shapes, gpu_device, seed=99)
    opt_wu = ZipSRAdamW(
        p_wu,
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=-1,
        global_seed=42,
    )
    opt_wu.step()
    opt_wu_ref = ZipSRAdamW(
        [nn.Parameter(p.detach().clone()) for p in p_wu],
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=0,
        global_seed=42,
    )
    for pr, pw in zip(opt_wu_ref.param_groups[0]["params"], p_wu, strict=True):
        pr.grad = pw.grad.detach().clone()
    opt_wu_ref.step()
    torch.cuda.synchronize()
    del opt_wu, opt_wu_ref, p_wu

    opt_mt = ZipSRAdamW(p_mt, lr=lr_mt, capturable=True, mt_max_numel=-1, global_seed=42)
    opt_ref = ZipSRAdamW(p_ref, lr=lr_ref, capturable=True, mt_max_numel=0, global_seed=42)

    # Pre-initialize state and MT bucket outside graph capture while keeping step == 0.
    for p in p_mt:
        st, _ = opt_mt._get_or_init_state(
            p, opt_mt.param_groups[0], use_fp32_state=False, capturable=True
        )
        assert float(st["step"].item()) == 0.0
    for p in p_ref:
        st, _ = opt_ref._get_or_init_state(
            p, opt_ref.param_groups[0], use_fp32_state=False, capturable=True
        )
        assert float(st["step"].item()) == 0.0

    # Pre-populate MT bucket tables before capture using a 0.0-lr? No, use step=-1?
    # Build bucket directly with exact same helper signature before capture.
    from zipsr_adamw._device import is_triton_device
    from zipsr_adamw.core.step_dispatch import enqueue_mt_if_eligible
    from zipsr_adamw.kernels.triton_v3 import validate_triton_kernel_dtypes

    tmp_buckets: dict = {}
    grp = opt_mt.param_groups[0]
    for i, p in enumerate(p_mt):
        ok = enqueue_mt_if_eligible(
            opt_mt,
            tmp_buckets,
            p,
            p,
            p.grad,
            grp,
            opt_mt.state[p],
            i,
            i,
            lr=lr_mt,
            b1=0.9,
            b2=0.999,
            eps=1e-8,
            wd=0.01,
            triton_available=True,
            is_triton_device_fn=is_triton_device,
            validate_dtypes_fn=validate_triton_kernel_dtypes,
            capturable=True,
        )
        assert ok
    assert len(tmp_buckets) == 1
    m_items = next(iter(tmp_buckets.values()))
    assert len(m_items) == 64
    dev = gpu_device
    cur_s = torch.cuda.current_stream(dev)
    s_key = int(getattr(cur_s, "cuda_stream", id(cur_s)))
    from zipsr_adamw.kernels.backend import resolve_backend_profile

    bpp_mt = resolve_backend_profile(dev).blocks_per_program_mt
    topo_key = (
        str(dev),
        s_key,
        bpp_mt,
        True,
        True,
        m_items[0]["eff_mode"],
        m_items[0]["use_cautious"],
        opt_mt.m_codebook,
        True,
        tuple(id(it["p_local"]) for it in m_items),
    )
    bucket = opt_mt._build_or_get_mt_bucket(topo_key, m_items, blocks_per_program=bpp_mt)
    assert bucket["uniform_ctas_per_tensor"] > 0
    for entry in bucket["entries"]:
        entry["g"] = None
    assert _count_stale_g_refs(opt_mt) == 0

    # Verify zero Triton kernel launches beyond 2 (prep + MT) during CUDA Graph capture.
    import zipsr_adamw.kernels.triton_v3 as tv3

    launch_counts = {"prep": 0, "mt": 0, "single": 0}
    orig_prep = tv3._zipsr_mt_cap_prep_kernel
    orig_mt = tv3.zipsr_adamw_4bit_multitensor_v3_kernel
    orig_single = tv3.zipsr_adamw_4bit_single_v3_kernel

    class _CountingKernel:
        def __init__(self, inner, key):
            self._inner = inner
            self._key = key

        def __getitem__(self, grid):
            launch_counts[self._key] += 1
            return self._inner[grid]

        def __getattr__(self, name):
            return getattr(self._inner, name)

    # Note: launch_zipsr_multitensor_step passes kernel_fn to triton_launch_kwargs,
    # so only wrap __getitem__ via monkeypatch on the module reference after warm build.
    orig_mt_launch = tv3.launch_zipsr_multitensor_step
    orig_single_launch = tv3.launch_zipsr_single_step

    def _wrapped_mt(*args, **kwargs):
        launch_counts["mt"] += 1
        return orig_mt_launch(*args, **kwargs)

    def _wrapped_single(*args, **kwargs):
        launch_counts["single"] += 1
        return orig_single_launch(*args, **kwargs)

    # Capture MT graph on step 0 -> 1.
    graph_mt = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    # Patch imported refs in optim / step_dispatch by capturing launch_zipsr_* calls.
    import zipsr_adamw.optim as opt_mod

    orig_opt_mt = opt_mod.launch_zipsr_multitensor_step
    orig_opt_s = opt_mod.launch_zipsr_single_step

    def _capture(g: torch.cuda.CUDAGraph, opt: ZipSRAdamW) -> None:
        g.enable_debug_mode()
        with torch.cuda.graph(g):
            opt.step()

    opt_mod.launch_zipsr_multitensor_step = _wrapped_mt
    opt_mod.launch_zipsr_single_step = _wrapped_single
    try:
        mt_mod_launches, mt_total_launches = _count_capture_kernel_launches(
            lambda: _capture(graph_mt, opt_mt)
        )
    finally:
        opt_mod.launch_zipsr_multitensor_step = orig_opt_mt
        opt_mod.launch_zipsr_single_step = orig_opt_s
        _ = (orig_prep, orig_mt, orig_single)

    assert launch_counts["mt"] == 1, f"Expected 1 MT launch, got {launch_counts}"
    assert launch_counts["single"] == 0, f"Expected 0 single launches, got {launch_counts}"
    assert _count_stale_g_refs(opt_mt) == 0

    graph_ref = torch.cuda.CUDAGraph()
    launch_counts_ref = {"mt": 0, "single": 0}
    opt_mod.launch_zipsr_multitensor_step = lambda *a, **kw: (
        launch_counts_ref.__setitem__("mt", launch_counts_ref["mt"] + 1) or orig_opt_mt(*a, **kw)
    )
    opt_mod.launch_zipsr_single_step = lambda *a, **kw: (
        launch_counts_ref.__setitem__("single", launch_counts_ref["single"] + 1)
        or orig_opt_s(*a, **kw)
    )
    try:
        ref_mod_launches, ref_total_launches = _count_capture_kernel_launches(
            lambda: _capture(graph_ref, opt_ref)
        )
    finally:
        opt_mod.launch_zipsr_multitensor_step = orig_opt_mt
        opt_mod.launch_zipsr_single_step = orig_opt_s

    assert launch_counts_ref["single"] == 64
    assert launch_counts_ref["mt"] == 0

    mt_nodes = _count_graph_kernel_nodes(graph_mt)
    ref_nodes = _count_graph_kernel_nodes(graph_ref)
    print(
        f"CUDAGraph launches: MT=(mod={mt_mod_launches}, tot={mt_total_launches}) "
        f"vs ref=(mod={ref_mod_launches}, tot={ref_total_launches}) "
        f"DOT=(MT={mt_nodes}, ref={ref_nodes})"
    )
    assert mt_mod_launches == 2, (
        f"Expected 2 Triton kernel launches in MT graph, got {mt_mod_launches}"
    )
    assert ref_mod_launches == 64, (
        f"Expected 64 Triton launches in ref graph, got {ref_mod_launches}"
    )
    assert ref_total_launches >= 128
    if mt_nodes is not None and ref_nodes is not None:
        assert mt_nodes == 2
        assert ref_nodes >= 120

    # Replay 3 times (0 -> 1 -> 2 -> 3) with in-place grad mutations between replays.
    for expected_step in (1.0, 2.0, 3.0):
        if expected_step > 1.0:
            gen_r = torch.Generator(device=gpu_device).manual_seed(int(1000 + expected_step))
            for gm, gr in zip(g_mt, g_ref, strict=True):
                new_g = (
                    torch.randn(gm.shape, device=gpu_device, dtype=gm.dtype, generator=gen_r) * 0.2
                )
                gm.copy_(new_g)
                gr.copy_(new_g)
        graph_mt.replay()
        graph_ref.replay()
        torch.cuda.synchronize()

        for idx, (pm, pr) in enumerate(zip(p_mt, p_ref, strict=True)):
            sm = opt_mt.state[pm]
            sr = opt_ref.state[pr]
            assert float(sm["step"].item()) == expected_step, (
                f"param {idx} step={sm['step'].item()} != {expected_step}"
            )
            assert float(sr["step"].item()) == expected_step
            assert torch.equal(pm, pr), (
                f"step {expected_step} param {idx} mismatch: "
                f"max_diff={(pm.float() - pr.float()).abs().max().item()}"
            )
            for k in ("m_q", "m_scale", "v_q", "v_scale"):
                assert torch.equal(sm[k], sr[k]), f"step {expected_step} param {idx} {k} mismatch"

    opt_mt.zero_grad(set_to_none=True)
    assert _count_stale_g_refs(opt_mt) == 0
    assert_kernel_spills(
        (_zipsr_mt_cap_prep_kernel, zipsr_multitensor_shell_kernel),
        "capturable_mt_kernels",
    )


def test_capturable_mt_invalid_lr_guard_gpu(gpu_device: torch.device) -> None:
    shapes = [(256, 256)] * 8
    params, grads = _make_params_and_grads(shapes, gpu_device, seed=19)
    lr_t = torch.tensor(1e-3, device=gpu_device, dtype=torch.float32)
    opt = ZipSRAdamW(params, lr=lr_t, capturable=True, mt_max_numel=-1, global_seed=11)
    # Warm up step 1
    opt.step()
    torch.cuda.synchronize()
    saved_p = [p.detach().clone() for p in params]
    saved_steps = [float(opt.state[p]["step"].item()) for p in params]
    assert all(s == 1.0 for s in saved_steps)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        opt.step()

    for bad_val in (float("nan"), -1.0, float("inf"), float(torch.finfo(torch.float32).max)):
        lr_t.fill_(bad_val)
        graph.replay()
        torch.cuda.synchronize()
        for p, sp in zip(params, saved_p, strict=True):
            assert torch.equal(p, sp), f"bad lr={bad_val} mutated weight!"
            assert float(opt.state[p]["step"].item()) == 1.0, f"bad lr={bad_val} mutated step!"

    # Restore valid lr and confirm recovery advances to step 2.
    lr_t.fill_(1e-3)
    graph.replay()
    torch.cuda.synchronize()
    assert all(float(opt.state[p]["step"].item()) == 2.0 for p in params)
    assert any(not torch.equal(p, sp) for p, sp in zip(params, saved_p, strict=True))
    assert _count_stale_g_refs(opt) == 0
    _ = grads


@pytest.mark.parametrize("m_codebook", ["nf4", "dyn_signed"])
@pytest.mark.parametrize("mode", ["bf16_sr_noeco", "bf16_int8_kahan"])
@pytest.mark.parametrize("use_tensor_lr", [True, False])
def test_capturable_mt_nonuniform_codebook_mode_and_float_lr_gpu(
    gpu_device: torch.device,
    m_codebook: str,
    mode: str,
    use_tensor_lr: bool,
) -> None:
    shapes = [(256, 256), (512, 128), (1024, 128), (256, 512)]
    p_mt, _ = _make_params_and_grads(shapes, gpu_device, seed=31)
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_mt]
    for pm, pr in zip(p_mt, p_ref, strict=True):
        pr.grad = pm.grad.detach().clone()

    lr_mt: float | torch.Tensor = (
        torch.tensor(2e-3, device=gpu_device, dtype=torch.float32) if use_tensor_lr else 2e-3
    )
    lr_ref: float | torch.Tensor = (
        torch.tensor(2e-3, device=gpu_device, dtype=torch.float32) if use_tensor_lr else 2e-3
    )
    opt_mt = ZipSRAdamW(
        p_mt,
        lr=lr_mt,
        capturable=True,
        m_codebook=m_codebook,
        mode=mode,
        mt_max_numel=-1,
        global_seed=5,
    )
    opt_ref = ZipSRAdamW(
        p_ref,
        lr=lr_ref,
        capturable=True,
        m_codebook=m_codebook,
        mode=mode,
        mt_max_numel=0,
        global_seed=5,
    )

    # First eager step initializes and builds non-uniform MT bucket (`uniform_ctas_per_tensor == 0`).
    opt_mt.step()
    opt_ref.step()
    torch.cuda.synchronize()
    assert len(opt_mt._mt_cache) == 1
    bucket = next(iter(opt_mt._mt_cache.values()))
    assert bucket["uniform_ctas_per_tensor"] == 0

    g_mt = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mt):
        opt_mt.step()
    g_ref = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ref):
        opt_ref.step()

    for expected_step in (2.0, 3.0):
        g_mt.replay()
        g_ref.replay()
        torch.cuda.synchronize()
        for pm, pr in zip(p_mt, p_ref, strict=True):
            assert float(opt_mt.state[pm]["step"].item()) == expected_step
            assert torch.equal(pm, pr), (
                f"({m_codebook},{mode},tensor_lr={use_tensor_lr}) "
                f"step {expected_step} max_diff={(pm.float() - pr.float()).abs().max().item()}"
            )
    assert _count_stale_g_refs(opt_mt) == 0


def test_capturable_mt_size1_bucket_fallback_gpu(gpu_device: torch.device) -> None:
    p_mt, _ = _make_params_and_grads([(512, 256)], gpu_device, seed=55)
    p_ref = [nn.Parameter(p_mt[0].detach().clone())]
    p_ref[0].grad = p_mt[0].grad.detach().clone()
    opt_mt = ZipSRAdamW(
        p_mt,
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=-1,
        global_seed=9,
    )
    opt_ref = ZipSRAdamW(
        p_ref,
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=0,
        global_seed=9,
    )
    opt_mt.step()
    opt_ref.step()
    torch.cuda.synchronize()
    assert len(opt_mt._mt_cache) == 0
    assert float(opt_mt.state[p_mt[0]]["step"].item()) == 1.0
    assert torch.equal(p_mt[0], p_ref[0])
