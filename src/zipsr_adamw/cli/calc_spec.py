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
"""Single-source model catalog, crossover tables, hardware tiers, and HTML spec export."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ZIPSR_VERSION = "0.2.8.6"
FORMULA_OVERHEAD_FACTOR = 1.07
FORMULA_CUDA_CTX_GIB = 0.85
COLD_WEIGHT_DEFAULT = "bfloat16"

GPU_TIERS_GIB: tuple[int, ...] = (16, 24, 32, 48, 80, 96)
RAM_TIERS_GB: tuple[int, ...] = (64, 128, 256)
CONFIG_FORMATS: tuple[str, ...] = ("python", "trl", "axolotl", "verl")
ALL_FORMATS: tuple[str, ...] = ("table", "json", "python", "trl", "axolotl", "verl")


@dataclass(frozen=True)
class CrossoverRow:
    arm: str
    grad_ckpt: bool
    bs: int
    seq_len: int
    status: str
    n_params: int | None = None
    weight_bpp: float | None = None
    state_bpp: float | None = None
    persistent_bpp: float | None = None
    weight_gib: float | None = None
    state_gib: float | None = None
    step_ms_median: float | None = None
    opt_ms_median: float | None = None
    tok_per_s: float | None = None
    peak_alloc_gib: float | None = None
    peak_reserved_gib: float | None = None
    fits_24gb: bool | None = None
    fits_80gb: bool | None = None
    fits_96gb: bool | None = None


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    aliases: tuple[str, ...]
    params_b: float
    active_params_b: float
    expert_params_b: float
    is_moe: bool
    num_layers: int
    hidden_size: int
    zipsr_bpp: float
    fp32_adamw_bpp: float
    bnb8_bpp: float
    provenance: str
    source_receipt: str
    hardware_tag: str
    anchor_bs: int
    anchor_seq_len: int
    anchor_grad_ckpt: bool
    anchor_alloc_gib: float
    anchor_reserved_gib: float
    anchor_sib_alloc_gib: float | None
    anchor_sib_reserved_gib: float | None
    anchor_offload_alloc_gib: float | None
    anchor_offload_reserved_gib: float | None
    states_only_host_gb: float
    weights_states_host_gb: float | None
    weights_states_gpu_alloc_gib: float | None
    weights_states_gpu_reserved_gib: float | None
    act_base_ckpt_gib: float
    act_per_bs_ckpt_gib: float
    act_per_bs_nockpt_gib: float
    notes: str
    crossover_rows: tuple[CrossoverRow, ...] = ()


# Exact measured rows from g4_bsz_crossover_3p5b.json
CROSSOVER_3P5B_ROWS: tuple[CrossoverRow, ...] = (
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=False,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=11.233,
        state_gib=22.466,
        step_ms_median=170.16,
        opt_ms_median=57.59,
        tok_per_s=6017.7,
        peak_alloc_gib=45.014,
        peak_reserved_gib=51.1,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=False,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=11.233,
        state_gib=22.466,
        step_ms_median=395.57,
        opt_ms_median=57.56,
        tok_per_s=10354.6,
        peak_alloc_gib=58.298,
        peak_reserved_gib=62.264,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=16, seq_len=1024, status="oom"),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=64, seq_len=1024, status="oom_skipped"),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=11.233,
        state_gib=22.466,
        step_ms_median=200.51,
        opt_ms_median=57.55,
        tok_per_s=5107.0,
        peak_alloc_gib=45.014,
        peak_reserved_gib=46.518,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=11.233,
        state_gib=22.466,
        step_ms_median=478.0,
        opt_ms_median=57.55,
        tok_per_s=8569.0,
        peak_alloc_gib=45.316,
        peak_reserved_gib=47.504,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=16,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=11.233,
        state_gib=22.466,
        step_ms_median=1690.89,
        opt_ms_median=57.53,
        tok_per_s=9689.6,
        peak_alloc_gib=47.778,
        peak_reserved_gib=49.254,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=64,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=11.233,
        state_gib=22.466,
        step_ms_median=6342.88,
        opt_ms_median=57.54,
        tok_per_s=10332.2,
        peak_alloc_gib=67.746,
        peak_reserved_gib=80.938,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=False,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=102.85,
        opt_ms_median=19.2,
        tok_per_s=9956.3,
        peak_alloc_gib=19.938,
        peak_reserved_gib=23.564,
        fits_24gb=True,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=False,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=319.78,
        opt_ms_median=19.22,
        tok_per_s=12808.9,
        peak_alloc_gib=33.013,
        peak_reserved_gib=34.469,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=False,
        bs=16,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=1284.89,
        opt_ms_median=19.24,
        tok_per_s=12751.3,
        peak_alloc_gib=88.083,
        peak_reserved_gib=90.785,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
    CrossoverRow(arm="zipsr_adamw", grad_ckpt=False, bs=64, seq_len=1024, status="oom"),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=122.3,
        opt_ms_median=19.17,
        tok_per_s=8373.0,
        peak_alloc_gib=19.935,
        peak_reserved_gib=20.57,
        fits_24gb=True,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=388.57,
        opt_ms_median=19.2,
        tok_per_s=10541.1,
        peak_alloc_gib=20.239,
        peak_reserved_gib=22.055,
        fits_24gb=True,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=16,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=1585.73,
        opt_ms_median=19.24,
        tok_per_s=10332.2,
        peak_alloc_gib=22.7,
        peak_reserved_gib=29.902,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=64,
        seq_len=1024,
        status="ok",
        n_params=3015355392,
        weight_bpp=2.0653,
        state_bpp=1.0629,
        persistent_bpp=3.1282,
        weight_gib=5.8,
        state_gib=2.985,
        step_ms_median=6142.7,
        opt_ms_median=19.31,
        tok_per_s=10668.9,
        peak_alloc_gib=47.713,
        peak_reserved_gib=58.48,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
)

# Exact measured rows from g4_bsz_crossover_6p7b.json
CROSSOVER_6P7B_ROWS: tuple[CrossoverRow, ...] = (
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=False,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=22.103,
        state_gib=44.205,
        step_ms_median=300.09,
        opt_ms_median=113.25,
        tok_per_s=3412.3,
        peak_alloc_gib=88.492,
        peak_reserved_gib=92.088,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=4, seq_len=1024, status="oom"),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=16, seq_len=1024, status="oom_skipped"),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=64, seq_len=1024, status="oom_skipped"),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=22.103,
        state_gib=44.205,
        step_ms_median=357.92,
        opt_ms_median=113.22,
        tok_per_s=2861.0,
        peak_alloc_gib=88.488,
        peak_reserved_gib=91.697,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=22.103,
        state_gib=44.205,
        step_ms_median=856.74,
        opt_ms_median=113.24,
        tok_per_s=4780.9,
        peak_alloc_gib=88.837,
        peak_reserved_gib=90.637,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused",
        grad_ckpt=True,
        bs=16,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=4.0,
        state_bpp=8.0,
        persistent_bpp=12.0,
        weight_gib=22.103,
        state_gib=44.205,
        step_ms_median=2937.54,
        opt_ms_median=113.23,
        tok_per_s=5577.5,
        peak_alloc_gib=92.131,
        peak_reserved_gib=93.594,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
    CrossoverRow(arm="adamw_fused", grad_ckpt=True, bs=64, seq_len=1024, status="oom"),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=False,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=2.0443,
        state_bpp=1.0628,
        persistent_bpp=3.1071,
        weight_gib=11.296,
        state_gib=5.873,
        step_ms_median=171.89,
        opt_ms_median=37.27,
        tok_per_s=5957.3,
        peak_alloc_gib=39.208,
        peak_reserved_gib=46.527,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=False,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=2.0443,
        state_bpp=1.0628,
        persistent_bpp=3.1071,
        weight_gib=11.296,
        state_gib=5.873,
        step_ms_median=559.87,
        opt_ms_median=37.28,
        tok_per_s=7316.0,
        peak_alloc_gib=56.467,
        peak_reserved_gib=58.236,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(arm="zipsr_adamw", grad_ckpt=False, bs=16, seq_len=1024, status="oom"),
    CrossoverRow(arm="zipsr_adamw", grad_ckpt=False, bs=64, seq_len=1024, status="oom_skipped"),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=1,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=2.0443,
        state_bpp=1.0628,
        persistent_bpp=3.1071,
        weight_gib=11.296,
        state_gib=5.873,
        step_ms_median=205.44,
        opt_ms_median=37.25,
        tok_per_s=4984.4,
        peak_alloc_gib=39.216,
        peak_reserved_gib=40.193,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=4,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=2.0443,
        state_bpp=1.0628,
        persistent_bpp=3.1071,
        weight_gib=11.296,
        state_gib=5.873,
        step_ms_median=683.95,
        opt_ms_median=37.28,
        tok_per_s=5988.7,
        peak_alloc_gib=39.552,
        peak_reserved_gib=40.529,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=16,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=2.0443,
        state_bpp=1.0628,
        persistent_bpp=3.1071,
        weight_gib=11.296,
        state_gib=5.873,
        step_ms_median=2749.82,
        opt_ms_median=37.45,
        tok_per_s=5958.2,
        peak_alloc_gib=42.794,
        peak_reserved_gib=54.232,
        fits_24gb=False,
        fits_80gb=True,
        fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw",
        grad_ckpt=True,
        bs=64,
        seq_len=1024,
        status="ok",
        n_params=5933109248,
        weight_bpp=2.0443,
        state_bpp=1.0628,
        persistent_bpp=3.1071,
        weight_gib=11.296,
        state_gib=5.873,
        step_ms_median=10852.7,
        opt_ms_median=37.42,
        tok_per_s=6038.7,
        peak_alloc_gib=76.699,
        peak_reserved_gib=93.938,
        fits_24gb=False,
        fits_80gb=False,
        fits_96gb=True,
    ),
)


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="gpt2-124m",
        display_name="GPT-2 124M",
        aliases=("gpt2", "124m", "gpt2_124m"),
        params_b=0.1244,
        active_params_b=0.1244,
        expert_params_b=0.0,
        is_moe=False,
        num_layers=12,
        hidden_size=768,
        zipsr_bpp=3.699,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured",
        source_receipt="SM120 Dense Baseline / RX 7800 XT v0.1.3 GA ROCm Gate",
        hardware_tag="SM120 + RX 7800 XT (ROCm 6.4)",
        anchor_bs=8,
        anchor_seq_len=1024,
        anchor_grad_ckpt=False,
        anchor_alloc_gib=8.19,
        anchor_reserved_gib=8.95,
        anchor_sib_alloc_gib=None,
        anchor_sib_reserved_gib=None,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=0.0,
        weights_states_host_gb=None,
        weights_states_gpu_alloc_gib=None,
        weights_states_gpu_reserved_gib=None,
        act_base_ckpt_gib=0.35,
        act_per_bs_ckpt_gib=0.12,
        act_per_bs_nockpt_gib=0.78,
        notes="Measured 8.19 GiB on SM120 (BS=8, ga=4, grad_ckpt=False); RX 7800 XT v0.1.3 GA ROCm gate: 2.17x step speedup (4.37 ms vs 9.49 ms; ModernLlama 125M: 2.05x, 4.71 ms vs 9.65 ms).",
    ),
    ModelSpec(
        model_id="gpt2-774m",
        display_name="GPT-2 774M",
        aliases=("774m", "gpt2-large", "gpt2_774m"),
        params_b=0.7737,
        active_params_b=0.7737,
        expert_params_b=0.0,
        is_moe=False,
        num_layers=36,
        hidden_size=1280,
        zipsr_bpp=3.235,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured",
        source_receipt="SM120 GPT-2 774M Benchmark",
        hardware_tag="NVIDIA Blackwell SM120",
        anchor_bs=8,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=4.51,
        anchor_reserved_gib=6.14,
        anchor_sib_alloc_gib=None,
        anchor_sib_reserved_gib=None,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=0.0,
        weights_states_host_gb=None,
        weights_states_gpu_alloc_gib=None,
        weights_states_gpu_reserved_gib=None,
        act_base_ckpt_gib=0.65,
        act_per_bs_ckpt_gib=0.28,
        act_per_bs_nockpt_gib=2.15,
        notes="Measured 6.14 GiB (mbs=8, ga=4, grad_ckpt=True) and 4.51 GiB compiled.",
    ),
    ModelSpec(
        model_id="modernllama-1.42b",
        display_name="ModernLlama 1.42B",
        aliases=("1.42b", "1.4b", "llama-1.42b"),
        params_b=1.42,
        active_params_b=1.42,
        expert_params_b=0.0,
        is_moe=False,
        num_layers=24,
        hidden_size=2048,
        zipsr_bpp=3.208,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured_bpp_analytical_peak",
        source_receipt="SM120 ModernLlama 1.42B Microbench",
        hardware_tag="NVIDIA Blackwell SM120 (opt 10.62 ms)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=6.5,
        anchor_reserved_gib=7.2,
        anchor_sib_alloc_gib=None,
        anchor_sib_reserved_gib=None,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=0.0,
        weights_states_host_gb=None,
        weights_states_gpu_alloc_gib=None,
        weights_states_gpu_reserved_gib=None,
        act_base_ckpt_gib=1.1,
        act_per_bs_ckpt_gib=0.35,
        act_per_bs_nockpt_gib=2.6,
        notes="Measured 3.208 B/p (4.24 GiB weights+state) and 10.62 ms pure opt step; ~6.5/7.2 GiB total derived with ~2.3 GiB act/grad.",
    ),
    ModelSpec(
        model_id="modernllama-3.48b",
        display_name="ModernLlama 3.48B (3.02B-3.48B Class)",
        aliases=("3.48b", "3.02b", "3.5b", "llama-3.48b", "modernllama-3.02b"),
        params_b=3.48,
        active_params_b=3.48,
        expert_params_b=0.0,
        is_moe=False,
        num_layers=28,
        hidden_size=3072,
        zipsr_bpp=3.152,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured",
        source_receipt="SM120 3.02B Crossover Sweep / 3.48B SIB Anchor",
        hardware_tag="NVIDIA RTX PRO 6000 Blackwell (SM120)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=17.06,
        anchor_reserved_gib=17.80,
        anchor_sib_alloc_gib=13.32,
        anchor_sib_reserved_gib=14.52,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=0.0,
        weights_states_host_gb=None,
        weights_states_gpu_alloc_gib=None,
        weights_states_gpu_reserved_gib=None,
        act_base_ckpt_gib=1.8,
        act_per_bs_ckpt_gib=0.52,
        act_per_bs_nockpt_gib=4.55,
        notes=(
            "Includes full SM120 crossover matrix (n_params=3.02B, 3.1282 B/p, 19.2 ms opt vs 57.5 ms AdamW): "
            "bs=16 grad_ckpt=False reaches 12,751.3 tok/s in 90.785 GiB (+31.6% vs AdamW ckpt 9,689.6 tok/s), "
            "and 3.48B SIB anchor 13.32/14.52 GiB fits 16G."
        ),
        crossover_rows=CROSSOVER_3P5B_ROWS,
    ),
    ModelSpec(
        model_id="modernllama-6.74b",
        display_name="ModernLlama 6.74B (5.93B-6.74B Class)",
        aliases=("6.74b", "5.93b", "6.7b", "7b", "llama-6.74b"),
        params_b=6.74,
        active_params_b=6.74,
        expert_params_b=0.0,
        is_moe=False,
        num_layers=32,
        hidden_size=4096,
        zipsr_bpp=3.101,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured",
        source_receipt="SM120 5.93B Crossover Sweep / 6.74B Offload+SIB Anchor",
        hardware_tag="NVIDIA RTX PRO 6000 Blackwell (SM120)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=32.42,
        anchor_reserved_gib=33.19,
        anchor_sib_alloc_gib=25.41,
        anchor_sib_reserved_gib=26.13,
        anchor_offload_alloc_gib=16.76,
        anchor_offload_reserved_gib=17.79,
        states_only_host_gb=7.5,
        weights_states_host_gb=None,
        weights_states_gpu_alloc_gib=None,
        weights_states_gpu_reserved_gib=None,
        act_base_ckpt_gib=2.6,
        act_per_bs_ckpt_gib=0.70,
        act_per_bs_nockpt_gib=5.75,
        notes=(
            "Includes full SM120 crossover matrix (n_params=5.93B, 3.1071 B/p, 37.3 ms opt vs 113.2 ms AdamW): "
            "bs=4 grad_ckpt=False reaches 7,316.0 tok/s in 58.236 GiB (+53.0% vs AdamW ckpt 4,780.9 tok/s); "
            "6.74B Offload+SIB anchor hits 16.76/17.79 GiB (fits 24G with 7.5 GB host RAM)."
        ),
        crossover_rows=CROSSOVER_6P7B_ROWS,
    ),
    ModelSpec(
        model_id="minicpm5-15b-a2.5b",
        display_name="MiniCPM5-15B-A2.5B (MoE)",
        aliases=("minicpm5", "15b-a2.5b", "minicpm5-15b"),
        params_b=15.00,
        active_params_b=2.50,
        expert_params_b=13.59,
        is_moe=True,
        num_layers=40,
        hidden_size=2560,
        zipsr_bpp=3.09,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured_states_only_analytical_dual",
        source_receipt="SM120 MiniCPM5-15B states_only / analytical weights_and_states",
        hardware_tag="NVIDIA SM120 (states_only measured)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=57.53,
        anchor_reserved_gib=59.12,
        anchor_sib_alloc_gib=44.5,
        anchor_sib_reserved_gib=47.0,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=16.0,
        weights_states_host_gb=44.1,
        weights_states_gpu_alloc_gib=11.8,
        weights_states_gpu_reserved_gib=14.5,
        act_base_ckpt_gib=1.5,
        act_per_bs_ckpt_gib=0.55,
        act_per_bs_nockpt_gib=4.2,
        notes=(
            "states_only measured 57.53/59.12 GiB (16.0 GB host RAM); "
            "weights_and_states analytical BF16 cold-weight default needs 44.1 GB host RAM (27.18 GB BF16 weights + 15.94 GB states + 1.0 GB staging) and ~11.8-14.5 GiB VRAM."
        ),
    ),
    ModelSpec(
        model_id="lfm2.5-24b-a2b",
        display_name="LFM2.5-24B-A2B (MoE)",
        aliases=("lfm2.5", "24b-a2b", "lfm25-24b-a2b"),
        params_b=23.97,
        active_params_b=2.00,
        expert_params_b=22.00,
        is_moe=True,
        num_layers=40,
        hidden_size=2048,
        zipsr_bpp=3.07,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured_states_only_analytical_dual",
        source_receipt="SM120 LFM2.5-24B states_only+sib / analytical weights_and_states",
        hardware_tag="NVIDIA SM120 (states_only+sib measured)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=67.0,
        anchor_reserved_gib=70.5,
        anchor_sib_alloc_gib=48.65,
        anchor_sib_reserved_gib=50.90,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=25.5,
        weights_states_host_gb=72.5,
        weights_states_gpu_alloc_gib=10.5,
        weights_states_gpu_reserved_gib=13.5,
        act_base_ckpt_gib=1.35,
        act_per_bs_ckpt_gib=0.50,
        act_per_bs_nockpt_gib=3.8,
        notes=(
            "states_only + sib measured 48.65/50.90 GiB (25.5 GB host RAM); "
            "weights_and_states analytical BF16 cold-weight default needs 72.5 GB host RAM (requires 128G+ host RAM; exceeds 64G!) and ~10.5-13.5 GiB VRAM."
        ),
    ),
    ModelSpec(
        model_id="qwen3-30b-a3b",
        display_name="Qwen3-30B-A3B (MoE)",
        aliases=("qwen3", "30b-a3b", "qwen3-30b"),
        params_b=30.53,
        active_params_b=3.00,
        expert_params_b=28.99,
        is_moe=True,
        num_layers=48,
        hidden_size=2048,
        zipsr_bpp=3.09,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="analytical",
        source_receipt="Analytical from exact 30.53B architecture (28.99B expert = 94.95%)",
        hardware_tag="Analytical (unmeasured on target MoE hardware)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=82.5,
        anchor_reserved_gib=86.5,
        anchor_sib_alloc_gib=68.0,
        anchor_sib_reserved_gib=71.0,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=32.4,
        weights_states_host_gb=91.9,
        weights_states_gpu_alloc_gib=13.8,
        weights_states_gpu_reserved_gib=17.5,
        act_base_ckpt_gib=1.8,
        act_per_bs_ckpt_gib=0.65,
        act_per_bs_nockpt_gib=5.0,
        notes=(
            "BF16 cold-weight default ONLY (NO FP8 cold-weight default): weights_and_states requires 91.9 GB host RAM "
            "(57.98 GB BF16 cold weights + 32.44 GB 4-bit states + 1.5 GB staging -> fits 128G/256G RAM, exceeds 64G) "
            "and ~13.8-17.5 GiB VRAM (16G is tight*, requiring seq_len <= 512 and chunked_ce=True)."
        ),
    ),
    ModelSpec(
        model_id="qwen3.5-4b",
        display_name="Qwen3.5-4B (3:1 GDN + 248K Vocab)",
        aliases=("qwen35-4b", "4b-gdn"),
        params_b=4.54,
        active_params_b=4.54,
        expert_params_b=0.0,
        is_moe=False,
        num_layers=32,
        hidden_size=2560,
        zipsr_bpp=3.06,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="measured",
        source_receipt="SM120 Qwen3.5-4B 5-Arm Kill-LoRA Benchmark (cuda_sm120_qwen35_4b_h2h.json)",
        hardware_tag="NVIDIA RTX PRO 6000 Blackwell (SM120)",
        anchor_bs=2,
        anchor_seq_len=256,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=34.678,
        anchor_reserved_gib=39.031,
        anchor_sib_alloc_gib=None,
        anchor_sib_reserved_gib=None,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=0.0,
        weights_states_host_gb=None,
        weights_states_gpu_alloc_gib=None,
        weights_states_gpu_reserved_gib=None,
        act_base_ckpt_gib=1.9,
        act_per_bs_ckpt_gib=0.58,
        act_per_bs_nockpt_gib=4.8,
        notes=(
            "Measured on SM120 (bs=2 micro-batch, ga=2, seq_len=256, unchunked FP32 CE, 4.21B trainable / "
            "297 visual tensors frozen): zipsr_full 34.678 GiB alloc / 39.031 GiB resv "
            "(opt 4.150 GiB = 1.06 B/p -> 3.06 B/p, 497.25 ms, fastest of 5 arms) vs FP32 AdamW "
            "73.474 GiB alloc / 76.264 GiB resv (opt 31.335 GiB, 581.09 ms). "
            "In that v0.2.4 receipt embed_tokens landed in the fp32 bucket (is_embedding=false, "
            "emb_state_mode=null, fp32_state=false); use chunked_ce=True when extrapolating 248K vocab to longer seq_len."
        ),
    ),
    ModelSpec(
        model_id="qwen3.6-35b-a3b",
        display_name="Qwen3.6-35B-A3B (MoE, Vals RSI Task 04)",
        aliases=("qwen36-35b-a3b", "35b-a3b", "qwen3.5-35b-a3b"),
        params_b=35.95,
        active_params_b=3.00,
        expert_params_b=32.21,
        is_moe=True,
        num_layers=40,
        hidden_size=2048,
        zipsr_bpp=3.09,
        fp32_adamw_bpp=12.0,
        bnb8_bpp=6.0,
        provenance="analytical",
        source_receipt=(
            "Analytical from saved Qwen/Qwen3.6-35B-A3B HF config "
            "(qwen36_35b_a3b_hf_config_receipt.json; 35.95B total, 32.21B 256-expert routed = 89.6%, 248K untied vocab)"
        ),
        hardware_tag="Analytical (Vals RSI Index Task 04 target: RTX PRO 6000 96GB)",
        anchor_bs=1,
        anchor_seq_len=1024,
        anchor_grad_ckpt=True,
        anchor_alloc_gib=96.5,
        anchor_reserved_gib=101.0,
        anchor_sib_alloc_gib=81.0,
        anchor_sib_reserved_gib=85.0,
        anchor_offload_alloc_gib=None,
        anchor_offload_reserved_gib=None,
        states_only_host_gb=38.2,
        weights_states_host_gb=105.6,
        weights_states_gpu_alloc_gib=15.5,
        weights_states_gpu_reserved_gib=19.2,
        act_base_ckpt_gib=1.9,
        act_per_bs_ckpt_gib=0.70,
        act_per_bs_nockpt_gib=5.4,
        notes=(
            "40 hybrid 3:1 GDN+Attention layers + 1 MTP layer, 256 experts (top-8), 248,320 untied vocab. "
            "FP32 AdamW static=431.4 GB; ZipSR static=111.1 GB (2x RTX PRO 6000 96GB GPU-resident, "
            "1x 96GB via ExpertPaged states_only+SIB ~81.0 GiB alloc / 85.0 GiB resv VRAM + 38.2 GB RAM, "
            "or 1x 24G/32G via weights_and_states ~15.5-19.2 GiB VRAM + 105.6 GB host RAM: "
            "64.42 GB BF16 cold weights + 38.20 GB 4-bit states + 3.0 GB staging buffer)."
        ),
    ),
)

_MODEL_BY_KEY: dict[str, ModelSpec] = {}
for _spec in MODEL_SPECS:
    _MODEL_BY_KEY[_spec.model_id.lower()] = _spec
    for _alias in _spec.aliases:
        _MODEL_BY_KEY[_alias.lower()] = _spec


def resolve_model(name: str) -> ModelSpec:
    key = name.strip().lower()
    if key not in _MODEL_BY_KEY:
        valid = ", ".join(m.model_id for m in MODEL_SPECS)
        raise ValueError(f"Unknown model {name!r}. Valid models: {valid}")
    return _MODEL_BY_KEY[key]


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_template_path() -> Path:
    return _default_repo_root() / "docs" / "calculator" / "template.html"


def default_html_path() -> Path:
    return _default_repo_root() / "docs" / "calculator" / "index.html"


def export_calculator_spec_json(
    table_payload: dict[str, Any] | None = None, *, indent: int | None = 2
) -> str:
    """Serialize canonical calculator data payload to JSON for static HTML embedding."""
    if table_payload is None:
        payload: dict[str, Any] = {
            "schema_version": "zipsr_calc.table.v1",
            "zipsr_version": ZIPSR_VERSION,
            "gpu_tiers_gib": list(GPU_TIERS_GIB),
            "ram_tiers_gb": list(RAM_TIERS_GB),
            "formula": {
                "expression": "1.07 * (w_gpu_gib + state_gpu_gib + grad_gpu_gib + act_gib + slab_gpu_gib) + 0.85",
                "overhead_factor": FORMULA_OVERHEAD_FACTOR,
                "cuda_ctx_gib": FORMULA_CUDA_CTX_GIB,
                "cold_weight_default": COLD_WEIGHT_DEFAULT,
            },
            "models": [asdict(spec) for spec in MODEL_SPECS],
        }
    else:
        payload = table_payload
    return json.dumps(payload, indent=indent, sort_keys=False)


def render_calculator_html(
    table_payload: dict[str, Any],
    *,
    template_path: Path | None = None,
) -> str:
    """Render `docs/calculator/index.html` from `template.html` and canonical JSON payload."""
    tmpl = (default_template_path() if template_path is None else template_path).read_text(
        encoding="utf-8"
    )
    data_json = export_calculator_spec_json(table_payload, indent=2)
    return tmpl.replace("__ZIPSR_CALC_DATA_JSON__", data_json).replace(
        "__ZIPSR_VERSION__", ZIPSR_VERSION
    )


# ---------------------------------------------------------------------------
# RL Fleet & Compute Island Sizer (zero-torch; Baseten Ep #1 & Kimi K3 refs)
# ---------------------------------------------------------------------------

RL_BW_PRESETS_GBPS: tuple[float, ...] = (10.0, 100.0, 400.0, 3200.0)

RL_GPU_SKUS: dict[str, dict[str, float]] = {
    "B200_192GB": {"total_gb": 192.0, "hbm_gb": 180.0, "usable_gb": 136.4},
    "H200_141GB": {"total_gb": 141.0, "hbm_gb": 141.0, "usable_gb": 100.0},
    "H100_80GB": {"total_gb": 80.0, "hbm_gb": 80.0, "usable_gb": 56.8},
    "RTX_PRO_6000_96GB": {"total_gb": 96.0, "hbm_gb": 96.0, "usable_gb": 68.2},
}

RL_OPTIMIZER_BPP: dict[str, float] = {
    "fp32_adamw": 16.0,
    "zipsr_sr": 3.0625,
    "zipsr_kahan": 4.0625,
}

RL_SYNC_BYTES_PER_CHANGED: dict[str, float] = {
    "full_bf16": 2.0,
    "sparse_xor_raw": 6.0,
    "sparse_xor_zstd": 2.0,
    "zdr1_ulp1_expcond": 0.06705 / 8.0,
}

# Fixed full-model wire rate (bits/param) for entropy-coded 1-ULP modes (independent of flip_ratio).
RL_SYNC_BITS_PER_PARAM: dict[str, float] = {
    "zdr1_ulp1_expcond": 0.06705,
}

# Per-framework W_old shadow copy and HBM diff scan accounting (bytes per BF16 parameter).
RL_SYNC_FRAMEWORKS: dict[str, dict[str, Any]] = {
    "zipsr": {
        "display_name": "ZipSR Epilogue (Zero W_old)",
        "role": "trainer_emitter",
        "requires_w_old_shadow": False,
        "w_old_shadow_host_bpp": 0.0,
        "w_old_shadow_hbm_bpp": 0.0,
        "hbm_diff_read_bpp": 0.0,
        "notes": "Single-pass register epilogue emits deltas directly without a W_old copy or HBM diff pass.",
    },
    "verl": {
        "display_name": "verl (delta_sync sparse_gather)",
        "role": "rl_trainer",
        "requires_w_old_shadow": True,
        "w_old_shadow_host_bpp": 2.0,
        "w_old_shadow_hbm_bpp": 0.0,
        "hbm_diff_read_bpp": 2.0,
        "notes": "Maintains 1x pinned CPU W_old shard snapshot and performs full-shard bytewise diff per step.",
    },
    "slime": {
        "display_name": "slime (UpdateWeightFromDiskDelta)",
        "role": "rl_trainer",
        "requires_w_old_shadow": True,
        "w_old_shadow_host_bpp": 2.0,
        "w_old_shadow_hbm_bpp": 0.0,
        "hbm_diff_read_bpp": 2.0,
        "notes": "Maintains 1x CPU W_old snapshot on PP-src and diffs after full HF tensor gather.",
    },
    "prime-rl": {
        "display_name": "prime-rl (sparse delta PR series)",
        "role": "rl_trainer",
        "requires_w_old_shadow": True,
        "w_old_shadow_host_bpp": 2.0,
        "w_old_shadow_hbm_bpp": 0.0,
        "hbm_diff_read_bpp": 4.0,
        "notes": "Requires 1x pinned host W_old snapshot or pre-step chunk capture / dual quantization diff.",
    },
    "vllm": {
        "display_name": "vLLM (SparseNCCLWeightTransferEngine)",
        "role": "rollout_receiver",
        "requires_w_old_shadow": False,
        "w_old_shadow_host_bpp": 0.0,
        "w_old_shadow_hbm_bpp": 0.0,
        "hbm_diff_read_bpp": 0.0,
        "notes": "Pure receiver accepting (indices, values) SparseWeightPatch payloads; stores zero W_old copy.",
    },
    "sglang": {
        "display_name": "SGLang (--custom-weight-loader)",
        "role": "rollout_receiver",
        "requires_w_old_shadow": False,
        "w_old_shadow_host_bpp": 0.0,
        "w_old_shadow_hbm_bpp": 0.0,
        "hbm_diff_read_bpp": 0.0,
        "notes": "Pure receiver applying sparse payloads in-place via custom weight loader; stores zero W_old copy.",
    },
}

RL_PRESETS: dict[str, dict[str, Any]] = {
    "glm53-750b": {
        "display_name": "GLM-5.3 (~750B MoE, Baseten Ep #1)",
        "total_params_b": 750.0,
        "active_params_b": 40.0,
        "is_moe": True,
        "rollout_seq_len": 200_000,
        "rollout_steps_per_ep": 100,
        "rollouts_per_step": 1024,
        "target_step_wall_s": 600.0,
        "prefill_tps_per_gpu": 13_128.25,
        "decode_tps_per_gpu": 853.34,
        "async_overlap_eff": 0.61,
        "source": "Baseten Ep #1 (eAQ5M44b4lw): 750B, 1024x200K tok / 600s, 88 trainer + 26 prefill + 400 decode B200s",
    },
    "kimi-k3-2.8t": {
        "display_name": "Kimi K3 (2.8T / 104.2B active LatentMoE)",
        "total_params_b": 2800.0,
        "active_params_b": 104.2,
        "is_moe": True,
        "rollout_seq_len": 200_000,
        "rollout_steps_per_ep": 100,
        "rollouts_per_step": 1024,
        "target_step_wall_s": 600.0,
        "prefill_tps_per_gpu": 5_040.0,
        "decode_tps_per_gpu": 327.6,
        "async_overlap_eff": 0.61,
        "source": "Kimi K3 arXiv:2607.24653 (2.8T total / 104.2B active; analytical rollout throughput scaled by active params)",
    },
    "qwen3-1.7b": {
        "display_name": "Qwen3-1.7B (1.72B dense RLVR)",
        "total_params_b": 1.72,
        "active_params_b": 1.72,
        "is_moe": False,
        "rollout_seq_len": 4096,
        "rollout_steps_per_ep": 100,
        "rollouts_per_step": 64,
        "target_step_wall_s": 30.0,
        "prefill_tps_per_gpu": 60_000.0,
        "decode_tps_per_gpu": 4_500.0,
        "async_overlap_eff": 0.5,
        "source": "Dense 1.72B RLVR calibration preset (0.06705 b/p -> ~14.4 MB/step)",
    },
    "qwen2.5-7b": {
        "display_name": "Qwen2.5-7B (7.0B dense RLVR)",
        "total_params_b": 7.0,
        "active_params_b": 7.0,
        "is_moe": False,
        "rollout_seq_len": 4096,
        "rollout_steps_per_ep": 100,
        "rollouts_per_step": 64,
        "target_step_wall_s": 45.0,
        "prefill_tps_per_gpu": 28_000.0,
        "decode_tps_per_gpu": 2_200.0,
        "async_overlap_eff": 0.5,
        "source": "Dense 7.0B RLVR analytical preset (0.06705 b/p -> ~58.7 MB/step)",
    },
}


@dataclass(frozen=True)
class RLFleetInput:
    total_params_b: float = 750.0
    active_params_b: float = 40.0
    is_moe: bool = True
    rollout_seq_len: int = 200_000
    rollout_steps_per_ep: int = 100
    rollouts_per_step: int = 1024
    target_step_wall_s: float = 600.0
    inter_island_bw_gbps: float = 100.0
    gpu_sku: str = "B200_192GB"
    optimizer_mode: str = "zipsr_kahan"
    sync_mode: str = "sparse_xor_zstd"
    sync_framework: str = "zipsr"
    flip_ratio: float = 0.02
    async_overlap_eff: float = 0.61
    headroom_factor: float = 1.4
    prefill_tps_per_gpu: float = 13_128.25
    decode_tps_per_gpu: float = 853.34
    preset_id: str | None = None


@dataclass(frozen=True)
class RLFleetOutput:
    total_params_b: float
    active_params_b: float
    optimizer_mode: str
    optimizer_bpp: float
    gpu_sku: str
    sync_mode: str
    flip_ratio: float
    inter_island_bw_gbps: float
    target_step_wall_s: float
    target_tok_per_s: float
    trainer_mem_tb: float
    trainer_mem_gib: float
    trainer_gpus_mem_floor: int
    trainer_gpus_with_headroom: int
    prefill_gpus: int
    decode_gpus: int
    total_gpus: int
    total_gpus_async: int
    full_sync_gb: float
    delta_sync_gb: float
    full_sync_s: float
    delta_sync_s: float
    full_sync_pct_of_step: float
    sync_pct_of_step: float
    baseline_mirror_host_gb: float
    headroom_factor: float
    provenance: str
    notes: str
    delta_sync_mb: float = 0.0
    sync_framework: str = "zipsr"
    framework_w_old_host_gb: float = 0.0
    framework_w_old_hbm_gb: float = 0.0
    framework_hbm_diff_scan_gb: float = 0.0
    saved_w_old_host_gb_vs_verl: float = 0.0
    framework_comparison: dict[str, dict[str, float | bool]] = None  # type: ignore[assignment]


def rl_fleet_input_from_preset(preset_id: str, **overrides: Any) -> RLFleetInput:
    key = preset_id.strip().lower()
    if key not in RL_PRESETS:
        valid = ", ".join(RL_PRESETS.keys())
        raise ValueError(f"Unknown RL fleet preset {preset_id!r}. Valid presets: {valid}")
    p = RL_PRESETS[key]
    kwargs: dict[str, Any] = {
        "total_params_b": float(p["total_params_b"]),
        "active_params_b": float(p["active_params_b"]),
        "is_moe": bool(p["is_moe"]),
        "rollout_seq_len": int(p["rollout_seq_len"]),
        "rollout_steps_per_ep": int(p["rollout_steps_per_ep"]),
        "rollouts_per_step": int(p["rollouts_per_step"]),
        "target_step_wall_s": float(p["target_step_wall_s"]),
        "prefill_tps_per_gpu": float(p["prefill_tps_per_gpu"]),
        "decode_tps_per_gpu": float(p["decode_tps_per_gpu"]),
        "async_overlap_eff": float(p["async_overlap_eff"]),
        "preset_id": key,
    }
    for ok, ov in overrides.items():
        if ov is not None:
            kwargs[ok] = ov
    return RLFleetInput(**kwargs)


def size_rl_fleet(inp: RLFleetInput) -> RLFleetOutput:
    """Analytical PD-disaggregated async-RL trainer/rollout fleet & WAN delta-sync sizer."""
    if inp.total_params_b <= 0.0:
        raise ValueError(f"total_params_b must be > 0, got {inp.total_params_b}")
    if inp.active_params_b <= 0.0 or inp.active_params_b > inp.total_params_b:
        raise ValueError(
            f"active_params_b must be in (0, total_params_b], got {inp.active_params_b}"
        )
    if inp.target_step_wall_s <= 0.0:
        raise ValueError(f"target_step_wall_s must be > 0, got {inp.target_step_wall_s}")
    if inp.inter_island_bw_gbps <= 0.0:
        raise ValueError(f"inter_island_bw_gbps must be > 0, got {inp.inter_island_bw_gbps}")
    if not (0.0 <= inp.flip_ratio <= 1.0):
        raise ValueError(f"flip_ratio must be in [0, 1], got {inp.flip_ratio}")
    if not (0.0 <= inp.async_overlap_eff < 1.0):
        raise ValueError(f"async_overlap_eff must be in [0, 1), got {inp.async_overlap_eff}")
    if inp.headroom_factor < 1.0:
        raise ValueError(f"headroom_factor must be >= 1.0, got {inp.headroom_factor}")
    if inp.gpu_sku not in RL_GPU_SKUS:
        raise ValueError(f"Unknown gpu_sku {inp.gpu_sku!r}; choose from {tuple(RL_GPU_SKUS)}")
    if inp.optimizer_mode not in RL_OPTIMIZER_BPP:
        raise ValueError(
            f"Unknown optimizer_mode {inp.optimizer_mode!r}; choose from {tuple(RL_OPTIMIZER_BPP)}"
        )
    if inp.sync_mode not in RL_SYNC_BYTES_PER_CHANGED:
        raise ValueError(
            f"Unknown sync_mode {inp.sync_mode!r}; choose from {tuple(RL_SYNC_BYTES_PER_CHANGED)}"
        )
    fw_key = inp.sync_framework.strip().lower()
    if fw_key not in RL_SYNC_FRAMEWORKS:
        raise ValueError(
            f"Unknown sync_framework {inp.sync_framework!r}; choose from {tuple(RL_SYNC_FRAMEWORKS)}"
        )

    sku = RL_GPU_SKUS[inp.gpu_sku]
    usable_gb = sku["usable_gb"]
    bpp = RL_OPTIMIZER_BPP[inp.optimizer_mode]
    trainer_mem_gb = inp.total_params_b * bpp
    trainer_mem_tb = trainer_mem_gb / 1000.0
    trainer_mem_gib = (inp.total_params_b * 1e9 * bpp) / float(1024**3)
    trainer_gpus_floor = math.ceil(trainer_mem_gb / usable_gb)
    eff_headroom = 1.0 if inp.optimizer_mode == "fp32_adamw" else inp.headroom_factor
    trainer_gpus_headroom = math.ceil((trainer_mem_gb * eff_headroom) / usable_gb)

    target_tok_per_s = (inp.rollouts_per_step * inp.rollout_seq_len) / inp.target_step_wall_s
    prefill_gpus = math.ceil(target_tok_per_s / max(1e-6, inp.prefill_tps_per_gpu))
    decode_gpus = math.ceil(target_tok_per_s / max(1e-6, inp.decode_tps_per_gpu))
    total_gpus = trainer_gpus_headroom + prefill_gpus + decode_gpus
    total_gpus_async = math.ceil(total_gpus * (1.0 - inp.async_overlap_eff))

    full_sync_gb = inp.total_params_b * 2.0
    if inp.sync_mode == "full_bf16":
        delta_sync_gb = full_sync_gb
    elif inp.sync_mode in RL_SYNC_BITS_PER_PARAM:
        delta_sync_gb = inp.total_params_b * (RL_SYNC_BITS_PER_PARAM[inp.sync_mode] / 8.0)
    else:
        delta_sync_gb = (
            inp.total_params_b * inp.flip_ratio * RL_SYNC_BYTES_PER_CHANGED[inp.sync_mode]
        )
    delta_sync_mb = delta_sync_gb * 1000.0
    full_sync_s = (full_sync_gb * 8.0) / inp.inter_island_bw_gbps
    delta_sync_s = (delta_sync_gb * 8.0) / inp.inter_island_bw_gbps
    full_sync_pct = 100.0 * full_sync_s / inp.target_step_wall_s
    sync_pct = 100.0 * delta_sync_s / inp.target_step_wall_s
    baseline_mirror_host_gb = full_sync_gb if inp.optimizer_mode == "fp32_adamw" else 0.0

    fw_spec = RL_SYNC_FRAMEWORKS[fw_key]
    fw_w_old_host_gb = inp.total_params_b * float(fw_spec["w_old_shadow_host_bpp"])
    fw_w_old_hbm_gb = inp.total_params_b * float(fw_spec["w_old_shadow_hbm_bpp"])
    fw_hbm_diff_gb = inp.total_params_b * float(fw_spec["hbm_diff_read_bpp"])
    verl_host_gb = inp.total_params_b * float(RL_SYNC_FRAMEWORKS["verl"]["w_old_shadow_host_bpp"])
    saved_vs_verl_gb = verl_host_gb - fw_w_old_host_gb
    fw_comp: dict[str, dict[str, float | bool]] = {}
    for fk, fv in RL_SYNC_FRAMEWORKS.items():
        fw_comp[fk] = {
            "requires_w_old_shadow": bool(fv["requires_w_old_shadow"]),
            "w_old_host_gb": round(inp.total_params_b * float(fv["w_old_shadow_host_bpp"]), 3),
            "w_old_hbm_gb": round(inp.total_params_b * float(fv["w_old_shadow_hbm_bpp"]), 3),
            "hbm_diff_scan_gb": round(inp.total_params_b * float(fv["hbm_diff_read_bpp"]), 3),
        }

    src_note = (
        RL_PRESETS[inp.preset_id]["source"]
        if inp.preset_id in RL_PRESETS
        else "Custom analytical RL fleet projection"
    )
    notes = (
        f"{src_note}; usable_gb={usable_gb:.1f} GB/{inp.gpu_sku} "
        f"(headroom={eff_headroom:.2f}x; Baseten 88x B200 already folds activation/EP headroom into 136.4 GB/GPU)."
    )
    return RLFleetOutput(
        total_params_b=round(inp.total_params_b, 3),
        active_params_b=round(inp.active_params_b, 3),
        optimizer_mode=inp.optimizer_mode,
        optimizer_bpp=bpp,
        gpu_sku=inp.gpu_sku,
        sync_mode=inp.sync_mode,
        flip_ratio=inp.flip_ratio,
        inter_island_bw_gbps=inp.inter_island_bw_gbps,
        target_step_wall_s=inp.target_step_wall_s,
        target_tok_per_s=round(target_tok_per_s, 1),
        trainer_mem_tb=round(trainer_mem_tb, 4),
        trainer_mem_gib=round(trainer_mem_gib, 1),
        trainer_gpus_mem_floor=trainer_gpus_floor,
        trainer_gpus_with_headroom=trainer_gpus_headroom,
        prefill_gpus=prefill_gpus,
        decode_gpus=decode_gpus,
        total_gpus=total_gpus,
        total_gpus_async=total_gpus_async,
        full_sync_gb=round(full_sync_gb, 3),
        delta_sync_gb=round(delta_sync_gb, 6),
        full_sync_s=round(full_sync_s, 3),
        delta_sync_s=round(delta_sync_s, 3),
        full_sync_pct_of_step=round(full_sync_pct, 3),
        sync_pct_of_step=round(sync_pct, 3),
        baseline_mirror_host_gb=round(baseline_mirror_host_gb, 3),
        headroom_factor=eff_headroom,
        provenance="analytical",
        notes=notes,
        delta_sync_mb=round(delta_sync_mb, 2),
        sync_framework=fw_key,
        framework_w_old_host_gb=round(fw_w_old_host_gb, 3),
        framework_w_old_hbm_gb=round(fw_w_old_hbm_gb, 3),
        framework_hbm_diff_scan_gb=round(fw_hbm_diff_gb, 3),
        saved_w_old_host_gb_vs_verl=round(saved_vs_verl_gb, 3),
        framework_comparison=fw_comp,
    )


def export_rl_fleet_spec() -> dict[str, Any]:
    return {
        "schema_version": "zipsr_calc.rl_fleet.v2",
        "presets": RL_PRESETS,
        "gpu_skus": RL_GPU_SKUS,
        "bw_presets_gbps": list(RL_BW_PRESETS_GBPS),
        "optimizer_bpp": RL_OPTIMIZER_BPP,
        "sync_bytes_per_changed": RL_SYNC_BYTES_PER_CHANGED,
        "sync_bits_per_param": RL_SYNC_BITS_PER_PARAM,
        "sync_frameworks": RL_SYNC_FRAMEWORKS,
        "default_flip_ratio": 0.02,
        "default_headroom_factor": 1.4,
    }
