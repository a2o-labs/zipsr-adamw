"""Zero-dependency VRAM, host-RAM, and config calculator for ZipSR-AdamW (M2.4).

Calibrated strictly against measured NVIDIA Blackwell SM120 and AMD ROCm RX 7800 XT
benchmarks alongside explicitly labeled analytical MoE projections (v0.1.3 GA / v0.2.0).
Uses 100% Python stdlib so users can size runs on CPU-only machines without torch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from typing import Any

ZIPSR_VERSION = "0.2.0"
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
        arm="adamw_fused", grad_ckpt=False, bs=1, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=11.233, state_gib=22.466, step_ms_median=170.16, opt_ms_median=57.59,
        tok_per_s=6017.7, peak_alloc_gib=45.014, peak_reserved_gib=51.1,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=False, bs=4, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=11.233, state_gib=22.466, step_ms_median=395.57, opt_ms_median=57.56,
        tok_per_s=10354.6, peak_alloc_gib=58.298, peak_reserved_gib=62.264,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=16, seq_len=1024, status="oom"),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=64, seq_len=1024, status="oom_skipped"),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=1, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=11.233, state_gib=22.466, step_ms_median=200.51, opt_ms_median=57.55,
        tok_per_s=5107.0, peak_alloc_gib=45.014, peak_reserved_gib=46.518,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=4, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=11.233, state_gib=22.466, step_ms_median=478.0, opt_ms_median=57.55,
        tok_per_s=8569.0, peak_alloc_gib=45.316, peak_reserved_gib=47.504,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=16, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=11.233, state_gib=22.466, step_ms_median=1690.89, opt_ms_median=57.53,
        tok_per_s=9689.6, peak_alloc_gib=47.778, peak_reserved_gib=49.254,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=64, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=11.233, state_gib=22.466, step_ms_median=6342.88, opt_ms_median=57.54,
        tok_per_s=10332.2, peak_alloc_gib=67.746, peak_reserved_gib=80.938,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=False, bs=1, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=102.85, opt_ms_median=19.2,
        tok_per_s=9956.3, peak_alloc_gib=19.938, peak_reserved_gib=23.564,
        fits_24gb=True, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=False, bs=4, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=319.78, opt_ms_median=19.22,
        tok_per_s=12808.9, peak_alloc_gib=33.013, peak_reserved_gib=34.469,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=False, bs=16, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=1284.89, opt_ms_median=19.24,
        tok_per_s=12751.3, peak_alloc_gib=88.083, peak_reserved_gib=90.785,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
    ),
    CrossoverRow(arm="zipsr_adamw", grad_ckpt=False, bs=64, seq_len=1024, status="oom"),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=1, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=122.3, opt_ms_median=19.17,
        tok_per_s=8373.0, peak_alloc_gib=19.935, peak_reserved_gib=20.57,
        fits_24gb=True, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=4, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=388.57, opt_ms_median=19.2,
        tok_per_s=10541.1, peak_alloc_gib=20.239, peak_reserved_gib=22.055,
        fits_24gb=True, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=16, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=1585.73, opt_ms_median=19.24,
        tok_per_s=10332.2, peak_alloc_gib=22.7, peak_reserved_gib=29.902,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=64, seq_len=1024, status="ok",
        n_params=3015355392, weight_bpp=2.0653, state_bpp=1.0629, persistent_bpp=3.1282,
        weight_gib=5.8, state_gib=2.985, step_ms_median=6142.7, opt_ms_median=19.31,
        tok_per_s=10668.9, peak_alloc_gib=47.713, peak_reserved_gib=58.48,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
)

# Exact measured rows from g4_bsz_crossover_6p7b.json
CROSSOVER_6P7B_ROWS: tuple[CrossoverRow, ...] = (
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=False, bs=1, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=22.103, state_gib=44.205, step_ms_median=300.09, opt_ms_median=113.25,
        tok_per_s=3412.3, peak_alloc_gib=88.492, peak_reserved_gib=92.088,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
    ),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=4, seq_len=1024, status="oom"),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=16, seq_len=1024, status="oom_skipped"),
    CrossoverRow(arm="adamw_fused", grad_ckpt=False, bs=64, seq_len=1024, status="oom_skipped"),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=1, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=22.103, state_gib=44.205, step_ms_median=357.92, opt_ms_median=113.22,
        tok_per_s=2861.0, peak_alloc_gib=88.488, peak_reserved_gib=91.697,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=4, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=22.103, state_gib=44.205, step_ms_median=856.74, opt_ms_median=113.24,
        tok_per_s=4780.9, peak_alloc_gib=88.837, peak_reserved_gib=90.637,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
    ),
    CrossoverRow(
        arm="adamw_fused", grad_ckpt=True, bs=16, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=4.0, state_bpp=8.0, persistent_bpp=12.0,
        weight_gib=22.103, state_gib=44.205, step_ms_median=2937.54, opt_ms_median=113.23,
        tok_per_s=5577.5, peak_alloc_gib=92.131, peak_reserved_gib=93.594,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
    ),
    CrossoverRow(arm="adamw_fused", grad_ckpt=True, bs=64, seq_len=1024, status="oom"),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=False, bs=1, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=2.0443, state_bpp=1.0628, persistent_bpp=3.1071,
        weight_gib=11.296, state_gib=5.873, step_ms_median=171.89, opt_ms_median=37.27,
        tok_per_s=5957.3, peak_alloc_gib=39.208, peak_reserved_gib=46.527,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=False, bs=4, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=2.0443, state_bpp=1.0628, persistent_bpp=3.1071,
        weight_gib=11.296, state_gib=5.873, step_ms_median=559.87, opt_ms_median=37.28,
        tok_per_s=7316.0, peak_alloc_gib=56.467, peak_reserved_gib=58.236,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(arm="zipsr_adamw", grad_ckpt=False, bs=16, seq_len=1024, status="oom"),
    CrossoverRow(arm="zipsr_adamw", grad_ckpt=False, bs=64, seq_len=1024, status="oom_skipped"),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=1, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=2.0443, state_bpp=1.0628, persistent_bpp=3.1071,
        weight_gib=11.296, state_gib=5.873, step_ms_median=205.44, opt_ms_median=37.25,
        tok_per_s=4984.4, peak_alloc_gib=39.216, peak_reserved_gib=40.193,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=4, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=2.0443, state_bpp=1.0628, persistent_bpp=3.1071,
        weight_gib=11.296, state_gib=5.873, step_ms_median=683.95, opt_ms_median=37.28,
        tok_per_s=5988.7, peak_alloc_gib=39.552, peak_reserved_gib=40.529,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=16, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=2.0443, state_bpp=1.0628, persistent_bpp=3.1071,
        weight_gib=11.296, state_gib=5.873, step_ms_median=2749.82, opt_ms_median=37.45,
        tok_per_s=5958.2, peak_alloc_gib=42.794, peak_reserved_gib=54.232,
        fits_24gb=False, fits_80gb=True, fits_96gb=True,
    ),
    CrossoverRow(
        arm="zipsr_adamw", grad_ckpt=True, bs=64, seq_len=1024, status="ok",
        n_params=5933109248, weight_bpp=2.0443, state_bpp=1.0628, persistent_bpp=3.1071,
        weight_gib=11.296, state_gib=5.873, step_ms_median=10852.7, opt_ms_median=37.42,
        tok_per_s=6038.7, peak_alloc_gib=76.699, peak_reserved_gib=93.938,
        fits_24gb=False, fits_80gb=False, fits_96gb=True,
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


def parse_capacity_gb(raw: str, allowed: tuple[int, ...], kind: str) -> int:
    text = raw.strip().lower().removesuffix("gib").removesuffix("gb").removesuffix("g")
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {kind} size {raw!r}; expected one of {allowed}") from exc
    if val not in allowed:
        raise ValueError(f"Unsupported {kind} tier {val}G; choose from {allowed}")
    return val


def parse_grad_ckpt(raw: str) -> bool | None:
    key = raw.strip().lower()
    if key == "auto":
        return None
    if key in ("true", "1", "yes", "on"):
        return True
    if key in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"Invalid --grad-ckpt value {raw!r}; expected auto|true|false")


def _gib_from_params(params_b: float, bpp: float) -> float:
    return (params_b * 1e9 * bpp) / float(1024**3)


def _lookup_crossover(spec: ModelSpec, arm: str, grad_ckpt: bool, bs: int, seq_len: int) -> CrossoverRow | None:
    for row in spec.crossover_rows:
        if row.arm == arm and row.grad_ckpt == grad_ckpt and row.bs == bs and row.seq_len == seq_len:
            return row
    return None


def _act_gib(spec: ModelSpec, bs: int, seq_len: int, grad_ckpt: bool) -> float:
    scale = (bs * seq_len) / 1024.0
    if grad_ckpt:
        return spec.act_base_ckpt_gib * math.sqrt(seq_len / 1024.0) + spec.act_per_bs_ckpt_gib * scale
    return spec.act_base_ckpt_gib * 1.15 * math.sqrt(seq_len / 1024.0) + spec.act_per_bs_nockpt_gib * scale


def _analytical_vram_reserved(
    w_gpu_gib: float,
    state_gpu_gib: float,
    grad_gpu_gib: float,
    act_gib: float,
    slab_gpu_gib: float,
) -> float:
    raw = w_gpu_gib + state_gpu_gib + grad_gpu_gib + act_gib + slab_gpu_gib
    return round(FORMULA_OVERHEAD_FACTOR * raw + FORMULA_CUDA_CTX_GIB, 2)


def _estimate_baseline_vram(
    spec: ModelSpec,
    bpp: float,
    bs: int,
    seq_len: int,
    grad_ckpt: bool,
    arm: str | None = None,
) -> tuple[float, str, bool]:
    if arm is not None:
        row = _lookup_crossover(spec, arm, grad_ckpt, bs, seq_len)
        if row is not None:
            if row.status in ("oom", "oom_skipped"):
                # Report analytical estimate + OOM marker matching Blackwell SM120 94.97 GiB limit
                est = _analytical_vram_reserved(
                    _gib_from_params(spec.params_b, 4.0),
                    _gib_from_params(spec.params_b, 8.0),
                    _gib_from_params(spec.active_params_b, 2.0),
                    _act_gib(spec, bs, seq_len, grad_ckpt),
                    0.5,
                )
                return max(95.0, est), "measured_oom", True
            if row.peak_reserved_gib is not None:
                return round(row.peak_reserved_gib, 3), "measured", False

    w_gib = _gib_from_params(spec.params_b, min(4.0, bpp))
    state_gib = _gib_from_params(spec.params_b, max(0.0, bpp - min(4.0, bpp)))
    grad_gib = _gib_from_params(spec.active_params_b, 2.0)
    act_gib = _act_gib(spec, bs, seq_len, grad_ckpt)
    res = _analytical_vram_reserved(w_gib, state_gib, grad_gib, act_gib, 0.4)
    return res, "analytical", False


def _estimate_zipsr_mode_vram(
    spec: ModelSpec,
    mode: str,
    bs: int,
    seq_len: int,
    grad_ckpt: bool,
) -> tuple[float, float, float, str, str]:
    """Return (alloc_gib, reserved_gib, host_ram_gb, provenance, source_note)."""
    act_extra = _act_gib(spec, bs, seq_len, grad_ckpt) - _act_gib(spec, 1, 1024, True)

    if mode == "GPU-Resident":
        row = _lookup_crossover(spec, "zipsr_adamw", grad_ckpt, bs, seq_len)
        if row is not None:
            if row.status in ("oom", "oom_skipped"):
                raw_est = _analytical_vram_reserved(
                    _gib_from_params(spec.params_b, 2.05),
                    _gib_from_params(spec.params_b, 1.063),
                    _gib_from_params(spec.params_b, 2.0),
                    _act_gib(spec, bs, seq_len, grad_ckpt),
                    0.4,
                )
                est = max(95.0, raw_est)
                return est, est, 0.0, "measured_oom", f"Blackwell SM120 crossover OOM at bs={bs}, grad_ckpt={grad_ckpt}"
            assert row.peak_alloc_gib is not None and row.peak_reserved_gib is not None
            return (
                row.peak_alloc_gib,
                row.peak_reserved_gib,
                0.0,
                "measured",
                f"Exact Blackwell SM120 crossover row ({spec.source_receipt})",
            )

        if (
            spec.provenance == "measured"
            and bs == spec.anchor_bs
            and seq_len == spec.anchor_seq_len
            and grad_ckpt == spec.anchor_grad_ckpt
        ):
            return (
                spec.anchor_alloc_gib,
                spec.anchor_reserved_gib,
                0.0,
                "measured",
                f"Measured hardware anchor ({spec.source_receipt})",
            )

        if (
            not spec.is_moe
            and bs == 1
            and seq_len == 1024
            and grad_ckpt
            and spec.provenance == "measured"
            and spec.model_id in ("modernllama-3.48b", "modernllama-6.74b")
        ):
            return (
                spec.anchor_alloc_gib,
                spec.anchor_reserved_gib,
                0.0,
                "measured",
                f"Measured dense anchor ({spec.source_receipt})",
            )

        w_gib = _gib_from_params(spec.params_b, 2.06)
        s_gib = _gib_from_params(spec.params_b, max(0.9, spec.zipsr_bpp - 2.06))
        g_gib = _gib_from_params(spec.params_b, 2.0)
        act_gib = _act_gib(spec, bs, seq_len, grad_ckpt)
        res = _analytical_vram_reserved(w_gib, s_gib, g_gib, act_gib, 0.3)
        alloc = round(max(0.5, (res - FORMULA_CUDA_CTX_GIB) / FORMULA_OVERHEAD_FACTOR), 2)
        return alloc, res, 0.0, "analytical", "Calibrated formula 1.07*(w+s+g+act+slab)+0.85"

    if mode == "Step-in-Backward":
        if (
            spec.anchor_sib_reserved_gib is not None
            and spec.anchor_sib_alloc_gib is not None
            and bs == 1
            and seq_len == 1024
            and grad_ckpt
        ):
            prov = "measured" if spec.model_id in ("modernllama-3.48b", "modernllama-6.74b") else "analytical"
            return (
                spec.anchor_sib_alloc_gib,
                spec.anchor_sib_reserved_gib,
                0.0,
                prov,
                f"SIB anchor ({spec.source_receipt})",
            )
        w_gib = _gib_from_params(spec.params_b, 2.06)
        s_gib = _gib_from_params(spec.params_b, max(0.9, spec.zipsr_bpp - 2.06))
        g_gib = _gib_from_params(spec.params_b, 0.25)  # layer-by-layer freed immediately
        act_gib = _act_gib(spec, bs, seq_len, grad_ckpt)
        res = _analytical_vram_reserved(w_gib, s_gib, g_gib, act_gib, 0.3)
        alloc = round(max(0.5, (res - FORMULA_CUDA_CTX_GIB) / FORMULA_OVERHEAD_FACTOR), 2)
        return alloc, res, 0.0, "analytical", "Calibrated SIB projection (immediate grad release)"

    if mode == "CPUOffload+SIB":
        if (
            spec.anchor_offload_reserved_gib is not None
            and spec.anchor_offload_alloc_gib is not None
            and bs == 1
            and seq_len == 1024
            and grad_ckpt
        ):
            return (
                spec.anchor_offload_alloc_gib,
                spec.anchor_offload_reserved_gib,
                spec.states_only_host_gb,
                "measured",
                f"CPUOffload+SIB measured anchor ({spec.source_receipt})",
            )
        w_gib = _gib_from_params(spec.params_b, 2.06)
        s_gib = 0.0  # paged to aligned host pinned pool
        g_gib = _gib_from_params(spec.params_b, 0.25)
        act_gib = _act_gib(spec, bs, seq_len, grad_ckpt)
        slab_gib = 0.6
        res = _analytical_vram_reserved(w_gib, s_gib, g_gib, act_gib, slab_gib)
        alloc = round(max(0.5, (res - FORMULA_CUDA_CTX_GIB) / FORMULA_OVERHEAD_FACTOR), 2)
        host_gb = round(max(spec.states_only_host_gb, (spec.params_b * 1.1) + 0.5), 1)
        return alloc, res, host_gb, "analytical", "Calibrated CPUOffload+SIB projection"

    if mode == 'ExpertPaged("states_only")':
        if spec.model_id == "minicpm5-15b-a2.5b" and bs == 1 and seq_len == 1024 and grad_ckpt:
            return (
                spec.anchor_alloc_gib,
                spec.anchor_reserved_gib,
                spec.states_only_host_gb,
                "measured",
                f"Measured states_only MoE run ({spec.source_receipt})",
            )
        if spec.model_id == "lfm2.5-24b-a2b" and bs == 1 and seq_len == 1024 and grad_ckpt:
            assert spec.anchor_sib_alloc_gib is not None and spec.anchor_sib_reserved_gib is not None
            return (
                spec.anchor_sib_alloc_gib,
                spec.anchor_sib_reserved_gib,
                spec.states_only_host_gb,
                "measured",
                f"Measured states_only+SIB MoE run ({spec.source_receipt})",
            )
        base_alloc = spec.anchor_sib_alloc_gib or spec.anchor_alloc_gib
        base_res = spec.anchor_sib_reserved_gib or spec.anchor_reserved_gib
        alloc = round(base_alloc + max(0.0, act_extra), 2)
        res = round(base_res + max(0.0, FORMULA_OVERHEAD_FACTOR * act_extra), 2)
        return alloc, res, spec.states_only_host_gb, "analytical", "Analytical ExpertPaged states_only+SIB"

    if mode == 'ExpertPaged("weights_and_states")':
        assert spec.weights_states_gpu_alloc_gib is not None
        assert spec.weights_states_gpu_reserved_gib is not None
        assert spec.weights_states_host_gb is not None
        if bs == 1 and seq_len == 512 and grad_ckpt and spec.model_id == "qwen3-30b-a3b":
            # Tight* 16G edge profile with seq_len<=512 + chunked_ce
            return (
                12.4,
                14.9,
                spec.weights_states_host_gb,
                "analytical",
                "Analytical BF16 cold weights (tight seq_len<=512 + chunked_ce=True profile)",
            )
        alloc = round(spec.weights_states_gpu_alloc_gib + act_extra, 2)
        res = round(spec.weights_states_gpu_reserved_gib + FORMULA_OVERHEAD_FACTOR * act_extra, 2)
        return (
            alloc,
            res,
            spec.weights_states_host_gb,
            "analytical",
            "Analytical BF16 cold-weight ExpertPaged('weights_and_states') (NO FP8 default)",
        )

    raise ValueError(f"Unsupported mode {mode!r}")


def _crossover_hint(spec: ModelSpec, gpu_gib: int, bs: int, effective_grad_ckpt: bool) -> str:
    if spec.model_id == "modernllama-3.48b":
        return (
            "SM120 3.02B crossover: grad_ckpt=False at bs=16 hits 12,751.3 tok/s (90.79 GiB, +31.6% vs "
            "adamw_fused ckpt 9,689.6 tok/s where no-ckpt OOMs); opt step 19.2 ms vs 57.5 ms (3.0x). "
            + ("On <=24G GPUs keep grad_ckpt=True (bs=1 fits 20.57 GiB; 16G requires SIB 14.52 GiB)." if gpu_gib <= 24 else f"On {gpu_gib}G GPU at bs={bs}, grad_ckpt={effective_grad_ckpt} balances throughput vs headroom.")
        )
    if spec.model_id == "modernllama-6.74b":
        return (
            "SM120 5.93B crossover: grad_ckpt=False at bs=4 reaches 7,316.0 tok/s in 58.24 GiB "
            "(+53.0% vs adamw_fused ckpt 4,780.9 tok/s where no-ckpt OOMs; opt step 37.3 ms vs 113.2 ms, 3.04x). "
            "On 24G GPUs use CPUOffload+SIB (17.79 GiB VRAM, 7.5 GB host RAM); on 32G use SIB (26.13 GiB)."
        )
    if spec.is_moe:
        return (
            "MoE activation footprint stays small (~2-3B active params). Keep grad_ckpt=True on 16G-24G GPUs "
            "and pair with chunked_ce=True; grad_ckpt=False only benefits >=48G-96G with small bs."
        )
    if not effective_grad_ckpt:
        return "grad_ckpt=False selected for maximum throughput because VRAM headroom suffices."
    return "grad_ckpt=True keeps activation memory low so masterless ZipSRAdamW fits comfortably without OOM."


def _build_snippets(
    spec: ModelSpec,
    mode: str,
    grad_ckpt: bool,
    seq_len: int,
    bs: int,
    ram_gb: int,
) -> dict[str, str]:
    is_dual_moe = mode == 'ExpertPaged("weights_and_states")'
    is_states_moe = mode == 'ExpertPaged("states_only")'
    is_offload = mode == "CPUOffload+SIB"

    if is_dual_moe or is_states_moe:
        page_mode = "weights_and_states" if is_dual_moe else "states_only"
        py_opt = (
            "from zipsr_adamw import ExpertPagedZipSR\n"
            "\n"
            "opt = ExpertPagedZipSR(\n"
            f'    model, model=model, lr=1e-4, page_mode="{page_mode}", cold_weight_dtype="bf16",\n'
            f"    lazy_expert_step=True, use_cautious=True,\n"
            f")  # host_ram={ram_gb}G budget, seq_len={seq_len}, bs={bs}"
        )
    elif is_offload:
        py_opt = (
            "from zipsr_adamw import CPUOffloadZipSR, ZipsrEmb32StepController\n"
            "\n"
            "opt = CPUOffloadZipSR(\n"
            "    model, lr=1e-4, use_cautious=True,\n"
            f")  # ~7.5 GB host RAM paged state, seq_len={seq_len}, bs={bs}\n"
            "ctl = ZipsrEmb32StepController(model, opt, step_in_backward=True)"
        )
    elif mode == "Step-in-Backward":
        py_opt = (
            "from zipsr_adamw import build_zipsr_adamw\n"
            "\n"
            "bundle = build_zipsr_adamw(\n"
            '    model, lr=1e-4, mode="bf16_sr_noeco", use_cautious=True, step_in_backward=True,\n'
            f")  # frees grads per layer, bs={bs}, seq_len={seq_len}\n"
            "opt = bundle.optimizer"
        )
    else:
        py_opt = (
            "from zipsr_adamw import build_zipsr_adamw\n"
            "\n"
            "bundle = build_zipsr_adamw(\n"
            '    model, lr=1e-4, mode="bf16_sr_noeco", emb_state_fp32=False,\n'
            f"    use_cautious=True,  # grad_ckpt={grad_ckpt}, bs={bs}, seq_len={seq_len}\n"
            ")\n"
            "opt = bundle.optimizer"
        )

    use_cpu_offload_trl = is_offload or is_dual_moe or is_states_moe
    use_expert_paged_trl = is_dual_moe or is_states_moe
    trl_page_lines = (
        '    page_mode="weights_and_states", hot_cache_experts=0,\n'
        if is_dual_moe
        else ""
    )
    trl_snippet = (
        "from zipsr_adamw.integrations.trl import ZipSRSFTTrainer, ZipSRTRLConfig\n"
        "from trl import SFTConfig\n"
        "\n"
        "args = SFTConfig(\n"
        f"    output_dir='./out', bf16=True, per_device_train_batch_size={bs},\n"
        f"    max_length={seq_len}, gradient_checkpointing={grad_ckpt},\n"
        ")\n"
        "zcfg = ZipSRTRLConfig(\n"
        '    mode="bf16_sr_noeco", emb_state_fp32=False, use_cautious=True,\n'
        f"    use_chunked_ce=True, chunk_size=1024, cpu_offload={use_cpu_offload_trl},\n"
        f"    expert_paged={use_expert_paged_trl},\n"
        f"{trl_page_lines}"
        f'    zipsr_kwargs={{"expert_chunked_3d": {spec.is_moe}, "lazy_expert_step": {spec.is_moe}}},\n'
        ")\n"
        "trainer = ZipSRSFTTrainer(model=model, args=args, zipsr_config=zcfg, train_dataset=ds)\n"
        "trainer.train()"
    )

    axolotl_offload = is_offload or is_dual_moe or is_states_moe
    axolotl_page_lines = (
        "\nzipsr_page_mode: weights_and_states\nzipsr_hot_cache_experts: 0"
        if is_dual_moe
        else ""
    )
    axolotl_snippet = (
        "# Works on unpatched Axolotl today via plugin hook (post-PR adds optimizer: zipsr_adamw_4bit)\n"
        "optimizer: adamw_torch\n"
        "plugins:\n"
        "  - zipsr_adamw.integrations.axolotl.ZipSRAxolotlPlugin\n"
        "\n"
        f"gradient_checkpointing: {str(grad_ckpt).lower()}\n"
        f"micro_batch_size: {bs}\n"
        f"sequence_len: {seq_len}\n"
        "zipsr_weight_mode: bf16_sr_noeco\n"
        "zipsr_use_cautious: true\n"
        "zipsr_chunked_ce: true\n"
        "zipsr_chunk_size: 2048\n"
        f"zipsr_cpu_offload: {str(axolotl_offload).lower()}\n"
        f"zipsr_expert_chunked_3d: {str(spec.is_moe).lower()}\n"
        f"zipsr_lazy_expert_step: {str(spec.is_moe).lower()}"
        f"{axolotl_page_lines}"
    )

    override_lines = [
        "        mode: bf16_sr_noeco",
        "        emb_state_fp32: false",
        "        use_cautious: true  # call tag_verl_model_for_zipsr(model), or set false for Tier-0",
        "        cautious_2d_only: true",
        f"        expert_chunked_3d: {str(spec.is_moe).lower()}",
        f"        lazy_expert_step: {str(spec.is_moe).lower()}",
    ]
    if is_dual_moe or is_states_moe:
        page_mode = "weights_and_states" if is_dual_moe else "states_only"
        override_lines.append(
            f"        # Note: attach ExpertPagedZipSR(..., page_mode={page_mode!r}, cold_weight_dtype='bf16') outside FSDPOptimizerConfig."
        )
    elif is_offload:
        override_lines.append(
            "        # Note: wrap with CPUOffloadZipSR + ZipsrEmb32StepController(step_in_backward=True) outside FSDPOptimizerConfig."
        )

    verl_snippet = "\n".join(
        [
            "actor_rollout_ref:",
            "  model:",
            f"    enable_gradient_checkpointing: {str(grad_ckpt).lower()}",
            "  actor:",
            "    use_kl_loss: true",
            "    kl_loss_coef: 0.01",
            "    kl_loss_type: low_var_kl",
            f"    ppo_micro_batch_size_per_gpu: {bs}",
            "    optim:",
            "      _target_: verl.workers.config.FSDPOptimizerConfig",
            "      optimizer_impl: zipsr_adamw.integrations.verl",
            "      optimizer: ZipSRVerlAdamW",
            "      lr: 1e-6",
            "      override_optimizer_config:",
            *override_lines,
        ]
    )

    return {
        "python": py_opt,
        "trl": trl_snippet,
        "axolotl": axolotl_snippet,
        "verl": verl_snippet,
    }


def evaluate_config(
    model_name: str,
    gpu: str = "24g",
    ram: str = "128g",
    seq_len: int = 1024,
    bs: int = 1,
    grad_ckpt_arg: str = "auto",
) -> dict[str, Any]:
    if seq_len <= 0:
        raise ValueError(f"--seq-len must be > 0, got {seq_len}")
    if bs <= 0:
        raise ValueError(f"--bs must be > 0, got {bs}")

    spec = resolve_model(model_name)
    gpu_gib = parse_capacity_gb(gpu, GPU_TIERS_GIB, "gpu")
    ram_gb = parse_capacity_gb(ram, RAM_TIERS_GB, "ram")
    requested_ckpt = parse_grad_ckpt(grad_ckpt_arg)

    if spec.is_moe:
        candidate_modes = ['ExpertPaged("states_only")', 'ExpertPaged("weights_and_states")']
    else:
        candidate_modes = ["GPU-Resident", "Step-in-Backward", "CPUOffload+SIB"]

    if requested_ckpt is None:
        ckpt_order = [False, True]
    else:
        ckpt_order = [requested_ckpt]

    chosen: dict[str, Any] | None = None
    best_fallback: dict[str, Any] | None = None

    for ckpt in ckpt_order:
        for mode in candidate_modes:
            alloc, res, host_gb, prov, source_note = _estimate_zipsr_mode_vram(
                spec, mode, bs, seq_len, ckpt
            )
            # Small headroom threshold for --grad-ckpt auto: require ~10% headroom for grad_ckpt=False
            # (or explicit grad_ckpt=False matches full 100% capacity) to avoid brittle OOM near cap.
            vram_limit = float(gpu_gib) * (0.90 if (requested_ckpt is None and not ckpt) else 1.0)
            vram_fits = res <= vram_limit and prov != "measured_oom"
            ram_fits = host_gb <= float(ram_gb)
            cand = {
                "mode": mode,
                "grad_ckpt": ckpt,
                "alloc_gib": alloc,
                "reserved_gib": res,
                "host_ram_gb": host_gb,
                "vram_fits": vram_fits,
                "ram_fits": ram_fits,
                "fits": vram_fits and ram_fits,
                "provenance": prov,
                "source_note": source_note,
            }
            if best_fallback is None or res < best_fallback["reserved_gib"]:
                best_fallback = cand
            if cand["fits"]:
                chosen = cand
                break
        if chosen is not None:
            break

    if chosen is None:
        assert best_fallback is not None
        chosen = best_fallback

    eff_ckpt = bool(chosen["grad_ckpt"])
    eff_mode = str(chosen["mode"])

    # Baselines (unpaged resident comparisons at same bs/seq_len/effective grad_ckpt)
    fp32_res, fp32_prov, fp32_oom = _estimate_baseline_vram(
        spec, spec.fp32_adamw_bpp, bs, seq_len, eff_ckpt, arm="adamw_fused"
    )
    bnb8_res, bnb8_prov, _ = _estimate_baseline_vram(
        spec, spec.bnb8_bpp, bs, seq_len, eff_ckpt, arm=None
    )

    warnings: list[str] = []
    if requested_ckpt is False and not chosen["vram_fits"]:
        warnings.append(
            f"grad_ckpt=False overflows {gpu_gib}G VRAM ({chosen['reserved_gib']:.2f} GiB reserved); "
            "switch to --grad-ckpt true (or auto) to cut activation memory."
        )
    if not chosen["ram_fits"]:
        warnings.append(
            f"Recommended mode {eff_mode} requires {chosen['host_ram_gb']:.1f} GB host RAM "
            f"(exceeds {ram_gb} GB --ram tier; upgrade to {128 if ram_gb < 128 else 256}G host RAM)."
        )
    if spec.is_moe and eff_mode == 'ExpertPaged("weights_and_states")':
        if gpu_gib == 16 and not chosen["vram_fits"]:
            warnings.append(
                "16G GPU headroom is tight* for 30B-A3B BF16 dual paging: lower --seq-len to 512 and enable chunked_ce=True."
            )
    if spec.model_id == "modernllama-6.74b" and gpu_gib == 16 and not chosen["vram_fits"]:
        warnings.append(
            "16G GPU headroom is tight* for 6.74B even with CPUOffload+SIB (17.79 GiB measured at seq_len=1024; requires <=512 seq_len or 24G GPU)."
        )

    fit_label = "YES" if chosen["fits"] else "NO"
    if spec.model_id == "qwen3-30b-a3b" and gpu_gib == 16 and chosen["ram_fits"] and seq_len <= 512:
        fit_label = "TIGHT*"
    elif not chosen["vram_fits"] and gpu_gib == 16 and spec.model_id in ("qwen3-30b-a3b", "modernllama-6.74b"):
        fit_label = "NO*"

    snippets = _build_snippets(spec, eff_mode, eff_ckpt, seq_len, bs, ram_gb)

    return {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "params_b": spec.params_b,
        "active_params_b": spec.active_params_b,
        "is_moe": spec.is_moe,
        "gpu_gib": gpu_gib,
        "ram_gb": ram_gb,
        "seq_len": seq_len,
        "bs": bs,
        "grad_ckpt_requested": grad_ckpt_arg,
        "grad_ckpt_effective": eff_ckpt,
        "recommended_mode": eff_mode,
        "cold_weight_default": COLD_WEIGHT_DEFAULT if spec.is_moe else "n/a",
        "persistent_bpp": {
            "fp32_adamw": spec.fp32_adamw_bpp,
            "bnb_8bit": spec.bnb8_bpp,
            "zipsr_adamw": spec.zipsr_bpp,
        },
        "vram_gib": {
            "fp32_adamw_reserved": fp32_res,
            "fp32_adamw_oom": fp32_oom or fp32_res > float(gpu_gib),
            "fp32_adamw_provenance": fp32_prov,
            "bnb_8bit_reserved": bnb8_res,
            "bnb_8bit_oom": bnb8_res > float(gpu_gib),
            "bnb_8bit_provenance": bnb8_prov,
            "zipsr_alloc": chosen["alloc_gib"],
            "zipsr_reserved": chosen["reserved_gib"],
            "zipsr_oom": not chosen["vram_fits"],
        },
        "host_ram_needed_gb": chosen["host_ram_gb"],
        "vram_fits": chosen["vram_fits"],
        "ram_fits": chosen["ram_fits"],
        "fits": chosen["fits"],
        "fit_verdict": fit_label,
        "provenance": chosen["provenance"],
        "model_provenance": spec.provenance,
        "source_receipt": spec.source_receipt,
        "source_note": chosen["source_note"],
        "crossover_hint": _crossover_hint(spec, gpu_gib, bs, eff_ckpt),
        "warnings": warnings,
        "configs": snippets,
    }


def export_calibration_table() -> dict[str, Any]:
    matrix: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        row_cells: dict[str, dict[str, Any]] = {}
        for gpu in GPU_TIERS_GIB:
            res = evaluate_config(spec.model_id, gpu=f"{gpu}g", ram="128g", seq_len=1024, bs=1, grad_ckpt_arg="true")
            row_cells[f"{gpu}g"] = {
                "mode": res["recommended_mode"],
                "reserved_gib": res["vram_gib"]["zipsr_reserved"],
                "host_ram_gb": res["host_ram_needed_gb"],
                "fits": res["fits"],
                "fit_verdict": res["fit_verdict"],
                "provenance": res["provenance"],
            }
        matrix.append({"model_id": spec.model_id, "tiers": row_cells})

    return {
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
        "matrix_128g_bs1_seq1024_ckpt": matrix,
    }


def _fmt_gib(val: float) -> str:
    s3 = f"{val:.3f}"
    return s3[:-1] if s3.endswith("0") else s3


def format_table_report(res: dict[str, Any]) -> str:
    bpp = res["persistent_bpp"]
    vram = res["vram_gib"]
    lines = [
        f"ZipSR-Calc (zipsr-adamw v{ZIPSR_VERSION}) — {res['display_name']} [{res['model_id']}]",
        f"Hardware Target : GPU={res['gpu_gib']} GiB | Host RAM={res['ram_gb']} GB | bs={res['bs']} | seq_len={res['seq_len']} | grad_ckpt={res['grad_ckpt_effective']} (req={res['grad_ckpt_requested']})",
        f"Recommended Mode: {res['recommended_mode']} | Verdict={res['fit_verdict']} (VRAM fits={res['vram_fits']}, RAM fits={res['ram_fits']})",
        f"Provenance      : {res['provenance']} | Source: {res['source_receipt']}",
        f"Host RAM Needed : {res['host_ram_needed_gb']:.1f} GB (cold_weight_default={res['cold_weight_default']})",
        "",
        "Optimizer        Persistent B/p   Peak Reserved VRAM   Status",
        "---------------  --------------   ------------------   ------",
        f"FP32 AdamW       {bpp['fp32_adamw']:>10.2f} B/p   {_fmt_gib(vram['fp32_adamw_reserved']):>14} GiB   {'OOM' if vram['fp32_adamw_oom'] else 'FITS'} ({vram['fp32_adamw_provenance']})",
        f"bnb 8-bit        {bpp['bnb_8bit']:>10.2f} B/p   {_fmt_gib(vram['bnb_8bit_reserved']):>14} GiB   {'OOM' if vram['bnb_8bit_oom'] else 'FITS'} ({vram['bnb_8bit_provenance']})",
        f"ZipSRAdamW       {bpp['zipsr_adamw']:>10.3f} B/p   {_fmt_gib(vram['zipsr_reserved']):>14} GiB   {'OOM' if vram['zipsr_oom'] else 'FITS'} ({res['provenance']}, alloc={_fmt_gib(vram['zipsr_alloc'])} GiB)",
        "",
        f"Crossover Hint  : {res['crossover_hint']}",
        f"Detail          : {res['source_note']}",
    ]
    if res["warnings"]:
        lines.append("")
        for w in res["warnings"]:
            lines.append(f"WARNING: {w}")
    return "\n".join(lines)


def format_model_list() -> str:
    lines = [
        "Supported calibrated models (zipsr-calc):",
        "MODEL ID              PARAMS (ACTIVE)    ZIPSR B/p  PROVENANCE                       SOURCE",
        "--------------------  -----------------  ---------  -------------------------------  ------------------------------",
    ]
    for m in MODEL_SPECS:
        p_str = f"{m.params_b:.2f}B ({m.active_params_b:.1f}B)" if m.is_moe else f"{m.params_b:.2f}B"
        lines.append(
            f"{m.model_id:<20}  {p_str:<17}  {m.zipsr_bpp:>9.3f}  {m.provenance:<31}  {m.source_receipt}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-calc",
        description="Interactive CLI VRAM, Host-RAM, and config calculator for zipsr-adamw.",
    )
    parser.add_argument("--model", default="modernllama-3.48b", help="Model ID or alias (--list-models).")
    parser.add_argument("--gpu", default="24g", help="GPU VRAM tier: 16g|24g|32g|48g|80g|96g.")
    parser.add_argument("--ram", default="128g", help="Host RAM tier: 64g|128g|256g.")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length (default: 1024).")
    parser.add_argument("--bs", type=int, default=1, help="Micro-batch size per GPU (default: 1).")
    parser.add_argument("--grad-ckpt", default="auto", help="Gradient checkpointing: auto|true|false.")
    parser.add_argument(
        "--format",
        choices=ALL_FORMATS,
        default="table",
        help="Output format: table|json|python|trl|axolotl|verl.",
    )
    parser.add_argument("--export-table", action="store_true", help="Export full calibration JSON table.")
    parser.add_argument("--list-models", action="store_true", help="List calibrated models and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print(format_model_list())
        return 0
    if args.export_table:
        print(json.dumps(export_calibration_table(), indent=2, sort_keys=False))
        return 0

    try:
        res = evaluate_config(
            model_name=args.model,
            gpu=args.gpu,
            ram=args.ram,
            seq_len=args.seq_len,
            bs=args.bs,
            grad_ckpt_arg=args.grad_ckpt,
        )
    except ValueError as exc:
        print(f"zipsr-calc error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(res, indent=2))
    elif args.format == "table":
        print(format_table_report(res))
    else:
        print(format_table_report(res))
        print(f"\n--- {args.format.upper()} CONFIG SNIPPET ---")
        print(res["configs"][args.format])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
