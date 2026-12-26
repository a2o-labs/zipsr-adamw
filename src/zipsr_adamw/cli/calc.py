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
"""Zero-dependency VRAM, host-RAM, and config calculator for ZipSR-AdamW (M2.4).

Calibrated strictly against measured NVIDIA Blackwell SM120 and AMD ROCm RX 7800 XT
benchmarks alongside explicitly labeled analytical MoE projections (v0.1.3 GA / v0.2.0 / v0.2.1 / v0.2.2).
Uses 100% Python stdlib so users can size runs on CPU-only machines without torch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from calc_spec import (
        ALL_FORMATS,
        COLD_WEIGHT_DEFAULT,
        CONFIG_FORMATS,
        CROSSOVER_3P5B_ROWS,
        CROSSOVER_6P7B_ROWS,
        FORMULA_CUDA_CTX_GIB,
        FORMULA_OVERHEAD_FACTOR,
        GPU_TIERS_GIB,
        MODEL_SPECS,
        RAM_TIERS_GB,
        RL_BW_PRESETS_GBPS,
        RL_GPU_SKUS,
        RL_OPTIMIZER_BPP,
        RL_PRESETS,
        RL_SYNC_BITS_PER_PARAM,
        RL_SYNC_BYTES_PER_CHANGED,
        RL_SYNC_FRAMEWORKS,
        ZIPSR_VERSION,
        CrossoverRow,
        ModelSpec,
        RLFleetInput,
        RLFleetOutput,
        default_html_path,
        default_template_path,
        export_calculator_spec_json,
        export_rl_fleet_spec,
        render_calculator_html,
        resolve_model,
        rl_fleet_input_from_preset,
        size_rl_fleet,
    )
else:
    from .calc_spec import (
        ALL_FORMATS,
        COLD_WEIGHT_DEFAULT,
        CONFIG_FORMATS,
        CROSSOVER_3P5B_ROWS,
        CROSSOVER_6P7B_ROWS,
        FORMULA_CUDA_CTX_GIB,
        FORMULA_OVERHEAD_FACTOR,
        GPU_TIERS_GIB,
        MODEL_SPECS,
        RAM_TIERS_GB,
        RL_BW_PRESETS_GBPS,
        RL_GPU_SKUS,
        RL_OPTIMIZER_BPP,
        RL_PRESETS,
        RL_SYNC_BITS_PER_PARAM,
        RL_SYNC_BYTES_PER_CHANGED,
        RL_SYNC_FRAMEWORKS,
        ZIPSR_VERSION,
        CrossoverRow,
        ModelSpec,
        RLFleetInput,
        RLFleetOutput,
        default_html_path,
        default_template_path,
        export_calculator_spec_json,
        export_rl_fleet_spec,
        render_calculator_html,
        resolve_model,
        rl_fleet_input_from_preset,
        size_rl_fleet,
    )

__all__ = [
    "ALL_FORMATS",
    "COLD_WEIGHT_DEFAULT",
    "CONFIG_FORMATS",
    "CROSSOVER_3P5B_ROWS",
    "CROSSOVER_6P7B_ROWS",
    "FORMULA_CUDA_CTX_GIB",
    "FORMULA_OVERHEAD_FACTOR",
    "GPU_TIERS_GIB",
    "MODEL_SPECS",
    "RAM_TIERS_GB",
    "RL_BW_PRESETS_GBPS",
    "RL_GPU_SKUS",
    "RL_OPTIMIZER_BPP",
    "RL_PRESETS",
    "RL_SYNC_BITS_PER_PARAM",
    "RL_SYNC_BYTES_PER_CHANGED",
    "RL_SYNC_FRAMEWORKS",
    "ZIPSR_VERSION",
    "CrossoverRow",
    "ModelSpec",
    "RLFleetInput",
    "RLFleetOutput",
    "check_html_sync",
    "evaluate_config",
    "export_calculator_spec_json",
    "export_calibration_table",
    "export_rl_fleet_spec",
    "format_rl_fleet_report",
    "render_calculator_html",
    "resolve_model",
    "rl_fleet_input_from_preset",
    "size_rl_fleet",
]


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


def _lookup_crossover(
    spec: ModelSpec, arm: str, grad_ckpt: bool, bs: int, seq_len: int
) -> CrossoverRow | None:
    for row in spec.crossover_rows:
        if (
            row.arm == arm
            and row.grad_ckpt == grad_ckpt
            and row.bs == bs
            and row.seq_len == seq_len
        ):
            return row
    return None


def _act_gib(spec: ModelSpec, bs: int, seq_len: int, grad_ckpt: bool) -> float:
    scale = (bs * seq_len) / 1024.0
    if grad_ckpt:
        return (
            spec.act_base_ckpt_gib * math.sqrt(seq_len / 1024.0) + spec.act_per_bs_ckpt_gib * scale
        )
    return (
        spec.act_base_ckpt_gib * 1.15 * math.sqrt(seq_len / 1024.0)
        + spec.act_per_bs_nockpt_gib * scale
    )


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
                return (
                    est,
                    est,
                    0.0,
                    "measured_oom",
                    f"Blackwell SM120 crossover OOM at bs={bs}, grad_ckpt={grad_ckpt}",
                )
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
            prov = (
                "measured"
                if spec.model_id in ("modernllama-3.48b", "modernllama-6.74b")
                else "analytical"
            )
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
            assert (
                spec.anchor_sib_alloc_gib is not None and spec.anchor_sib_reserved_gib is not None
            )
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
        return (
            alloc,
            res,
            spec.states_only_host_gb,
            "analytical",
            "Analytical ExpertPaged states_only+SIB",
        )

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
            + (
                "On <=24G GPUs keep grad_ckpt=True (bs=1 fits 20.57 GiB; 16G requires SIB 14.52 GiB)."
                if gpu_gib <= 24
                else f"On {gpu_gib}G GPU at bs={bs}, grad_ckpt={effective_grad_ckpt} balances throughput vs headroom."
            )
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
        est_host_gb = max(spec.states_only_host_gb, round((spec.params_b * 1.1) + 0.5, 1))
        py_opt = (
            "from zipsr_adamw import CPUOffloadZipSR, ZipsrEmb32StepController\n"
            "\n"
            "opt = CPUOffloadZipSR(\n"
            "    model, lr=1e-4, use_cautious=True,\n"
            f")  # ~{est_host_gb:.1f} GB host RAM paged state, seq_len={seq_len}, bs={bs}\n"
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
        '    page_mode="weights_and_states", hot_cache_experts=0,\n' if is_dual_moe else ""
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
        "\nzipsr_page_mode: weights_and_states\nzipsr_hot_cache_experts: 0" if is_dual_moe else ""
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

    if spec.is_moe:
        search_order = [(ckpt, mode) for mode in candidate_modes for ckpt in ckpt_order]
    else:
        search_order = [(ckpt, mode) for ckpt in ckpt_order for mode in candidate_modes]

    for ckpt, mode in search_order:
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
                f"16G GPU headroom is tight* for {spec.display_name} BF16 dual paging: lower --seq-len to 512 and enable chunked_ce=True."
            )
    if spec.model_id == "qwen3.5-4b" and chosen["provenance"] == "analytical":
        warnings.append(
            "Analytical extrapolation omits 248K-vocab unchunked CE logits spikes "
            "(measured bs=2, seq_len=256 anchor is 39.031 GiB reserved); enable chunked_ce=True for long sequences."
        )
    if spec.model_id == "modernllama-6.74b" and gpu_gib == 16 and not chosen["vram_fits"]:
        warnings.append(
            "16G GPU headroom is tight* for 6.74B even with CPUOffload+SIB (17.79 GiB measured at seq_len=1024; requires <=512 seq_len or 24G GPU)."
        )

    fit_label = "YES" if chosen["fits"] else "NO"
    if spec.model_id == "qwen3-30b-a3b" and gpu_gib == 16 and chosen["ram_fits"] and seq_len <= 512:
        fit_label = "TIGHT*"
    elif (
        not chosen["vram_fits"]
        and gpu_gib == 16
        and spec.model_id in ("qwen3-30b-a3b", "modernllama-6.74b")
    ):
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
            res = evaluate_config(
                spec.model_id, gpu=f"{gpu}g", ram="128g", seq_len=1024, bs=1, grad_ckpt_arg="true"
            )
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
        "rl_fleet": export_rl_fleet_spec(),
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
        p_str = (
            f"{m.params_b:.2f}B ({m.active_params_b:.1f}B)" if m.is_moe else f"{m.params_b:.2f}B"
        )
        lines.append(
            f"{m.model_id:<20}  {p_str:<17}  {m.zipsr_bpp:>9.3f}  {m.provenance:<31}  {m.source_receipt}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-calc",
        description="Interactive CLI VRAM, Host-RAM, and config calculator for zipsr-adamw.",
    )
    parser.add_argument(
        "--model", default="modernllama-3.48b", help="Model ID or alias (--list-models)."
    )
    parser.add_argument("--gpu", default="24g", help="GPU VRAM tier: 16g|24g|32g|48g|80g|96g.")
    parser.add_argument("--ram", default="128g", help="Host RAM tier: 64g|128g|256g.")
    parser.add_argument(
        "--seq-len", type=int, default=1024, help="Sequence length (default: 1024)."
    )
    parser.add_argument("--bs", type=int, default=1, help="Micro-batch size per GPU (default: 1).")
    parser.add_argument(
        "--grad-ckpt", default="auto", help="Gradient checkpointing: auto|true|false."
    )
    parser.add_argument(
        "--format",
        choices=ALL_FORMATS,
        default="table",
        help="Output format: table|json|python|trl|axolotl|verl.",
    )
    parser.add_argument(
        "--export-table", action="store_true", help="Export full calibration JSON table."
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List calibrated models and exit."
    )
    parser.add_argument(
        "--check-html-sync",
        action="store_true",
        help="Verify docs/calculator/index.html matches calc_spec.py + template.html.",
    )
    parser.add_argument(
        "--html-path", default=None, help="Optional override path for calculator HTML."
    )
    parser.add_argument(
        "--template-path", default=None, help="Optional override path for calculator template."
    )
    return parser


def check_html_sync(
    *,
    html_path: Path | None = None,
    template_path: Path | None = None,
) -> tuple[bool, str]:
    """Check whether `index.html` matches output rendered from `calc_spec.py` + `template.html`."""
    target_html = default_html_path() if html_path is None else Path(html_path)
    target_tmpl = default_template_path() if template_path is None else Path(template_path)
    if not target_tmpl.is_file():
        return False, f"Missing calculator template: {target_tmpl} (run from a source checkout)."
    if not target_html.is_file():
        return (
            False,
            f"Missing calculator HTML: {target_html}. Regenerate with: python3 scripts/build_calculator_html.py",
        )
    expected = render_calculator_html(export_calibration_table(), template_path=target_tmpl)
    actual = target_html.read_text(encoding="utf-8")
    if actual != expected:
        return (
            False,
            f"Calculator HTML drift detected at {target_html}. Regenerate with: python3 scripts/build_calculator_html.py",
        )
    return True, f"Calculator HTML is in sync: {target_html}"


def format_rl_fleet_report(out: RLFleetOutput) -> str:
    lines = [
        f"ZipSR-Calc RL Fleet Sizer (zipsr-adamw v{ZIPSR_VERSION}) — analytical",
        f"Model           : {out.total_params_b:.1f}B total / {out.active_params_b:.1f}B active | target={out.target_tok_per_s:,.1f} tok/s (step={out.target_step_wall_s:.0f}s)",
        f"Optimizer / SKU : {out.optimizer_mode} ({out.optimizer_bpp:.4f} B/p) on {out.gpu_sku} (headroom={out.headroom_factor:.2f}x)",
        f"Trainer Memory  : {out.trainer_mem_tb:.4f} TB ({out.trainer_mem_gib:,.1f} GiB) | baseline host mirror={out.baseline_mirror_host_gb:,.1f} GB",
        f"GPU Breakdown   : trainer={out.trainer_gpus_mem_floor} floor / {out.trainer_gpus_with_headroom} w/ headroom | prefill={out.prefill_gpus} | decode={out.decode_gpus}",
        f"Fleet Totals    : sync={out.total_gpus} GPUs | async~={out.total_gpus_async} GPUs",
        f"Weight Sync     : mode={out.sync_mode} | fw={out.sync_framework} | flip={out.flip_ratio * 100.0:.2f}% | bw={out.inter_island_bw_gbps:.0f} Gbps",
        f"  Full BF16     : {out.full_sync_gb:,.2f} GB -> {out.full_sync_s:,.2f} s ({out.full_sync_pct_of_step:.2f}% of step)",
        f"  Delta Payload : {out.delta_sync_gb:,.4f} GB ({out.delta_sync_mb:,.2f} MB) -> {out.delta_sync_s:,.3f} s ({out.sync_pct_of_step:.2f}% of step)",
        f"  W_old Shadow  : host={out.framework_w_old_host_gb:,.2f} GB | hbm={out.framework_w_old_hbm_gb:,.2f} GB | hbm_diff_scan={out.framework_hbm_diff_scan_gb:,.2f} GB | saved_vs_verl={out.saved_w_old_host_gb_vs_verl:,.2f} GB",
        f"Notes           : {out.notes}",
    ]
    return "\n".join(lines)


def build_rl_fleet_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-calc rl-fleet",
        description="PD-disaggregated async-RL trainer/rollout fleet & WAN delta-sync sizer (zero-torch).",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(RL_PRESETS.keys()),
        default="glm53-750b",
        help="RL fleet preset (default: glm53-750b).",
    )
    parser.add_argument("--total-params-b", type=float, default=None, help="Total params (B).")
    parser.add_argument("--active-params-b", type=float, default=None, help="Active params (B).")
    parser.add_argument("--rollout-seq-len", type=int, default=None, help="Tokens per rollout.")
    parser.add_argument("--rollouts-per-step", type=int, default=None, help="Rollouts per RL step.")
    parser.add_argument(
        "--target-step-wall-s", type=float, default=None, help="Target step wall time (s)."
    )
    parser.add_argument(
        "--bw-gbps",
        type=float,
        default=100.0,
        help="Inter-island bandwidth in Gbps (e.g. 10, 100, 400, 3200).",
    )
    parser.add_argument(
        "--gpu-sku",
        choices=tuple(RL_GPU_SKUS.keys()),
        default="B200_192GB",
        help="Trainer GPU SKU (default: B200_192GB).",
    )
    parser.add_argument(
        "--optimizer-mode",
        choices=tuple(RL_OPTIMIZER_BPP.keys()),
        default="zipsr_kahan",
        help="Optimizer memory mode (default: zipsr_kahan).",
    )
    parser.add_argument(
        "--sync-mode",
        choices=tuple(RL_SYNC_BYTES_PER_CHANGED.keys()),
        default="sparse_xor_zstd",
        help="Weight sync encoding (default: sparse_xor_zstd).",
    )
    parser.add_argument(
        "--sync-framework",
        choices=tuple(RL_SYNC_FRAMEWORKS.keys()),
        default="zipsr",
        help="RL/inference framework W_old shadow accounting (default: zipsr).",
    )
    parser.add_argument(
        "--flip-ratio",
        type=float,
        default=0.02,
        help="Per-step BF16 flip ratio in [0, 1] (default: 0.02).",
    )
    parser.add_argument(
        "--async-overlap-eff",
        type=float,
        default=None,
        help="Fraction of fleet reduced by async overlap in [0, 1).",
    )
    parser.add_argument(
        "--headroom-factor",
        type=float,
        default=1.4,
        help="Trainer activation/EP headroom factor for ZipSR modes (default: 1.4).",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format: table|json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "rl-fleet":
        rl_args = build_rl_fleet_parser().parse_args(raw_argv[1:])
        try:
            inp = rl_fleet_input_from_preset(
                rl_args.preset,
                total_params_b=rl_args.total_params_b,
                active_params_b=rl_args.active_params_b,
                rollout_seq_len=rl_args.rollout_seq_len,
                rollouts_per_step=rl_args.rollouts_per_step,
                target_step_wall_s=rl_args.target_step_wall_s,
                inter_island_bw_gbps=rl_args.bw_gbps,
                gpu_sku=rl_args.gpu_sku,
                optimizer_mode=rl_args.optimizer_mode,
                sync_mode=rl_args.sync_mode,
                sync_framework=rl_args.sync_framework,
                flip_ratio=rl_args.flip_ratio,
                async_overlap_eff=rl_args.async_overlap_eff,
                headroom_factor=rl_args.headroom_factor,
            )
            out = size_rl_fleet(inp)
        except ValueError as exc:
            print(f"zipsr-calc rl-fleet error: {exc}", file=sys.stderr)
            return 2
        if rl_args.format == "json":
            print(json.dumps(asdict(out), indent=2))
        else:
            print(format_rl_fleet_report(out))
        return 0

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.list_models:
        print(format_model_list())
        return 0
    if args.check_html_sync:
        ok, msg = check_html_sync(
            html_path=Path(args.html_path) if args.html_path else None,
            template_path=Path(args.template_path) if args.template_path else None,
        )
        stream = sys.stdout if ok else sys.stderr
        print(msg, file=stream)
        return 0 if ok else 1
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
