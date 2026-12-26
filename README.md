<p align="center">
  <img alt="ZipSR-AdamW — Masterless BF16 & 4-bit Stochastic-Rounding AdamW in Triton" src="https://raw.githubusercontent.com/a2o-labs/zipsr-adamw/main/assets/zipsr-hero-dark.svg" width="680">
</p>

<p align="center">
  <a href="https://pypi.org/project/zipsr-adamw/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zipsr-adamw?color=2b6cb0"></a>
  <a href="https://pepy.tech/project/zipsr-adamw"><img alt="Downloads" src="https://img.shields.io/pepy/dt/zipsr-adamw?color=2f855a"></a>
  <a href="https://github.com/a2o-labs/zipsr-adamw/actions/workflows/ci-cpu.yml"><img alt="CI" src="https://github.com/a2o-labs/zipsr-adamw/actions/workflows/ci-cpu.yml/badge.svg"></a>
  <a href="https://github.com/a2o-labs/zipsr-adamw/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <a href="https://arxiv.org/abs/2612.32866v2"><img alt="arXiv:2612.32866v2" src="https://img.shields.io/badge/arXiv-2612.32866v2-b31b1b.svg"></a>
  <a href="https://colab.research.google.com/github/a2o-labs/zipsr-adamw/blob/main/examples/colab_zipsr_3b_16gb_quickstart.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

<p align="center">Drop-in masterless 4-bit AdamW (<code>3.0625 B/p</code> on 2D layers, pure Python + Triton, zero C++ build) — beats torchao 4-bit on memory and step speed across CUDA, Blackwell, and ROCm.</p>

<p align="center"><a href="#quickstart">Quickstart</a> · <a href="#benchmarks">Benchmarks</a> · <a href="https://a2o-labs.github.io/zipsr-adamw/calculator/">VRAM Calculator</a> · <a href="https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md">Changelog</a></p>

## Quickstart

```bash
pip install zipsr-adamw                 # Core (PyTorch >= 2.4, zero C++ / numpy)
pip install "zipsr-adamw[triton]"       # Linux x86_64 CUDA ONLY (keep pytorch-triton-rocm on ROCm; bundled Triton on aarch64)
```

```python
from zipsr_adamw import build_zipsr_adamw

optimizer = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=3e-4, weight_decay=0.1).optimizer
# Or RLVR preset (row-FP32 v + INT8 m embeddings): build_zipsr_adamw(model, preset="rlvr", lr=5e-6)
```

> **Typed Config & `profile=` API (`v0.2.8.6`)**: Configure via `5` modality profiles — `llm_pretrain`, `llm_sft`, `vla_continuous`, `rlvr_colocated`, and `moe_sparse` — e.g. `build_zipsr_adamw(model, profile="llm_pretrain", lr=3e-4)`, or typed `PrecisionConfig` / `KernelConfig` / `MoEConfig` objects (all legacy kwargs stay supported until `v0.4`). Global PRNG default stays **`Keep-7-Default`** (`philox_rounds=7`; `philox_rounds=5` fails strict avalanche by `+43.02` sigma on `w3` low bits).

> **ROCm / Intel XPU**: On ROCm, keep the Triton wheel bundled with ROCm PyTorch (upstream MIOpen BF16 `Conv1d` limitations apply outside ZipSR's optimizer kernels). On Intel XPU (`torch>=2.10+xpu`), install `triton-xpu` from the PyTorch `/whl/xpu` index.

> **Known Boundaries & Opt-In Guards**:
> - **MXFP8 Width (`D >= 2048`)**: `attach_te_fp8_epilogue` / `attach_torchao_fp8_epilogue` emit one `UserWarning` per `attach_*` call when `mxfp8_*` targets any 2D weight with `min(shape) < 2048` (silence with `warn_small_dim=False`); standalone quantization overhead often exceeds Tensor Core gains below `D=2048`.
> - **Blackwell B200 Dual-Track**: Verified `sm_100` defaults stay `num_warps=1, num_stages=1`. For sweeping alongside `ZIPSR_KERNEL_BACKEND=sleek`, override via positive-integer env vars `ZIPSR_TRITON_NUM_WARPS` (power of 2), `ZIPSR_TRITON_NUM_STAGES`, and `ZIPSR_TRITON_BPP` (overrides both `blocks_per_program` and `blocks_per_program_mt`).
> - **Adaptive NVMe FDP IO Alignment**: `ZipSRIOUringFDPStorageWriter` / `Reader` accept `io_alignment_bytes` (`4096` default, `16384` / `32768` IU, or `"auto"` sysfs probe) and persist it in pure-JSON `.metadata` so readers auto-match writers (without downgrading `"auto"` below the local device alignment).
> - **NaN/Inf Circuit Breaker**: Eager (non-capturable) `ZipSRAdamW.step()` training (not `step_in_backward`) can attach `NonFiniteGradGuard` via `zipsr_adamw.runtime.attach_nonfinite_grad_guard(optimizer, zero_poisoned_grads=False, max_consecutive_skips=None)` to skip updates with zero weight/state/step mutation on non-finite grads or scalar loss.

## Benchmarks

Core comparison across persistent 2D footprint (`B/p`) and historical verified GPU runs (`v0.1.1` through `v0.2.8.6`; defaults unchanged with `DEFAULT_PHILOX_ROUNDS=7` and `cold_wd_policy="lazy_exact"`):

| Optimizer | 2D Persistent `B/p` | A100 1.5B (VRAM / Step) | A100 3.5B (VRAM / Step) | OLMoE 6.92B (A100) | RX 7800 XT ROCm 6.4 (`124M`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FP32 AdamW (fused)` | `12.0000` | — | — | OOM | `9.05 ms` / `1.86 GiB` |
| `torchao 4-bit` | `3.0635` (bf16_sr) / `5.0+` (fp32) | `8.146 GiB` / `1.00×` | `18.449 GiB` / `1.00×` | — | — |
| **`ZipSR-AdamW`** | **`3.0625`** | **`6.678 GiB` / `6.49×`** | **`16.247 GiB` / `3.29×`** | **`33.51` (res.) / `26.81 GiB` (paged)** | **`3.59 ms` (`2.52×`) / `0.75 GiB` / `0` spills** |

*A100 `1.5B`/`3.5B` speedups are isolated `opt.step()` microbenchmarks vs `torchao.optim.AdamW4bit(bf16_stochastic_round=True)` (`1.00×` baseline); conservative in-loop `124M` speedup is `2.24×` (see [`pytorch_ao_rfc.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/upstream_prs/pytorch_ao_rfc.md)).*

| Supplemental Anchor | Baseline / Comparator | ZipSR / Variant | Key Delta & Hardware Scope |
| :--- | :---: | :---: | :--- |
| **A100 `124M` 4k WSD** (`HostPolyakEMA`, `0 B` GPU) | FP32 LAMBADA `115.23` / FineWeb `3.5221` | `113.94` PPL (`+16` hits) / `3.5151` (`kahan raw`) | `-1.29` PPL, `-3.60 GiB` VRAM ([`bench_gpt2_124m_wsd_4k.py`](https://github.com/a2o-labs/zipsr-adamw/blob/main/benchmarks/bench_gpt2_124m_wsd_4k.py)) |
| **A100 `Qwen3.5-0.8B-Base` 400-step WSD** (`PASS_PARITY_QWEN35`, `10/10` pass) | FP32 LAMBADA `12.9684` / WT-103 `14.4620` / FineWeb `2.621584` / `71.5522 GiB` | `P2A-C1 swa_full_fp32` `12.5715` / `14.3287` / `2.622696` / `66.4816 GiB` (raw `12.6883`/`14.3221`, `12.7177`/`14.3269`) | `-0.3969` (`-3.06%`, `2,572` vs `2,527` hits), `+0.001112` FW, `-5.0706 GiB` peak alloc, `0` non-finite |
| **A100 `Qwen3.5-4B-Base` Preflight** (`grad_ckpt=True`) | FP32 OOM (`mbs=4`, `77.041 GiB`) / `77.920 GiB` resv (`mbs=2`, `3,106.4 tok/s`) | `bf16_sr_noeco` `50.947 GiB` resv (`mbs=4`, `3,767.4 tok/s`) | `-26.973 GiB` resv, `+21.28%` throughput (FP32 exceeded `76.5 GiB` cap) |
| **Modal B200 `67.11M` Dual-Track** (`128 MB` L2 flush) | `torch_fused_adamw_fp32` `309.28 us` | `sleek_zipsr_v4_hw` `202.72 us` / `v4_sw` `206.82 us` / `official_zipsr` `489.47 us` | `cvt.rs.bf16x2.f32` is `4.10 us` (`2.0%`), `sm_100a`/`sm_103a` only (unsupported on `sm_120a`) |

On **NVIDIA RTX PRO 6000 Blackwell** (`Gemma-4-E2B-it` GRPO, `seed=42`, `GSM8K dev_100` base `64%`), `preset="rlvr"` reaches **`85%`** (vs `89%` FP32, `74%` BF16 RTN; 2-seed mean parity `85.5%` vs `85.5%`) at **`6.252` vs `34.486 GiB`** optimizer state (`5.52×` smaller) and **`48.39` vs `89.79 ms`** (`1.86×` faster).

<details>
<summary><b>4 Key Capabilities (Async RL Delta · NVMe FDP · HostPolyakEMA · Formal & Plugin ABI)</b></summary>

1. **Zero-`W_old` Async RL Sparse Delta (`EPILOGUE=4`)**: Single-pass dirty/XOR emission inside both `Single` and `MultiTensor` Triton shells (`zstd -1` XOR ratio `0.35–0.48` on `Single`; MT GPU `0`-spill verification deferred to `v0.3.0`), aligned with vLLM `v0.35.0` & SGLang `v1.0.1` (`__zipsr_idx` / `__zipsr_val_xor` / `__zipsr_val_ow`).
2. **`io_uring O_DIRECT` / NVMe FDP DCP**: Pure-Python Linux `x86_64` and ARM64 3-tier safety (`liburing-ffi.so.2` → `libatomic.so.1` → `pwrite_odirect`), pure-JSON `.metadata` (zero `pickle`), `8.617×` vs FP32 POSIX on `x86_64` NVMe (`ext4`, Linux `6.18.37`; live `aarch64` hardware verification deferred to `v0.3.0`), one-click `AsyncZipSRCheckpointAdapter(storage_backend="iouring_fdp")`.
3. **`0 B` GPU VRAM Tail-Averaging & RLVR Memory**: `HostPolyakEMA` (`polyak_window`, `0 B` GPU VRAM: `113.94` vs `115.23` LAMBADA PPL, `+16` hits, `−3.60 GiB` VRAM on A100 `124M 4k` WSD [`bench_gpt2_124m_wsd_4k.py`](https://github.com/a2o-labs/zipsr-adamw/blob/main/benchmarks/bench_gpt2_124m_wsd_4k.py); raw `bf16_int8_kahan` cooldown hits `3.5151` vs `3.5221` FineWeb val & `50.14` vs `51.28` WT-103 PPL; prior Cosine `-5.38` PPL on `124M`), `HostAnchorW0` + `WiSE-FT`, `emb_state_mode="row_v_int8_m"` (`1.032 B/p` opt state), and zero-graph-break `chunked_linear_cross_entropy`.
4. **Formal Verification, Blackwell Fusion & Plugin ABI**: `9/9` TLC TLA+ checks, capturable MT CUDA Graph fusion (`704 → 2` launches, `2.974×` on RX 7800 XT), and opt-in `kernel_backend` / `ZIPSR_KERNEL_BACKEND` plugin dispatch compatible with **`ologan-sleek>=0.2.1`** (live Blackwell joint run deferred to `v0.3.0`; do **not** install unrelated PyPI package `sleek==0.0.1`).

</details>

## Latest Release (`v0.2.8.6`)

`v0.2.8.6` consolidates Wave B r2 (IEEE-754 `rint` + FTZ-safe `E8M0` `RCEIL`, `ZipSRTailSwitchCallback`, `Qwen3.5-0.8B` Phase 2A `10/10` parity sync), adaptive NVMe FDP `io_alignment_bytes` (capped at `4 MiB`), opt-in `NonFiniteGradGuard` (`dist.all_reduce(MAX)` sync + `(device, dtype)` bucketing), Blackwell `sm_100` env overrides & `D >= 2048` MXFP8 warning, abelian mod-65536 reversible RL deltas (`ZDR1`/`ZDR2`) + `zipsr-calc rl-fleet` v2, `CTRL-EPLB` `SliceGuardTable` (`zdr_layout_v3`, `12/12` TLC TLA+ checks), `ZeroDiff-Muon` `EPILOGUE=4`, and clean-room 3-perspective Red-Team hardening (`647 passed, 3 skipped, 0 failed`; `core_total_loc = 11,919 / 13,000`, `core_non_kernels_loc = 7,999 / 8,000`, `ema_engine_loc = 650`).

See [`RELEASE_NOTES_v0.2.8.6.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.6.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

### Previous Release (`v0.2.8.5`)

`v0.2.8.5` is the API & reliability de-roughening release (`core_total_loc = 11,813 / 12,200`, `core_non_kernels_loc = 7,971 / 8,000`, `NotImplementedError` sites `16 -> 7`): it adds frozen/slotted `PrecisionConfig` / `KernelConfig` / `MoEConfig` + `5` modality `profile=` presets (`Keep-7-Default` `philox_rounds=7`, `rlvr_colocated` banning `row_v_int8_m` default), fixes PyTorch `2.6` `weights_only=True` and DCP `flatten_optimizer_state_dict=True` (`param_shape` moved to `zipsr_meta["param_shapes"]`), hardens `grouping_policy` (`nn.RMSNorm`, `FSDP2` MRO unwrapping, full `diffusers` AdaLN, 2D MoE router FP32 + cautious exemption, `fp32_non_emb_2d_ratio <= 0.05` guard, Rank-0 `3`-line startup summary), adds streaming FP64 + HMT `rSVD` delta spectrum diagnostics (`rho_r`, `stable_rank`, labeled `erank_top_r` + flat-tail upper bound), adds `1x` Host RAM tail-weighted `HostPolyakEMA` (`tail_uniform` / `poly_suffix` / `inv_lr`) + Host RAM precheck, relocates `triton_delta_epilogue.py` to `runtime/kernels/`, and fixes MoE3D negative/overflow Tensor `lr` + `triton_op` `fullgraph` wrapping + `_KwMultiTensorBridge` Kahan passthrough + `lazy_exact` `state_dict()` auto-flush.

See [`RELEASE_NOTES_v0.2.8.5.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.5.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

### Previous Release (`v0.2.8.4`)

`v0.2.8.4` bundles the surgical core/EMA refactor (`394a440`: removed `_epilogue_launch.py`, relocated FP8/Target-EMA epilogue launchers to `runtime/kernels/`, stateful `ShadowAggregator` ownership shrinking `engine.py` `975 → 648` LOC, `core_total_loc = 12,134 / 13,000`), Four-Pillar features **F1–F4** (`bd1dfb3`: fail-closed MoE expert layout signature guard against `NeMo-RL #5846/#5885`, SSM/GDN/Mamba2/MoE router precision islands + `looped_tied` VLA preset, zero-scan `active_expert_mask` + `cold_wd_policy="lazy_exact"` with overflow-skip guard, and v2 `ZipSRFlatArenaKernelBackend` / safe `is_triton_pdl_safe()` ABI), and immutable `tla2tools.jar v1.7.4` CI pinning (`9/9` TLC checks). Verified on CPU (`537 passed, 3 skipped`), dual offline `mypy 2.5.0` (`101` source files), `ruff` (`189` files), and AMD RX 7800 XT ROCm `6.4` live smoke (`0` spills); live SM90+/SM100/SM120/CDNA3 silicon validation, multi-node IB/RoCE, and enterprise NVMe FDP WAF remain reserved for `v0.3.0`.

See [`RELEASE_NOTES_v0.2.8.4.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.4.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

## Documentation & Integrations

- **Architecture & Kernels**: [`docs/architecture.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/architecture.md) (quantization modes, Triton v3, `chunked_linear_cross_entropy`, `ZipSRState4Bit`, known limitations)
- **Related Work (`ReAdam`, `SparseRL-Sync`, WSD)**: [`docs/related_work.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/related_work.md)
- **Interactive Calculator & CLIs**: [VRAM & RL Fleet Calculator](https://a2o-labs.github.io/zipsr-adamw/calculator/) (`zipsr-calc rl-fleet`, `zipsr-convert`, `zipsr-export-delta`)
- **Framework Recipes**: [`examples/`](https://github.com/a2o-labs/zipsr-adamw/tree/main/examples) (`TRL`, `verl`, `Axolotl`, `LLaMA-Factory`, `CPUOffloadZipSR`, `MuonWithZipSRAux`) and [`docs/upstream_prs/verl_v1_pr.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/upstream_prs/verl_v1_pr.md)
- **Machine-Readable Summary**: [`llms.txt`](https://github.com/a2o-labs/zipsr-adamw/blob/main/llms.txt) · **HF Benchmarks**: [lngel/zipsr-adamw-benchmarks](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)

## Verification

```bash
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" pytest tests/cpu/ -v
ruff check src tests examples benchmarks scripts fuzz
python benchmarks/quickstart_synthetic.py --device cpu
```

## Citation

```bibtex
@article{kyo2026zipsradamw,
  title   = {ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection, Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels},
  author  = {Kyo, Lngel},
  journal = {arXiv preprint arXiv:2612.32866},
  year    = {2026}
}
```

Licensed under [Apache-2.0](https://github.com/a2o-labs/zipsr-adamw/blob/main/LICENSE).
