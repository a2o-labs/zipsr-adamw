<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/zipsr-hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/zipsr-hero-light.svg">
    <img alt="ZipSR-AdamW — Masterless BF16 & 4-bit Stochastic-Rounding AdamW in Triton" src="assets/zipsr-hero-dark.svg" width="680">
  </picture>
</p>

# zipsr-adamw

**Paper:** [arXiv:2612.32866](https://arxiv.org/abs/2612.32866) · **Docs & Calculator:** [a2o-labs.github.io/zipsr-adamw](https://a2o-labs.github.io/zipsr-adamw/) · **PyPI:** [zipsr-adamw](https://pypi.org/project/zipsr-adamw/) · **Benchmarks:** [HF Dataset](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)

Masterless BF16 + 4-bit stochastic-rounded AdamW optimizer (`NF4` first moment + preconditioner-space `Dyn4` second moment with block-128 scaling), Triton v3 fused kernels for CUDA and ROCm, zero-graph-break chunked linear cross-entropy, and PyTorch distributed integrations.

Licensed under Apache-2.0 (`requires-python>=3.10`, core runtime dependency: `torch>=2.4` only — no `numpy`, no `triton`, and no C++ extensions required for import or CPU execution).

## Design Summary

- **Optimizer state footprint (default `emb_state_fp32=False`, matching paper defaults)**:
  - `bf16_sr_noeco` (default): `2.0 B/p` weights (BF16 SR) + `1.0625 B/p` 4-bit state (`0.5 B/p` packed `m` + `0.5 B/p` packed `v` + `0.0625 B/p` FP32 block-128 scales) = **`3.0625 B/p`** persistent on large 2D BF16 matrices. With FP32 embeddings + 1D norms and 4-bit embedding moments (`emb_state_fp32=False`), end-to-end analytical persistent totals are **`~3.70 B/p`** on GPT-2 124M and **`~3.15 B/p`** on 3.48B LLMs (`emb_state_fp32=True` retains FP32 embedding moments, raising GPT-2 124M to `~5.90 B/p`).
  - `bf16_rtn_eco050`: `3.0625 B/p` persistent on 2D matrices (RTN weights + bounded error feedback into `m`, default `eco_ef_cap=0.15`).
  - `bf16_int8_kahan`: `4.0625 B/p` persistent on 2D matrices (adds `1.0 B/p` signed INT8 sub-ULP Kahan residual).
  - `fp32_master`: `5.0625 B/p` persistent on 2D matrices (FP32 parameters + 4-bit state).
  - Note: `build_zipsr_adamw(..., cast_2d_to_bf16=True)` casts quantized 2D+ FP32 weights to BF16 when `mode != "fp32_master"`. Calling `ZipSRAdamW` directly on FP32 parameters preserves full 23-bit mantissa precision (`WEIGHT_MODE_FP32_MASTER` per parameter). 1D parameters (`ndim < 2`), tensors with `numel < 4096`, and tensors not divisible by `128` fall back to FP32 optimizer state while preserving the configured BF16 writeback policy (SR / Kahan / ECO) on BF16 fallback tensors.
- **Cross-platform Triton v3 kernels (`zipsr_adamw.kernels.triton_v3`)**:
  - 64-bit pointer offset indexing (`int64`) avoiding signed 32-bit overflow above `2^31` elements.
  - Full 64-bit deterministic Philox-4x32 keys (`k0`, `k1`) + 64-bit byte offsets + device-resident `step` counter (`ctr2`, `ctr3`) so `capturable=True` replays stay unbiased across steps without host sync.
  - Bucketed multi-tensor eager launch (`launch_zipsr_multitensor_step` via `_mt_cache`) plus `torch._foreach_*` vectorization for FP32 1D norms.
  - Registered via `torch.library.triton_op` + `wrap_triton` (both scalar `zipsr_adamw::step_single` and zero-sync `zipsr_adamw::step_single_captured`); `maxnreg` is injected inside the op only on non-HIP CUDA devices when supported, never bypassing `triton_op`.
- **Memory-efficient loss (`zipsr_adamw.losses.chunked_ce`)**:
  - `chunked_linear_cross_entropy` (alias `chunked_lm_head_cross_entropy`) accepts `lm_head: nn.Module | torch.Tensor` and `chunk_size` / `chunk_tokens`.
  - Zero `.item()` host syncs, zero boolean indexing, and analytical softmax/softcap/z-loss backward accumulating weight gradients in-place via `addmm_` (`0` Dynamo graph breaks, compatible with `torch.compile(fullgraph=True)`).
  - Supports `shift_labels`, `n_items`, `label_smoothing`, `logit_softcapping`, `logit_scale_multiply`, `logit_scale_divide`, `z_loss`/`z_loss_weight`, adaptive `target_mb`, BF16-hidden + FP32-head alignment, and safe all-ignored wrapped-module fallback with a `requires_grad=True` anchor.
- **Parameter grouping (`zipsr_adamw.grouping`, `zipsr_adamw.core.grouping_policy`)**:
  - Exact dot-separated segment matching for `DEFAULT_EXEMPT_CAUTIOUS_PATTERNS` (`lm_head`, embeddings, `router`, `mlp.gate`, `gate`) so MoE `mlp.gate` is exempted while dense SwiGLU `mlp.gate_proj` remains masked.
  - Promotes `nn.Embedding`, norm layers, and direct positional/cls `nn.Parameter` attributes (`pos_embed`, `cls_token`) to FP32.
  - Custom data-only architecture profiles register in `<= 5` lines:
    ```python
    from zipsr_adamw import ArchProfile, register_arch_profile
    register_arch_profile(ArchProfile(name="my_arch", modality_fp32_tokens=("sensor_proj",)))
    ```
- **Distributed & framework integrations**:
  - `ZipSRState4Bit` (`TorchAOBaseTensor` when `torchao` is installed, else pure `torch.Tensor` subclass) with arbitrary same-numel `view`/`_unsafe_view`, `empty_like`, `new_empty`, `cat`, lossless block-128-aligned `dim=0` slicing, and explicit lossy dequant-slice-requant fallback for `dim!=0` (`Shard(1)` TP).
  - `DDPTransientFP32GradController` using `bucket.gradients()`, active-parameter tracking (keeping unused params `grad=None` with zero decay), CUDA async event recording/waiting, and missing-bucket rank-sync failure checks.
  - Adapters for TorchTitan (`state_format="auto"`, `match_titan_param_group` returning split groups, zero-step `init_optim_state`), Accelerate (`AccelerateZipSRBridge`), Hugging Face Trainer (`optimizers=(make_zipsr_factory(model, ...), None)`), LLaMA-Factory (`ZipSRTrainerMixin`), and Axolotl (custom plugin registration template).

## v0.2 Preview Features

### Pinned Host Offload (`CPUOffloadZipSR`)

Keep 4-bit optimizer states persistently in host CPU RAM (pinned with double-buffered async H2D/D2H streams on CUDA/ROCm; zero-copy synchronous passthrough on CPU) while holding only weights + activations on device:

```python
from zipsr_adamw import CPUOffloadZipSR, build_zipsr_adamw

bundle = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=1e-3)
opt = CPUOffloadZipSR(bundle.optimizer, pin_memory=True, double_buffer=True)
loss.backward()
opt.step()
opt.zero_grad(set_to_none=True)
print(opt.report_device_vs_host_bytes())
```

### Muon + ZipSR Auxiliary (`MuonWithZipSRAux`)

Route hidden 2D matrices (including dense SwiGLU `mlp.gate_proj`) to Muon (external `muon_optimizer` or built-in 5-step Newton-Schulz orthogonalization) and embeddings, `lm_head`, `router`/`mlp.gate`, and 1D norms/biases to `ZipSRAdamW` (`emb_state_fp32=False`, `cautious_2d_only=True`):

```python
from zipsr_adamw import MuonWithZipSRAux

opt = MuonWithZipSRAux(model, muon_lr=0.02, aux_lr=3e-4, weight_decay=0.1)
loss.backward()
opt.step()
opt.zero_grad(set_to_none=True)
```

## What's New in v0.2.6 – v0.2.8.post1

- **vLLM `v0.35.0` & SGLang `v1.0.1` Compatibility (`v0.2.8.post1`)**: Fixed `pack_flattened_bucket_payloads` to serialize `{"flattened_tensor", "metadata"}` dicts with per-rank lists (`num_ranks`, `per_rank_list`, `#48657`), added `ZipSRFlattenedTensorBucket(..., sglang_byte_numel=...)` + `to_sglang_metadata()`, added pure-tensor SGLang delta pairs (`__zipsr_idx` / `__zipsr_val_xor` / `__zipsr_val_ow` via `encode_sglang_sparse_named_tensors`), updated `ZipSRWeightSync` for SGLang `named_tensors` + `begin/end_weight_update`, `PyNcclCommunicator` wrapping, and vLLM `WeightTransferEngine` duck protocol, and added `ZipSRSparseWeightPatch` / `build_vllm_sparse_weight_patches` plus `use_load_plan`, `AITER`/`EPLB`/`ONLINE_QUANT` guards in `check_sparse_plannable`. Added Python `3.14` classifier. See [`RELEASE_NOTES_v0.2.8.post1.md`](RELEASE_NOTES_v0.2.8.post1.md).

- **Capturable Multi-Tensor CUDA Graph Fusion (`v0.2.8`)**: Eligible `capturable=True` 4-bit params now coalesce into `_zipsr_mt_cap_prep_kernel` + `zipsr_multitensor_shell_kernel` with `O(1)` uniform indexing (`UNIFORM_CTAS_PER_TENSOR`), collapsing `64×1024×1024` graphs from `704 → 2` optimizer kernel launches (`5,908.9 → 1,986.8 µs`, **`2.974×`** cold L2 on RX 7800 XT ROCm `6.4`; `489.5/491.6 µs` single-tensor `8192×8192` on Modal B200, `751.6/753.7 µs` RTX 5070 Ti) and adding `benchmarks/bench_blackwell_mt_cudagraph.py`. Defaults stay `num_warps=1`, `DEFAULT_PHILOX_ROUNDS=7`, `m_codebook="nf4"`.
- **Opt-In `dyn_signed`, `EPILOGUE_DIRTY_XOR_DELTA = 4`, & Plugin ABI (`v0.2.8`)**: Added opt-in signed dynamic first-moment codebook (`m_codebook="dyn_signed"`), single-pass `EPILOGUE=4` dirty/XOR emission (`0 B/p` snapshot, `0` spills, `zstd -1` XOR ratio `0.35–0.48` vs OVERWRITE `0.78`), zero-fork vLLM/SGLang bridges with vectorized `_coalesce_name_patches` and `30.0 s` `zstd` CLI timeout, plus `ZipSRKernelBackend` / `ZipSRMultiTensorKernelBackend` (`STATE_LAYOUT_CONTRACT`, `use_cautious`, `m_nf4_sr`, `cautious_semantics`, `state_layout_contract`).
- **Path A `ZipSR-FDP` PyTorch DCP `io_uring` `O_DIRECT` + `9/9` TLC (`v0.2.8`)**: Pure-Python Linux `x86_64` `io_uring` `O_DIRECT` wrapper (`F_SET_RW_HINT` + Linux `>=6.16` `sqe->write_stream`) and zero-fork DCP `StorageWriter`/`StorageReader` with strict pure-JSON `.metadata` (`schema="zipsr.fdp.dcp.v1"`, zero `pickle`), anti-ZipSlip confinement, bounded streaming reads, and generation-stamped crash-safe commits. Live Linux `6.18.37` NVMe (`256M` params, `ext4`): **`216.982 ms` (`3.7887 GB/s`, `2.225×` vs ZipSR POSIX, `8.617×` vs FP32 POSIX)**. `formal/check_tla.sh` passes **`9/9` TLC checks** (`2` proofs + `7` negative controls). See [`RELEASE_NOTES_v0.2.8.md`](RELEASE_NOTES_v0.2.8.md).
- **Peak-Alloc Fix, RL Fleet Sizer & Refactor (`v0.2.6 – v0.2.7`)**: Unified Triton math core (`-52.8%` kernel LOC), `14` curated `__all__` exports, OpenSSF `10/10` SHA-pinned workflows, `_mt_cache` stale-grad release (`-2.18 GiB` @ `1.5B` RX 7800 XT), zero-`torch` `zipsr-calc rl-fleet`, and 16-slot `ZipSRMonitor`.

## What's New in v0.2.3 – v0.2.5

- **3-Domain Real-Model Benchmarks (`v0.2.5`)**:
  - **LLM (`Qwen/Qwen3.5-4B`, SM120)**: `73.474 -> 34.678 GiB` alloc (`39.031 GiB` resv), `31.335 -> 4.150 GiB` opt (`7.55x`), `497.25 ms` (fastest vs LoRA `r=16` `532.71 ms`); `HostAnchorW0 + WiSE-FT α=0.7` hits `0.16807` target NLL with `1.74x` less forgetting; `zipsr-export-delta` emits `58.24 MB` PEFT LoRA `r=16`.
  - **Diffusion (`FLUX.1-schnell` `11.89B`, SM120, `imagenette2-320`)**: `FP32+GPU EMA` and `bnb 8-bit+GPU EMA` both OOM on `96GB`; `ZipSR + 0 B GPU Host EDM2 EMA` fits `81.928 GiB` alloc (`0.46927` val flow MSE, best of all arms) and exports `356.76 MB` diffusers / `356.80 MB` ComfyUI LoRA (`2.00x` smaller than native `713.36 MB`).
  - **Robotics (`LeRobot DiffusionPolicy` `76.07M`, `94.57%` Conv1d, RX 7800 XT ROCm `6.4`, 3-arm PushT)**: `zipsr_bf16_int8_kahan` cuts opt state `3.79x` (`580.34 -> 153.12 MiB`), ties FP32 `2/50` success (`0/50` BF16 RTN), `0.6811` avg max reward (`2.55x` RTN), and `110.19` avg sum reward (beats FP32 `107.97`).
- **`@ValsAI` Hardening & 3-Red-Team Remediation (`v0.2.5`)**: FLUX FP32 over-promotion cut from `42.6%` to `0.371%`, `canonicalize_signed_zero=True` FNV-1a-64 default, strict `< FP32_MAX` & product-overflow fail-closed guards (incl. scratch `amax_buf` preservation), zero-LR Kahan bit-exact no-op (`decay == 1.0`), `HostAnchorW0` `skip_cold_experts=True` + cross-device/dual-paged Kahan + `wise_ft_blend` flush/LRU invalidation, `preset="moe_agent_posttrain"`, `qwen3.5-4b` + `qwen3.6-35b-a3b` calculator specs, and `16/16` Red-Team P1s closed. See [`RELEASE_NOTES_v0.2.5.md`](RELEASE_NOTES_v0.2.5.md).
- **`zipsr-export-delta` CLI (`v0.2.4`)**: Train 100% full-parameter models with zero low-rank bottleneck, then export standard `peft-lora` (`vLLM MaxLoRARanks` guard), `diffusers-lora`, `comfyui-lora`, `bitdelta` (`0.125 B/p` packed sign + FP32 scale), `lora-sparse`, or lossless 0-ULP `.zdelta` (`ulp-diff`).
- **Zero-VRAM Anti-Forgetting (`v0.2.4`)**: `HostAnchorW0` (`0 B` GPU VRAM, BF16 or `nf4_block128` in CPU RAM) + `wise_ft_blend` (antipodal-safe SLERP/linear) + `preset="sft_low_forget"`.
- **One-Line Fast Full-FT (`v0.2.4`)**: `enable_fast_full_ft()` combines `chunked_ce`, stream-safe `activation_offload_context`, lazy `Liger-Kernel` probing (CE conflict guard), `LayerPagedZipSR.for_consumer_gpu()` (fail-closed `85% MemAvailable`), and optional `HostAnchorW0` / `HostPolyakEMA`.
- **Multimodal, DiT, World Model & VLA (`v0.2.3`)**: `ParamOverrideRule` / `lr_rules`, `unfreeze_module_for_zipsr()`, `53` verified modality tokens (`AdaLayerNorm*`, `action_head`, `FLUX.2` modulation), size-gated dense Conv (`>= 65536`), clean-room `HostEDM2MultiEMA` (`0 B` GPU VRAM), fused Triton GPU Target-Encoder EMA (`0` spills `gfx1101`/`SM80`), `diffusers`/`lerobot`/`llamafactory`/`ms_swift` adapters, and `6` domain presets.

## Related Work Distinction (`ReAdam`, `arXiv:2612.29311`)

*ReAdam* (Prabhu et al., `arXiv:2612.29311`, MIT) compresses **optimizer state only** via coordinate-wise gradient scale (Adafactor rank-1 FP32 row/column scales $S_t$), 8-bit dynamic fallback for 1D tensors, and blockless 4-bit hybrid log-linear normalized state $U_t \in [-1, 1]$ (`~0.50 B/p` state), while **retaining FP32/AMP master weights** with RTN casts (`~4.50–6.50 B/p` total) and applying Philox-4x32-10 stochastic rounding solely to the 4-bit state $U_t$ (no weight BF16-SR, no Triton/ROCm/XPU kernels, no single-pass FP8/MXFP8 epilogue, no FSDP2/HSDP/DCP patrol, and analytical metadata estimates rather than measured MoE training). By contrast, **ZipSR-AdamW** eliminates the FP32 master copy completely (`~3.06 B/p` total in `bf16_sr_noeco`, `~4.06 B/p` in `bf16_int8_kahan`), applying unbiased Philox-4x32 stochastic rounding directly to BF16 weights alongside Triton v3 CUDA/ROCm kernels, single-pass FP8/MXFP8 epilogues, FSDP2/HSDP/DCP support, and measured MoE/RLVR training.

## Quick Install

```bash
# Core (CPU / pure PyTorch)
pip install zipsr-adamw

# Optional GPU Triton kernels (CUDA ONLY; see ROCm warning below)
pip install "zipsr-adamw[triton]"

# Optional dev tools / HF integrations / torchao subclass
pip install "zipsr-adamw[dev]"
pip install "zipsr-adamw[bench]"
pip install "zipsr-adamw[scaling]"
```

> **ROCm & Intel XPU Warning**: On AMD ROCm systems, **do NOT** run `pip install "zipsr-adamw[triton]"`; PyPI `triton>=3.0` can overwrite `pytorch-triton-rocm`. Use the Triton wheel bundled with your ROCm PyTorch installation. On Intel XPU with PyTorch `>=2.10+xpu`, use `triton-xpu` from the PyTorch `/whl/xpu` index (not legacy `pytorch-triton-xpu`).

## What's New in `v0.2.2` GA (`emb_state_mode="row_v_int8_m"` + `preset="rlvr"` + Hardening)

> **Release Status (`v0.2.2` GA)**: Closes all `12/12` `redteam-v022-inc` audit items (`RT022-01..12`), all `5/5` live AMD RX 7800 XT defects caught on `v0.2.2.dev0`, and productizes **`emb_state_mode="row_v_int8_m"`** (alias `"row_v_fp32_m_int8"`) + one-line **`preset="rlvr"`** via the dedicated kernel `zipsr_adamw.kernels.triton_emb_rowv`. See `RELEASE_NOTES_v0.2.2.md` for full closure tables and details.
> - **Low-memory RLVR embeddings (`emb_state_mode="row_v_int8_m"`)**: Row-level FP32 `v_row` (`4/d B/p`) + block-128 symmetric INT8 RTN `m` (`1.03125 B/p`) stored under collision-free Schema v2 keys (`v_row`, `m_q_i8`, `m_scale_i8`), optional backward-compatible `emb_state_mode` metadata, safe 64-bit indexing for `>2.14B`-elem vocab tables, and zero-`.item()` `step_ptr` + finite/positive `lr_scale` early-return guard.
> - **One-line `preset="rlvr"`**: Available on `build_zipsr_adamw`, `ZipSRTRLConfig`, `build_verl_tier0_config`, and `ZipSRVerlAdamW` (`mode="bf16_int8_kahan"`, `use_cautious=False`, `emb_state_mode="row_v_int8_m"`, overridable per argument).

```python
from zipsr_adamw import build_zipsr_adamw

bundle = build_zipsr_adamw(model, preset="rlvr", lr=5e-6)
```

### Verified `google/gemma-4-E2B-it` 7-Arm Matched-Seed RLVR (GRPO)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`torch 2.14.1+cu130`, `seed=42`, `40` steps, `G=4`, `lr=5e-6`, `beta_kl=0.01`, `GSM8K dev_100` base `64%`, `2,751,463,424` detached embedding params, `softcap=30.0`, `nf=0`):

| Optimizer Arm | GSM8K `dev_100` | Δ pp | Reward (`f10→l10`) | Opt GiB | Emb B/p | Eff B/p | Total Resv GiB | `opt_ms` | `w_dL2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp32_adamw_fused` | **89%** | +25 | `0.3312 → 0.6813` | `34.486` | `8.000` | `12.000` | `93.746` | `89.79` | `1.426` |
| `zipsr_kahan_emb_rowv_m8_nocaut` (**`preset="rlvr"`**) | **85%** | +21 | `0.3125 → 0.5750` | **`6.252`** (`5.52×`) | **`1.032`** | `4.639` | `68.725` (`-25.02`) | **`48.39`** (`1.86×`) | `1.106` |
| `zipsr_kahan_v030` | `83%` | +19 | `0.3063 → 0.4000` | `6.330` | `1.063` | `4.657` | `74.582` | `45.55` | `1.141` |
| `zipsr_kahan_emb_rowv_m8` | `82%` | +18 | `0.3187 → 0.4375` | `6.252` | `1.032` | `4.639` | `66.750` | `50.33` | `1.172` |
| `zipsr_sr_emb_rowv_m8` | `80%` | +16 | `0.3312 → 0.5750` | `4.504` | `1.032` | `4.234` | `60.639` | `47.50` | `3.587` |
| `zipsr_adamw_v030` | `80%` | +16 | `0.2812 → 0.5062` | `4.582` | `1.063` | `4.252` | `73.273` | `42.61` | `3.539` |
| `bf16_rtn_adamw` | `74%` | +10 | `0.2875 → 0.3500` | `34.486` | `8.000` | `10.000` | `71.168` | `225.10` | `0.246` |

## Prior Release: `v0.2.1` GA (`Stage 0` + Single-Node/2-Rank `M3.1`–`M3.4` Preview)

> **Release Status (`v0.2.1` GA)**: Relabeled from `0.3.0.dev4` / `0.3.0rc1` receipt provenance after closing all `10/10` `redteam-v021` blockers (`RT021-01..10`). Ships `Stage 0` + experimental single-node/2-rank-certified `M3.1`–`M3.4` preview APIs + Gemma-4 RLVR + 124M `Emb32` benchmarks; reserves `v0.3.0` for multi-node 16–32 GPU IB NDR (`3.2 Tbps`) / RoCE `M3.5` validation. See `RELEASE_NOTES_v0.2.1.md` for full tables and provenance notes.
> - **`Stage 0` (`RT20-20`)**: Unified `_dtensor.py`, modular `optim.py` (`843 L`) / `kernels/triton_v3.py` (`732 L`), single-source calculator (`zipsr-calc --check-html-sync`).
> - **`M3.1` Preview (`triton_fp8_epilogue.py`, `integrations/fp8_cache.py`)**: Single-pass BF16-SR + FP8/MXFP8 epilogue cache (`mxfp8_ue8m0_rowwise`/`dual`, `fp8_rowwise`/`tensorwise`), `torchao` `RCEIL` bit-exact (`0 mm`), `delayed_scale_deq_max=2000.0`, `lm_head` excluded, single-GPU fail-closed (`allow_shadow_cache=True` opt-in).
> - **`M3.2` Preview (`distributed/async_dcp.py`)**: Non-blocking pinned-slab Async DCP, persistent per-device `d2h_stream`, H2 fence on `step()` & `step_single_param()`, dedicated `gloo` `_ckpt_pg`, and `ema_grad_norm`-safe `N → N-k` elastic shrink (incl. 2D TP `Shard(1)`).
> - **`M3.3` Preview (`distributed/mesh4d.py`, `distributed/replica_patrol.py`)**: 4D `[E,2,F,D]` MoE, collective-safe `clip_grad_norm_4d_mesh`, and `HSDPReplicaHashPatrol` (`SplitMix64` XOR, `dp_rep_src0=None`, FP8 invalidation).
> - **`M3.4` Preview (`monitor.py`, `kernels/triton_moe3d.py`)**: Zero-sync `8 KB` GPU ring `ZipSRMonitor` + `triton_moe3d` `capturable=True` `custom_op` (200-step CUDAGraph & HIPGraph PASS).
> - **RLVR & Tail-Averaging**: `chunked_per_token_logps_and_entropy(..., logit_softcapping=...)` and `HostPolyakEMA(..., restore_row_rms=False)`.
> - **Gemma-4-E2B-it 4-Arm RLVR (GSM8K `dev_100`, base `64.0%`)**: `fp32_adamw_fused` `89.0%` (`12.0 B/p`, `89.8 ms`), **`zipsr_kahan` `83.0%` (`4.657 B/p`, `45.6 ms` = `1.97×`, `w_dL2 3.10×` lower than SR)**, `zipsr_sr` `80.0%` (`4.252 B/p`, `42.6 ms` = `2.11×`), `bf16_rtn` `74.0%` (`10.0 B/p`, `98.8%` weights frozen).
> - **RX 7800 XT Default `Emb32` `opt.step()`**: **`3.71 ms` vs `8.75 ms` (`2.359×`)**, `0.89` vs `2.05 GiB`.
> - **124M From-Scratch `Emb32=True` 4k (`2.10B` tok, G4 SM120, `emb_state_fp32=False`)**: `raw` `val=3.5221 / LAMBADA PPL=140.31` → `ema99_rmst_fp32` **`val=3.5102 / PPL=128.80`** → `polyak_rmst_fp32` **`PPL=125.81 (-14.49 PPL, -4.36 from RMS-T alone)`** (`0 B` GPU VRAM, `0` nonfinite; honestly remains above legacy L4 4k raw `3.514691 / 118.7234` + RX 7800 XT tail-500s `HostPolyakEMA` resume `3.507267 / 115.1476` & FP32 `109.22` with 4-bit embedding moments).

## Prior Release: `v0.2.0` GA (`M2.1`–`M2.6`)

> **Release Status (`v0.2.0` GA)**: Built cleanly on top of `v0.1.3` GA. Adds:
> - **`M2.6` (`LayerPagedZipSR` + `ZipSRHostOptimizer` MegaTrain Orthogonal Plugin)**: `src/zipsr_adamw/distributed/layer_pager.py` (`estimate_megatrain_vs_zipsr_host_ram()` + `LayerPagedZipSR` streaming transformer layers from 4KB-aligned host slabs with deferred updates, `use_reentrant=False|True` checkpointing, eval safety, `assign=True` & DDP guards) and duck-typed `src/zipsr_adamw/integrations/megatrain.py` (`ZipSRHostOptimizer` + `attach_zipsr_to_megatrain()` replacing `12.0 B/p` FP32 CPU master + AdamW with `3.0625 B/p` masterless BF16 + 4-bit host state, turning `176 GB` host RAM from `14B OOM` into `50B+`; zero eager `infinity`/`megatrain` deps). See `docs/upstream_prs/megatrain_pr.md`.
> - **`M2.1` (`ExpertPagedZipSR(page_mode="weights_and_states")`)**: reversible `attach_dual_paged_moe_hooks` relocating 3D/4D `is_moe_grouped` expert weights to 4096-byte aligned pinned host memory (BF16 cold-weight default preserving exact `theta_t == q_t` masterless SR; `fp8_e4m3` disabled), router-aware `_PagedMoEExpertsFn` with zero saved weights in `ctx`, `grad_ckpt=True` single-layer double-forward reuse (`<= 1` pinned layer), spare-VRAM `ExpertLRUCache`, `grad_accum`-amortized sparse paging, cold-expert bit-exact `Lazy-Step`, and `state_dict`/`load_state_dict` hooks substituting full `[E, *inner]` tensors.
> - **`M2.4` (`zipsr-calc` CLI + Static Calculator + Live-Main PR Packages)**: `src/zipsr_adamw/cli/calc.py` (`[project.scripts] zipsr-calc`), zero-CDN `docs/calculator/index.html`, and live-main-compliant `docs/upstream_prs/{axolotl_pr,hf_trl_issue_and_pr,pytorch_ao_rfc,verl_v1_pr}.md`.
> - **`M2.2` (`zipsr-convert` CLI)**: bidirectional `from-adamw`, `from-bnb`, `from-torchao`, `to-adamw`, and `export-hf` (pure-PyTorch `bitsandbytes` / `torchao` zero-omitting-qmap dequant, deterministic NF4 & sqrt-preconditioner Dyn4 RTN, exact `step` preservation, `kahan_i8` residual folding, tied-weight dedup, soft `safetensors` import, `--streaming`, `--dry-run`, `--verify`).
> - **`M2.5` (`MuonWithZipSRAux` `int8_block128` + BF16 SR, opt-in)**: row-wise block-128 symmetric INT8 RTN momentum (`3.03125 B/p` 2D trunk; `muon_momentum_mode="fp32"` remains default until GPU `KILL-MM-2` `< +0.025` clears), Philox-7 BF16 SR weight writeback, `DTensor` `Shard(0)` wrapping, `e8m0` opt-in knob, `moonlight` LR scaling, and `zipsr_muon_meta` validation. Strictly zero 4-bit Muon momentum (`NEG-MM-01`) and standard quintic Newton-Schulz only (`GINV-01`).
> - **`M2.3` (`ZipSRWeightSync` in `zipsr_adamw.integrations.rlvr_sync`)**: lazy zero-copy BF16 weight push for `vLLM V1` / `SGLang` (`colocate_ipc` & `nccl_bucketed`), unbiased Philox-7 `sr_cast_fp32_to_bf16` for promoted FP32 `Emb32`/`LN32` (`~14–15%` on 152k-vocab models), tied `lm_head` dedup, FSDP2 layerwise unshard/reshard, and fused/per-expert 3D MoE weight mapping.

## Prior Release: `v0.1.3` GA

> **Release Status (`v0.1.3` GA)**: `v0.1.3` resolves all 16 `redteam-v013` findings (`RT13-01 .. RT13-16`), adds the 4096-byte aligned contiguous pinned slab pool (`_AlignedSlabPool`) for `CPUOffloadZipSR` / `ExpertPagedZipSR` with ring-buffered async D2H writeback, changes `HostPolyakEMA` default to `update_every=10` (alias `update_interval`), and adds `benchmarks/bsz_crossover_bench.py` (with Blackwell SM120 crossover measurements below). `Eigen-SWA` is not included in this release.

- **Graduated `v0.1.3` Moat Pillars & Public Top-Level API**:
  - `HostPolyakEMA`: strict `0 B` GPU VRAM pinned-host FP32 EMA / Polyak window / SWA averager with default **`update_every=10`** (`update_interval` alias, amortizing host D2H sync wait `~10x` on `3B+` models), CPU-mirror `DTensor` DCP adapter (`as_dcp_stateful()` with fixed-slot stacked `[window_size, *shape]` `window_bufs` + `window_valid_len` for `2->2` / `2->1` real `dcp.save`/`dcp.load`), partial-swap rollback in `swap_for_eval()`, `close()`-in-swap guard, `_slot_free` deadlock guard, validated `load_state_dict()`, non-finite chunk skip, and `step=` deduplication.
  - Coalesced-128 `triton_moe3d` grouped-expert kernel + `ExpertPagedZipSR` (default `expert_chunked_3d=True`, `page_mode="states_only"`): 4096-byte aligned contiguous `_AlignedSlabPool` with ring-buffered async D2H writeback (no per-parameter blocking `ev_d2h.synchronize()`), `prefetch_param()` / `flush_async()` / `clear_staging_cache()`, explicit `device_slab_bytes` / `host_slab_bytes` reporting, `torch.optim.Optimizer` inheritance (`LRScheduler` & `get_optimizer_state_dict` compatible), CPU-mirror `DTensor` state wrapping, `NaN`/`+Inf` `lr_scale` guards, `E=0`/`lr_scale=0` step parity, expanded `moe` / `expert_*` / `experts_*` grouping, and `0`-match `UserWarning`.
  - `FSDP2StepInBackwardController` (graduated public API alongside `ZeroSyncInBackwardClipper` and `validate_or_rescale_ema_norm_for_world_size()`): zero-collective analytical `_should_use_fp32_state` (no uneven-shard hangs, topology-invariant `2->4` DCP resharding), `DTensor`-wrapped MoE3D & `kahan_i8` under both `state_format="packed"` and `"subclass"`, deferred `ZipSRFSDP2LMHead.unsharded_context()` supporting multi-loss sequential & post-exit `.backward()`, `_awaiting_finish_step` guard, per-param `Shard(0)` HSDP `ema_world_size`, IEEE-754 zero-ULP `NaN` hold in `_clip_ema_norm`, and double-rescale guard.
  - Hybrid-SSM / Conv / `LFM2.5` grouping hardening: `_is_conv_param_name` keeps 1D/squeezed-2D conv kernels and `*_conv1d` depthwise weights FP32 + cautious-exempt while restoring 2D `conv.in_proj`/`out_proj` to 4-bit; 2D Mamba-1 / Jamba `A_log` & `dt_bias` stay FP32 + `wd=0.0` + exempt; `p._zipsr_name` is attached automatically; `split_zipsr_named_params` and `is_moe_grouped_tensor` are exported at top level.
- **Verified Real-Hardware Evidence (pre-`rc2` baseline runs)**:
  - **AMD RX 7800 XT (124M `4,000s` / `2.1B` tok)**: tail-stage `HostPolyakEMA` (`0.00 GiB` GPU VRAM delta, `-0.013%` steady overhead) reduced `LAMBADA PPL` **`120.5262 -> 115.1476` (`-5.38`)**, `FineWeb val_loss` `3.516295 -> 3.507267`, `4-bench macro_acc` **`0.385025` vs FP32 AdamW `0.381347`**, BF16-rounded Polyak `115.1918` (preserves nearly 100% of gain).
  - **NVIDIA RTX PRO 6000 Blackwell SM120**: `MiniCPM5-15B-A2.5B` default `ExpertPagedZipSR` (`62.47%` cold-expert skip, `gpu_state_bytes=0`, loss `11.21 -> 6.53`); `LFM2.5-24B-A2B` `step_in_backward` + conv fix (`503.5M -> 184.3K` FP32 conv params, `~3.49 GB` optimizer state saved, `48.65 / 50.90 GiB` peak, loss `11.80 -> 1.78`, `32.04%` cold skip).
  - **Kaggle `2xT4` NCCL**: `v0.2.0.dev5` code parity certified `GO` (2-rank FSDP2 `HostPolyakEMA` `shadows_all_cpu=true`, `0 B` CUDA delta, DCP `2->2` & `2->1` `0.0` diff).
- **Operational Guidance (`3B+` models & `NaN` fusing)**:
  - `HostPolyakEMA` now defaults to **`update_every=10`** (`update_interval` alias) and warns on `>=2 GiB` accelerator models if `update_every=1` is passed (on `4.17B` `Nanbeige4.3-3B` at `update_every=1`, synchronous wait added `540.6 ms/step` on G4; interval updates amortize host D2H + CPU FP32 accumulation cost `~10x–50x` while preserving `0 B` GPU VRAM).
  - Automatic `NaN` step-fusing (`lr_scale=0.0` protecting `m_scale`/`v_scale` from `torch.clamp(NaN, ...)` propagation) requires `ZipsrEmb32StepController` or `FSDP2StepInBackwardController`; raw `ZipSRAdamW.step()` does not filter non-finite gradients automatically.
- **Wave A & Framework Integration Hardening**:
  - `MuonWithZipSRAux` supports LoRA-only / pure-2D models (`aux_optimizer=None`), routes `lora_a`/`lora_b`/`a_log`/`dt_bias` to aux, warns on mixed-dtype promotion (`promote_dtypes` kwarg), exposes unified `{"state", "param_groups"}` in `state_dict()`, routes `add_param_group()` cleanly, and honors `load_hparams=False` + `muon_kind` checks.
  - `match_titan_param_group` passes `promote_dtypes=False`, `emb_state_fp32`, and `block_size`; `ZipSRTitanOptimizer` allows Intel `xpu`; `ZipSRVerlAdamW` warns on mixed-dtype promotion; `ZipSRAxolotlPlugin` & `ZipSRTRLConfig` auto-select `ExpertPagedZipSR` when offloading with `expert_chunked_3d=True`.

## Small-Batch vs. Large-Batch Crossover

Run `python benchmarks/bsz_crossover_bench.py --preset 3.5b` (or `6.7b`) to measure both regimes:

- **Small-to-medium micro-batch (`BS = 1..4`, SFT / RLVR / local 16–24 GB GPUs)**: ZipSR-AdamW wins on low step latency and zero PCIe streaming tax (`3.15–3.23 B/p` resident vs `12–16 B/p` for FP32-master AdamW).
- **Large micro-batch (`BS = 16..64`, pretraining / high-VRAM GPUs)**: the saved `~9 B/p` optimizer memory can be traded for larger micro-batches, longer sequence lengths, or disabling `+33%` activation recomputation (`grad_ckpt=False`).

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`94.97 GiB` usable, `seq_len=1024`, `zipsr-adamw 0.1.3rc1`, `torch 2.14.1+cu130`, `triton 3.8.0`):

| Model (`n_params`) | `BS` | `grad_ckpt` | `AdamW(fused)` (`12.00 B/p`, `tok/s` / `GiB` / `opt`) | `ZipSRAdamW` (`3.11–3.13 B/p`, `tok/s` / `GiB` / `opt`) | End-to-End Delta |
| --- | ---: | :---: | :---: | :---: | :--- |
| ModernLlama 3.48B (`3.02B`) | 1 | `False` | `6,017.7` / `51.10 GiB` / `57.59 ms` | **`9,956.3`** / **`23.56 GiB`** / `19.20 ms` | **`1.65x`**, `-27.54 GiB` (`opt 3.00x`) |
| ModernLlama 3.48B (`3.02B`) | 4 | `False` | `10,354.6` / `62.26 GiB` / `57.56 ms` | **`12,808.9`** / **`34.47 GiB`** / `19.22 ms` | **`1.24x`**, `-27.79 GiB` |
| ModernLlama 3.48B (`3.02B`) | 16 | `False` | `OOM` | **`12,751.3`** / `90.78 GiB` / `19.24 ms` | **`+31.6%`** vs `AdamW ckpt=True bs=16` |
| ModernLlama 3.48B (`3.02B`) | 64 | `False` | `OOM` (skipped) | `OOM` | — |
| ModernLlama 3.48B (`3.02B`) | 1 | `True` | `5,107.0` / `46.52 GiB` / `57.55 ms` | **`8,373.0`** / **`20.57 GiB`** / `19.17 ms` | **`1.64x`**, `-25.95 GiB` |
| ModernLlama 3.48B (`3.02B`) | 4 | `True` | `8,569.0` / `47.50 GiB` / `57.55 ms` | **`10,541.1`** / **`22.05 GiB`** / `19.20 ms` | **`1.23x`**, `-25.45 GiB` |
| ModernLlama 3.48B (`3.02B`) | 16 | `True` | `9,689.6` / `49.25 GiB` / `57.53 ms` | **`10,332.2`** / **`29.90 GiB`** / `19.24 ms` | **`1.07x`**, `-19.35 GiB` |
| ModernLlama 3.48B (`3.02B`) | 64 | `True` | `10,332.2` / `80.94 GiB` / `57.54 ms` | **`10,668.9`** / **`58.48 GiB`** / `19.31 ms` | **`+3.3%`**, `-22.46 GiB` (`opt 2.98x`) |
| ModernLlama 6.74B (`5.93B`) | 1 | `False` | `3,412.3` / `92.09 GiB` / `113.25 ms` | **`5,957.3`** / **`46.53 GiB`** / `37.27 ms` | **`1.75x`**, `-45.56 GiB` (`opt 3.04x`) |
| ModernLlama 6.74B (`5.93B`) | 4 | `False` | `OOM` | **`7,316.0`** / **`58.24 GiB`** / `37.28 ms` | **`+31.2%`** vs `AdamW ckpt=True bs=16` (`-35.36 GiB`) |
| ModernLlama 6.74B (`5.93B`) | 16 | `False` | `OOM` (skipped) | `OOM` | — |
| ModernLlama 6.74B (`5.93B`) | 64 | `False` | `OOM` (skipped) | `OOM` (skipped) | — |
| ModernLlama 6.74B (`5.93B`) | 1 | `True` | `2,861.0` / `91.70 GiB` / `113.22 ms` | **`4,984.4`** / **`40.19 GiB`** / `37.25 ms` | **`1.74x`**, `-51.50 GiB` |
| ModernLlama 6.74B (`5.93B`) | 4 | `True` | `4,780.9` / `90.64 GiB` / `113.24 ms` | **`5,988.7`** / **`40.53 GiB`** / `37.28 ms` | **`1.25x`**, `-50.11 GiB` |
| ModernLlama 6.74B (`5.93B`) | 16 | `True` | `5,577.5` / `93.59 GiB` / `113.23 ms` | **`5,958.2`** / **`54.23 GiB`** / `37.45 ms` | **`1.07x`**, `-39.36 GiB` |
| ModernLlama 6.74B (`5.93B`) | 64 | `True` | `OOM` | **`6,038.7`** / `93.94 GiB` / `37.42 ms` | Only arm fitting `bs=64` |

*(Note: `torchao 4-bit` was not part of this two-arm Blackwell crossover sweep; exact `n_params` are tied-head configurations `3,015,355,392` and `5,933,109,248`.)*

## Prior Highlights (`v0.1.1`)

- **ROCm RDNA3/4 & CDNA3 + Intel `torch.xpu` Backend Profiles**: Hardware-aware Triton v3 launch defaults (`num_warps=1`, `num_stages=1`, `waves_per_eu=2` strictly on `IS_HIP`, `blocks_per_program_mt=4`, uncapped `mt_max_numel`), explicit `LUT_CACHE_MOD=".ca"` preserved across CUDA/ROCm/XPU (avoiding `triton-xpu` `.cg` bypass), scalar 64-bit SGPR block bases + `_philox4x32_scalar_hi`, and race-free `_mt_cache` LRU (`128` entries, stream-keyed).
- **Verified Hardware Gains (`v0.1.1`)**:
  - **AMD RX 7800 XT (ROCm 6.4, pure default settings, `0` register spills)**: `GPT-2 124M` **`2.52x`** (`3.59 ms` vs `9.05 ms` `AdamW(fused)`, `0.75 GiB` alloc) and `ModernLlama 125M` **`2.41x`** (`3.89 ms` vs `9.36 ms`, `0.74 GiB` alloc), up from `0.78x` / `0.83x` in `v0.1.0`; `2/2` GPU pytest PASS, `emb_fp32_numel=0`, `40`-group LLRD `0` thrashing.
  - **NVIDIA `2x Tesla T4` (CUDA 13.0 NCCL)**: `2/2` GPU pytest PASS, `0` Triton bypass / `365` Triton calls per rank in internal FSDP2 step-in-backward verification, `DCP 2->1` & uneven `[191, 128]` `0.0` diff, `40`-group LLRD `0` thrashing, and `0.0 * NaN = NaN` Triton protection.
- **RLVR Chunked Log-Probs & Entropy (`zipsr_adamw.losses.chunked_per_token_logps_and_entropy`)**: Zero-`.item()` exact chunked per-token log-probabilities and Shannon entropy with causal-shift leakage guard (`shift_inputs=True`) and autograd-safe empty returns.
- **Apache-2.0 Framework Integrations (`zipsr_adamw.integrations`)**: `trl` (`ZipSRSFTTrainer`, `ZipSRGRPOTrainer`), `verl` (`build_verl_tier0_config`, `tag_verl_model_for_zipsr`, `ZipSRVerlAdamW`), `axolotl` (`ZipSRAxolotlPlugin`), and `llamafactory` (`ZipSRTrainerMixin`, `build_llamafactory_zipsr_optimizer`, `patch_llamafactory_custom_trainer`).

## Minimal Usage

```python
import torch
from zipsr_adamw import build_zipsr_adamw
from zipsr_adamw.losses import chunked_linear_cross_entropy

model = MyModel()
bundle = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=1e-3, weight_decay=0.1)
optimizer = bundle.optimizer

with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = chunked_linear_cross_entropy(hidden, lm_head, labels=input_ids, shift_labels=True)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

## Known Limitations (`0.2.5`)

- When `promote_embeddings=True` / `promote_norms=True` is combined with `cast_2d_to_bf16=True`, run forward passes under `torch.amp.autocast(..., dtype=torch.bfloat16)` (or pass `cast_2d_to_bf16=False`) to avoid FP32-embedding into BF16-linear dtype mismatches.
- `ExpertPagedZipSR` supports both `page_mode="states_only"` and `page_mode="weights_and_states"` (BF16 cold weights preserving exact `theta_t == q_t` masterless SR, optional spare-VRAM LRU cache, and `grad_accum`-amortized sparse paging) with host RAM budget enforcement. `cold_weight_dtype="fp8_e4m3"` is intentionally blocked as a masterless-SR safety guardrail (to accelerate FP8/MXFP8 GEMMs without corrupting BF16 SR masterless updates, use the `M3.1` single-pass read-only epilogue cache in `zipsr_adamw.integrations.fp8_cache`). `nvme_spill_dir` is an explicit low-priority non-goal (`3.0625 B/p` already fits `50B` models in `143.8 GiB` RAM and `Qwen3-30B-A3B` in `93.5 GB`).
- When using `M3.1` `mxfp8_ue8m0_*` epilogue modes alongside `torchao 0.10.0`, note that `torchao`'s `to_mx` defaults to `ScaleCalculationMode.FLOOR` whereas `mxfp8_ue8m0_*` follows OCP `RCEIL` power-of-two scaling; single-GPU non-`WeightWithDynamicFloat8CastTensor` `Float8Linear`/`MXLinear` modules fail closed unless `allow_shadow_cache=True` is passed explicitly, and `attach_te_fp8_epilogue` supports exact per-step block-scaled `mxfp8_ue8m0_rowwise` / `mxfp8_ue8m0_dual` modes.
- Live hardware verification on Intel XPU (`torch.xpu` + `triton-xpu`) and AMD CDNA3 (`gfx942`/`gfx950`) awaits external hardware windows.
- `ZipsrEmb32StepController(..., step_in_backward=True)` auto-installs backward hooks, flushes leftover microstep grads in `controller.step()`, and requires `controller.step()` between final microsteps. It rejects `DDP` / multi-rank non-DTensor models, `DTensor` sharded parameters (use `FSDP2StepInBackwardController` for FSDP2), `DDPTransientFP32GradController` hooks, and `GradScaler`. Synchronous global `max_grad_norm` is incompatible with `step_in_backward=True`; pass `lagged_global_clip=True` with `max_grad_norm > 0` for single-GPU zero-host-sync lagged-step global norm clipping.
- `fsdp2_unshard=True` in `chunked_linear_cross_entropy` and `chunked_per_token_logps_and_entropy` defers resharding until post-backward when `torch.is_grad_enabled()`. For multi-call loss+logps sharing one unshard/reshard, use `ZipSRFSDP2LMHead.unsharded_context()`.
- Hugging Face `Trainer(optimizer_cls_and_kwargs=...)` does not pass `model` or parameter names to `Optimizer.__init__`; pass `optimizers=(make_zipsr_factory(model, ...), None)` or subclass `Trainer.create_optimizer(self)` for full Emb32/LN32 and untied-`lm_head`/router protection.
- `load_state_dict` uses Schema v2 (`zipsr_meta`) and fails closed on header/dtype mismatch; use `migrate_v1_state_dict()` to upgrade legacy Schema v1 (`"m"`/`"v"`) checkpoints.
- `use_transient_fp32_grad="auto"` activates transient FP32 gradient accumulation only when `grad_accum >= 5`; for sensitive SFT/RLVR `ga=2..4` microbatching (avoiding BF16 in-place accumulation drift), explicitly pass `transient_fp32_min_grad_accum=2` or `use_transient_fp32_grad=True`. `scale_grads_by_inv_ga` defaults to `False` (expecting pre-divided `(loss / grad_accum).backward()`); `ZipsrEmb32StepController` emits a one-time first-step `UserWarning` confirming the active scaling contract whenever `grad_accum > 1` with transient FP32 accumulation enabled.
- `ZipSRAdamW(model)` and `ZipSRAdamW(model.named_parameters())` auto-apply Emb32/LN32 and cautious-exemption grouping without mutating parameter dtypes in-place; raw multi-tensor `ZipSRAdamW(model.parameters())` calls emit a one-time `UserWarning` unless `warn_untagged_params=False`.
- Single-GPU `ZipsrEmb32StepController(..., step_in_backward=True, max_grad_norm=1.0, lagged_global_clip=True)` enables zero-host-sync lagged-step global norm clipping (optional `lagged_clip_ema_beta`), reusing the Triton `lr_scale_t` kernel path without eager fallback.

## Verification

```bash
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" pytest tests/cpu/ -v
ruff check .
python benchmarks/quickstart_synthetic.py --device cpu
```
