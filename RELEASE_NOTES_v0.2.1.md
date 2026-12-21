# `zipsr-adamw v0.2.1` GA Release Notes

- **Date**: `2026-12-22`
- **Version**: `0.2.1` (relabeled from `0.3.0.dev4` / `0.3.0rc1` receipt provenance after closing all `10/10` `redteam-v021` blockers `RT021-01..10`)
- **License**: Apache-2.0 (`requires-python>=3.10`, core runtime dep: `torch>=2.4` only)
- **Scope**: Ships `Stage 0` + experimental single-node/2-rank-certified `M3.1`–`M3.4` preview APIs + Gemma-4 RLVR + 124M `Emb32` benchmarks. Reserves `v0.3.0` for multi-node 16–32 GPU IB NDR (`3.2 Tbps`) / RoCE `M3.5` validation.

## What's New in `v0.2.1`

1. **`Stage 0` (`RT20-20`) Modular Decomposition & Single-Source Calculator**:
   - Extracted unified `_dtensor.py` (`DUP_DEF_COUNT=0`), split `optim.py` (`841 L`), `kernels/triton_v3.py` (`732 L`), `kernels/backend.py`, `kernels/philox_sr.py`, `kernels/quant_device.py`, `core/schema.py`, `core/step_dispatch.py`, and `core/builder.py`.
   - Single-source calculator build (`cli/calc_spec.py` → `scripts/build_calculator_html.py` + `zipsr-calc --check-html-sync`).
2. **`M3.1` Preview — Single-Pass FP8 / MXFP8 Epilogue Cache (`triton_fp8_epilogue.py`, `integrations/fp8_cache.py`)**:
   - Single-HBM-pass BF16-SR writeback + simultaneous `mxfp8_ue8m0_rowwise`, `mxfp8_ue8m0_dual`, `fp8_rowwise`, and `fp8_tensorwise` emission (`θ_bf16` remains the sole ground truth — zero accumulation drift).
   - `torchao` `mxfp8_ue8m0_rowwise` matches `to_mx(..., ScaleCalculationMode.RCEIL)` with `0` byte mismatches; single-GPU non-FSDP `Float8Linear`/`MXLinear` fails closed unless `allow_shadow_cache=True`; plain `nn.Linear` (`lm_head`) excluded by default predicate; TE integration supports exact per-step block-scaled `mxfp8_ue8m0_*` modes.
   - `v0.2.1` hardening (`RT021-01`, `RT021-04`): 5-arg PyTorch 2.6+ FSDP2 `fsdp_pre_all_gather` signature + cross-process pickle factory + leak-free `assign=True` subclass rebind, finite-scale delayed `row_scale`/`amax_buf` scrubbing in `invalidate()`/`update_delayed_scale_from_amax()`, host-side `_param_step_host` freshness tracking (zero `.item()` sync), and 0-D Tensor `lr_scale` Triton support.
3. **`M3.2` Preview — Non-Blocking Async DCP & `N → N-k` Elastic Shrink (`distributed/async_dcp.py`)**:
   - Double-buffered 4KB-aligned pinned slab + persistent per-device `d2h_stream` + H2 step-fence enforced on both `step()` and `step_single_param()` + dedicated `gloo` `_ckpt_pg` isolating background collectives from `dist.group.WORLD`.
   - `v0.2.1` hardening (`RT021-02`, `RT021-03`, `RT021-06`): lossless 2D TP `Shard(1)` 4-bit state preservation across `TP=4→2` and `TP=2→1` (`no_dist=True`) with fail-closed FP32 fallback when `C_loc % 128 != 0`, cold `CPUOffloadZipSR`/`LayerPagedZipSR` `host_state` resume, unstepped `p.grad=None` checkpoint metadata filtering, `ExpertLRUCache.evict_param()` / `clear()` invalidation, per-tensor multi-device `d2h_stream` scoping, `__init__` cleanup on failure, and post-`close()` `RuntimeError` guards.
4. **`M3.3` Preview — 4D Parallelism & `HSDPReplicaHashPatrol` (`distributed/mesh4d.py`, `distributed/replica_patrol.py`)**:
   - 4D `[E, 2, F, D]` TorchTitan MoE support, `clip_grad_norm_4d_mesh` with collective-safe non-finite propagation, and periodic FNV-1a-64 XOR replica drift patrol (`SplitMix64` domain separation, `dp_rep_src0=None` global-rank resolution, FP8 invalidation, NCCL CPU-to-device broadcast staging, and post-`close()` guard).
5. **`M3.4` Preview — Zero-Sync `ZipSRMonitor` & `triton_moe3d` CUDAGraph (`monitor.py`, `kernels/triton_moe3d.py`)**:
   - Preallocated `8 KB` `[256, 8]` FP32 GPU ring buffer with `0` `.item()` syncs, device `int64` step counter for CUDAGraph/HIPGraph capture, and `strict=False` fault-isolated sinks.
   - `triton_moe3d` `capturable=True` `custom_op` (declaring `monitor_row`/`monitor_cnt` mutations), GPU lazy `kahan_i8` allocation, and non-finite/negative `lr_f` early return (`RT021-05`), plus `FSDP2StepInBackwardController.finish_step()` monitor flush & `base_opt._global_step` propagation, atomic `ZipSRAdamW.add_param_group` validation, and `LayerPagedZipSR.add_param_group`.
6. **RLVR & Tail-Averaging (`RT021-07`, `RT021-08`)**:
   - `chunked_per_token_logps_and_entropy(..., logit_softcapping=...)` (exact Gemma-2/3/4 softcap forward & analytical backward, `0` `.item()` syncs, finite `> 0` validation, ignored-row input sanitization before `F.linear`, explicit bias honor, and wrapped-module / `ZipSRFSDP2LMHead` chunked fallback).
   - `HostPolyakEMA(..., restore_row_rms=False)` opt-in zero-`v` `RMS-T` row-norm restoration (`0 B` GPU VRAM), persisted/restored `restore_row_rms` in `state_dict`/DCP, `_active_swap_backups` capture inside `swap_for_eval()`, non-finite/sub-`1e-12` norm guard, and `tok_emb`/`pos_emb` exemption via `grouping`.
7. **Red-Team Closure (`redteam-v030dev4` + `redteam-v021`)**:
   - Closed all `16/16` `RT030-01..16` items (`0.3.0.dev4` / `0.3.0rc1` receipt provenance) plus all `10/10` `redteam-v021` blocker items (`RT021-01..10`: `2 P0 + 7 P1 + 1 P2`, relabeled to `0.2.1`; deferred non-blocker items `RT021-11..15` left for `v0.2.x` / `v0.3.0`).

## Verified `google/gemma-4-E2B-it` 4-Arm Matched-Seed RLVR (GRPO)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`94.97 GiB`, `seed=42`, `40` steps, `batch_prompts=4`, `G=4`, `max_new=256`, `lr=5e-6`, `beta_kl=0.01`, `max_grad_norm=1.0`, `GSM8K dev_100` greedy `max_new=384`; `4.629B` trainable text params incl. `2.35B` PLE `embed_tokens_per_layer`, `475.7M` frozen vision/audio, `softcap=30.0`, `cdiff=0.0`, true KV-cache rollout logprobs; recorded on `0.3.0.dev4` / `0.3.0rc1` prior to the `0.2.1` relabel):

- **Base checkpoint**: `64/100 (64.00%)` (verified identical across both runs)

| Optimizer Arm | GSM8K `dev_100` | Δ pp | Reward (first10→last10) | `k3 KL` mean / p95 | `IS ratio` mean / clip | `w_dL2` / `chg` | Model / Opt GiB | Eff B/p | Trainer Alloc / Total Resv GiB* | `opt_ms` | `step_ms` | `nf` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp32_adamw_fused` | **89/100 (89.0%)** | +25.0 | `0.331 → 0.681` | `0.00146 / 0.00262` | `0.9944 / 0.0125` | `1.4265 / 0.8722` | `17.24 / 34.49` | `12.000` | `81.30 / 93.75` | `89.79` | `7041.7` | `0` |
| `zipsr_kahan` (`bf16_int8_kahan`) | **83/100 (83.0%)** | +19.0 | `0.306 → 0.400` | `0.00151 / 0.00275` | `0.9940 / 0.0121` | `1.1407 / 0.6917` | `13.75 / 6.33` | `4.657` | `59.02 / 74.58` | **`45.55`** (`1.97×`) | `6883.7` | `0` |
| `zipsr_sr` (`bf16_sr_noeco`) | **80/100 (80.0%)** | +16.0 | `0.281 → 0.506` | `0.00139 / 0.00281` | `0.9945 / 0.0118` | `3.5392 / 0.7521` | `13.75 / 4.58` | `4.252` | `57.27 / 73.27` | **`42.61`** (`2.11×`) | `6879.5` | `0` |
| `bf16_rtn` (no SR, 16M chunked) | `74/100 (74.0%)` | +10.0 | `0.288 → 0.350` | `0.00172 / 0.00331` | `0.9933 / 0.0149` | `0.2458 / 0.0120` | `8.62 / 34.49` | `10.000` | `57.98 / 71.17` | `225.10` (`0.40×`) | `7200.8` | `0` |

*\*`Total Resv GiB` includes the `9.54 GiB` frozen reference model (`total peak_alloc_gib = 90.84 / 68.55 / 66.81 / 67.52 GiB` across the four arms).*

*Key findings*: Without stochastic rounding, `bf16_rtn` freezes `98.8%` of 2D weights (`chg=0.0120`) and stalls at `74.0%` (`10.0 B/p`). Adding `1 B/p` INT8 Kahan residual (`bf16_int8_kahan`) cuts ultra-low-LR (`5e-6`) random-walk variance **`3.10×`** (`w_dL2`: `3.539 → 1.141`), lifts GSM8K to **`83.0% (+19.0 pp)`**, saves `5.45×` optimizer state (`-22.28 GiB` trainer alloc), and runs `opt.step()` **`1.97×` faster** than `AdamW(fused=True)`. Effective `B/p` (`4.252` / `4.657`) reflects Gemma-4's `2.35B` PLE `embed_tokens_per_layer` (`50.7%` of trainable params) retained in FP32 by `Emb32`.

## Verified Dual-Hardware Certification (`0.3.0rc1` receipt provenance → `0.2.1`)

| Check | AMD RX 7800 XT (ROCm `gfx1101`) | NVIDIA G4 Blackwell (`SM120`, CUDA 13.0, `torchao 0.10.0`) |
| :--- | :--- | :--- |
| Triton v3 `Dyn4` `100,098`-elem parity | PASS (`gpu_mm=0, cpu_mm=0`) | PASS (`gpu_mm=0, cpu_mm=0`) |
| `M3.4` Monitor + 200-step MoE3D Graph | PASS (`cold_diff=0.0, frozen=0, opt_mon_rows=21`) | PASS (`cold_diff=0.0, frozen=0, opt_mon_rows=21`) |
| `M3.3` FNV-1a-64 XOR + `16.78M` collision | PASS (3/3 bit-exact, collision avoided) | PASS (3/3 bit-exact, collision avoided) |
| `M3.2` Async DCP + `step_single_param` fence | PASS (`pinned=False` (ROCm safe unpinned fallback), fences `2→0`, `diff=0.0`) | PASS (`pinned=True`, fences `2→0`, `diff=0.0`) |
| `M3.1` FP8/MXFP8 Epilogue & `torchao` guards | PASS (graceful `skipped_sm89_only`) | PASS (4/4 modes `mm=0`, `RCEIL mm=0`, `deq_max=2000.0`, `lm_head` excluded, single-GPU fail-closed) |
| Scope B `logit_softcapping` + `HostPolyakEMA(RMS-T)` | PASS (`lp=1.91e-6`, `0 B` VRAM, `rms_err=0.0`) | PASS (`lp=9.5e-7`, `0 B` VRAM, `rms_err=0.0`) |
| 124M `Emb32` default `opt.step()` vs `AdamW(fused)` | **`3.71 ms` vs `8.75 ms` (`2.359×`)**, `0.89` vs `2.05 GiB` | *(Coexisted cleanly with `124M 4k` training job)* |

## GPT-2 124M From-Scratch `Emb32=True` 4,000-Step FineWeb-10B & `LAMBADA OpenAI`

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`4,000` steps × `524,288` tok/step = `2.10B` tokens, `2.864 s/step` / `183,042 tok/s`, `22.96 GiB` reserved, `0` nonfinite; `mode="bf16_sr_noeco"`, `promote_embeddings=True`, `promote_norms=True`, `emb_state_fp32=False`, tail window `3501..4000`; exact FP32 MATH SDPA eval on `FineWeb-10B` `640×16×1024` + `LAMBADA OpenAI` `5,153` test items, `max_batched_vs_unpadded_diff <= 1.20e-5` (`1.192e-5`); recorded on `0.3.0.dev4` / `0.3.0rc1` provenance prior to the `0.2.1` relabel):

| Endpoint | FineWeb-10B `val_loss` | `LAMBADA OpenAI` PPL | `LAMBADA` Exact Acc | Exact Hits / `5,153` |
| :--- | :---: | :---: | :---: | :---: |
| `raw_step4000` | `3.522087` | `140.3074` | `0.212109` | `1,093 / 5,153` |
| `ema99_fp32` (tail 500s) | `3.510194` (`-0.0119`) | `130.4851` (`-9.82`) | `0.221036` | `1,139 / 5,153` |
| `ema99_rmst_fp32` (`EMA99 + RMS-T`) | **`3.510177`** (`-0.0119`) | `128.8030` (`-11.50`) | `0.223171` | `1,150 / 5,153` |
| `polyak_fp32` (tail 500s) | `3.512427` (`-0.0097`) | `130.1748` (`-10.13`) | `0.220260` | `1,135 / 5,153` |
| `polyak_rmst_fp32` (`Polyak + RMS-T`) | `3.512467` (`-0.0096`) | **`125.8134`** (**`-14.49`**) | **`0.224141`** | **`1,155 / 5,153`** |

*Reference anchors (prior runs)*: legacy L4 `ZipSR 4k` raw `val=3.514691` / `LAMBADA PPL=118.7234` (`acc=0.230739`); RX 7800 XT tail-500s `HostPolyakEMA` resume `val=3.507267` / `PPL=115.1476` (`1,204/5,153`); `FP32 AdamW(fused) 4k` `val=3.491100` / `PPL=109.2206` (`1,205/5,153`).

*Honest findings*: `HostPolyakEMA` with zero-`v` `RMS-T` (`restore_row_rms=True`) cuts `LAMBADA PPL` **`-14.49`** (`140.31 → 125.81`; `-4.36` PPL from `RMS-T` alone over `Polyak`) and improves FineWeb `val_loss` by `-0.0119` nat (`EMA99 + RMS-T`) at `0 B` extra GPU VRAM. However, single-seed from-scratch `Emb32` with 4-bit embedding moments (`emb_state_fp32=False`) did **not** close the gap to legacy L4 / RX 7800 XT resume (`115.15`) or FP32 AdamW (`109.22` PPL), which remains an honest open optimization direction (`emb_state_fp32=True` / LR-schedule tuning).
