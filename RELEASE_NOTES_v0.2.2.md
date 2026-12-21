# `zipsr-adamw v0.2.2` GA Release Notes

- **Date**: `2026-12-22`
- **Version**: `0.2.2` (GA release built on `v0.2.1` + `v0.2.2.dev0` CI/CD, PR governance, and supply-chain hardening)
- **License**: Apache-2.0 (`requires-python>=3.10`, core runtime dep: `torch>=2.4` only)
- **Scope**: Closes all `12/12` `redteam-v022-inc` audit items (`RT022-01..12`), all `5/5` live AMD RX 7800 XT defects caught on `v0.2.2.dev0`, and productizes **`emb_state_mode="row_v_int8_m"`** (alias `"row_v_fp32_m_int8"`) + one-line **`preset="rlvr"`** backed by the dedicated Triton kernel `zipsr_adamw.kernels.triton_emb_rowv`. Multi-node 16–32 GPU IB NDR (`3.2 Tbps`) / RoCE `M3.5` validation remains reserved for `v0.3.0`.

## What's New in `v0.2.2`

### 1. Low-Memory Embedding Mode `emb_state_mode="row_v_int8_m"` & One-Line `preset="rlvr"`
- **Dedicated Triton kernel (`src/zipsr_adamw/kernels/triton_emb_rowv.py`)**:
  - `_emb_row_v_fp32_m_int8_kernel`: row-level FP32 second moment `v_row[r]` (`4/d B/p`, full `1e-38..3.4e38` range) + block-128 symmetric INT8 RTN first moment `m` (`1.03125 B/p`, sign-symmetric round-half-away-from-zero, `s_new = 1.0` on zero block, clamped `1e-35`).
  - Safe 64-bit scalar indexing (`tl.zeros((), dtype=tl.int64) + x`) for `>2.14B`-element vocab tables (such as Gemma-4 PLE `[262144, 8960]`) and Triton `n_blk == 1` scalar-int specialization safety.
  - Supports FP32 and BF16 `p`/`g`, `HAS_LR_SCALE` with finite/positive `lr_f` early-return guard (`lr_scale <= 0.0` or non-finite leaves `p`, `v_row`, `m_q_i8`, and `m_scale_i8` untouched), and device-tensor `step_ptr` for zero-`.item()` `step_in_backward` / `lagged_global_clip` paths.
  - Theoretical embedding optimizer-state footprint `(4*V + V*d + 4*V*ceil(d/128)) / (V*d)`: **`1.033854 B/p`** @ `262144x1536`, **`1.031696 B/p`** @ `262144x8960`, **`1.036458 B/p`** @ `50304x768` (`1.032012 B/p` combined across Gemma-4-E2B embeddings).
- **Schema v2 Safety (`src/zipsr_adamw/core/schema.py`)**:
  - Distinct state tensor keys avoid dtype/semantic collisions with 4-bit `m_q` (`uint8`) / `m_scale` (`float32`):
    - `"v_row"`: `torch.float32`, shape `(V,)`
    - `"m_q_i8"`: `torch.int8`, shape `(V, d)`
    - `"m_scale_i8"`: `torch.float32`, shape `(V, ceil(d / 128))`
  - `"emb_state_mode"` is optional and backward-compatible in `validate_state_meta(...)` (NOT in `REQUIRED_META_KEYS`), preserving `100%` load compatibility for frozen `v0.1.3`, `v0.2.0`, and `v0.2.1` golden checkpoints.
- **Public API & Presets (`grouping.py`, `core/builder.py`, `optim.py`, `core/step_dispatch.py`, `integrations/trl.py`, `integrations/verl.py`)**:
  - Canonical `emb_state_mode` values: `"4bit"` (default), `"fp32"`, `"row_v_int8_m"` (alias `"row_v_fp32_m_int8"`). Rejects unknown values or contradictory `emb_state_fp32=True` with `"4bit"` / `"row_v_int8_m"`.
  - One-line **`preset="rlvr"`** on `build_zipsr_adamw(...)`, `ZipSRTRLConfig` (propagated through `ZipSRSFTTrainer` & `ZipSRGRPOTrainer`), `build_verl_tier0_config(...)`, and `ZipSRVerlAdamW(...)` applies the verified Gemma-4-E2B champion defaults (`mode="bf16_int8_kahan"`, `use_cautious=False`, `emb_state_mode="row_v_int8_m"`) unless explicitly overridden per argument.
  - Supports `DTensor` `Shard(0)` vocab-parallel embeddings natively on local `(V_loc, d)` shards; `Shard(1)` and 1D embeddings fall back cleanly to FP32 state. Works seamlessly with `step_in_backward=True` (`ZipsrEmb32StepController`).

### 2. Verified `google/gemma-4-E2B-it` 7-Arm Matched-Seed RLVR (GRPO)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`torch 2.14.1+cu130`, `seed=42`, `40` steps, `batch_prompts=4`, `G=4`, `max_new_tokens=256`, `eval_max_new=384`, `lr=5e-6`, `beta_kl=0.01`, `max_grad_norm=1.0`, `GSM8K dev_100` greedy; `4,628,569,344` trainable text params incl. `2,751,463,424` detached embedding params: `embed_tokens` `[262144, 1536]` + `embed_tokens_per_layer` `[262144, 8960]`; `475,728,160` frozen vision/audio params; `softcap=30.0`; `chunked_vs_full_max_diff=0.0`; `ref_alloc=9.539 GiB` / `ref_resv=9.545 GiB`; recorded across the merged 7-arm `gemma4_rlvr_7arm_merged_sm120` run prior to `v0.2.2` GA packaging):

- **Base checkpoint**: `64/100 (64.0%)`

| Optimizer Arm | GSM8K `dev_100` | Δ pp | Reward (first10→last10) | `k3 KL` mean / p95 | `w_dL2` / `chg` | Opt GiB | Emb B/p | Eff B/p | Trainer Alloc / Total Resv GiB* | `opt_ms` | `step_ms` | `nf` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fp32_adamw_fused` | **89% (89/100)** | +25.0 | `0.3312 → 0.6813` | `0.00146 / 0.00262` | `1.4265 / 0.8722` | `34.486` | `8.000` | `12.000` | `81.298 / 93.746` | `89.79` | `7041.69` | `0` |
| `zipsr_kahan_emb_rowv_m8_nocaut` (**`preset="rlvr"`**) | **85% (85/100)** | +21.0 | `0.3125 → 0.5750` | `0.00152 / 0.00322` | `1.1056 / 0.5550` | **`6.252`** (`5.52×`) | **`1.032`** | `4.639` | `49.983 / 68.725` (`-25.02 GiB`) | **`48.39`** (`1.86×`) | `6879.86` | `0` |
| `zipsr_kahan_v030` | `83% (83/100)` | +19.0 | `0.3063 → 0.4000` | `0.00151 / 0.00275` | `1.1407 / 0.6917` | `6.330` | `1.063` | `4.657` | `59.015 / 74.582` | `45.55` | `6883.68` | `0` |
| `zipsr_kahan_emb_rowv_m8` (`use_cautious=True`) | `82% (82/100)` | +18.0 | `0.3187 → 0.4375` | `0.00163 / 0.00272` | `1.1722 / 0.5517` | `6.252` | `1.032` | `4.639` | `48.682 / 66.750` | `50.33` | `6890.42` | `0` |
| `zipsr_sr_emb_rowv_m8` | `80% (80/100)` | +16.0 | `0.3312 → 0.5750` | `0.00131 / 0.00264` | `3.5868 / 0.6112` | **`4.504`** | `1.032` | `4.234` | `49.983 / 60.639` | `47.50` | `6922.30` | `0` |
| `zipsr_adamw_v030` | `80% (80/100)` | +16.0 | `0.2812 → 0.5062` | `0.00139 / 0.00281` | `3.5392 / 0.7521` | `4.582` | `1.063` | `4.252` | `57.271 / 73.273` | **`42.61`** | `6879.47` | `0` |
| `bf16_rtn_adamw` | `74% (74/100)` | +10.0 | `0.2875 → 0.3500` | `0.00172 / 0.00331` | `0.2458 / 0.0120` | `34.486` | `8.000` | `10.000` | `57.978 / 71.168` | `225.10` | `7200.84` | `0` |

*\*`Total Resv GiB` includes the `9.545 GiB` frozen reference model (`model_trainable_gib = 17.243` for `fp32_adamw_fused`, `13.747` for all `zipsr_*` arms, `8.621` for `bf16_rtn_adamw`).*

*Embedding kernel parity self-test (`emb_kernel_selftest`)*: `17x128` (`w_diff=5.82e-11`, `vr_rel=7.68e-8`, `mq_mism=0`), `19x300` (`w_diff=1.16e-10`, `vr_rel=7.76e-8`, `mq_mism=0`), `32x1536` (`w_diff=5.03e-8`, `vr_rel=1.37e-7`, `mq_mism=0`).

### 3. Security, CI/CD, PR Governance & Audit Closure (`RT022-01..12`)
- **`RT022-01` (P0)**: Prepended standard Apache-2.0 header to `src/zipsr_adamw/cli/calc.py` and added CPU regression test enforcing the `security.yml` `license-audit` check across every `src/zipsr_adamw/**/*.py` module.
- **`RT022-02` (P0)**: `.github/workflows/release.yml` adds pinned `actions/checkout` (`persist-credentials: false`), `GH_REPO` / `--repo`, dual `*.intoto.jsonl` + `*.sigstore.json` attestation bundles covered by `SHA256SUMS`, and strips `dist/*.sigstore.json` before PyPI publish.
- **`RT022-03` (P1)**: Added `edited` to `pull_request.types` in `ci-cpu.yml` and `ci-package-and-triton.yml`; removed `--depth=1` in `ci-cpu.yml` with explicit non-swallowed refspec fetch for `diff-cover`.
- **`RT022-04` (P1)**: Moved commit SHA / PR number validation ahead of `actions/checkout` on both `gpu-cuda` and `gpu-rocm` in `ci-gpu-gated.yml`; installed `"pytest>=8.0"` alongside `--no-deps -e .` on ROCm jobs; required `vars.ENABLE_GPU_RUNNER == 'true'` even on `workflow_dispatch` in `nightly-gpu.yml`.
- **`RT022-05` (P1)**: Instrumented `fuzz/fuzz_schema.py` under `atheris.instrument_imports()`, added iterative JSON nesting depth limit (`<= 16`) + `RecursionError` guard + 560-deep seed in `--smoke`, added `.clusterfuzzlite/{Dockerfile,project.yaml,build.sh}`, wired `fuzz` into `pyproject.toml`, `ci-cpu.yml`, `security.yml`, and `.github/PULL_REQUEST_TEMPLATE.md`, and added CPU regression test.
- **`RT022-06` (P1)**: Hardened `scripts/compare_nightly_bench.py` with strict dict/key/type validation, `math.isfinite` checks, fail-closed `spills != 0` / `nonfinite != 0` (including negative sentinels), RFC-8259 `allow_nan=False` output sanitizing non-finite floats to `None`, and expanded unit tests.
- **`RT022-07` (P1)**: Moved `required_signatures` from admin-bypassed `release-tags-create` into `release-tags-immutable` (`bypass_actors: []`) in `scripts/configure_github_rulesets.sh`, added team existence/privacy preflight + `--paginate --slurp` + stdin/file JSON passing, added PR-blocking `zizmor==1.33.1 --pedantic` check in `security.yml`, and enabled `merge_group` in `security.yml` (`dco-check`) and `scorecard.yml`.
- **`RT022-08` (P1)**: Centralized `iter_triton_compiled_kernels(kern)` (`device_caches` + legacy `cache`) and `scan_kernel_spills(compiled)` (AMDGCN `finditer` + PTX `.local` excluding `.file` lines) in `src/zipsr_adamw/kernels/backend.py`, wired across `tests/gpu/conftest.py`, all GPU tests (`assert total > 0`), `benchmarks/bench_124m_step_nightly.py`, and `tests/cpu/test_triton_offline_compile.py`.
- **`RT022-09` (P1)**: Restored finite/positive `lr_sc_f`/`lr_f` early-return guard + `tl.zeros((), dtype=tl.int64) + x` + zero-`.item()` `step_ptr`/`CAPTURED_STEP` path in both kernels inside `src/zipsr_adamw/kernels/triton_fp8_epilogue.py`.
- **`RT022-10` (P2)**: Hardened `scripts/check_github_actions_pins.py` against block-scalar headers, multiline/folded/literal `uses:`, inline flow mappings, and loose Docker digests, with 10 bypass + 2 valid block-scalar regression tests.
- **`RT022-11` (P2)**: Fixed element-wise `window_bufs` validation, `step`/`ema_grad_norm`/`ema_norm_step`/`expert_steps` parity, `as_dcp_stateful().load_state_dict()`, and widened banned binary suffixes in `tests/cpu/test_golden_checkpoints.py` and `scripts/generate_golden_checkpoints.py`, plus added `tests/fixtures/golden_v021_full.json` (`4` verified JSON fixtures, `0` binary artifacts).
- **`RT022-12` (P2)**: Added `MANIFEST.in` so source distributions include `LICENSE`, `DCO`, `README.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CODEOWNERS`, `AI_POLICY.md`, and `tests/` (excluding caches/binaries); hardened `.pre-commit-config.yaml` `signoff-commit` against empty `user.name`/`user.email`.

### 4. Live AMD RX 7800 XT Defect Fixes (`5/5`)
1. `src/zipsr_adamw/kernels/triton_muon_int8.py`: replaced scalar `.to(tl.int64)` calls with `tl.zeros((), dtype=tl.int64) + x` to prevent Triton `== 1` Python-`int` specialization crashes.
2. `tests/gpu/test_triton_v3_gpu.py`: replaced nonexistent `foreach=use_mt` kwarg with `mt_max_numel=1_000_000 if use_mt else 0`.
3. `tests/gpu/test_m2x_parity_and_spills_gpu.py`: replaced nonexistent `opt.close()` with `opt.detach_moe_hooks()`.
4. `tests/gpu/test_m2x_parity_and_spills_gpu.py`: replaced `--input`/`--output` with `--in`/`--out` on `convert_main(...)`.
5. `benchmarks/bench_124m_step_nightly.py`: resolved concrete `cuda:{torch.cuda.current_device()}` index when `device.index is None` before `reset_peak_memory_stats`.

See `RELEASE_NOTES_v0.2.1.md` for prior `v0.2.1` benchmarks and `Stage 0` / `M3.1`–`M3.4` preview details.
