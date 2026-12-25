# Upstream Plan for `huggingface/trl` (Issue-First) + Companion `huggingface/transformers` PR

- **Status**: Draft Issue + Recipe PR Sketch (DO NOT auto-submit — human review & maintainer assignment required first)
- **Primary Target**: `huggingface/trl` (audited ref `1ade777e247ab3b6`, `2026-12-22`, `Apache-2.0`; GitHub **Feature Request Issue first**)
- **Companion Target**: `huggingface/transformers` (`docs/upstream_prs/transformers_pr.md`, audited ref `d21dedb0b9e270a2`; `0` duplicate optimizer dispatch LOC in `trl`)
- **Key Verified `trl` Seam**: `trl/trainer/sft_config.py:25-31` & `grpo_trainer.py:329,1100` inherit `TrainingArguments.optim` directly; `trl/trainer/sft_trainer.py:708` accepts `optimizer_cls_and_kwargs`! Note live `trl/trainer/sft_trainer.py:1282-1285` deprecated `use_liger_kernel=True` in favor of Hub kernels (`use_kernels=True`), reinforcing external optional packages over in-tree trainer forks.
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft Issue + recipe PR sketch (unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Hard `huggingface/trl` Governance & Compliance Gates

Per live `huggingface/trl` `CONTRIBUTING.md` and `.github/PULL_REQUEST_TEMPLATE.md:18-19`:
1. **Mandatory Issue-first assignment**: First-time contributors **MUST** open a concise Feature Request Issue and wait for maintainer assignment (*"the issue above must be assigned to you before you open this PR"*).
2. **Strict human-authorship standard**: Every issue/PR submitted must be authored, verified, and trimmed by a human contributor.
3. **Minimal core surface area**: Do **not** fork or clutter core `trl/trainer/sft_trainer.py` or `trl/trainer/grpo_trainer.py` when passing a standard `torch.optim.Optimizer` (`optimizers=(opt, None)`) or lightweight docs/example recipe suffices. Run `ruff` (`pre-commit`) and `pytest`.

---

## Track A (Day-1 Action): Human-Reviewable Feature Request Issue for `huggingface/trl`

**Suggested Issue Title**: `[Feature] Document & optionally integrate zipsr-adamw (3.1 B/p masterless BF16-SR optimizer + chunked RLVR entropy)`

**Issue Body Draft**:

### Summary

We would like permission to contribute a lightweight, zero-hard-dependency integration guide / optional recipe pointing `trl` users to **`zipsr-adamw`** (`v0.2.5`, Apache-2.0, `torch>=2.4` only, `arXiv:2612.32866`) for memory-constrained full-parameter `SFTTrainer` and `GRPOTrainer` workloads.

We are **not** requesting changes to core `trl/trainer/sft_trainer.py` or `trl/trainer/grpo_trainer.py` runtime loops unless maintainers prefer an optional hook; `ZipSRSFTTrainer`, `ZipSRGRPOTrainer`, and `chunked_per_token_logps_and_entropy` already live cleanly inside `zipsr_adamw.integrations.trl` and follow standard HF `Trainer` optimizer contracts (`optimizers=(opt, None)` or custom `create_optimizer`).

### Why This Helps `trl` (`SFTTrainer` & `GRPOTrainer`) Users

- **Eliminates BF16 RTN lag without FP32 master weights**: Masterless BF16 stochastic rounding + 4-bit block-128 AdamW (`ZipSRAdamW`) maintains `theta_t == q_t` natively at **`3.0625 B/p`** on 2D trunk matrices (`~3.10–3.15 B/p` end-to-end on 3B–7B models with `Emb32`/`LN32` & router Cautious exemptions).
- **Verified Gemma-4-E2B-it GRPO 2-Seed Parity (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)**:
  - **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), **`31.3–32.6` GiB** lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Verified Qwen3.5-4B Fair Control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**:
  - `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.
- **Verified Blackwell SM120 Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`)**:
  - **3.02B dense (`3.1282 B/p`)**: `bs=1` fits `20.57 GiB` reserved (vs `46.52 GiB` for `AdamW(fused=True)`). At `bs=16` (`grad_ckpt=False`), hits `12,751.3 tok/s` (`90.79 GiB`) = **`+31.6%`** over checkpointed `AdamW(fused=True)` (`9,689.6 tok/s`).
  - **5.93B dense (`3.1071 B/p`)**: Optimizer step **`3.04x` faster** (`37.3 ms` vs `113.2 ms`), **`7,316.0 tok/s`** at `bs=4` (`58.24 GiB`, **`+53.0%`** over checkpointed `AdamW(fused=True)` at `4,780.9 tok/s`).
- **Chunked per-token log-prob & entropy guardrails**: `chunked_per_token_logps_and_entropy` computes `[chunk_size, V]` FP32 slices with zero `.item()` syncs, `shift_inputs=True` causal alignment guard, autograd-safe empty slices, and FSDP2 `set_reshard_after_forward(False)` handling.

### Proposed Minimal Contribution (Pending Maintainer Assignment)

1. A concise `docs/` section + runnable example recipe (`SFTTrainer` + `GRPOTrainer` with `beta=0.01`, `gradient_checkpointing`, and `ga=2..4` `transient_fp32_min_grad_accum` note).
2. Zero new mandatory runtime dependencies (`import zipsr_adamw` stays lazy when external).
3. Request maintainer guidance on whether you prefer:
   - (Option 1) docs + example recipe in `huggingface/trl` only, or
   - (Option 2) pairing with `--optim zipsr_adamw` in `huggingface/transformers` (Track B below).

If this fits `trl`'s roadmap, please assign me to open the PR.

---

## Track B (Companion PR): `huggingface/transformers` `--optim zipsr_adamw`

Standard `--optim` strings in `trl` (`SFTConfig(optim=...)`, `GRPOConfig(optim=...)`) resolve cleanly through `transformers`'s `_OPTIMIZER_HANDLERS` (`src/transformers/trainer_optimizer.py:603-622`) rather than hardcoding optimizer branches inside `trl`:

- **`src/transformers/training_args.py`** (`OptimizerNames` `ExplicitEnum`):
  ```python
  ZIPSR_ADAMW = "zipsr_adamw"
  ```
- **`src/transformers/trainer_optimizer.py:603-622`** (`_OPTIMIZER_HANDLERS` with `ctx: OptimizerContext`; see `docs/upstream_prs/transformers_pr.md` for the full `@lru_cache` + `@_make_compile_constant` sketch):
  ```python
  OptimizerNames.ZIPSR_ADAMW: _get_zipsr_adamw_optimizer,
  ```
- **Verification plan**: `ruff` (`pre-commit`), CPU `OptimizerNames` resolution mock test without requiring GPU/Triton, plus verified Gemma-4-E2B-it GRPO and Qwen3.5-4B fair-control evidence attached.
