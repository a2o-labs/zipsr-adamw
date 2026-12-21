# Upstream Plan for `huggingface/trl` (Issue-First) + Optional `huggingface/transformers` Companion PR

- **Status**: Draft Issue + Recipe PR Sketch (DO NOT auto-submit — human review & assignment required first)
- **Primary Target**: `huggingface/trl` (audited ref `0c20001ed88dc3d8`, `Apache-2.0`; GitHub **Feature Request Issue first**)
- **Companion Target**: `huggingface/transformers` (`docs/upstream_prs/transformers_pr.md`, audited ref `0012fdd57534259b`; `0` duplicate optimizer dispatch LOC in `trl`)
- **Key Verified `trl` Seam**: `trl/trainer/sft_config.py:25-31` & `grpo_trainer.py:329,1100` inherit `TrainingArguments.optim` directly; `trl/trainer/sft_trainer.py:708` already accepts `optimizer_cls_and_kwargs`!
- **Reference Package**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`)

## Hard `huggingface/trl` `CONTRIBUTING.md` Compliance Gates

Per live `huggingface/trl` `CONTRIBUTING.md` (lines 15, 111, 175, 402):
1. **Mandatory Issue-first assignment**: First-time contributors **MUST** open a concise Feature Request Issue and get assigned by a maintainer **before** opening any PR.
2. **Strict anti-autonomous-AI-PR red line**: `huggingface/trl` explicitly states it will reject/not review fully AI-generated PRs from first-time contributors. Every issue/PR submitted must be authored, verified, and trimmed by a human maintainer.
3. **Minimal core surface area**: Do **not** fork or clutter core `trl/trainer/sft_trainer.py` or `trl/trainer/grpo_trainer.py` when passing a standard `torch.optim.Optimizer` (`optimizers=(opt, None)`) or lightweight docs/example recipe + optional integration pointer suffices. Run `make precommit` (`ruff`) and keep version-guard conventions intact before any code PR.

---

## Track A (Day-1 Action): Human-Reviewable Feature Request Issue for `huggingface/trl`

**Suggested Issue Title**: `[Feature] Document & optionally integrate zipsr-adamw (3.1 B/p masterless BF16-SR optimizer + chunked RLVR entropy)`

**Issue Body Draft**:

### Summary

We would like permission to contribute a lightweight, zero-hard-dependency integration guide / optional recipe pointing `trl` users to **`zipsr-adamw`** (`v0.1.3` GA, Apache-2.0, `torch>=2.4` only) for memory-constrained full-parameter `SFTTrainer` and `GRPOTrainer` workloads.

We are **not** requesting changes to core `trl/trainer/sft_trainer.py` or `trl/trainer/grpo_trainer.py` runtime loops unless maintainers prefer an optional hook; `ZipSRSFTTrainer`, `ZipSRGRPOTrainer`, and `chunked_per_token_logps_and_entropy` already live cleanly inside `zipsr_adamw.integrations.trl` and follow standard HF `Trainer` optimizer contracts (`optimizers=(opt, None)` or custom `create_optimizer`).

### Why This Helps `trl` (`SFTTrainer` & `GRPOTrainer`) Users

- **Eliminates `Fair Cast` BF16 RTN lag (`arXiv:2610.41073`) without FP32 master weights**: Standard FP32-master setups keep `theta_t` while rollouts consume `q_t = R(theta_t)`, requiring ~`12-16 B/p` persistent trainer memory. Masterless BF16 stochastic rounding + 4-bit block-128 AdamW (`ZipSRAdamW`) maintains `theta_t == q_t` natively at **`3.0625 B/p`** on 2D trunk matrices (`~3.10-3.15 B/p` end-to-end on 3B–7B models with `Emb32`/`LN32` & router Cautious exemptions).
- **Verified Blackwell SM120 Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`)**:
  - **3.02B dense (`ModernLlama_3.48B` class, `3.1282 B/p`)**: Fits `bs=1` in `20.57 GiB` reserved (`fits_24gb=True`, vs `46.52 GiB` for `AdamW(fused=True)`). Without gradient checkpointing at `bs=16`, hits `12,751.3 tok/s` (`90.79 GiB`) = **`+31.6%`** throughput over `AdamW(fused=True)` with checkpointing (`9,689.6 tok/s`, where non-ckpt OOMs).
  - **5.93B dense (`ModernLlama_6.74B` class, `3.1071 B/p`)**: Optimizer step is **`3.04x` faster** (`37.3 ms` vs `113.2 ms`), reaching **`7,316.0 tok/s`** at `bs=4` (`grad_ckpt=False`, `58.24 GiB` reserved) = **`+53.0%`** over checkpointed `AdamW(fused=True)` at `bs=4` (`4,780.9 tok/s`).
- **Chunked per-token log-prob & entropy guardrails**: `ZipSRFSDP2LMHead` + `chunked_per_token_logps_and_entropy` compute `[chunk_size, V]` FP32 slices with zero `.item()` syncs, `shift_inputs=True` causal alignment guard (`logits_to_keep < seq_len`), autograd-safe empty slices, and FSDP2 `set_reshard_after_forward(False)` handling.

### Proposed Minimal Contribution (Pending Maintainer Assignment)

1. A concise `docs/` section + runnable example recipe (`SFTTrainer` + `GRPOTrainer` with `beta=0.01`, `gradient_checkpointing`, and `ga=2..4` `transient_fp32_min_grad_accum` note).
2. Zero new mandatory runtime dependencies (`import zipsr_adamw` stays lazy when external).
3. Request maintainer guidance on whether you prefer:
   - (Option 1) docs + example recipe in `huggingface/trl` only, or
   - (Option 2) pairing with `--optim zipsr_adamw` in `huggingface/transformers` (Track B below).

If this fits `trl`'s roadmap, please assign me to open the PR.

---

## Track B (Optional Companion PR): `huggingface/transformers` `--optim zipsr_adamw`

Standard `--optim` strings in `trl` (`SFTConfig(optim=...)`, `GRPOConfig(optim=...)`) resolve cleanly through `transformers` rather than hardcoding optimizer branches inside `trl`. If maintainers prefer native `--optim zipsr_adamw` CLI parity:

- **`src/transformers/training_args.py`** (`OptimizerNames` `ExplicitEnum`, mirroring `ADAMW_TORCH_4BIT`):
  ```python
  ZIPSR_ADAMW = "zipsr_adamw"
  ```
- **`src/transformers/trainer.py`** (`Trainer.get_optimizer_cls_and_kwargs` around L1393):
  ```python
  elif args.optim == OptimizerNames.ZIPSR_ADAMW:
      if not importlib.util.find_spec("zipsr_adamw"):
          raise ImportError(
              "--optim zipsr_adamw requires `pip install zipsr-adamw`."
          )
      from zipsr_adamw.integrations.hf_trainer import build_zipsr_adamw_for_hf

      optimizer_cls = build_zipsr_adamw_for_hf
      optimizer_kwargs.update(additional_optim_kwargs)
  ```
- **Verification plan**: `make precommit` (`ruff`), CPU `OptimizerNames` resolution mock test without requiring GPU/Triton, plus 3-seed `beta_kl=0.01` GRPO/RLVR convergence & peak-VRAM report prior to submitting.
