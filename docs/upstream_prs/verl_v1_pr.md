# PR Draft: `[trainer, cfg, doc] feat: add optional ZipSRVerlAdamW FSDPOptimizerConfig recipe & tests`

- **CI-Enforced PR Title**: `[trainer, cfg, doc] feat: add optional ZipSRVerlAdamW FSDPOptimizerConfig recipe & tests` *(must match `[{modules}] {type}: {description}`)*
- **Status**: Draft PR package (for human review & 3-seed RLVR curve attachment BEFORE opening on `verl-project/verl`)
- **Upstream Target**: `verl-project/verl` (`verl/workers/engine/fsdp/transformer_impl.py`, `tests/workers/config/test_optimizer_config.py`, `examples/grpo_trainer/`)
- **Reference Package**: `a2o-labs/zipsr-adamw` (Apache-2.0, `zipsr-adamw==0.2.0`, built on `v0.1.3` GA)

## Mandatory `verl` PR Template & CI Gates

- [ ] **Similar-PR search link**: `[INSERT: https://github.com/verl-project/verl/pulls?q=is%3Apr+optimizer+FSDPOptimizerConfig before opening]`
- [ ] **Mandatory Hydra config regeneration**: `pre-commit run --all-files autogen-trainer-cfg`
- [ ] **Repo lint**: `pre-commit run --all-files ruff`
- [ ] **Experimental evidence attached**: 3-seed `beta_kl=0.01` GRPO/RLVR convergence & peak-VRAM comparison curves (`FP32 AdamW + RTN` vs `ZipSRAdamW`) — mandatory for optimizer additions not fully coverable in CPU CI.

## Summary

Adds clean, zero-hard-dependency support and documentation for **`zipsr-adamw`** (`v0.1.3` GA) in `verl` `v1` using live `verl.workers.config.FSDPOptimizerConfig` (`build_optimizer`) semantics — requiring **zero changes** to `core_algos.py` or `losses.py`:

1. **Engine / Config Compatibility (`verl/workers/engine/fsdp/transformer_impl.py`, `tests/workers/config/test_optimizer_config.py`)**:
   - Supports optional `tag_verl_model_for_zipsr` parameter annotation (`embed_tokens`, `pos_embed`, `cls_token`, routing gates `mlp.gate`/`router`, untied `lm_head`, and conv/vision non-MoE tagging) and passing `named_parameters` cleanly into `build_optimizer` when `optimizer_impl: zipsr_adamw.integrations.verl`.
   - Zero eager import of `zipsr_adamw` unless configured via `FSDPOptimizerConfig`.
2. **RLVR Train-Inference Metric Alignment (Unmodified Core `verl` Keys)**:
   - Aligns seamlessly with `verl`'s existing `v1` keys under matched `beta_kl = 0.01`: `actor/kl_loss` (`"low_var_kl"` / `"k3+"`), `rollout_corr/kl`, `rollout_corr/k3_kl`, `rollout_corr/rollout_is_{mean,std,min,max,eff_sample_size}`, `actor/pg_clipfrac`, `actor/pg_clipfrac_lower`, and `actor/ppo_kl`.
3. **Optional 3D/4D Grouped-Expert `Lazy-Step`**: For MoE RLVR (`Qwen3Moe`/`DeepseekV3`/`Mixtral` 3D `[E, O, I]` or 4D `[E, 2, F, D]`), setting `expert_chunked_3d: true` and `lazy_expert_step: true` in `override_optimizer_config` isolates block-128 scales per expert and avoids cold-expert decay drift while keeping conv/vision weights untagged as MoE (`is_moe_grouped=False`).

## Why Masterless BF16-SR Fits RLVR (`arXiv:2610.41073` + SM120 Benchmarks)

- **Eliminates FP32->BF16 RTN export lag**: Under standard FP32-master trainers (`12-16 B/p`), served rollout weights `q_t = R(theta_t)` suffer small-LR update swallowing (`Fair Cast`, `arXiv:2610.41073`). `ZipSRAdamW` keeps **`theta_t == q_t`** natively via masterless BF16 stochastic rounding and 4-bit block-128 AdamW state (`3.0625 B/p` on 2D matrices, `~3.10-3.15 B/p` whole-model).
- **Verified Blackwell SM120 Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`)**:
  - **3.02B (`ModernLlama_3.48B` class, `3.1282 B/p`)**: Fits `24G` GPUs (`20.57 GiB` reserved at `bs=1, grad_ckpt=True` vs `46.52 GiB` for `AdamW(fused=True)`). At `bs=16, grad_ckpt=False` (`90.79 GiB` reserved), sustains `12,751.3 tok/s` (**`+31.6%`** vs checkpointed `AdamW(fused=True)` at `9,689.6 tok/s`, where non-ckpt `AdamW` OOMs).
  - **5.93B (`ModernLlama_6.74B` class, `3.1071 B/p`)**: Optimizer step is **`3.04x` faster** (`37.3 ms` vs `113.2 ms`), delivering **`7,316.0 tok/s`** at `bs=4, grad_ckpt=False` (`58.24 GiB` reserved, **`+53.0%`** vs checkpointed `AdamW(fused=True)` at `4,780.9 tok/s`).

## Live `verl` `v1` `FSDPOptimizerConfig` YAML Contract

Using live `verl/workers/config/optimizer.py` (`FSDPOptimizerConfig` + `build_optimizer`):

```yaml
actor_rollout_ref:
  actor:
    use_kl_loss: true
    kl_loss_coef: 0.01
    kl_loss_type: low_var_kl
    optim:
      _target_: verl.workers.config.FSDPOptimizerConfig
      optimizer_impl: zipsr_adamw.integrations.verl
      optimizer: ZipSRVerlAdamW
      lr: 1e-6
      weight_decay: 0.01
      override_optimizer_config:
        mode: bf16_sr_noeco
        emb_state_fp32: false
        use_cautious: true
        cautious_2d_only: true
        expert_chunked_3d: false
        lazy_expert_step: false

algorithm:
  rollout_correction:
    rollout_is: token
    rollout_is_threshold: 2.0
    bypass_mode: false
```

Keep `kl_loss_coef = 0.01` matched across all comparison arms (`FP32 AdamW + RTN`, `FP32 AdamW + Fair Cast SR`, `Masterless BF16 + RTN`, and `ZipSRAdamW`) so implicit RTN lag cannot confound KL regularization.

## Verification Checklist

- [x] `zipsr-adamw` CPU suite verifies `ZipSRVerlAdamW` parity with `build_zipsr_adamw` on `embed_tokens`, `pos_embed`, `mlp.gate`, untied `lm_head`, zero eager `verl` import, and schema v2 (`ema_grad_norm` / `ema_norm_step`) checkpoints.
- [ ] Run `pre-commit run --all-files autogen-trainer-cfg` and `pre-commit run --all-files ruff` inside `verl-project/verl`.
- [ ] Run `pytest tests/workers/config/test_optimizer_config.py -v` verifying `FSDPOptimizerConfig` YAML deserialization + graceful `ImportError` when `zipsr-adamw` is absent.
- [ ] Attach 3-seed `beta_kl=0.01` live `verl` `v1` + vLLM training curves and peak-VRAM table before marking ready for review.
