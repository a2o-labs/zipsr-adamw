# PR Draft: `[trainer, cfg, doc] feat: add optional ZipSRVerlAdamW FSDPOptimizerConfig recipe & tests`

- **CI-Enforced PR Title**: `[trainer, cfg, doc] feat: add optional ZipSRVerlAdamW FSDPOptimizerConfig recipe & tests` *(must match `[{modules}] {type}: {description}`)*
- **Status**: Draft PR package (for human review BEFORE opening on `verl-project/verl`)
- **Upstream Target**: `verl-project/verl` (canonical repo renamed from `volcengine/verl`; audited ref `eb5e6920883b9936`, `2026-12-22`, `Apache-2.0`; files: `verl/workers/engine/fsdp/transformer_impl.py:509-514`, `tests/workers/config/test_optim_config_on_cpu.py`, `examples/grpo_trainer/`)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])

## Mandatory `verl` PR Template & CI Gates

- [ ] **Similar-PR search link**: `[INSERT: https://github.com/verl-project/verl/pulls?q=is%3Apr+optimizer+FSDPOptimizerConfig before opening]`
- [ ] **Mandatory Hydra config regeneration**: `pre-commit run --all-files autogen-trainer-cfg`
- [ ] **Repo lint**: `pre-commit run --all-files ruff`
- [ ] **Experimental evidence attached**: 2-seed Gemma-4-E2B-it GRPO parity + Qwen3.5-4B fair-control comparison curves (`arXiv:2612.32866`) and peak-VRAM table.

## Summary

Adds clean, zero-hard-dependency support and documentation for **`zipsr-adamw`** (`v0.2.5`, `arXiv:2612.32866`) in `verl` `v1` using live `verl.workers.config.FSDPOptimizerConfig` (`build_optimizer`) semantics — requiring **zero changes** to `core_algos.py` or `losses.py`:

1. **Engine / Config Compatibility (`verl/workers/engine/fsdp/transformer_impl.py:509-514`, `tests/workers/config/test_optim_config_on_cpu.py`)**:
   - Live `verl/workers/config/optimizer.py:101-127,311-364` already dynamically imports `optimizer_impl` + `optimizer` + `override_optimizer_config` (and forwards `betas` because `"adam" in "zipsradamw"`). The remaining seam is `transformer_impl.py:512` calling `build_optimizer(module.parameters(), ...)` without param names — supported cleanly via `tag_verl_model_for_zipsr` / `ZipSRVerlAdamW` or an optional module-aware factory branch.
   - Zero eager import of `zipsr_adamw` unless configured via `FSDPOptimizerConfig`.
2. **RLVR Train-Inference Metric Alignment (Unmodified Core `verl` Keys)**:
   - Aligns seamlessly with `verl`'s existing `v1` keys under matched `beta_kl = 0.01`: `actor/kl_loss` (`"low_var_kl"` / `"k3+"`), `rollout_corr/kl`, `rollout_corr/k3_kl`, `rollout_corr/rollout_is_{mean,std,min,max,eff_sample_size}`, `actor/pg_clipfrac`, `actor/pg_clipfrac_lower`, and `actor/ppo_kl`.
3. **Optional 3D/4D Grouped-Expert `Lazy-Step`**: For MoE RLVR (`Qwen3Moe`/`DeepseekV3`/`Mixtral` 3D `[E, O, I]` or 4D `[E, 2, F, D]`), setting `expert_chunked_3d: true` and `lazy_expert_step: true` in `override_optimizer_config` isolates block-128 scales per expert and avoids cold-expert decay drift while keeping conv/vision weights untagged as MoE.

## Why Masterless BF16-SR Fits RLVR (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

- **Eliminates FP32→BF16 RTN export lag**: `ZipSRAdamW` keeps **`theta_t == q_t`** natively via masterless BF16 stochastic rounding and 4-bit block-128 AdamW state (`3.0625 B/p` on 2D matrices, `~3.10–3.15 B/p` whole-model).
- **Verified Gemma-4-E2B-it GRPO 2-Seed Parity**: **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), `31.3–32.6` GiB lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Verified Qwen3.5-4B Fair Control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**: `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.
- **Verified Blackwell SM120 Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`)**:
  - **3.02B (`3.1282 B/p`)**: Fits `24G` GPUs (`20.57 GiB` reserved at `bs=1, grad_ckpt=True` vs `46.52 GiB` for `AdamW(fused=True)`). At `bs=16, grad_ckpt=False` (`90.79 GiB`), sustains `12,751.3 tok/s` (**`+31.6%`** vs checkpointed `AdamW(fused=True)` at `9,689.6 tok/s`).
  - **5.93B (`3.1071 B/p`)**: Optimizer step **`3.04x` faster** (`37.3 ms` vs `113.2 ms`), **`7,316.0 tok/s`** at `bs=4, grad_ckpt=False` (`58.24 GiB`, **`+53.0%`** vs checkpointed `AdamW(fused=True)` at `4,780.9 tok/s`).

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

Keep `kl_loss_coef = 0.01` matched across comparison arms so implicit RTN lag cannot confound KL regularization.

## Verification Checklist

- [x] `zipsr-adamw` CPU suite verifies `ZipSRVerlAdamW` parity with `build_zipsr_adamw` on `embed_tokens`, `pos_embed`, `mlp.gate`, untied `lm_head`, zero eager `verl` import, and schema v2 checkpoints.
- [ ] Run `pre-commit run --all-files autogen-trainer-cfg` and `pre-commit run --all-files ruff` inside `verl-project/verl`.
- [ ] Run `pytest tests/workers/config/test_optim_config_on_cpu.py -v` verifying `FSDPOptimizerConfig` YAML deserialization + graceful `ImportError` when `zipsr-adamw` is absent.
- [ ] Attach live `verl` `v1` + vLLM training curves and peak-VRAM table (alongside `arXiv:2612.32866` Gemma-4 / Qwen3.5-4B runs) before marking ready for review.
