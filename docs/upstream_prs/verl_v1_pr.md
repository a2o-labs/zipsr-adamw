# PR Draft: `[recipe, doc] feat: add single-GPU 16GB/24GB full-parameter GRPO recipe with ZipSRAdamW`

- **CI-Enforced PR Title**: `[recipe, doc] feat: add single-GPU 16GB/24GB full-parameter GRPO recipe with ZipSRAdamW` *(matches `[{modules}] {type}: {description}`)*
- **Status**: Draft PR blueprint (for human review BEFORE opening on `verl-project/verl`)
- **Upstream Target**: `verl-project/verl` (renamed from `volcengine/verl`; audited `2026-12-24`, `Apache-2.0`; `verl/workers/config/optimizer.py::build_optimizer` already dynamically imports arbitrary `optimizer_impl` + `optimizer` + `override_optimizer_config` and forwards `betas` whenever `"adam"` appears in the class name — **zero core engine changes required**)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.8.1`, `arXiv:2612.32866`; builds on `v0.2.5` verified Gemma-4 / Qwen3.5-4B GRPO parity baselines)

## Why This Recipe (3 Files, `~125` LOC, Zero Core Edits)

Every GRPO example currently in `verl`'s `examples/grpo_trainer/` targets multi-GPU clusters. A self-contained single-GPU `16GB`/`24GB` full-parameter GRPO/RLVR recipe (following `examples/muon/README.md`) fills an unserved gap without touching `core_algos.py`, `losses.py`, FSDP wrappers, or Hydra schemas.

## Minimal File Change List (`3` Files, `~125` LOC)

1. **`examples/zipsr_adamw/README.md`** (new, `~65` L):
   - Mirrors `examples/muon/README.md`.
   - Shows `pip install zipsr-adamw` (`[triton]` on CUDA only; keep bundled `pytorch-triton-rocm` on ROCm).
   - **Tier-0 zero-code-change config**: `optimizer_impl: zipsr_adamw`, `optimizer: ZipSRAdamW`, `override_optimizer_config: {mode: bf16_sr_noeco, use_cautious: false, state_format: auto}`.
   - **Tier-1 `preset="rlvr"` config**: `optimizer_impl: zipsr_adamw.integrations.verl`, `optimizer: ZipSRVerlAdamW`, `override_optimizer_config: {preset: rlvr}` (`bf16_int8_kahan`, `use_cautious=False`, `emb_state_mode="row_v_int8_m"`).
   - Matched `kl_loss_coef: 0.01` discipline (`low_var_kl`) and `arXiv:2612.32866` summary (`Gemma-4-E2B-it` GRPO 2-seed mean parity **`85.5%` vs `85.5%`** [`seed=42`: `85%` vs `89%`; `seed=43`: `86.0%` vs `82.0%`] at `6.252` vs `34.486 GiB` opt state, `48.39` vs `89.79 ms` opt step).
2. **`examples/zipsr_adamw/run_qwen2_5_1p5b_grpo_single_gpu.sh`** (new, `~45` L):
   - Reproducible single-GPU launch (`trainer.n_gpus_per_node=1`).
   - Env switches: `MODEL_PATH` (default `Qwen/Qwen2.5-1.5B-Instruct` for `16GB`, switchable to `3B` for `24GB`) and `GPU_MEM_UTIL`.
   - Wires `actor_rollout_ref.actor.optim._target_=verl.workers.config.FSDPOptimizerConfig`.
3. **`tests/workers/config/test_optim_config_on_cpu.py`** (append `~15` L):
   - CPU mock test verifying `build_optimizer` YAML deserialization for `ZipSRAdamW` / `ZipSRVerlAdamW` and graceful `ImportError` when `zipsr-adamw` is not installed.

## Hydra Override Contract (`FSDPOptimizerConfig`)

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
        preset: rlvr
        state_format: auto
```

## Pre-Submission Checklist

- [ ] Search similar PRs on `verl-project/verl/pulls?q=is%3Apr+optimizer+FSDPOptimizerConfig`.
- [ ] Run `pre-commit run --all-files ruff` inside `verl-project/verl` (no Hydra schema edits needed; run `pre-commit run --all-files autogen-trainer-cfg` only if modifying trainer YAML schemas).
- [ ] Run `pytest tests/workers/config/test_optim_config_on_cpu.py -v`.
- [ ] Attach single-GPU `16GB`/`24GB` GRPO smoke log and peak-VRAM table before marking ready for review.
