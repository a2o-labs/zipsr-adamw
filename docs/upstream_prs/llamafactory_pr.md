# PR Draft: Add Optional `zipsr_adamw` Optimizer Plugin to `hiyouga/LlamaFactory`

- **Status**: Draft PR package (for human review BEFORE opening on `hiyouga/LlamaFactory`)
- **Upstream Target**: `hiyouga/LlamaFactory` (canonical casing; audited ref `6f0ec85c4aca0709`, `2026-12-11`, `Apache-2.0`)
- **Files Touched** (keep v1 PR strictly separate from v0 per `.github/instructions-v0.md` and `.github/instructions-v1.md`):
  - **v1 plugin (preferred minimal PR, `~35 LOC`)**: `src/llamafactory/v1/plugins/trainer_plugins/optimizers/optimizer.py:132-167` (`@OptimizerPlugin("zipsr_adamw").register()`, matching `create_muon_optimizer(model: HFModel, optim_config: PluginConfig)`)
  - **v0 fallback (separate PR if desired, `~45 LOC`)**: `src/llamafactory/hparams/finetuning_args.py`, `src/llamafactory/train/trainer_utils.py:527-550` (`create_custom_optimizer`), `src/llamafactory/extras/packages.py`
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft PR package (unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Human-Review & Governance Gate (`.github/CONTRIBUTING.md:53`)

- [ ] Open a concise enhancement issue first if requested by maintainers.
- [ ] Keep **v1** and **v0** changes in separate PRs (per `.github/instructions-v0.md` / `.github/instructions-v1.md`).
- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Zero hard dependency on `zipsr-adamw`; fail with clear `ImportError` when requested but uninstalled.
- [ ] Run `make style && make quality` and disclose exact test hardware scope.

## Verified Benchmarks (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

- **Gemma-4-E2B-it GRPO (2-seed parity)**: **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), `31.3–32.6` GiB lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Qwen3.5-4B fair control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**: `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.

## Minimal Patch Sketch

### v1 Plugin (`src/llamafactory/v1/plugins/trainer_plugins/optimizers/optimizer.py`)

Matches live `OptimizerPlugin` dict-like `PluginConfig` contract (`optim_config.get("lr", 1e-3)`):

```python
@OptimizerPlugin("zipsr_adamw").register()
def build_zipsr_adamw_plugin(model: HFModel, optim_config: PluginConfig):
    try:
        from zipsr_adamw.integrations.llamafactory import build_llamafactory_zipsr_optimizer
    except ImportError as exc:
        raise ImportError("optimizer='zipsr_adamw' requires `pip install zipsr-adamw`.") from exc

    return build_llamafactory_zipsr_optimizer(model, optim_config)
```

### v0 Custom Optimizer Hook (Separate PR Only: `src/llamafactory/train/trainer_utils.py:527-550`)

```python
    if finetuning_args.use_zipsr:
        from zipsr_adamw import build_zipsr_preset

        bundle = build_zipsr_preset(
            model,
            getattr(finetuning_args, "zipsr_preset", "sft_low_forget"),
            lr=training_args.learning_rate,
            weight_decay=training_args.weight_decay,
        )
        return bundle.optimizer
```

> Note: Once `huggingface/transformers` merges `OptimizerNames.ZIPSR_ADAMW`, standard `optim: zipsr_adamw` configs also flow automatically through `TrainingArguments`.

## Verification Checklist

- [ ] CPU unit test verifying v1 `PluginConfig` mapping (`lr` default `1e-3`, `betas`, `vision_tower_lr`, `mm_projector_lr`), lazy `ImportError`, and `Emb32`/`LN32` preservation.
- [ ] `make style && make quality` passes cleanly.
- [ ] Hardware disclosure (`CPU-checked only; GPU e2e pending CI` unless run on GPU).
