# PR Draft: Add Optional `zipsr_adamw` Optimizer Plugin to `hiyouga/LLaMA-Factory`

- **Status**: Draft PR package (for human review BEFORE opening on `hiyouga/LLaMA-Factory`)
- **Upstream Target**: `hiyouga/LLaMA-Factory` (audited ref `6f0ec85c4aca0709`, `Apache-2.0`)
- **Files Touched**:
  - **v1 plugin (preferred minimal PR, `~35 LOC`)**: `src/llamafactory/v1/plugins/trainer_plugins/optimizers/optimizer.py:35-36` (`@OptimizerPlugin("zipsr_adamw").register()`)
  - **v0 fallback (`~45 LOC`)**: `src/llamafactory/hparams/finetuning_args.py:266-553`, `src/llamafactory/train/trainer_utils.py:43-48,527-550` (`create_custom_optimizer`), `src/llamafactory/extras/packages.py`
- **Reference Package**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`)

## Human-Review Gate

- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Zero hard dependency on `zipsr-adamw`; fail with clear `ImportError` when requested but uninstalled.
- [ ] Disclose exact test hardware scope in PR description.

## Summary

Adds optional `zipsr_adamw` registration mirroring existing low-memory optimizer hooks (`GaLore`, `APOLLO`, `BAdam`, `Adam-mini`, `Muon`) and delegating directly to `zipsr_adamw.integrations.llamafactory` / `build_zipsr_preset`.

## Minimal Patch Sketch

### v1 Plugin (`src/llamafactory/v1/plugins/trainer_plugins/optimizers/optimizer.py`, near lines `35-36`)

```python
@OptimizerPlugin("zipsr_adamw").register()
def build_zipsr_adamw_plugin(model, training_args, **kwargs):
    try:
        from zipsr_adamw import build_zipsr_preset
    except ImportError as exc:
        raise ImportError("optimizer='zipsr_adamw' requires `pip install zipsr-adamw`.") from exc

    preset = kwargs.pop("preset", "sft_low_forget")
    bundle = build_zipsr_preset(
        model,
        preset,
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
        **kwargs,
    )
    return bundle.optimizer
```

### v0 Custom Optimizer Hook (`src/llamafactory/train/trainer_utils.py`, near lines `527-550`)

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

- [ ] CPU unit test verifying plugin registration, lazy `ImportError`, and `Emb32`/`LN32` preservation.
- [ ] `ruff check` on modified files.
- [ ] Hardware disclosure (`CPU-checked only; GPU e2e pending CI` unless run on GPU).
