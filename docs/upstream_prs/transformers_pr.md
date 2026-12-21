# PR Draft: Add Optional `OptimizerNames.ZIPSR_ADAMW` Support to `huggingface/transformers`

- **Status**: Draft PR package (for human review BEFORE opening on `huggingface/transformers`)
- **Upstream Target**: `huggingface/transformers` (audited ref `0012fdd57534259b`, `Apache-2.0`)
- **Files Touched**:
  - `src/transformers/utils/import_utils.py` (`is_zipsr_adamw_available`)
  - `src/transformers/training_args.py:113-158` (`OptimizerNames.ZIPSR_ADAMW`)
  - `src/transformers/trainer_optimizer.py:450-476,603-620` (`_get_zipsr_adamw_optimizer` + `_OPTIMIZER_HANDLERS`)
  - `tests/trainer/test_trainer_zipsr_adamw.py` (CPU mock test)
- **Reference Package**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `torch>=2.4` only)

## Human-Review Gate

- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Run `ruff check` / `ruff format --check` and CPU-only unit test suite; honestly disclose GPU validation scope.
- [ ] Zero hard runtime dependency added: `zipsr-adamw` stays strictly optional and lazily imported.

## Why This Is the #1 Force Multiplier

Registering `OptimizerNames.ZIPSR_ADAMW = "zipsr_adamw"` in `transformers` mirrors the existing `_get_torchao_optimizer` handler and unlocks `--optim zipsr_adamw` across **TRL**, **LLaMA-Factory**, **Axolotl**, and **ms-swift** with zero duplicate dispatch code inside downstream trainers.

## Minimal Patch Sketch (`~45 LOC`)

### 1. `src/transformers/utils/import_utils.py`

```python
_zipsr_adamw_available = _is_package_available("zipsr_adamw")


def is_zipsr_adamw_available() -> bool:
    return _zipsr_adamw_available
```

### 2. `src/transformers/training_args.py` (inside `OptimizerNames`, lines `113-158`)

```python
    ZIPSR_ADAMW = "zipsr_adamw"
```

### 3. `src/transformers/trainer_optimizer.py` (mirror `_get_torchao_optimizer` at lines `450-476` and register in `_OPTIMIZER_HANDLERS` at lines `603-620`)

```python
def _get_zipsr_adamw_optimizer(
    args: TrainingArguments,
    optim_args: dict[str, Any],
) -> tuple[type, dict[str, Any]]:
    if not is_zipsr_adamw_available():
        raise ImportError("--optim zipsr_adamw requires `pip install zipsr-adamw`.")
    from zipsr_adamw import ZipSRAdamW

    kwargs: dict[str, Any] = {
        "lr": args.learning_rate,
        "betas": (args.adam_beta1, args.adam_beta2),
        "eps": args.adam_epsilon,
        "weight_decay": args.weight_decay,
    }
    for key in ("mode", "preset", "emb_state_mode", "use_cautious"):
        if key in optim_args:
            kwargs[key] = optim_args[key]
    return ZipSRAdamW, kwargs
```

Register in `_OPTIMIZER_HANDLERS`:

```python
    OptimizerNames.ZIPSR_ADAMW: _get_zipsr_adamw_optimizer,
```

## Platform Notes

- **AMD ROCm**: Do **not** install `zipsr-adamw[triton]`; keep the Triton bundled with ROCm PyTorch.
- **CPU / pure PyTorch**: Imports cleanly without `numpy`, `triton`, or CUDA/ROCm extensions.

## Verification Checklist

- [ ] `pytest tests/trainer/test_trainer_zipsr_adamw.py` (checks `OptimizerNames.ZIPSR_ADAMW`, lazy `ImportError` when absent, and `optim_args` passthrough).
- [ ] `ruff check` + `ruff format --check` on touched files.
- [ ] Disclose `CPU-checked only; GPU e2e pending maintainer CI` if no GPU run is attached.
