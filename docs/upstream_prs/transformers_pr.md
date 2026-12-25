# PR Draft: Add Optional `OptimizerNames.ZIPSR_ADAMW` Support to `huggingface/transformers`

- **Status**: Draft PR package (for human review BEFORE opening on `huggingface/transformers`)
- **Upstream Target**: `huggingface/transformers` (audited ref `d21dedb0b9e270a2`, `2026-12-22`, `Apache-2.0`)
- **Files Touched**:
  - `src/transformers/utils/import_utils.py` (`is_zipsr_adamw_available`)
  - `src/transformers/training_args.py:113-158` (`OptimizerNames.ZIPSR_ADAMW`)
  - `src/transformers/trainer_optimizer.py:55-77,450-476,603-622` (`_get_zipsr_adamw_optimizer` + `_OPTIMIZER_HANDLERS`)
  - `tests/trainer/test_trainer_zipsr_adamw.py` (CPU mock test)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `torch>=2.4` only, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft PR package (unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Human-Review & Governance Gate (`CONTRIBUTING.md`)

- [ ] Concise single-PR scope (per `CONTRIBUTING.md:21-66`, standalone PRs must stay short and high-evidence; avoid multi-PR bursts and open a concise Issue if requested for `triaged` / `contributions-welcome`).
- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Run `make style` (`ruff check` / `ruff format --check`) and CPU unit tests in `tests/trainer/`; honestly disclose GPU validation scope.
- [ ] Zero hard runtime dependency added: `zipsr-adamw` stays strictly optional and lazily imported.

## Why This Is the #1 Force Multiplier

Registering `OptimizerNames.ZIPSR_ADAMW = "zipsr_adamw"` in `transformers` mirrors the existing `_get_torchao_optimizer` handler and unlocks `--optim zipsr_adamw` across **TRL**, **LlamaFactory**, **Axolotl**, and **ms-swift** with zero duplicate dispatch code inside downstream trainers.

### Verified Benchmarks (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

- **Gemma-4-E2B-it GRPO (2-seed parity)**: **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), `31.3–32.6` GiB lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Qwen3.5-4B fair control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**: `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.

## Minimal Patch Sketch (`~50 LOC`)

### 1. `src/transformers/utils/import_utils.py`

Mirror `is_grokadamw_available` (`src/transformers/utils/import_utils.py:920-923`):

```python
@lru_cache
@_make_compile_constant
def is_zipsr_adamw_available() -> bool:
    return _is_package_available("zipsr_adamw")
```

### 2. `src/transformers/training_args.py` (inside `OptimizerNames`, lines `113-158`)

```python
    ZIPSR_ADAMW = "zipsr_adamw"
```

### 3. `src/transformers/trainer_optimizer.py` (live `OptimizerContext` contract, lines `55-77,450-476,603-622`)

Live `main` passes a single `ctx: OptimizerContext` (`args`, `model`, `optimizer_kwargs`, `adam_kwargs`, `optim_args`) and returns `tuple[Any, dict[str, Any]]`. Because `trainer_optimizer.py:80-95` (`is_optimizer_factory`) supports returning a callable factory when full `ctx.model` structural grouping (`Emb32` / `LN32` / cautious exemptions) is desired, `_get_zipsr_adamw_optimizer` returns `(ZipSRAdamW, kwargs)` directly or delegates via `build_zipsr_adamw`:

```python
def _get_zipsr_adamw_optimizer(
    ctx: OptimizerContext,
) -> tuple[Any, dict[str, Any]]:
    if not is_zipsr_adamw_available():
        raise ImportError("--optim zipsr_adamw requires `pip install zipsr-adamw`.")
    from zipsr_adamw import ZipSRAdamW

    kwargs: dict[str, Any] = {
        **ctx.adam_kwargs,
        "weight_decay": ctx.args.weight_decay,
    }
    for key in ("mode", "preset", "emb_state_mode", "use_cautious"):
        if key in ctx.optim_args:
            kwargs[key] = ctx.optim_args[key]
    return ZipSRAdamW, kwargs
```

Register in `_OPTIMIZER_HANDLERS` (`src/transformers/trainer_optimizer.py:603-622`):

```python
    OptimizerNames.ZIPSR_ADAMW: _get_zipsr_adamw_optimizer,
```

## Platform Notes

- **AMD ROCm**: Do **not** install `zipsr-adamw[triton]`; keep the Triton bundled with ROCm PyTorch.
- **CPU / pure PyTorch**: Imports cleanly without `numpy`, `triton`, or CUDA/ROCm extensions.

## Verification Checklist

- [ ] `pytest tests/trainer/test_trainer_zipsr_adamw.py` (checks `OptimizerNames.ZIPSR_ADAMW`, `OptimizerContext` handler return tuple, lazy `ImportError` when absent, and `optim_args` passthrough).
- [ ] `make style` (`ruff check` + `ruff format --check`) on touched files.
- [ ] Disclose `CPU-checked only; GPU e2e pending maintainer CI` if no GPU run is attached.
