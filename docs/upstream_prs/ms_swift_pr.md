# PR Draft: Register Optional `zipsr` Optimizer Callback in `modelscope/ms-swift`

- **Status**: Draft PR package (for human review BEFORE opening on `modelscope/ms-swift`)
- **Upstream Target**: `modelscope/ms-swift` (audited ref `8ddfaaefa5ebca14`, `2026-12-22`, `Apache-2.0`)
- **Files Touched**:
  - `swift/optimizers/zipsr.py` (new, inherits `OptimizerCallback` at `swift/optimizers/base.py:33-51,517`)
  - `swift/optimizers/mapping.py:9-16` (`optimizers_map["zipsr"] = ZipSROptimizerCallback`)
  - Optional v2 registration: `swift/dev/builder/optimizer_plugins.py` (`PARAM_GROUPS`)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`]; ships `zipsr_adamw.integrations.ms_swift`)
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft PR package (unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Human-Review & Governance Gate (`.github/PULL_REQUEST_TEMPLATE.md:229-230`)

- [ ] **`Fixes #<issue>` linked** (mandatory for first-time contributors).
- [ ] Complete diff reviewed line-by-line by a human contributor (human-understanding attestation).
- [ ] Experiment results section included (verified `v0.2.5` / `arXiv:2612.32866` benchmarks below).
- [ ] Zero hard dependency added to `ms-swift`; `zipsr_adamw` imported lazily inside callback.

## Verified Benchmarks (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

- **Gemma-4-E2B-it GRPO (2-seed parity)**: **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), `31.3–32.6` GiB lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Qwen3.5-4B fair control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**: `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.

## Minimal Patch Sketch (`~38 LOC`)

### 1. `swift/optimizers/zipsr.py`

Matches live `swift/optimizers/base.py:517` signature `def create_optimizer(self, model=None) -> Optimizer`:

```python
from .base import OptimizerCallback


class ZipSROptimizerCallback(OptimizerCallback):
    def create_optimizer(self, model=None):
        try:
            from zipsr_adamw import build_zipsr_preset
        except ImportError as exc:
            raise ImportError("--optimizer zipsr requires `pip install zipsr-adamw`.") from exc

        args = self.args
        target_model = model if model is not None else self.model
        preset = getattr(args, "zipsr_preset", "sft_low_forget")
        bundle = build_zipsr_preset(
            target_model,
            preset,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
        )
        return bundle.optimizer, None
```

### 2. `swift/optimizers/mapping.py` (lines `9-16`)

```python
from .zipsr import ZipSROptimizerCallback

optimizers_map["zipsr"] = ZipSROptimizerCallback
```

> Note: Once `huggingface/transformers` merges `OptimizerNames.ZIPSR_ADAMW`, standard `--optim zipsr_adamw` configs also flow automatically through `TrainingArguments`.

## Verification Checklist

- [ ] CPU test verifying `optimizers_map["zipsr"]` lookup, `create_optimizer(model=...)` and `model=None` fallback, graceful `ImportError`, and optimizer creation on a tiny module.
- [ ] Repository linter/formatter check passes cleanly.
- [ ] State `CPU-checked only; GPU e2e pending CI` if no GPU run is included.
