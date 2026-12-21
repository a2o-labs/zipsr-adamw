# PR Draft: Register Optional `zipsr` Optimizer Callback in `modelscope/ms-swift`

- **Status**: Draft PR package (for human review BEFORE opening on `modelscope/ms-swift`)
- **Upstream Target**: `modelscope/ms-swift` (audited ref `24f978f07d850c24`, `Apache-2.0`)
- **Files Touched**:
  - `swift/optimizers/zipsr.py` (new, inherits `OptimizerCallback` at `swift/optimizers/base.py:33-51`)
  - `swift/optimizers/mapping.py:9-16` (`optimizers_map["zipsr"] = ZipSROptimizerCallback`)
  - Optional v2 registration: `swift/dev/builder/optimizer_plugins.py:14-36` (`PARAM_GROUPS`)
- **Reference Package**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, already ships `zipsr_adamw.integrations.ms_swift`)

## Human-Review Gate

- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Zero hard dependency added to `ms-swift`; `zipsr_adamw` imported lazily inside callback.
- [ ] Confirm test scope and hardware limitations in the PR description.

## Minimal Patch Sketch (`~35 LOC`)

### 1. `swift/optimizers/zipsr.py`

```python
from .base import OptimizerCallback


class ZipSROptimizerCallback(OptimizerCallback):
    def create_optimizer(self):
        try:
            from zipsr_adamw import build_zipsr_preset
        except ImportError as exc:
            raise ImportError("--optimizer zipsr requires `pip install zipsr-adamw`.") from exc

        args = self.args
        preset = getattr(args, "zipsr_preset", "sft_low_forget")
        bundle = build_zipsr_preset(
            self.model,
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

## Verification Checklist

- [ ] CPU test verifying `optimizers_map["zipsr"]` lookup, graceful `ImportError`, and optimizer creation on a tiny module.
- [ ] Repository linter/formatter check passes cleanly.
- [ ] State `CPU-checked only; GPU e2e pending CI` if no GPU run is included.
