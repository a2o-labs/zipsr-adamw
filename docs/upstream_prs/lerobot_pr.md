# PR Draft: Register Optional `ZipSRAdamWConfig` (`zipsr_adamw`) in `huggingface/lerobot`

- **Status**: Draft PR package (for human review BEFORE opening on `huggingface/lerobot`)
- **Upstream Target**: `huggingface/lerobot` (audited ref `e7a398e1a91c0ff4`, `Apache-2.0`)
- **Files Touched**:
  - `src/lerobot/optim/optimizers.py:48-120` (`@OptimizerConfig.register_subclass("zipsr_adamw")` below `AdamWConfig` at `L107-120`)
  - `src/lerobot/optim/factory.py:29` (optional factory dispatch if not handled via `build()`)
- **Reference Package**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, already ships `zipsr_adamw.integrations.lerobot`)

## Human-Review Gate

- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Zero hard dependency added; lazy import inside `build()`.
- [ ] Verify `safetensors` checkpoint round-trip against `src/lerobot/optim/optimizers.py:354,388` flat-state saver before opening PR.

## Important Checkpoint Compatibility Note

`src/lerobot/optim/optimizers.py:354,388` flattens optimizer state into `safetensors` (`save_file` / `load_file`), which only accepts tensor values. `zipsr_adamw.integrations.lerobot.ZipSRLeRobotOptimizer` separates non-tensor metadata cleanly; verify `save_optimizer_state` / `load_optimizer_state` round-trip in `lerobot`'s test suite before submitting.

## Minimal Patch Sketch (`~30 LOC`)

In `src/lerobot/optim/optimizers.py` directly below `AdamWConfig` (lines `107-120`):

```python
@OptimizerConfig.register_subclass("zipsr_adamw")
@dataclass
class ZipSRAdamWConfig(OptimizerConfig):
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    mode: str = "bf16_int8_kahan"
    grad_clip_norm: float = 1.0

    def build(self, params: dict) -> torch.optim.Optimizer:
        try:
            from zipsr_adamw.integrations.lerobot import ZipSRLeRobotOptimizer
        except ImportError as exc:
            raise ImportError(
                "optimizer='zipsr_adamw' requires `pip install zipsr-adamw`."
            ) from exc

        return ZipSRLeRobotOptimizer(
            params,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            mode=self.mode,
            safetensors_compat=True,
        )
```

> Note: Existing users on unpatched `lerobot` can also call `zipsr_adamw.integrations.lerobot.register_lerobot_zipsr_optimizer()` (`--optimizer.type=zipsr`) directly today.

## Verification Checklist

- [ ] CPU test verifying `draccus` registration for `"zipsr_adamw"` and lazy `ImportError`.
- [ ] CPU round-trip test through `lerobot`'s `safetensors` optimizer state save/load path.
- [ ] `ruff check` + hardware disclosure (`CPU-checked only; VLA/robotics GPU e2e pending`).
