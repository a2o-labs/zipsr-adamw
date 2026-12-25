# PR Draft: Register Optional `ZipSRAdamWConfig` (`zipsr_adamw`) in `huggingface/lerobot`

- **Status**: Draft PR package (for human review BEFORE opening on `huggingface/lerobot`)
- **Upstream Target**: `huggingface/lerobot` (audited ref `8ee7fb2e1db4b8ce`, `2026-12-22`, `Apache-2.0`)
- **Files Touched**:
  - `src/lerobot/optim/optimizers.py` (`@OptimizerConfig.register_subclass("zipsr_adamw")`, mirroring merged **`PraxisAdamWConfig`** precedent at `src/lerobot/optim/optimizers.py:238-267` — *"AdamW for the bfloat16 Praxis-1 weights, with stochastic rounding"*)
  - `src/lerobot/optim/factory.py` (optional factory dispatch if not handled via `build()`)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft PR package (unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Human-Review & Governance Gate (`.github/PULL_REQUEST_TEMPLATE.md:165`)

- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] **Community Review**: I have reviewed another contributor's open PR and linked it here (mandatory LeRobot PR template item).
- [ ] Zero hard dependency added; lazy import inside `build()`.
- [ ] Verify `safetensors` checkpoint round-trip against `src/lerobot/optim/optimizers.py:349-355` (`_save_single_optimizer_state` / `load_file`) before opening PR.
- [ ] Run `pre-commit run -a` and `pytest`.

## Important Checkpoint Compatibility Note

`src/lerobot/optim/optimizers.py:349-355` flattens optimizer state into `safetensors` (`safetensors.torch.save_file(flatten_dict(state), ...)`), which accepts tensor values only. `zipsr_adamw.integrations.lerobot.ZipSRLeRobotOptimizer` (`safetensors_compat=True`) separates non-tensor metadata cleanly for lossless save/load round-trips.

## Verified `8/8` PushT DiffusionPolicy Parity (RX 7800 XT, ROCm 6.4, `zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

| Learning Rate | Optimizer Arm | Opt State (MiB) | Compression vs FP32 | Successes / 50 | `maxR` | `sumR` |
|---|---|---:|---:|---:|---:|---:|
| `1e-4` | `zipsr_bf16_sr_noeco` | **`82.03`** | **`7.07x`** | `1/50` | `0.6675` | `106.53` |
| `1e-4` | `zipsr_bf16_int8_kahan` | `153.12` | `3.79x` | `2/50` | `0.6811` | **`110.19`** |
| `1e-4` | `fp32` baseline | `580.34` | `1.00x` | `2/50` | `0.6901` | `107.97` |
| `1e-4` | `bf16_rtn` | — | — | `0/50` | `0.2668` | `20.24` |
| `2.5e-5` | `zipsr_bf16_int8_kahan` | `153.86` | `3.79x` | — | **`0.2474`** | **`18.19`** |
| `2.5e-5` | `fp32` baseline | `580.34` | `1.00x` | — | `0.2349` | `16.49` |
| `2.5e-5` | `zipsr_bf16_sr_noeco` | **`82.03`** | **`7.07x`** | — | `0.2254` | `14.99` |
| `2.5e-5` | `bf16_rtn` | — | — | — | `0.1295` | `8.64` |

At `lr=2.5e-5`, `zipsr_bf16_int8_kahan` beats FP32 (`0.2474 / 18.19` vs `0.2349 / 16.49`), ahead of `sr_noeco` (`0.2254 / 14.99`) and far above `bf16_rtn` (`0.1295 / 8.64`).

## Minimal Patch Sketch (`~30 LOC`)

In `src/lerobot/optim/optimizers.py` mirroring `PraxisAdamWConfig` (`src/lerobot/optim/optimizers.py:238-267`):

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

    def build(self, params: OptimizerParams) -> torch.optim.Optimizer:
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

- [ ] CPU test verifying `draccus` registration for `"zipsr_adamw"`, `OptimizerParams` typing, and lazy `ImportError`.
- [ ] CPU round-trip test through `lerobot`'s `safetensors` optimizer state save/load path.
- [ ] `pre-commit run -a` + `pytest` + linked Community Review PR.
