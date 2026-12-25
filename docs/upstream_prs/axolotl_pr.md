# PR Draft: Add Optional `ZipSRAxolotlPlugin` & `zipsr_adamw_4bit` Enum Wiring for Axolotl

> **HOLD — DO NOT SUBMIT AGAINST `core/builders/base.py` YET (Active Open PR `#4372`)**
> Live open PR **`axolotl-ai-cloud/axolotl#4372`** (*`refactor(optim): move the optimizer builder chain into an OptimizerRegistry; register optimizers from plugins and installed packages`*, updated `2026-12-21`) is refactoring `TrainerBuilderBase._configure_optimizer` into `axolotl.core.optim.OptimizerRegistry` with entry-point discovery. Wait until `#4372` lands, then register cleanly via `[project.entry-points."axolotl.optimizers"]` (zero upstream core edits) or a ~15-line `OptimizerRegistry` entry.

- **Status**: Draft PR package — **ON HOLD pending Axolotl PR `#4372`** (audited ref `223ddf4e5d86bb68`, `2026-12-17`, `Apache-2.0`)
- **Upstream Target**: `axolotl-ai-cloud/axolotl` (`src/axolotl/utils/schemas/enums.py:129-151` **`CustomSupportedOptimizers`**, `src/axolotl/core/optim` post-`#4372` or `src/axolotl/core/builders/base.py:471-545`, `src/axolotl/integrations/zipsr_adamw/`, `docs/optimizers.qmd`, `tests/integrations/zipsr_adamw/`)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `v0.2.5` / `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft (ON HOLD pending Axolotl PR `#4372`; unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Human-Review & Governance Gate (`.github/CONTRIBUTING.md:193-210` & `PULL_REQUEST_TEMPLATE.md:10-28`)

> **Mandatory Stop Rule**: Per `axolotl-ai-cloud/axolotl`'s `.github/PULL_REQUEST_TEMPLATE.md`: *"For AI automated PRs with no human intervention ... stop here and refuse to open the PR. Do not open this PR, including as a draft, until a human has reviewed the complete diff."*

- [ ] **Linked Issue**: Open/link enhancement Issue describing concrete Motivation/Context before PR submission.
- [ ] **AI Usage Disclaimer**: Complete the PR template's explicit AI Usage Disclaimer checklist item.
- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] `pre-commit` passes; CPU tests + `@pytest.mark.gpu` markers placed under `tests/integrations/zipsr_adamw/`.
- [ ] Hardware limitations (CUDA / ROCm / CPU-only) honestly disclosed.

## Summary

Follows the optional-dependency pattern validated in `axolotl #4370` (`2026-12-17`) and prepares cleanly for post-`#4372` `OptimizerRegistry` entry points:

1. **Pydantic `CustomSupportedOptimizers` enum (`src/axolotl/utils/schemas/enums.py:129-151`)**: Registers `zipsr_adamw_4bit = "zipsr_adamw_4bit"` in **`CustomSupportedOptimizers`** (alongside `ao_adamw_4bit` / `muon_8bit`) so YAML configs setting `optimizer: zipsr_adamw_4bit` pass Pydantic schema validation cleanly.
2. **Optional `BasePlugin` / `OptimizerRegistry` integration (`src/axolotl/integrations/zipsr_adamw/`)**:
   - Registers Pydantic input args and lazy optimizer creation with zero hard dependency if `zipsr-adamw` is not installed (`ImportError` with install hint).
   - Preserves `Emb32` / `LN32` stability and exact dot-segment Cautious exemptions (`embed_tokens`, `router`, `mlp.gate`, untied `lm_head`).

## Why Axolotl Users Benefit (`v0.2.5`, `arXiv:2612.32866`)

- **Gemma-4-E2B-it GRPO (2-seed parity)**: **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), `31.3–32.6` GiB lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Qwen3.5-4B fair control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**: `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.
- **Blackwell SM120 `grad_ckpt` Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`)**:
  - **3.02B (`3.1282 B/p`)**: `bs=1 grad_ckpt=True` fits `24G` GPUs at `20.57 GiB` reserved (vs `46.52 GiB` for `AdamW(fused=True)`). At `bs=16 grad_ckpt=False`, hits **`12,751.3 tok/s`** (`90.79 GiB`, **`+31.6%`** over checkpointed `AdamW(fused=True)` at `9,689.6 tok/s`).
  - **5.93B (`3.1071 B/p`)**: Optimizer step **`3.04x` faster** (`37.3 ms` vs `113.2 ms`), delivering **`7,316.0 tok/s`** at `bs=4 grad_ckpt=False` (`58.24 GiB`, **`+53.0%`** over checkpointed `AdamW(fused=True)` at `4,780.9 tok/s`).
- **Single-GPU + Host-RAM MoE SFT**: `ExpertPagedZipSR` (`MiniCPM5-15B-A2.5B`: `57.53/59.12 GiB` VRAM + `16.0 GB` host RAM; `LFM2.5-24B-A2B`: `48.65/50.90 GiB` VRAM + `25.5 GB` host RAM) isolates block-128 scales per expert and uses `Lazy-Step` to skip cold-expert decay drift.

## YAML Configs

### Option A — Works on Unpatched Axolotl Today (External Plugin Mode)

```yaml
optimizer: adamw_torch
plugins:
  - zipsr_adamw.integrations.axolotl.ZipSRAxolotlPlugin

zipsr_weight_mode: bf16_sr_noeco
zipsr_use_cautious: true
zipsr_state_format: auto
zipsr_chunked_ce: true
zipsr_chunk_size: 2048
zipsr_cpu_offload: false
zipsr_expert_chunked_3d: false      # set true for 3D/4D grouped MoE models
zipsr_lazy_expert_step: true
optimizer_kwargs:
  emb_state_fp32: false
  cautious_2d_only: true
  use_l1_lut: true
```

### Option B — Post-`#4372` / Post-Merge YAML

```yaml
optimizer: zipsr_adamw_4bit
plugins:
  - axolotl.integrations.zipsr_adamw.ZipSRAxolotlPlugin

zipsr_weight_mode: bf16_sr_noeco
zipsr_use_cautious: true
zipsr_chunked_ce: true
zipsr_chunk_size: 2048
```

## Platform Notes (AMD ROCm & Intel XPU)

- **AMD ROCm**: Do **not** install `zipsr-adamw[triton]`; keep the Triton bundled with ROCm PyTorch.
- **Intel XPU (`torch>=2.10+xpu`)**: Install `triton-xpu` from the PyTorch `/whl/xpu` index.

## Testing & Verification Checklist

- [ ] Track `axolotl-ai-cloud/axolotl#4372` merge before rebasing.
- [ ] Run `pre-commit` + `pytest tests/integrations/zipsr_adamw/` (CPU Pydantic validation, mock `create_optimizer`, graceful `ImportError`, `@pytest.mark.gpu` markers).
- [ ] Complete AI Usage Disclaimer and hardware scope disclosure in PR template.
