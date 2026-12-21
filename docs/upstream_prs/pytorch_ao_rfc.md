# RFC: Pure-Python `OptimState4bit` Sqrt-Domain Dyn4 SR, 2D-Only Cautious Masking & `Shard(0)` Parity for `torchao.optim`

- **Status**: Draft RFC GitHub Issue (for human review BEFORE opening on `pytorch/ao`; Day-1 RFC Issue only — zero Day-1 code PR)
- **Upstream Target**: `pytorch/ao` (`torchao/optim/`, `test/test_low_bit_optim.py`, `benchmarks/benchmark_low_bit_adam.py`)
- **Reference Implementation**: `a2o-labs/zipsr-adamw` (Apache-2.0, `zipsr-adamw==0.2.0`, built on `v0.1.3` GA)

## Pre-Submission Compliance Gates (`pytorch/ao` `CONTRIBUTING.md` & `torchao/optim/README.md`)

- [ ] **Meta CLA signed**: `[CONFIRM BEFORE FILING: https://code.facebook.com/cla signed for submitting GitHub account]`
- [ ] **RFC Issue first**: Open strictly as a design RFC issue (matching `#3264`, `#4557`, `#4949`) and wait for maintainer scope sign-off before opening implementation PRs.
- [ ] **Architecture boundary**: Keep `torchao/optim` strictly **pure-Python `TorchAOBaseTensor` subclass + `torch.compile()`** (`OptimState4bit` / `AdamW4bit`). External custom Triton v3 / ROCm kernels remain outside `pytorch/ao` in `zipsr-adamw` on PyPI (noting `#4686` low-bit Adam custom `compile_backend` closed unmerged).
- [ ] **Repo lint & formatting**: Verify `ruff==0.11.6`, 2-space indentation where applicable in existing `optim` subclass files, and 80-character line limit before any follow-up code PR.
- [ ] **Human review completed**: Diffs and text reviewed by a human maintainer prior to posting.

## Summary

`torchao.optim` already ships `OptimState4bit`, `AdamW4bit`, and experimental `bf16_sr` weight updates built on composable `TorchAOBaseTensor` subclasses compiled via `torch.compile()`. This RFC proposes **three small, opt-in, pure-Python subclass enhancements** that keep external Triton kernels cleanly out of `pytorch/ao` while bringing key stability and scaling wins validated in `zipsr-adamw` `v0.1.3` GA:

1. **Zero-division preconditioner-space `Dyn4` stochastic rounding (`subclass_4bit.py`)**: Formulates 4-bit second-moment SR strictly without division in the hot path, preserving `d_r > d_l` endpoint guards and exact `u = 0` codebook fidelity across dynamic scales (`1e-6` to `1e3`), expressible cleanly in pure PyTorch ops for `torch.compile()`.
2. **Optional 2D-only Cautious masking (`adam.py` / `subclass_4bit.py`)**: Applies sign-agreement masking strictly to `ndim >= 2` non-embedding, non-router weights (`embed_tokens`, routing gates `router` / `mlp.gate`, norms, biases, and untied `lm_head` exempt via `param_type` / parameter-group tags) to stabilize RLVR/SFT runs without hurting calibration-sensitive 1D/vocab layers.
3. **Lossless block-128 `dim=0` (`Shard(0)` FSDP2) slicing & dequant-slice-requant fallback (`subclass_4bit.py`, `__init__.py`)**: Ensures block-aligned `dim=0` slicing stays zero-loss for FSDP2 sharding, documents explicit fallback semantics for `dim != 0` (`Shard(1)` TP), and accounts for tiny scalar telemetry (`ema_grad_norm` / `ema_norm_step`) consistently.

> **Architectural Scope Note**: Multi-tensor persistent Triton v3 kernels, ROCm `waves_per_eu=2` HIP launch profiles, and CPU/NVMe expert paging live permanently in the external `zipsr-adamw` PyPI package and are **not** proposed for inclusion inside `torchao/optim/`.

## Motivation & Verified Benchmarks (`zipsr-adamw` `v0.1.3` GA / Calibration Suite)

- **Persistent footprint (`emb_state_fp32=False` default)**:
  - `2.0 B/p` masterless BF16 weights + `1.0625 B/p` 4-bit block-128 state (`0.5 B/p` `m`, `0.5 B/p` `v`, `0.0625 B/p` FP32 scales) = **`3.0625 B/p`** on 2D BF16 trunk weights (`3.699 B/p` end-to-end on GPT-2 124M, `3.152 B/p` on ModernLlama 3.48B, `3.101 B/p` on ModernLlama 6.74B).
- **Verified NVIDIA Blackwell SM120 `grad_ckpt` Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`, `torch 2.14.1+cu130`)**:
  - `ModernLlama_3.48B` class (`3.02B` actual params, `3.1282 B/p`):
    - Optimizer step speed: **`19.2 ms`** vs `57.5 ms` (`AdamW(fused=True)`) = **`3.0x` faster optimizer step**.
    - At `bs=16`, `grad_ckpt=False`: `ZipSRAdamW` fits in **`90.79 GiB` reserved (`88.08 GiB` alloc)** at **`12,751.3 tok/s`** (**`+31.6%`** over `AdamW(fused=True)` with `grad_ckpt=True` at `9,689.6 tok/s`; `AdamW(fused=True)` with `grad_ckpt=False` **OOMs** on `94.97 GiB` capacity!).
    - At `bs=1`, `grad_ckpt=True`: `20.57 GiB` reserved (`fits_24gb=True`), vs `46.52 GiB` for `AdamW(fused=True)`.
  - `ModernLlama_6.74B` class (`5.93B` actual params, `3.1071 B/p`):
    - Optimizer step speed: **`37.3 ms`** vs `113.2 ms` (`AdamW(fused=True)`) = **`3.04x` faster optimizer step**.
    - At `bs=4`, `grad_ckpt=False`: `ZipSRAdamW` fits in **`58.24 GiB` reserved** (`fits_80gb=True`) at **`7,316.0 tok/s`** (**`+53.0%`** over `AdamW(fused=True)` with `grad_ckpt=True` at `4,780.9 tok/s`, and **`+31.2%`** over `AdamW(fused=True)` `bs=16 grad_ckpt=True` at `5,577.5 tok/s`; `AdamW(fused=True)` `bs=4 grad_ckpt=False` **OOMs**!).
- **Verified AMD RX 7800 XT (`v0.1.3` GA ROCm 6.4 gate, external Triton v3 baseline)** & **`2x Tesla T4` NCCL (`CUDA 13.0`)**:
  - `GPT-2 124M` RX 7800 XT: **`2.17x`** (`2.1721x`, `4.3682 ms` vs `9.4881 ms`); `ModernLlama 125M`: **`2.05x`** (`2.0485x`, `4.712 ms` vs `9.6524 ms`) vs `AdamW(fused=True)` (prior `v0.1.1` baseline: `2.52x` / `2.41x`).
  - `2x Tesla T4` NCCL `FSDP2` + `step_in_backward`: zero Triton bypass (`365` launches/rank), `DCP 2->1` exact `0.0` shard parity (`[191, 128]` uneven shapes).

## Proposed Incremental Patch Roadmap (Post-RFC Sign-Off Only)

| Stage | Scope | Target Files in `pytorch/ao` | Risk |
| --- | --- | --- | --- |
| Step 0 | **This RFC GitHub Issue** (design alignment + `OptimState4bit` API feedback) | GitHub Issue only (no code PR yet) | None |
| PR 1 | Opt-in zero-div `Dyn4` SR helper + exact CPU `u = 0` parity tests | `torchao/optim/subclass_4bit.py`, `test/test_low_bit_optim.py` | Low |
| PR 2 | Opt-in `cautious_2d_only` flag in `AdamW4bit` + param-group/DTensor `Shard(0)` tests | `torchao/optim/adam.py`, `torchao/optim/__init__.py`, `test/test_low_bit_optim.py` | Low-Med |

## Non-Goals

- Does **not** replace `AdamW8bit`, `AdamW4bit`, or `OptimState4bit` defaults.
- Does **not** introduce custom Triton kernels or non-PyTorch runtime dependencies into `torchao/optim`.
- Does **not** ship CPU/NVMe expert-paging harnesses in `pytorch/ao`.

## Verification Plan (For Follow-Up Code PRs)

- `ruff==0.11.6` formatting & lint check (80-char line limit, repository style).
- CPU parity tests in `test/test_low_bit_optim.py` at `u = 0` across 16 `Dyn4` levels and scales `(1e-6 .. 1e3)`.
- `torch.compile()` traceability test confirming zero graph breaks on `OptimState4bit` subclasses.
- `benchmarks/benchmark_low_bit_adam.py` run reporting `max_memory_allocated`, `max_memory_reserved`, and tokens/s.
