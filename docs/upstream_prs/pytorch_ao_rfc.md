# RFC: Pure-Python `OptimState4bit` Sqrt-Domain Dyn4 SR, 2D-Only Cautious Masking & `Shard(0)` Parity for `torchao.optim`

- **Status**: Draft RFC GitHub Issue (for human review BEFORE opening on `pytorch/ao`; **Day-1 RFC Issue only — zero Day-1 code PR**)
- **Upstream Target**: `pytorch/ao` (audited ref `3e2683f61744f8de`, `2026-12-14`, `BSD-3`; files: `torchao/optim/{__init__.py,adam.py,subclass_4bit.py}`, `test/test_low_bit_optim.py`, `benchmarks/benchmark_low_bit_adam.py`)
- **Reference Implementation & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])

## Pre-Submission Compliance Gates (`pytorch/ao` `CONTRIBUTING.md:92-96` & `torchao/optim/README.md`)

- [ ] **Meta CLA signed**: `[CONFIRM BEFORE FILING: https://code.facebook.com/cla signed for submitting GitHub account]`
- [ ] **RFC Issue first**: Open strictly as a design RFC issue and wait for maintainer scope sign-off before opening implementation PRs. Recent external optimizer PRs **`#4692`** (*COAT FP8 optimizer*) and **`#4686`** (*custom `compile_backend` for low-bit Adam*) were both **closed unmerged (`2026-12-11`)**, confirming a high review bar against large monolithic optimizer PRs.
- [ ] **Architecture boundary**: Keep `torchao/optim` strictly **pure-Python `TorchAOBaseTensor` subclass + `torch.compile()`** (`OptimState4bit` / `AdamW4bit`). External custom Triton v3 / ROCm kernels remain outside `pytorch/ao` in `zipsr-adamw` on PyPI.
- [ ] **Repo lint & formatting**: Verify `ruff==0.11.6`, 2-space indentation where applicable in existing `optim` subclass files, and 80-character line limit before any follow-up code PR.
- [ ] **Human review completed**: Diffs and text reviewed by a human maintainer prior to posting.

## Summary

`torchao.optim` already ships `OptimState4bit`, `AdamW4bit`, and experimental `bf16_sr` weight updates built on composable `TorchAOBaseTensor` subclasses compiled via `torch.compile()`. This RFC proposes **three small, opt-in, pure-Python subclass enhancements** that keep external Triton kernels cleanly out of `pytorch/ao` while bringing key stability and scaling wins validated in `zipsr-adamw` `v0.2.5` (`arXiv:2612.32866`):

1. **Zero-division preconditioner-space `Dyn4` stochastic rounding (`subclass_4bit.py`)**: Formulates 4-bit second-moment SR strictly without division in the hot path, preserving `d_r > d_l` endpoint guards and exact `u = 0` codebook fidelity across dynamic scales (`1e-6` to `1e3`), expressible cleanly in pure PyTorch ops for `torch.compile()`.
2. **Optional 2D-only Cautious masking (`adam.py` / `subclass_4bit.py`)**: Applies sign-agreement masking strictly to `ndim >= 2` non-embedding, non-router weights (`embed_tokens`, routing gates `router` / `mlp.gate`, norms, biases, and untied `lm_head` exempt via `param_type` / parameter-group tags) to stabilize RLVR/SFT runs without hurting calibration-sensitive 1D/vocab layers.
3. **Lossless block-128 `dim=0` (`Shard(0)` FSDP2) slicing & dequant-slice-requant fallback (`subclass_4bit.py`, `__init__.py`)**: Ensures block-aligned `dim=0` slicing stays zero-loss for FSDP2 sharding, documents explicit fallback semantics for `dim != 0` (`Shard(1)` TP), and accounts for tiny scalar telemetry consistently.

> **Architectural Scope Note**: Multi-tensor persistent Triton v3 kernels, ROCm `waves_per_eu=2` HIP launch profiles, and CPU/NVMe expert paging live permanently in the external `zipsr-adamw` PyPI package and are **not** proposed for inclusion inside `torchao/optim/`.

## Motivation & Verified Benchmarks (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

- **Persistent footprint (`emb_state_fp32=False` default)**:
  - `2.0 B/p` masterless BF16 weights + `1.0625 B/p` 4-bit block-128 state (`0.5 B/p` `m`, `0.5 B/p` `v`, `0.0625 B/p` FP32 scales) = **`3.0625 B/p`** on 2D BF16 trunk weights.
- **Gemma-4-E2B-it GRPO (2-seed parity)**: **`85.5%` vs `85.5%`** (`seed=43`: `86.0%` vs `82.0%`), **`5.52x`** smaller optimizer state (`6.252` vs `34.486` GiB), `31.3–32.6` GiB lower peak allocation, **`1.86–1.90x`** faster `opt.step()`, `0` nonfinite steps.
- **Qwen3.5-4B fair control (`fp32 + HostAnchorW0 + WiSE-FT(0.7)` vs ZipSR)**: `0.16393` / `+0.49062` (`73.474` GiB, `585.91` ms) vs `0.16807` / `+0.54989` (`38.018` GiB, `505.26` ms) → **`1.93x`** lower VRAM, **`1.16x`** faster step.
- **Verified Blackwell SM120 Crossover (`NVIDIA RTX PRO 6000 Blackwell`, `seq_len=1024`)**:
  - `ModernLlama_3.48B` class (`3.02B` actual params, `3.1282 B/p`): `19.2 ms` vs `57.5 ms` (`3.0x` faster step); `bs=16 grad_ckpt=False` hits `12,751.3 tok/s` (`90.79 GiB`, **`+31.6%`** over checkpointed `AdamW(fused=True)` at `9,689.6 tok/s`).
  - `ModernLlama_6.74B` class (`5.93B` actual params, `3.1071 B/p`): `37.3 ms` vs `113.2 ms` (`3.04x` faster step); `bs=4 grad_ckpt=False` hits `7,316.0 tok/s` (`58.24 GiB`, **`+53.0%`** over checkpointed `AdamW(fused=True)` at `4,780.9 tok/s`).
- **Verified `2x Tesla T4` NCCL `FSDP2` + `step_in_backward`**: zero Triton bypass (`365` launches/rank), `DCP 2->1` exact `0.0` shard parity (`[191, 128]` uneven shapes).

## Head-to-Head vs `torchao.optim.AdamW4bit(bf16_stochastic_round=True)`

`[PENDING LIVE A100/ROCm HARVEST]` — The 5-arm controlled head-to-head table comparing `torchao.optim.AdamW4bit(bf16_stochastic_round=True)` vs `ZipSRAdamW` (`bf16_sr_noeco`, `bf16_int8_kahan`), `AdamW(fused=True)`, and `BF16 RTN` under matched LR/seed/throughput accounting will be inserted here once the live A100/ROCm harvest completes.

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
