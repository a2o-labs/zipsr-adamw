# RFC: Pure-Python `OptimState4bit` Sqrt-Domain Dyn4 SR, 2D-Only Cautious Masking & `Shard(0)` Parity for `torchao.optim`

- **Status**: Draft RFC GitHub Issue (for human review BEFORE opening on `pytorch/ao`; **Day-1 RFC Issue only — zero Day-1 code PR**)
- **Upstream Target**: `pytorch/ao` (audited ref `3e2683f61744f8de`, `2026-12-14`, `BSD-3`; files: `torchao/optim/{__init__.py,adam.py,subclass_4bit.py}`, `test/test_low_bit_optim.py`, `benchmarks/benchmark_low_bit_adam.py`)
- **Reference Implementation & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft RFC Issue (unsubmitted; `v0.2.7` addendum retained below). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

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

Five arms, same model / data / LR schedule / seeds:

- **A**: `torch.optim.AdamW(fused=True)`, FP32 weights + FP32 state (`12.0 B/p`).
- **B**: `torchao.optim.AdamW4bit(bf16_stochastic_round=True)` on an all-BF16 model ("raw", tied embedding also BF16).
- **C**: `torchao.optim.AdamW4bit(bf16_stochastic_round=True)`, **byte-matched** to ZipSR: BF16 2D trunk, FP32 embedding with 4-bit state, FP32 state on small norms.
- **D1**: `ZipSRAdamW(mode="bf16_sr_noeco", use_cautious=False, emb_state_fp32=False)`. This is the like-for-like algorithmic comparison with C.
- **D2**: same as D1 but `use_cautious=True` (ZipSR default).

### Convergence: GPT-2 124M, FineWeb-10B, 1,000 steps × 65,536 tok, 3 seeds (A100-SXM4-80GB)

`torch 2.14.1+cu130`, `torchao 0.10.0`, `zipsr-adamw 0.2.5`, `micro_bs=16`, `grad_accum=4`, `seq_len=1024`, `lr 6e-4 → 6e-5` cosine, 100 warmup steps, 128 val batches. All 15 runs: `status=ok`, `0` nonfinite steps, step-counter saturation check passed.

| Arm | Persistent B/p | Final val loss (mean ± sd, s42/43/44) | `opt.step()` median in training loop | Peak alloc |
| --- | --- | --- | --- | --- |
| A `AdamW(fused)` | `12.0000` | `5.1758 ± 0.0089` | `2.09 ms` | `8.61 GiB` |
| B torchao 4-bit raw | `3.0635` | `5.1465 ± 0.0110` | `6.98 ms` | `7.04 GiB` |
| C torchao 4-bit matched | `3.6991` | `5.1455 ± 0.0054` | `6.67 ms` | `7.34 GiB` |
| D1 ZipSR no-cautious | `3.6991` | `5.1772 ± 0.0163` | `2.98 ms` | `7.64 GiB` |
| D2 ZipSR default (cautious) | `3.6991` | **`5.0831 ± 0.0025`** | `3.05 ms` | `7.64 GiB` |

Honest reading:

- **Like-for-like (C vs D1)**: at identical `3.6991 B/p`, ZipSR's fused step is **`2.24x`** faster inside the training loop. However, D1 ends `+0.032` nats **behind** torchao C (about 2.6 pooled sd over 3 seeds). D1 tracks FP32 AdamW (`5.1772` vs `5.1758`). At this scale, torchao's quantile 4-bit state lands slightly below both.
- **ZipSR default (D2)**: cautious masking gives `−0.062` nats vs C and `−0.093` vs FP32, with the lowest seed variance. This is an optimizer-algorithm difference (Cautious), not a quantizer difference, and could be offered to torchao as the opt-in `cautious_2d_only` flag (PR 2 below).
- **Peak allocation**: ZipSR peaks `+0.31 GiB` above C at 124M. The fused kernel's transient workspace is not yet tuned for small models.
- **End-to-end throughput** is dominated by forward/backward at 124M. A, C, D1 and D2 run at about `78k tok/s`; B reaches `115k tok/s` only because its embedding/LM head is BF16. That is a model-precision difference, not an optimizer one.

### Isolated `opt.step()` microbench (A100-SXM4-80GB and RX 7800 XT)

| Model | GPU | C torchao matched | D1 ZipSR | Speedup | B/p (C / D1) | Peak alloc (C / D1) |
| --- | --- | --- | --- | --- | --- | --- |
| 124M | A100 (`torchao 0.10.0`) | `67.73 ms` | `3.80 ms` | `17.8x` | `3.6991 / 3.6991` | `1.94 / 1.34 GiB` |
| 124M | RX 7800 XT, ROCm 6.4 (`torch 2.9.1`, `torchao 0.16.0`) | `23.39 ms` | `4.05 ms` | `5.78x` | `3.6991 / 3.6991` | `1.94 / 1.38 GiB` |
| 1.5B | A100 | `158.49 ms` | `24.09 ms` | `6.58x` | `3.2553 / 3.1592` | `11.18 / 11.76 GiB` |
| 3.5B | A100 | `184.84 ms` | `55.32 ms` | `3.34x` | `3.1797 / 3.1213` | `25.45 / 28.79 GiB` |

Caveats:

- The isolated microbench (cold state, single step timed in a loop) shows much larger torchao step times than the warmed in-loop measurement above (`67.7 ms` vs `6.7 ms` at 124M). We treat the **in-loop `2.24x`** as the conservative headline and report the microbench only as an upper bound until the gap is explained. We may be timing a torchao compile or guard path that real training amortizes.
- At 1.5B/3.5B, ZipSR peak allocation is `0.6–3.3 GiB` **higher** than torchao. Fused-kernel workspace sizing is a known item to fix.
- At 1.5B the harness keeps the untied LM head FP32 for arm C, so the B/p values differ slightly (`3.2553` vs `3.1592`).
- torchao versions differ across GPUs (`0.10.0` on A100 vs `0.16.0` on ROCm); both use the public `AdamW4bit(bf16_stochastic_round=True)` API.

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

## v0.2.7 Root-Cause Addendum (2026-12-23)

All three open caveats noted in the A100 head-to-head section above have now been root-caused (with the peak-allocation bug fixed in `v0.2.7` on `RX 7800 XT ROCm 6.4`, `torchao 0.16.0`; post-fix `v0.2.7` A100 isolated microbench re-measurements measuring peak allocated VRAM after the `_mt_cache` leak fix — distinct from the pre-fix table above — are tracked in `pytorch/ao#5261`: `1.5B` `8.146` vs `6.678 GiB` / `6.49×`, `3.5B` `18.449` vs `16.247 GiB` / `3.29×`, plus `OLMoE-1B-7B` `33.51` resident / `26.81 GiB` expert-paged — keeping the `2.24×` in-loop measurement as the conservative headline):

1. **Peak allocation (`+0.6–3.3 GiB` at `1.5B/3.5B`) — real `_mt_cache` bug fixed**:
   - `build_or_get_mt_bucket` in `src/zipsr_adamw/core/step_dispatch.py` kept `bucket["entries"][i]["g"] = it["g_local"]` inside `optimizer._mt_cache` across steps even after `opt.zero_grad(set_to_none=True)`.
   - Releasing `entry["g"] = None` in `finally:` immediately after `launch_mt_fn(...)` frees **`169` dead gradient refs (`2.4189 GiB`)** on `1.5B` (`RX 7800 XT`):
     - Peak alloc: **`11.7756 GiB → 9.5998 GiB` (`-2.1758 GiB`)** — now below the A100 `torchao C` reference (`11.1761 GiB`).
     - Post-`zero_grad` alloc: **`9.1112 GiB → 6.6913 GiB` (`-2.4199 GiB`, `0` stale refs)**.
2. **`17.8×` isolated microbench vs `2.24×` in-loop gap — CPU Dynamo dispatch bound**:
   - `torchao/optim/adam.py:142` invokes `torch.compile(single_param_adam, fullgraph=True, dynamic=False)` inside the `for p in group["params"]` loop under `disable_cache_limit()`.
   - On `RX 7800 XT` (`124M`), isolated `arm_c` is 100% CPU-dispatch-bound (`24.2642 ms` CPU submit vs `24.2565 ms` GPU event). Inside a training loop, backward work overlaps those CPU Dynamo guard checks (`24.26 → 14.52 ms` on ROCm; `67.73 → 6.67 ms` on A100), confirming **`2.24×` in-loop** is the right conservative metric.
3. **`D1` (`5.1772`) vs `torchao C` (`5.1455`, `+0.0317` nats) — unsigned linear `v` implicit damping**:
   - CPU quantizer ablation (`2,048×128`, `2%` `15×` outlier grads) compares `torchao` `OptimState4bit` (`subclass_4bit.py:35-41`: `create_dynamic_map(True, 3, 4)` `m`, unsigned linear `[0.0625..1.0]` `v` with **no zero**, RTN) against ZipSR (`NF4` `m` RTN + `Dyn4` `[0.0..1.0]` preconditioner-space SR).
   - `torchao`'s missing `0.0` floors `v >= 0.0625 * amax` (`v_rel_rmse=0.63044` vs ZipSR `0.04939`), damping small-element steps in outlier blocks to **`0.20843×`** (`update_norm_ratio=0.41496×`). That implicit variance-floor damping landed slightly below FP32 AdamW (`5.1455` vs `5.1758`) on 1,000-step 124M FineWeb @ `lr=6e-4`, whereas ZipSR `D1` faithfully tracks FP32 AdamW (`5.1772`, Δ=`+0.0014`) and wins the anisotropic quadratic (`0.083957` vs `0.120429`; Cautious `0.019087`).
