# zipsr-adamw

**[Docs & `llms.txt`](https://a2o-labs.github.io/zipsr-adamw/)** · **[PyPI (`v0.1.1`)](https://pypi.org/project/zipsr-adamw/)** · **[Hardware Benchmarks (Hugging Face)](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)** · **[CITATION.cff](./CITATION.cff)**

Masterless BF16 + 4-bit stochastic-rounded AdamW optimizer (`NF4` first moment + preconditioner-space `Dyn4` second moment with block-128 scaling), Triton v3 fused kernels for CUDA and ROCm, zero-graph-break chunked linear cross-entropy, and PyTorch distributed integrations.

Licensed under Apache-2.0 (`requires-python>=3.10`, core runtime dependency: `torch>=2.4` only — no `numpy`, no `triton`, and no C++ extensions required for import or CPU execution).

## Design Summary

- **Optimizer state footprint (default `emb_state_fp32=False`, matching paper defaults)**:
  - `bf16_sr_noeco` (default): `2.0 B/p` weights (BF16 SR) + `1.0625 B/p` 4-bit state (`0.5 B/p` packed `m` + `0.5 B/p` packed `v` + `0.0625 B/p` FP32 block-128 scales) = **`3.0625 B/p`** persistent on large 2D BF16 matrices. With FP32 embeddings + 1D norms and 4-bit embedding moments (`emb_state_fp32=False`), end-to-end analytical persistent totals are **`~3.70 B/p`** on GPT-2 124M and **`~3.15 B/p`** on 3.48B LLMs (`emb_state_fp32=True` retains FP32 embedding moments, raising GPT-2 124M to `~5.90 B/p`).
  - `bf16_rtn_eco050`: `3.0625 B/p` persistent on 2D matrices (RTN weights + bounded error feedback into `m`, default `eco_ef_cap=0.15`).
  - `bf16_int8_kahan`: `4.0625 B/p` persistent on 2D matrices (adds `1.0 B/p` signed INT8 sub-ULP Kahan residual).
  - `fp32_master`: `5.0625 B/p` persistent on 2D matrices (FP32 parameters + 4-bit state).
  - Note: `build_zipsr_adamw(..., cast_2d_to_bf16=True)` casts quantized 2D+ FP32 weights to BF16 when `mode != "fp32_master"`. Calling `ZipSRAdamW` directly on FP32 parameters preserves full 23-bit mantissa precision (`WEIGHT_MODE_FP32_MASTER` per parameter). 1D parameters (`ndim < 2`), tensors with `numel < 4096`, and tensors not divisible by `128` fall back to FP32 optimizer state while preserving the configured BF16 writeback policy (SR / Kahan / ECO) on BF16 fallback tensors.
- **Cross-platform Triton v3 kernels (`zipsr_adamw.kernels.triton_v3`)**:
  - 64-bit pointer offset indexing (`int64`) avoiding signed 32-bit overflow above `2^31` elements.
  - Full 64-bit deterministic Philox-4x32 keys (`k0`, `k1`) + 64-bit byte offsets + device-resident `step` counter (`ctr2`, `ctr3`) so `capturable=True` replays stay unbiased across steps without host sync.
  - Bucketed multi-tensor eager launch (`launch_zipsr_multitensor_step` via `_mt_cache`) plus `torch._foreach_*` vectorization for FP32 1D norms.
  - Registered via `torch.library.triton_op` + `wrap_triton` (both scalar `zipsr_adamw::step_single` and zero-sync `zipsr_adamw::step_single_captured`); `maxnreg` is injected inside the op only on non-HIP CUDA devices when supported, never bypassing `triton_op`.
- **Memory-efficient loss (`zipsr_adamw.losses.chunked_ce`)**:
  - `chunked_linear_cross_entropy` (alias `chunked_lm_head_cross_entropy`) accepts `lm_head: nn.Module | torch.Tensor` and `chunk_size` / `chunk_tokens`.
  - Zero `.item()` host syncs, zero boolean indexing, and analytical softmax/softcap/z-loss backward accumulating weight gradients in-place via `addmm_` (`0` Dynamo graph breaks, compatible with `torch.compile(fullgraph=True)`).
  - Supports `shift_labels`, `n_items`, `label_smoothing`, `logit_softcapping`, `logit_scale_multiply`, `logit_scale_divide`, `z_loss`/`z_loss_weight`, adaptive `target_mb`, BF16-hidden + FP32-head alignment, and safe all-ignored wrapped-module fallback with a `requires_grad=True` anchor.
- **Parameter grouping (`zipsr_adamw.grouping`)**:
  - Exact dot-separated segment matching for `DEFAULT_EXEMPT_CAUTIOUS_PATTERNS` (`lm_head`, embeddings, `router`, `mlp.gate`, `gate`) so MoE `mlp.gate` is exempted while dense SwiGLU `mlp.gate_proj` remains masked.
  - Promotes `nn.Embedding`, norm layers, and direct positional/cls `nn.Parameter` attributes (`pos_embed`, `cls_token`) to FP32.
- **Distributed & framework integrations**:
  - `ZipSRState4Bit` (`TorchAOBaseTensor` when `torchao` is installed, else pure `torch.Tensor` subclass) with arbitrary same-numel `view`/`_unsafe_view`, `empty_like`, `new_empty`, `cat`, lossless block-128-aligned `dim=0` slicing, and explicit lossy dequant-slice-requant fallback for `dim!=0` (`Shard(1)` TP).
  - `DDPTransientFP32GradController` using `bucket.gradients()`, active-parameter tracking (keeping unused params `grad=None` with zero decay), CUDA async event recording/waiting, and missing-bucket rank-sync failure checks.
  - Adapters for TorchTitan (`state_format="auto"`, `match_titan_param_group` returning split groups, zero-step `init_optim_state`), Accelerate (`AccelerateZipSRBridge`), Hugging Face Trainer (`optimizers=(make_zipsr_factory(model, ...), None)`), LLaMA-Factory (`ZipSRTrainerMixin`), and Axolotl (custom plugin registration template).

## v0.2 Preview Features

### Pinned Host Offload (`CPUOffloadZipSR`)

Keep 4-bit optimizer states persistently in host CPU RAM (pinned with double-buffered async H2D/D2H streams on CUDA/ROCm; zero-copy synchronous passthrough on CPU) while holding only weights + activations on device:

```python
from zipsr_adamw import CPUOffloadZipSR, build_zipsr_adamw

bundle = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=1e-3)
opt = CPUOffloadZipSR(bundle.optimizer, pin_memory=True, double_buffer=True)
loss.backward()
opt.step()
opt.zero_grad(set_to_none=True)
print(opt.report_device_vs_host_bytes())
```

### Muon + ZipSR Auxiliary (`MuonWithZipSRAux`)

Route hidden 2D matrices (including dense SwiGLU `mlp.gate_proj`) to Muon (external `muon_optimizer` or built-in 5-step Newton-Schulz orthogonalization) and embeddings, `lm_head`, `router`/`mlp.gate`, and 1D norms/biases to `ZipSRAdamW` (`emb_state_fp32=False`, `cautious_2d_only=True`):

```python
from zipsr_adamw import MuonWithZipSRAux

opt = MuonWithZipSRAux(model, muon_lr=0.02, aux_lr=3e-4, weight_decay=0.1)
loss.backward()
opt.step()
opt.zero_grad(set_to_none=True)
```

## Quick Install

```bash
# Core (CPU / pure PyTorch)
pip install zipsr-adamw

# Optional GPU Triton kernels (CUDA ONLY; see ROCm warning below)
pip install "zipsr-adamw[triton]"

# Optional dev tools / HF integrations / torchao subclass
pip install "zipsr-adamw[dev]"
pip install "zipsr-adamw[bench]"
pip install "zipsr-adamw[scaling]"
```

> **ROCm & Intel XPU Warning**: On AMD ROCm systems, **do NOT** run `pip install "zipsr-adamw[triton]"`; PyPI `triton>=3.0` can overwrite `pytorch-triton-rocm`. Use the Triton wheel bundled with your ROCm PyTorch installation. On Intel XPU with PyTorch `>=2.10+xpu`, use `triton-xpu` from the PyTorch `/whl/xpu` index (not legacy `pytorch-triton-xpu`).

## What's New in `v0.1.1`

- **ROCm RDNA3/4 & CDNA3 + Intel `torch.xpu` Backend Profiles**: Hardware-aware Triton v3 launch defaults (`num_warps=1`, `num_stages=1`, `waves_per_eu=2` strictly on `IS_HIP`, `blocks_per_program_mt=4`, uncapped `mt_max_numel`), explicit `LUT_CACHE_MOD=".ca"` preserved across CUDA/ROCm/XPU (avoiding `triton-xpu` `.cg` bypass), scalar 64-bit SGPR block bases + `_philox4x32_scalar_hi`, and race-free `_mt_cache` LRU (`128` entries, stream-keyed).
- **Verified Hardware Gains (`v0.1.1`)**:
  - **AMD RX 7800 XT (ROCm 6.4, pure default settings, `0` register spills)**: `GPT-2 124M` **`2.52x`** (`3.59 ms` vs `9.05 ms` `AdamW(fused)`, `0.75 GiB` alloc) and `ModernLlama 125M` **`2.41x`** (`3.89 ms` vs `9.36 ms`, `0.74 GiB` alloc), up from `0.78x` / `0.83x` in `v0.1.0`; `2/2` GPU pytest PASS, `emb_fp32_numel=0`, `40`-group LLRD `0` thrashing.
  - **NVIDIA `2x Tesla T4` (CUDA 13.0 NCCL)**: `2/2` GPU pytest PASS, `0` Triton bypass / `365` Triton calls per rank in internal FSDP2 step-in-backward verification, `DCP 2->1` & uneven `[191, 128]` `0.0` diff, `40`-group LLRD `0` thrashing, and `0.0 * NaN = NaN` Triton protection.
- **RLVR Chunked Log-Probs & Entropy (`zipsr_adamw.losses.chunked_per_token_logps_and_entropy`)**: Zero-`.item()` exact chunked per-token log-probabilities and Shannon entropy with causal-shift leakage guard (`shift_inputs=True`) and autograd-safe empty returns.
- **Apache-2.0 Framework Integrations (`zipsr_adamw.integrations`)**: `trl` (`ZipSRSFTTrainer`, `ZipSRGRPOTrainer`), `verl` (`build_verl_tier0_config`, `tag_verl_model_for_zipsr`, `ZipSRVerlAdamW`), `axolotl` (`ZipSRAxolotlPlugin`), and `llamafactory` (`ZipSRTrainerMixin`, `build_llamafactory_zipsr_optimizer`, `patch_llamafactory_custom_trainer`).

## Minimal Usage

```python
import torch
from zipsr_adamw import build_zipsr_adamw
from zipsr_adamw.losses import chunked_linear_cross_entropy

model = MyModel()
bundle = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=1e-3, weight_decay=0.1)
optimizer = bundle.optimizer

with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = chunked_linear_cross_entropy(hidden, lm_head, labels=input_ids, shift_labels=True)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

## Known Limitations (`v0.1.1`)

- When `promote_embeddings=True` / `promote_norms=True` is combined with `cast_2d_to_bf16=True`, run forward passes under `torch.amp.autocast(..., dtype=torch.bfloat16)` (or pass `cast_2d_to_bf16=False`) to avoid FP32-embedding into BF16-linear dtype mismatches.
- Direction #3 (`FSDP2StepInBackwardController` and `ZeroSyncInBackwardClipper`) is deferred out of the top-level `v0.1.1` API to `v0.2` (remains internal under `zipsr_adamw.distributed.fsdp2_controller` while GA/offload/multi-GPU checks finalize).
- Live hardware verification on Intel XPU (`torch.xpu` + `triton-xpu`) and AMD CDNA3 (`gfx942`/`gfx950`) awaits external hardware windows.
- `step_in_backward=True` auto-installs backward hooks in `ZipsrEmb32StepController.__init__` and flushes leftover microstep grads in `controller.step()`, but remains structurally incompatible with global `max_grad_norm`, `DTensor` sharded parameters, `DDPTransientFP32GradController` hooks, and `GradScaler`.
- `fsdp2_unshard=True` in `chunked_linear_cross_entropy` and `chunked_per_token_logps_and_entropy` wraps only forward chunk execution; preventing repeated FSDP2 resharding during `loss.backward()` requires configuring `set_reshard_after_forward(False)` outside the loss call.
- Hugging Face `Trainer(optimizer_cls_and_kwargs=...)` does not pass `model` or parameter names to `Optimizer.__init__`; pass `optimizers=(make_zipsr_factory(model, ...), None)` or subclass `Trainer.create_optimizer(self)` for full Emb32/LN32 and untied-`lm_head`/router protection.
- `load_state_dict` uses Schema v2 (`zipsr_meta`) and fails closed on header/dtype mismatch; use `migrate_v1_state_dict()` to upgrade legacy Schema v1 (`"m"`/`"v"`) checkpoints.
- `use_transient_fp32_grad="auto"` activates transient FP32 gradient accumulation only when `grad_accum >= 5`; `scale_grads_by_inv_ga` defaults to `False`.

## Optimizer Comparison

| Optimizer | Weight Precision | 2D Matrix Persistent Bytes/Param | Core Runtime Deps | Native ROCm Triton v3 | FSDP2 / DTensor / DCP |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `torch.optim.AdamW(fused=True)` | FP32 (or BF16+FP32 master) | `12.0`–`16.0` B/p (FP32 master + m + v) | PyTorch | PyTorch built-in | Yes |
| `bitsandbytes` 8-bit AdamW | FP32/BF16 | `~6.0`–`10.0` B/p (depends on master weights) | PyTorch + native CUDA/ROCm lib | Varies by build | Partial |
| **`zipsr-adamw` (`bf16_sr_noeco`)** | **Masterless BF16 (SR)** | **`3.0625` B/p** (`2.0 + 0.5 + 0.5 + 0.0625`) | **`torch>=2.4` only** | **Yes (`gfx1101` verified `2.523x`)** | **Yes (`2->1` resharding)** |

Verified pure-default AMD Radeon RX 7800 XT (`gfx1101`, ROCm `6.4`, PyTorch `2.9.1+rocm6.4`, Triton `3.5.1`, `warmup=20`, `iters=50`): `GPT2_124M_equiv` (`124.4M` params) runs in **`3.5879 ms`** vs `9.0507 ms` `AdamW(fused=True)` (**`2.523x` speedup**, live alloc `0.7519` vs `1.8573 GiB`), and `ModernLlama_125M_equiv` (`134.1M` params) runs in **`3.8936 ms`** vs `9.3641 ms` (**`2.405x` speedup**, live alloc `0.7433` vs `2.0035 GiB`) with `waves_per_eu=2`, `blocks_per_program_mt=4`, and `0` register spills. Verified raw telemetry JSONs are published at [lngel/zipsr-adamw-benchmarks](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks).

## FAQ

1. **How does `zipsr-adamw` reduce AdamW memory to `3.0625` B/p without FP32 master weights?**
   On large 2D BF16 weight matrices, `bf16_sr_noeco` keeps `2.0 B/p` BF16 weights updated with unbiased 64-bit Philox stochastic rounding, `0.5 B/p` packed `NF4` first moment (`m`), `0.5 B/p` packed preconditioner-space `Dyn4` second moment (`v`), and `0.0625 B/p` FP32 block-128 scales (`3.0625 B/p` total persistent state).
2. **Does `zipsr-adamw` run natively on AMD ROCm GPUs?**
   Yes. Its Triton v3 kernels target both CUDA and AMD ROCm natively with architecture-aware `BackendProfile` defaults (verified on RX 7800 XT `gfx1101`, ROCm `6.4`, `0` VGPR/SGPR spills). On ROCm, keep the bundled `pytorch-triton-rocm` package instead of installing PyPI `zipsr-adamw[triton]`.
3. **How do I install `zipsr-adamw` with CUDA vs ROCm vs CPU-only PyTorch?**
   Run `pip install zipsr-adamw` for CPU/pure PyTorch (`torch>=2.4` only), `pip install "zipsr-adamw[triton]"` on NVIDIA CUDA, and avoid the `[triton]` extra on AMD ROCm. On Intel XPU (`PyTorch >= 2.10+xpu`), install `triton-xpu` from the PyTorch `/whl/xpu` index.
4. **Is `zipsr-adamw` compatible with PyTorch `FSDP2`, `DTensor`, and `DCP`?**
   Yes. `ZipSRState4Bit` wraps packed 4-bit moments for `DTensor` sharding and PyTorch Distributed Checkpoint (`DCP`), verified with `0.0` max diff on `2->1` resharding and uneven `[191, 128]` `full_tensor()` gathering across `2 x Tesla T4` NCCL.

## Citation & Related Work

See [CITATION.cff](./CITATION.cff) for software citation metadata. Related published A2O Labs papers on deterministic GPU replay and optimizer precision dynamics:

- [arXiv:2610.38169](https://arxiv.org/abs/2610.38169) — Active-row deterministic embedding backward reduction replay
- [arXiv:2610.40485](https://arxiv.org/abs/2610.40485) — Precision walls and Adam epsilon floor dynamics
- [arXiv:2611.01868](https://arxiv.org/abs/2611.01868) — Power-law matrix sensing spectral dynamics

## Verification

```bash
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" pytest tests/cpu/ -v
ruff check .
python benchmarks/quickstart_synthetic.py --device cpu
```
