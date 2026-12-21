# zipsr-adamw

**[Docs & `llms.txt`](https://a2o-labs.github.io/zipsr-adamw/)** · **[Benchmarks](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)** · **[PyPI](https://pypi.org/project/zipsr-adamw/)**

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

## What's New in `v0.2.0` GA (`M2.1`–`M2.6`)

> **Release Status (`v0.2.0` GA)**: Built cleanly on top of `v0.1.3` GA. Adds:
> - **`M2.6` (`LayerPagedZipSR` + `ZipSRHostOptimizer` MegaTrain Orthogonal Plugin)**: `src/zipsr_adamw/distributed/layer_pager.py` (`estimate_megatrain_vs_zipsr_host_ram()` + `LayerPagedZipSR` streaming transformer layers from 4KB-aligned host slabs with deferred updates, `use_reentrant=False|True` checkpointing, eval safety, `assign=True` & DDP guards) and duck-typed `src/zipsr_adamw/integrations/megatrain.py` (`ZipSRHostOptimizer` + `attach_zipsr_to_megatrain()` replacing `12.0 B/p` FP32 CPU master + AdamW with `3.0625 B/p` masterless BF16 + 4-bit host state, turning `176 GB` host RAM from `14B OOM` into `50B+`; zero eager `infinity`/`megatrain` deps). See `docs/upstream_prs/megatrain_pr.md`.
> - **`M2.1` (`ExpertPagedZipSR(page_mode="weights_and_states")`)**: reversible `attach_dual_paged_moe_hooks` relocating 3D/4D `is_moe_grouped` expert weights to 4096-byte aligned pinned host memory (BF16 cold-weight default preserving exact `theta_t == q_t` masterless SR; `fp8_e4m3` disabled), router-aware `_PagedMoEExpertsFn` with zero saved weights in `ctx`, `grad_ckpt=True` single-layer double-forward reuse (`<= 1` pinned layer), spare-VRAM `ExpertLRUCache`, `grad_accum`-amortized sparse paging, cold-expert bit-exact `Lazy-Step`, and `state_dict`/`load_state_dict` hooks substituting full `[E, *inner]` tensors.
> - **`M2.4` (`zipsr-calc` CLI + Static Calculator + Live-Main PR Packages)**: `src/zipsr_adamw/cli/calc.py` (`[project.scripts] zipsr-calc`), zero-CDN `docs/calculator/index.html`, and live-main-compliant `docs/upstream_prs/{axolotl_pr,hf_trl_issue_and_pr,pytorch_ao_rfc,verl_v1_pr}.md`.
> - **`M2.2` (`zipsr-convert` CLI)**: bidirectional `from-adamw`, `from-bnb`, `from-torchao`, `to-adamw`, and `export-hf` (pure-PyTorch `bitsandbytes` / `torchao` zero-omitting-qmap dequant, deterministic NF4 & sqrt-preconditioner Dyn4 RTN, exact `step` preservation, `kahan_i8` residual folding, tied-weight dedup, soft `safetensors` import, `--streaming`, `--dry-run`, `--verify`).
> - **`M2.5` (`MuonWithZipSRAux` `int8_block128` + BF16 SR, opt-in)**: row-wise block-128 symmetric INT8 RTN momentum (`3.03125 B/p` 2D trunk; `muon_momentum_mode="fp32"` remains default until GPU `KILL-MM-2` `< +0.025` clears), Philox-7 BF16 SR weight writeback, `DTensor` `Shard(0)` wrapping, `e8m0` opt-in knob, `moonlight` LR scaling, and `zipsr_muon_meta` validation. Strictly zero 4-bit Muon momentum (`NEG-MM-01`) and standard quintic Newton-Schulz only (`GINV-01`).
> - **`M2.3` (`ZipSRWeightSync` in `zipsr_adamw.integrations.rlvr_sync`)**: lazy zero-copy BF16 weight push for `vLLM V1` / `SGLang` (`colocate_ipc` & `nccl_bucketed`), unbiased Philox-7 `sr_cast_fp32_to_bf16` for promoted FP32 `Emb32`/`LN32` (`~14–15%` on 152k-vocab models), tied `lm_head` dedup, FSDP2 layerwise unshard/reshard, and fused/per-expert 3D MoE weight mapping.

## Prior Release: `v0.1.3` GA

> **Release Status (`v0.1.3` GA)**: `v0.1.3` resolves all 16 `redteam-v013` findings (`RT13-01 .. RT13-16`), adds the 4096-byte aligned contiguous pinned slab pool (`_AlignedSlabPool`) for `CPUOffloadZipSR` / `ExpertPagedZipSR` with ring-buffered async D2H writeback, changes `HostPolyakEMA` default to `update_every=10` (alias `update_interval`), and adds `benchmarks/bsz_crossover_bench.py` (with Blackwell SM120 crossover measurements below). `Eigen-SWA` is not included in this release.

- **Graduated `v0.1.3` Moat Pillars & Public Top-Level API**:
  - `HostPolyakEMA`: strict `0 B` GPU VRAM pinned-host FP32 EMA / Polyak window / SWA averager with default **`update_every=10`** (`update_interval` alias, amortizing host D2H sync wait `~10x` on `3B+` models), CPU-mirror `DTensor` DCP adapter (`as_dcp_stateful()` with fixed-slot stacked `[window_size, *shape]` `window_bufs` + `window_valid_len` for `2->2` / `2->1` real `dcp.save`/`dcp.load`), partial-swap rollback in `swap_for_eval()`, `close()`-in-swap guard, `_slot_free` deadlock guard, validated `load_state_dict()`, non-finite chunk skip, and `step=` deduplication.
  - Coalesced-128 `triton_moe3d` grouped-expert kernel + `ExpertPagedZipSR` (default `expert_chunked_3d=True`, `page_mode="states_only"`): 4096-byte aligned contiguous `_AlignedSlabPool` with ring-buffered async D2H writeback (no per-parameter blocking `ev_d2h.synchronize()`), `prefetch_param()` / `flush_async()` / `clear_staging_cache()`, explicit `device_slab_bytes` / `host_slab_bytes` reporting, `torch.optim.Optimizer` inheritance (`LRScheduler` & `get_optimizer_state_dict` compatible), CPU-mirror `DTensor` state wrapping, `NaN`/`+Inf` `lr_scale` guards, `E=0`/`lr_scale=0` step parity, expanded `moe` / `expert_*` / `experts_*` grouping, and `0`-match `UserWarning`.
  - `FSDP2StepInBackwardController` (graduated public API alongside `ZeroSyncInBackwardClipper` and `validate_or_rescale_ema_norm_for_world_size()`): zero-collective analytical `_should_use_fp32_state` (no uneven-shard hangs, topology-invariant `2->4` DCP resharding), `DTensor`-wrapped MoE3D & `kahan_i8` under both `state_format="packed"` and `"subclass"`, deferred `ZipSRFSDP2LMHead.unsharded_context()` supporting multi-loss sequential & post-exit `.backward()`, `_awaiting_finish_step` guard, per-param `Shard(0)` HSDP `ema_world_size`, IEEE-754 zero-ULP `NaN` hold in `_clip_ema_norm`, and double-rescale guard.
  - Hybrid-SSM / Conv / `LFM2.5` grouping hardening: `_is_conv_param_name` keeps 1D/squeezed-2D conv kernels and `*_conv1d` depthwise weights FP32 + cautious-exempt while restoring 2D `conv.in_proj`/`out_proj` to 4-bit; 2D Mamba-1 / Jamba `A_log` & `dt_bias` stay FP32 + `wd=0.0` + exempt; `p._zipsr_name` is attached automatically; `split_zipsr_named_params` and `is_moe_grouped_tensor` are exported at top level.
- **Verified Real-Hardware Evidence (pre-`rc2` baseline runs)**:
  - **AMD RX 7800 XT (124M `4,000s` / `2.1B` tok)**: tail-stage `HostPolyakEMA` (`0.00 GiB` GPU VRAM delta, `-0.013%` steady overhead) reduced `LAMBADA PPL` **`120.5262 -> 115.1476` (`-5.38`)**, `FineWeb val_loss` `3.516295 -> 3.507267`, `4-bench macro_acc` **`0.385025` vs FP32 AdamW `0.381347`**, BF16-rounded Polyak `115.1918` (preserves nearly 100% of gain).
  - **NVIDIA RTX PRO 6000 Blackwell SM120**: `MiniCPM5-15B-A2.5B` default `ExpertPagedZipSR` (`62.47%` cold-expert skip, `gpu_state_bytes=0`, loss `11.21 -> 6.53`); `LFM2.5-24B-A2B` `step_in_backward` + conv fix (`503.5M -> 184.3K` FP32 conv params, `~3.49 GB` optimizer state saved, `48.65 / 50.90 GiB` peak, loss `11.80 -> 1.78`, `32.04%` cold skip).
  - **Kaggle `2xT4` NCCL**: `v0.2.0.dev5` code parity certified `GO` (2-rank FSDP2 `HostPolyakEMA` `shadows_all_cpu=true`, `0 B` CUDA delta, DCP `2->2` & `2->1` `0.0` diff).
- **Operational Guidance (`3B+` models & `NaN` fusing)**:
  - `HostPolyakEMA` now defaults to **`update_every=10`** (`update_interval` alias) and warns on `>=2 GiB` accelerator models if `update_every=1` is passed (on `4.17B` `Nanbeige4.3-3B` at `update_every=1`, synchronous wait added `540.6 ms/step` on G4; interval updates amortize host D2H + CPU FP32 accumulation cost `~10x–50x` while preserving `0 B` GPU VRAM).
  - Automatic `NaN` step-fusing (`lr_scale=0.0` protecting `m_scale`/`v_scale` from `torch.clamp(NaN, ...)` propagation) requires `ZipsrEmb32StepController` or `FSDP2StepInBackwardController`; raw `ZipSRAdamW.step()` does not filter non-finite gradients automatically.
- **Wave A & Framework Integration Hardening**:
  - `MuonWithZipSRAux` supports LoRA-only / pure-2D models (`aux_optimizer=None`), routes `lora_a`/`lora_b`/`a_log`/`dt_bias` to aux, warns on mixed-dtype promotion (`promote_dtypes` kwarg), exposes unified `{"state", "param_groups"}` in `state_dict()`, routes `add_param_group()` cleanly, and honors `load_hparams=False` + `muon_kind` checks.
  - `match_titan_param_group` passes `promote_dtypes=False`, `emb_state_fp32`, and `block_size`; `ZipSRTitanOptimizer` allows Intel `xpu`; `ZipSRVerlAdamW` warns on mixed-dtype promotion; `ZipSRAxolotlPlugin` & `ZipSRTRLConfig` auto-select `ExpertPagedZipSR` when offloading with `expert_chunked_3d=True`.

## Small-Batch vs. Large-Batch Crossover

Run `python benchmarks/bsz_crossover_bench.py --preset 3.5b` (or `6.7b`) to measure both regimes:

- **Small-to-medium micro-batch (`BS = 1..4`, SFT / RLVR / local 16–24 GB GPUs)**: ZipSR-AdamW wins on low step latency and zero PCIe streaming tax (`3.15–3.23 B/p` resident vs `12–16 B/p` for FP32-master AdamW).
- **Large micro-batch (`BS = 16..64`, pretraining / high-VRAM GPUs)**: the saved `~9 B/p` optimizer memory can be traded for larger micro-batches, longer sequence lengths, or disabling `+33%` activation recomputation (`grad_ckpt=False`).

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (`94.97 GiB` usable, `seq_len=1024`, `zipsr-adamw 0.1.3rc1`, `torch 2.14.1+cu130`, `triton 3.8.0`):

| Model (`n_params`) | `BS` | `grad_ckpt` | `AdamW(fused)` (`12.00 B/p`, `tok/s` / `GiB` / `opt`) | `ZipSRAdamW` (`3.11–3.13 B/p`, `tok/s` / `GiB` / `opt`) | End-to-End Delta |
| --- | ---: | :---: | :---: | :---: | :--- |
| ModernLlama 3.48B (`3.02B`) | 1 | `False` | `6,017.7` / `51.10 GiB` / `57.59 ms` | **`9,956.3`** / **`23.56 GiB`** / `19.20 ms` | **`1.65x`**, `-27.54 GiB` (`opt 3.00x`) |
| ModernLlama 3.48B (`3.02B`) | 4 | `False` | `10,354.6` / `62.26 GiB` / `57.56 ms` | **`12,808.9`** / **`34.47 GiB`** / `19.22 ms` | **`1.24x`**, `-27.79 GiB` |
| ModernLlama 3.48B (`3.02B`) | 16 | `False` | `OOM` | **`12,751.3`** / `90.78 GiB` / `19.24 ms` | **`+31.6%`** vs `AdamW ckpt=True bs=16` |
| ModernLlama 3.48B (`3.02B`) | 64 | `False` | `OOM` (skipped) | `OOM` | — |
| ModernLlama 3.48B (`3.02B`) | 1 | `True` | `5,107.0` / `46.52 GiB` / `57.55 ms` | **`8,373.0`** / **`20.57 GiB`** / `19.17 ms` | **`1.64x`**, `-25.95 GiB` |
| ModernLlama 3.48B (`3.02B`) | 4 | `True` | `8,569.0` / `47.50 GiB` / `57.55 ms` | **`10,541.1`** / **`22.05 GiB`** / `19.20 ms` | **`1.23x`**, `-25.45 GiB` |
| ModernLlama 3.48B (`3.02B`) | 16 | `True` | `9,689.6` / `49.25 GiB` / `57.53 ms` | **`10,332.2`** / **`29.90 GiB`** / `19.24 ms` | **`1.07x`**, `-19.35 GiB` |
| ModernLlama 3.48B (`3.02B`) | 64 | `True` | `10,332.2` / `80.94 GiB` / `57.54 ms` | **`10,668.9`** / **`58.48 GiB`** / `19.31 ms` | **`+3.3%`**, `-22.46 GiB` (`opt 2.98x`) |
| ModernLlama 6.74B (`5.93B`) | 1 | `False` | `3,412.3` / `92.09 GiB` / `113.25 ms` | **`5,957.3`** / **`46.53 GiB`** / `37.27 ms` | **`1.75x`**, `-45.56 GiB` (`opt 3.04x`) |
| ModernLlama 6.74B (`5.93B`) | 4 | `False` | `OOM` | **`7,316.0`** / **`58.24 GiB`** / `37.28 ms` | **`+31.2%`** vs `AdamW ckpt=True bs=16` (`-35.36 GiB`) |
| ModernLlama 6.74B (`5.93B`) | 16 | `False` | `OOM` (skipped) | `OOM` | — |
| ModernLlama 6.74B (`5.93B`) | 64 | `False` | `OOM` (skipped) | `OOM` (skipped) | — |
| ModernLlama 6.74B (`5.93B`) | 1 | `True` | `2,861.0` / `91.70 GiB` / `113.22 ms` | **`4,984.4`** / **`40.19 GiB`** / `37.25 ms` | **`1.74x`**, `-51.50 GiB` |
| ModernLlama 6.74B (`5.93B`) | 4 | `True` | `4,780.9` / `90.64 GiB` / `113.24 ms` | **`5,988.7`** / **`40.53 GiB`** / `37.28 ms` | **`1.25x`**, `-50.11 GiB` |
| ModernLlama 6.74B (`5.93B`) | 16 | `True` | `5,577.5` / `93.59 GiB` / `113.23 ms` | **`5,958.2`** / **`54.23 GiB`** / `37.45 ms` | **`1.07x`**, `-39.36 GiB` |
| ModernLlama 6.74B (`5.93B`) | 64 | `True` | `OOM` | **`6,038.7`** / `93.94 GiB` / `37.42 ms` | Only arm fitting `bs=64` |

*(Note: `torchao 4-bit` was not part of this two-arm Blackwell crossover sweep; exact `n_params` are tied-head configurations `3,015,355,392` and `5,933,109,248`.)*

## Prior Highlights (`v0.1.1`)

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

## Known Limitations (`0.2.0`)

- When `promote_embeddings=True` / `promote_norms=True` is combined with `cast_2d_to_bf16=True`, run forward passes under `torch.amp.autocast(..., dtype=torch.bfloat16)` (or pass `cast_2d_to_bf16=False`) to avoid FP32-embedding into BF16-linear dtype mismatches.
- `ExpertPagedZipSR` supports both `page_mode="states_only"` and `page_mode="weights_and_states"` (BF16 cold weights preserving exact `theta_t == q_t` masterless SR, optional spare-VRAM LRU cache, and `grad_accum`-amortized sparse paging) with host RAM budget enforcement; `nvme_spill_dir` and `cold_weight_dtype="fp8_e4m3"` fail closed with `NotImplementedError`.
- Grouped 3D/4D MoE Triton kernels (`launch_zipsr_moe3d_step`) do not yet support `capturable=True` or Tensor `lr` (fail closed with `ValueError`); use `lr_scale` for lagged clipping / NaN fusing.
- Live hardware verification on Intel XPU (`torch.xpu` + `triton-xpu`) and AMD CDNA3 (`gfx942`/`gfx950`) awaits external hardware windows.
- `ZipsrEmb32StepController(..., step_in_backward=True)` auto-installs backward hooks, flushes leftover microstep grads in `controller.step()`, and requires `controller.step()` between final microsteps. It rejects `DDP` / multi-rank non-DTensor models, `DTensor` sharded parameters (use `FSDP2StepInBackwardController` for FSDP2), `DDPTransientFP32GradController` hooks, and `GradScaler`. Synchronous global `max_grad_norm` is incompatible with `step_in_backward=True`; pass `lagged_global_clip=True` with `max_grad_norm > 0` for single-GPU zero-host-sync lagged-step global norm clipping.
- `fsdp2_unshard=True` in `chunked_linear_cross_entropy` and `chunked_per_token_logps_and_entropy` defers resharding until post-backward when `torch.is_grad_enabled()`. For multi-call loss+logps sharing one unshard/reshard, use `ZipSRFSDP2LMHead.unsharded_context()`.
- Hugging Face `Trainer(optimizer_cls_and_kwargs=...)` does not pass `model` or parameter names to `Optimizer.__init__`; pass `optimizers=(make_zipsr_factory(model, ...), None)` or subclass `Trainer.create_optimizer(self)` for full Emb32/LN32 and untied-`lm_head`/router protection.
- `load_state_dict` uses Schema v2 (`zipsr_meta`) and fails closed on header/dtype mismatch; use `migrate_v1_state_dict()` to upgrade legacy Schema v1 (`"m"`/`"v"`) checkpoints.
- `use_transient_fp32_grad="auto"` activates transient FP32 gradient accumulation only when `grad_accum >= 5`; for sensitive SFT/RLVR `ga=2..4` microbatching (avoiding BF16 in-place accumulation drift), explicitly pass `transient_fp32_min_grad_accum=2` or `use_transient_fp32_grad=True`. `scale_grads_by_inv_ga` defaults to `False` (expecting pre-divided `(loss / grad_accum).backward()`); `ZipsrEmb32StepController` emits a one-time first-step `UserWarning` confirming the active scaling contract whenever `grad_accum > 1` with transient FP32 accumulation enabled.
- `ZipSRAdamW(model)` and `ZipSRAdamW(model.named_parameters())` auto-apply Emb32/LN32 and cautious-exemption grouping without mutating parameter dtypes in-place; raw multi-tensor `ZipSRAdamW(model.parameters())` calls emit a one-time `UserWarning` unless `warn_untagged_params=False`.
- Single-GPU `ZipsrEmb32StepController(..., step_in_backward=True, max_grad_norm=1.0, lagged_global_clip=True)` enables zero-host-sync lagged-step global norm clipping (optional `lagged_clip_ema_beta`), reusing the Triton `lr_scale_t` kernel path without eager fallback.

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
