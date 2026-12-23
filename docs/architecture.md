# ZipSR-AdamW Architecture & Implementation Notes

This document holds the detailed design summary, optional feature snippets, and known limitations relocated from the top-level `README.md`.

## Optimizer State Modes & Footprint

- **`bf16_sr_noeco` (default)**: `2.0 B/p` BF16 weights (stochastic rounding) + `1.0625 B/p` 4-bit state (`0.5` packed `m` + `0.5` packed `v` + `0.0625` FP32 block-128 scales) = **`3.0625 B/p`** persistent on large 2D BF16 matrices (`~3.70 B/p` GPT-2 124M, `~3.15 B/p` 3.48B LLMs with `emb_state_fp32=False`).
- **`bf16_rtn_eco050`**: `3.0625 B/p` (RTN weights + bounded error feedback into `m`, default `eco_ef_cap=0.15`).
- **`bf16_int8_kahan`**: `4.0625 B/p` (adds `1.0 B/p` signed INT8 sub-ULP Kahan residual).
- **`fp32_master`**: `5.0625 B/p` (FP32 parameters + 4-bit state).
- `build_zipsr_adamw(..., cast_2d_to_bf16=True)` casts quantized 2D+ FP32 weights to BF16 when `mode != "fp32_master"`. Calling `ZipSRAdamW` directly on FP32 parameters preserves 23-bit mantissa precision (`WEIGHT_MODE_FP32_MASTER`). 1D parameters, tensors with `numel < 4096`, and tensors not divisible by `128` fall back to FP32 state.

## Cross-Platform Triton v3 Core & Shells

- Single canonical `@triton.jit` block-128 device core (`core/kernels/step_device.py::_zipsr_adamw_block_step_device`) called by 4 shells (`Single`, `MultiTensor`, `MoE3D`, `MXFP8Dual`) in `core/kernels/shells.py`.
- Full 64-bit pointer offset indexing (`int64`) avoiding signed 32-bit overflow above `2^31` elements.
- 64-bit deterministic Philox-4x32 keys + 64-bit byte offsets + device-resident `step` counter (`ctr2`, `ctr3`) for unbiased `capturable=True` CUDA/HIP Graph replay.
- `EPILOGUE_DIRTY_XOR_DELTA = 4`: supported in `Single` and `MultiTensor` shells (BF16 modes `1/2/3`, `m_codebook="nf4"`, contiguous static `MultiTensorDeltaBuffers` slab, zero `W_old` reads). `MoE3D` stays fail-closed to protect 3D `int32` indexing and VGPR pressure.
- `torch.library.triton_op` + `wrap_triton` registration (`zipsr_adamw::step_single`, `step_single_captured`, `step_moe3d_captured`), with fallback to `custom_op` (PyTorch `2.4`) or eager.
- Default hyperparameters unchanged: `num_warps=1`, `DEFAULT_PHILOX_ROUNDS=7`, `m_codebook="nf4"`, `storage_backend="posix"`.

## Plugin ABI (`kernel_backend` / `ZIPSR_KERNEL_BACKEND`)

- Resolved once in `ZipSRAdamW.__init__` (opt-in only: unset `ZIPSR_KERNEL_BACKEND` never scans/loads `entry_points`): **P1** explicit `ZipSRKernelBackend` instance > **P2** explicit string (`"auto"`, `"triton"`, `"none"`, plugin name; unknown explicit string raises `LookupError`) > **P3** explicit `ZIPSR_KERNEL_BACKEND` env var (`use_triton=False` disables `"auto"` plugin discovery; `"none"` disables Triton across all paths). First external selection logs backend name and distribution once.
- Zero-overhead bool short-circuit when built-in Triton is active.
- External plugins (such as `@OloganAI`'s **`ologan-sleek>=0.2.1`** — never unrelated PyPI `sleek==0.0.1`) receive 0-D device scalars (`lr_t, inv_bc1_t, inv_bc2_t, step_pre_t`, 0-based pre-step). `adapt_kw_multitensor_backend()` bridges kw-unpacked `prepare_multi(m_qs=...)` plugins with scalar `wd`/`seed_u64` and missing `min_mt` (default `1`).

## Memory-Efficient Loss & Grouping

- `zipsr_adamw.losses.chunked_linear_cross_entropy`: zero `.item()` syncs, zero boolean indexing, analytical softmax/softcap/z-loss backward via in-place `addmm_` (`0` Dynamo graph breaks).
- Dot-separated segment matching for `DEFAULT_EXEMPT_CAUTIOUS_PATTERNS` (`lm_head`, embeddings, `router`, `mlp.gate`, `gate`), keeping MoE `mlp.gate` exempt while masking dense SwiGLU `mlp.gate_proj`.
- Custom data-only architecture profiles:
  ```python
  from zipsr_adamw import ArchProfile, register_arch_profile
  register_arch_profile(ArchProfile(name="my_arch", modality_fp32_tokens=("sensor_proj",)))
  ```

## Distributed & Storage Stack

- `ZipSRState4Bit` (`TorchAOBaseTensor` when `torchao` is loaded, else pure `torch.Tensor` subclass) with PyTorch `2.4` `_import_dtensor()` fallback and PyTorch `2.6+` `_StridedShard` recognition.
- `AsyncZipSRCheckpointAdapter(..., storage_backend="posix" | "iouring_fdp", fdp_kwargs=...)`: double-buffered 4KB/64KB-aligned host slabs, isolated `gloo` `_ckpt_pg`, H2 step fence, strict pure-JSON `.metadata` (`schema="zipsr.fdp.dcp.v1"`, zero `pickle`), and strict 4-key Reader filtering.
- Linux `aarch64` `io_uring`/FDP 3-tier safety: `O_DIRECT` fallback (`x86_64: 0x4000`, `aarch64: 0x10000`), `max(4096, SC_PAGESIZE)` buffer alignment (4096 B `O_DIRECT` file offset/length alignment), Tier 1 `liburing-ffi.so.2` (`LIBURING_2.4+`) → Tier 2 `libatomic.so.1` acquire/release → Tier 3 fail-closed `pwrite_odirect` → `pwrite_buffered`.

## Optional Wrappers (`CPUOffloadZipSR`, `MuonWithZipSRAux`)

```python
from zipsr_adamw import CPUOffloadZipSR, MuonWithZipSRAux, build_zipsr_adamw

bundle = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=1e-3)
off_opt = CPUOffloadZipSR(bundle.optimizer, pin_memory=True, double_buffer=True)

muon_opt = MuonWithZipSRAux(model, muon_lr=0.02, aux_lr=3e-4, weight_decay=0.1)
```

## Known Limitations

- Combining `promote_embeddings=True`/`promote_norms=True` with `cast_2d_to_bf16=True` requires `torch.amp.autocast(..., dtype=torch.bfloat16)` (or `cast_2d_to_bf16=False`).
- `ExpertPagedZipSR` blocks `cold_weight_dtype="fp8_e4m3"` as a masterless-SR guardrail; use the `M3.1` single-pass read-only epilogue cache for FP8/MXFP8 GEMMs.
- Live hardware verification on Linux `aarch64` (GH200/GB200), enterprise NVMe FDP (`DTYPE=2`) SMART WAF, Intel XPU, AMD CDNA3, and multi-node IB/RoCE clusters remains reserved for `v0.3.0`.
- `ZipsrEmb32StepController(..., step_in_backward=True)` targets single-GPU training; use `FSDP2StepInBackwardController` for FSDP2.
- `load_state_dict` uses Schema v2 (`zipsr_meta`) and fails closed on mismatch; upgrade Schema v1 via `migrate_v1_state_dict()`.
- `use_transient_fp32_grad="auto"` activates only at `grad_accum >= 5`; pass `use_transient_fp32_grad=True` or `transient_fp32_min_grad_accum=2` for `ga=2..4`.
