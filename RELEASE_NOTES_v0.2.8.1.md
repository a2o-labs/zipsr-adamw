# ZipSR-AdamW `v0.2.8.1` Release Notes

**Release Date**: 2026-12-24  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.1"`)  
**Defaults (unchanged)**: `num_warps=1`, `DEFAULT_PHILOX_ROUNDS=7`, `m_codebook="nf4"`, `storage_backend="posix"`

`v0.2.8.1` consolidates the core subtraction refactor, three P0 last-mile wirings (`kernel_backend` dispatch, `MultiTensor` `EPILOGUE=4`, and Linux `aarch64` `io_uring`/FDP safety + `AsyncZipSRCheckpointAdapter` switch), PyTorch matrix CI, `4`-rank CPU `2D DeviceMesh` tests, and the 30-second `README.md` overhaul + `CHANGELOG.md`. **`v0.3.0` remains strictly reserved for real multi-node/multi-GPU cluster and enterprise NVMe FDP (`DTYPE=2`) hardware evidence.**

## Highlights

1. **Core Subtraction & PyTorch `2.4`/`2.6+` Fixes**:
   - In-place dequantization fold inside `_zipsr_adamw_block_step_device` (preserving the single `@triton.jit` core invariant).
   - Shared launch helpers (`advance_step_and_validate_lr`, `extract_and_validate_4bit_state`, `prepare_triton_launch_env`) in `kernels/backend.py` (zero eager `triton_*` imports).
   - `_dtensor.py::_import_dtensor()` (`torch.distributed.tensor` → `torch.distributed._tensor`) and `is_shard_placement`/`has_non_dim0_shard` (`_StridedShard` support).
   - Compacted `optim.py`, `core/step_dispatch.py`, and `core/kernels/shells.py` well below AST limits (`1050` / `8000` / `13000`).
2. **P0-1: `kernel_backend` / `ZIPSR_KERNEL_BACKEND` Wired into `ZipSRAdamW.step()`**:
   - Priority: P1 explicit instance > P2 explicit string (strict `LookupError`) > P3 one-time `ZIPSR_KERNEL_BACKEND` env read (strictly opt-in; unset env never scans/loads `entry_points`).
   - Zero-overhead bool short-circuit on built-in Triton; cached 0-D device scalar slots (`0`-based pre-step `step_t`); `min_mt` unlocking; cached `_filter_opt_kwargs`; `adapt_kw_multitensor_backend()` bridge compatible with **`ologan-sleek>=0.2.1`** (never install unrelated PyPI `sleek==0.0.1`).
3. **P0-2: `MultiTensor` `EPILOGUE_DIRTY_XOR_DELTA = 4` Contiguous Slab**:
   - Added `MultiTensorDeltaBuffers` + `launch_zipsr_multitensor_delta_epilogue_step` in `kernels/triton_delta_epilogue.py` and CTA-uniform slab loading outside the loop in `zipsr_multitensor_shell_kernel`.
   - `MoE3D` stays explicitly fail-closed to protect 3D `int32` indexing and VGPR pressure.
   - Cleared all stale `"reserved; raises NotImplementedError"` comments.
4. **P0-3: Linux `aarch64` `ZipSR-FDP` Safety & `AsyncZipSRCheckpointAdapter` Switch**:
   - Arch-branched `O_DIRECT` fallback (`x86_64: 0x4000`, `aarch64: 0x10000`, unknown: `None`), little-endian check, `max(4096, SC_PAGESIZE)` buffer alignment for `64 KiB` ARM64 pages (keeping `4096 B` `O_DIRECT` file offset/length alignment).
   - 3-tier ARMv8 safety: Tier 1 `liburing-ffi.so.2` (`LIBURING_2.4+` non-inline FFI symbols) → Tier 2 `libatomic.so.1` acquire/release atomics → Tier 3 fail-closed fallback to `pwrite_odirect` → `pwrite_buffered`.
   - Added `storage_backend: Literal["posix", "iouring_fdp"] = "posix"` and `fdp_kwargs` to `AsyncZipSRCheckpointAdapter`, with strict 4-key Reader filtering and leak-free `close()`.
5. **CI, Tests & Documentation**:
   - Added `.github/workflows/ci-pytorch-matrix.yml` (`py310-torch24`, `py311-torch26`, `py312-latest`, `py314-latest-vllm-compat`, `py312-nightly`, full 40-char SHA pins).
   - Added `tests/cpu/test_v028_1_2d_devicemesh_cpu.py` (`4`-rank CPU `gloo` `(2, 2)` mesh) and `tests/cpu/test_v028_1_wiring_and_fdp.py`.
   - Overhauled `README.md` with badges, Colab link, line-20 quickstart, and core comparison table; created `CHANGELOG.md`, `docs/architecture.md`, `docs/related_work.md`; refreshed `docs/upstream_prs/verl_v1_pr.md` to the 3-file single-GPU GRPO blueprint.

## Reserved for `v0.3.0` (Not Verified Here)

- Live `aarch64` (GH200/GB200) kernel execution, live enterprise NVMe FDP (`DTYPE=2`) SMART WAF (`ΔMBMW / ΔHBMW`), GPU `0`-spill re-check for MT `EPILOGUE=4`, live `ologan-sleek>=0.2.1` Blackwell runs, and remote PyTorch `2.4`/`3.14`/`nightly` CI execution.
