# ZipSR-AdamW `v0.2.8` Release Notes

**Release Date**: 2026-12-23  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8"`)  
**Defaults (unchanged)**: `m_codebook="nf4"`, `DEFAULT_PHILOX_ROUNDS=7`, `num_warps=1`

`v0.2.8` consolidates **five engineering tracks** plus **Red Team P0/P1 remediation**: capturable multi-tensor CUDA Graph fusion (`704 → 2` optimizer kernel nodes), opt-in `dyn_signed` first-moment quantization, single-pass `EPILOGUE_DIRTY_XOR_DELTA = 4` sparse delta sync bridges, a hardened `ZipSRKernelBackend` / `ZipSRMultiTensorKernelBackend` plugin ABI with behavioral conformance, and a zero-PyTorch-fork pure-Python Linux `io_uring` `O_DIRECT` + NVMe FDP PyTorch DCP backend backed by **`9/9` TLC formal checks**.

---

## 1. Capturable Multi-Tensor CUDA Graph Fusion & Blackwell/SM100 Audit

- **Graph node collapse (`core/kernels/shells.py`, `kernels/triton_v3.py`, `core/step_dispatch.py`, `optim.py`)**:
  - Added 1-CTA `_zipsr_mt_cap_prep_kernel` (validates `lr_ptr`/`lr_val`, computes bias correction once, vector-increments `step_ptrs`) + `CAPTURED_SCALARS` + `O(1)` `UNIFORM_CTAS_PER_TENSOR` indexing in `zipsr_multitensor_shell_kernel`.
  - Fixed cross-stream `_mt_cache` hit during CUDA Graph capture (warmup on default stream → capture on private stream), retaining zero-stale-grad `entry["g"] = None` cleanup.
- **Measured latencies (`benchmarks/bench_blackwell_mt_cudagraph.py`)**:
  - Local **RX 7800 XT (`gfx1101`, ROCm `6.4`)** `64 × (1024, 1024)` BF16: Triton launches **`64 → 2`** (all captured GPU launches **`706 → 4`**, incl. `2` PyTorch RNG setup kernels); cold 128 MB L2 flush CG **`5,908.9 → 1,986.8 µs` (`2.974×`)**; hot L2 CG **`5,645.0 → 1,990.0 µs` (`2.837×`)**; eager **`13,301.8 → 2,471.3 µs` (`5.38×`)**; bit-exact `torch.equal` parity on all 64 params and `step` `0 → 1 → 2 → 3`.
  - External **`v0.2.7` single-tensor `67.11M (8192×8192)` CUDA Graph reference**: RTX 5070 Ti (`sm_120a`) `751.6 / 753.7 µs` (`3.31× / 3.30×` vs FP32); Modal B200 (`sm_100`, HBM3e) `489.5 / 491.6 µs` (`1.11 TB/s`).
- **Offline `ptxas-blackwell` audit (`sm_100a`, `sm_90a`, `sm_120a`) & Philox parity**:
  - `sm_100a` `nw=1, pr=7` uses `80` regs (`25/64` warps, `39.1%` occ, `0` bar), whereas `nw=2/4, pr=7` uses `56–64` regs (`32–36/64` warps, `50.0–56.2%` occ, `0 B` spills, `1` bar). On RX 7800 XT, `nw=1` remains fastest (`1,856.7 µs` vs `2,196.6 µs` at `nw=2`, `3,518.5 µs` at `nw=4`), so default `num_warps` is left unchanged pending live B200 timing.
  - `philox_rounds=4` passed mean/variance parity and `verify_backend_conformance` (`8/8`), **but** exhibited lag-128 inter-block autocorrelation (`mean_lag128=+0.00796`, `z=+8.15`, `max_abs=0.09485`, 16 CPU seeds) and `8–16 B` register spills at `nw=1` on `sm_100a`/`sm_120a`. Opt-in `philox_rounds=5` (`z=+1.48`) / `6` (`z=-1.07`) are clean; default remains **`DEFAULT_PHILOX_ROUNDS = 7` (`z=-0.12`)**.

## 2. Opt-In `dyn_signed` Codebook & Real `build_zipsr_adamw` Ablation

- Added `m_codebook="dyn_signed"` (opt-in; `m_codebook="nf4"` remains default; fails closed on `m_nf4_sr=True` and non-`nf4` FP8/EMA epilogues) with coupled `(q_m, q_v)` store and unconditional `m_codebook` checkpoint validation.
- Real GPT-2 `124M` ablation (`build_zipsr_adamw`, `fineweb`, `200` steps, RX 7800 XT, `0` spills, `0` nonfinite steps): `nocaut` `dyn_signed` **`7.80254`** vs `nf4` `7.840149` (`-0.037609`); `cautious` `nf4` **`7.706393`** vs `dyn_signed` `7.732412` (`-0.026019`).

## 3. `EPILOGUE_DIRTY_XOR_DELTA = 4`, Delta Sync Bridges & Plugin ABI

- **Sparse delta epilogue (`kernels/triton_delta_epilogue.py`, `runtime/delta_sync.py`)**: Single-pass `OVERWRITE_U16`/`XOR_U16` emission (`0 B/p` snapshot, `0` spills on `gfx1101`), `zstd -1` ratios at `131,072` elems: `lr=0.001` `0.7765` (`OVERWRITE`) / `0.4819` (`XOR`); `lr=0.0001` `0.7833` / `0.35`. Zero-fork vLLM/SGLang bridges with repacked-MoE fail-closed guard.
- **Hardened plugin ABI (`kernels/plugin_api.py`, `testing/backend_conformance.py`)**: Exported `STATE_LAYOUT_CONTRACT` (`block_size=128`, `nibble_order="lo_even_hi_odd"`, `v_scale_domain="v"`), optional `ZipSRMultiTensorKernelBackend` (`prepare_multi`/`step_multi`), `use_cautious`/`m_nf4_sr` pass-through, `checks["cautious_semantics"]`, and `checks["state_layout_contract"]`.

## 4. Path A: Pure-Python `io_uring` `O_DIRECT` + NVMe FDP PyTorch DCP & `9/9` TLC

- **`distributed/iouring_fdp.py` + `distributed/dcp_fdp_writer.py`**: Zero-C-extension Linux `x86_64` `io_uring` wrapper (syscalls `425`/`426`/`427`, `IoUringSqe.write_stream` gated strictly on Linux `>=6.16`, `F_SET_RW_HINT` `1036`, fallback `io_uring_odirect -> pwrite_odirect -> pwrite_buffered`) and zero-fork PyTorch DCP `StorageWriter`/`StorageReader` with coalesced 4KB-aligned `.zslab` extents segregated by `FDPStreamClass` (`HOT_WEIGHTS`, `OPT_STATE_4BIT`, `EMA_AND_COLD`) + buffered `.zmeta` sidecar (`METADATA`).
- **Live Linux `6.18.37` (`ext4` NVMe) `256M`-param benchmark (`benchmarks/bench_dcp_iouring_fdp.py`)**:

| Arm | Backend | Disk (B) | `B/p` | Wall (ms) | `fsync` (ms) | BW (GB/s) | RT |
|---|---|---:|---:|---:|---:|---:|---|
| `fp32_posix_dcp` | `posix_filesystem_writer` | 3,221,231,516 | 12.000023 | 1,869.768 | 2.002 | 1.7228 | `True` |
| `zipsr_posix_dcp` | `posix_filesystem_writer` | 822,093,137 | 3.062536 | 482.850 | 2.254 | 1.7026 | `True` |
| `zipsr_iouring_fdp_dcp` | `io_uring_odirect` | 822,085,218 | 3.062506 | **216.982** | 6.471 | **3.7887** | `True` |

- **`formal/AsyncDCP.tla` (`formal/check_tla.sh`)**: Refined `"staged_writing"` into `{"sq_submitted", "cq_reaped", "data_fsynced"}` with nondeterministic `Crash`/`Recover`; **`9/9` TLC checks PASS** (`2` proofs + `7` unshadowed negative controls including `NoSlotReuseBeforeCQE` and `NoTornRecoveryOnCrash`; `AsyncDCP_safe.cfg`: `285,939` generated / `75,580` distinct).

## 5. Red Team Seal Remediation (`RT-V028-P0/P1`)

- **`RT-V028-P0-1`**: Removed `import pickle` completely from `dcp_fdp_writer.py`; replaced with strict versioned pure-JSON `.metadata` codec (`schema="zipsr.fdp.dcp.v1"`, fail-closed `TypeError` on non-JSON `planner_data`), `_safe_slab_path` anti-ZipSlip + symlink rejection, and pre-`memmove` bounds invariants.
- **`RT-V028-P0-2`**: Added `read_only=True` capability probing for `0o555`/ROFS dirs, cross-mode 4KB tail zero-pad + `fstat` buffered fallback, `EINTR` + partial-submit loop in `IoUringRing._enter()`, Linux `>=6.16` `sqe.write_stream` gate, aligned short-transfer guard, and bounded `AlignedBuffer(chunk_bytes)` streaming reads.
- **`RT-V028-P0-3`**: Added `STATE_LAYOUT_CONTRACT`, `ZipSRMultiTensorKernelBackend`, `use_cautious`/`m_nf4_sr` propagation, `cautious_semantics`, and `state_layout_contract` conformance checks.
- **`RT-V028-P1-1`**: Vectorized `_coalesce_name_patches` (zero per-element `.item()` syncs) and added `timeout=30.0` to `compress_delta_zstd1` CLI subprocess.
- **`RT-V028-P1-2`**: Refresh `_rank` in `write_data()`, unlink `.metadata.tmp` on error in `finish()`, and added ROFS / cross-mode / `kver=(6,8)` / `EINTR` / streaming-read / ZipSlip / 2-rank `gloo` tests.
- **`RT-V028-P1-3`**: Full `0.2.7 → 0.2.8` sync across package, calculator, docs, `llms.txt`, `CITATION.cff`, Colab notebook, and explicit version tests.

## 6. Disclosed Boundaries

- Consumer `ext4` NVMe exercises `io_uring` `O_DIRECT`, `F_SET_RW_HINT`, and Linux `>=6.16` `sqe->write_stream`; physical WAF `~1.0` via Reclaim Unit Handle isolation (`DTYPE=2`) requires enterprise NVMe FDP hardware.
- Pure-Python `io_uring` targets Linux `x86_64`; other platforms/seccomp sandboxes fall back cleanly to `pwrite_odirect` / `pwrite_buffered`.
- `OLMoE-1B-7B-0125-Instruct` MoE runner (`run_moe_e2e.py`) is smoke-verified on tiny config; full 13.84 GB real-weight run and multi-node `v0.3.0` cluster validation remain queued.
