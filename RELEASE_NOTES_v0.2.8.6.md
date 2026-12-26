# ZipSR-AdamW `v0.2.8.6` Release Notes

**Release Date**: 2026-12-26  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.6"`)  
**Defaults**: `DEFAULT_PHILOX_ROUNDS=7` (**`Keep-7-Default`**), `m_codebook="nf4"`, `storage_backend="posix"`, `cold_wd_policy="lazy_exact"`, `fp32_non_emb_2d_ratio <= 0.05` (`warn`), `num_warps=1` (CUDA/RDNA3/4), `num_warps=2` (CDNA3/CDNA2 Wave64)

`v0.2.8.6` rolls up Wave B (`rint` + FTZ-safe `E8M0`, `ZipSRTailSwitchCallback`, `Qwen3.5-0.8B` Phase 2A parity sync), adaptive NVMe FDP IO alignment, `NonFiniteGradGuard`, abelian mod-65536 reversible RL deltas (`ZDR1`/`ZDR2`), `CTRL-EPLB` `SliceGuardTable` (`12/12` TLC checks), `ZeroDiff-Muon` `EPILOGUE=4`, and clean-room 3-perspective Red-Team hardening (`RT-1`/`RT-2`/`RT-3`).

## Highlights

1. **Wave B r2 — IEEE-754 `rint` + FTZ-Safe `E8M0`, `ZipSRTailSwitchCallback` & `Qwen3.5` Phase 2A (`68106b5`)**:
   - Unified `triton_muon_int8.py` and `integrations/muon/__init__.py` on IEEE-754 round-to-nearest-even (`rint`) and exact bit-level FTZ-safe `E8M0` `RCEIL` (`eff >= s`), matching Blackwell PTX `cvt.rni.s32.f32` and preserving `amax==0 -> e8m0=127`.
   - Added `ZipSRTailSwitchCallback` (`integrations/tail_switch.py`) for WSD cooldown transitions (`bf16_sr_noeco -> bf16_int8_kahan` + optional `HostPolyakEMA`), unwrapping `CPUOffloadZipSR` / `ExpertPagedZipSR` wrappers.
   - Synced verified A100 `Qwen/Qwen3.5-0.8B-Base` `400`-step WSD (`PASS_PARITY_QWEN35`, `10/10` ZipSR endpoints beat FP32 on `LAMBADA` and `WT-103`).
2. **Adaptive NVMe FDP IO Alignment, `NonFiniteGradGuard` & Blackwell Env Overrides (`17ea0be`)**:
   - `ZipSRIOUringFDPStorageWriter` / `Reader` support `io_alignment_bytes` (`4096`, `16384`, `32768`, or `"auto"` sysfs probe) persisted in zero-pickle JSON `.metadata`, capped at `MAX_IO_ALIGNMENT_BYTES = 4 MiB`.
   - Opt-in `NonFiniteGradGuard` / `attach_nonfinite_grad_guard` (`runtime/grad_guard.py`) adds cross-rank `dist.all_reduce(MAX)` skip sync, `(device, dtype)` `_foreach_norm` bucketing, and strict mutual exclusion with `step_in_backward` and active CUDA Graph capture.
   - Validated `ZIPSR_TRITON_NUM_WARPS` (`<= 16` CDNA, `<= 32` other), `ZIPSR_TRITON_NUM_STAGES` (`<= 16`), and `ZIPSR_TRITON_BPP` (`<= 64`) overrides plus `D >= 2048` MXFP8 `warn_small_dim`.
3. **Abelian Reversible Delta Sync (`ZDR1`/`ZDR2`) & RL Fleet v2 Calculator (`4fcbe16`)**:
   - Mod-65536 signed ULP rollback and multi-step coalescing with duplicate-index `scatter_add_` folding and zero-`.item()` multi-patch coalescing (`_coalesce_name_patches`).
   - Updated `zipsr-calc rl-fleet` v2 CLI and rebuilt `docs/calculator/index.html`.
4. **`CTRL-EPLB` `SliceGuardTable` (`zdr_layout_v3`), TLA+ `12/12` TLC & `ZeroDiff-Muon` (`20df47d`, `c88a2ce`)**:
   - Per-slice EPLB epoch/slot fencing, `slice_table_hash` integrity verification, strict `replayed_epoch_token_mutation` ordering, `allow_rocm_bf16x3_router_gemm` fail-closed guard, and `vLLM v0.36.0` delimiter-safe backend normalization (`d126895`).
   - Extended `formal/AsyncDeltaSync.tla` to `12/12` TLC checks (`3` proofs + `9` unshadowed negative controls) including stale-version `DropRejectedSlicePkt`.
   - Wired `DELTA_MODE_MONO_TRIT_1ULP` into `EPILOGUE=4` Muon BF16-SR writeback (`block_size <= 128` guard).
5. **Clean-Room 3-Perspective Red-Team Hardening (`f4d5499`)**:
   - Closed `RT-1`, `RT-2`, and `RT-3` findings across `grad_guard`, `controller`, `muon`, `moe3d`, `triton_delta_epilogue`, `backend`, `delta/apply`, `delta_sync`, `async_dcp`, `cpu_offload`, `expert_pager`, `tail_switch`, `dcp_fdp_writer`, and `iouring_fdp`, adding `14` regression tests in `tests/cpu/test_v028_6_rt_fixes.py`, fixing `M_CODEBOOK: 0` in offline HIP `gfx1101` MoE3D compile check, and byte-syncing `docs/llms.txt` with `llms.txt`.

## Disclosed Validation Boundaries

- Pure CPU verification suite (`647 passed, 3 skipped, 0 failed`, with optional `safetensors` installed), `formal/check_tla.sh --download` (`12/12` TLC checks PASS), `ruff check` & `ruff format --check` (`212` files), dual `mypy 2.5.0` (with and without `torch`, `105` files, `0` errors), AST governance gates (`core_total_loc = 11,919 / 13,000`, `core_non_kernels_loc = 7,999 / 8,000`, `ema_engine_loc = 650`), `scripts/check_version_sync.py` (`4` files), `scripts/build_calculator_html.py --check`, and `scripts/check_github_actions_pins.py`.
- Note: `core_non_kernels_loc` sits at `7,999 / 8,000`; module slim-down toward `< 10,000` core total LOC remains slated for `v0.3.0`.
- Live SM90+/SM100/SM120/CDNA3 silicon validation, multi-node IB/RoCE traces, enterprise NVMe FDP WAF, and joint `ologan-sleek` B200 runs remain reserved for `v0.3.0`.
