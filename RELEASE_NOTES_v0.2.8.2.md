# ZipSR-AdamW `v0.2.8.2` Release Notes

**Release Date**: 2026-12-24  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.2"`)  
**Defaults (unchanged on CUDA `major < 10`, RDNA3/4, XPU, CPU)**: `DEFAULT_PHILOX_ROUNDS=7`, `m_codebook="nf4"`, `storage_backend="posix"`, `num_warps=1` (CUDA/RDNA3/4), `num_warps=2` (CDNA3/CDNA2 Wave64), `num_stages=1` (CUDA `major >= 10` Blackwell, ROCm, XPU, CPU)

`v0.2.8.2` hardens AMD CDNA3/CDNA2 Wave64 launches, `NVIDIA/TransformerEngine v3.0.0-rc.1` MXFP8 compatibility, fused Triton `128×4` (`SWIZZLE_32_4_4`) MXFP8 preswizzle scale storage, Blackwell `num_stages=1` launch configuration, and the `tla2tools.jar v1.8.0` stable-release SHA-256 pin (`9/9` TLC checks). **`v0.2.9` (including any conditional WSD-Kahan mode switch pending Colab A100 Phase 1) and `v0.3.0` (multi-node IB/RoCE and enterprise NVMe FDP `DTYPE=2` evidence) remain separate milestones.**

## Highlights

1. **AMD CDNA3/CDNA2 Wave64 Launch Profile (`ce7016e`)**:
   - Set `num_warps=2` default for `cdna3` (`gfx942`/`gfx95x`) and `cdna2` (`gfx90x`) Wave64 targets while keeping RDNA3/4 (`gfx1101`/`gfx120x`) at `num_warps=1`.
   - Added offline `gfx942` Triton compilation checks in CI.
2. **`NVIDIA/TransformerEngine v3.0.0-rc.1` MXFP8 Compatibility (`bfb9038`, `b3022fc`)**:
   - Mapped `LayerNormMLP` (`fc1_weight`/`fc2_weight`) and non-grouped `GroupedLinear` (`weight0..weight{N-1}`) workspace keys instead of hard-coding `"weight"`.
   - Fail-closed guards for `is_fsdp2=True`, `with_2d_quantization=True`, and `_with_gemm_swizzled_scales=True` (unless opting into `unswizzle_te_scales=True` or `swizzle_te_scales=True`).
   - Added non-transposed `_columnwise_data` (`[R, C]`) support in `zipsr_mxfp8_dual_shell_kernel` (`COL_TRANSPOSED=False`) and zero-copy `.view(torch.float8_e4m3fn)` binding for `uint8` TE storage buffers.
   - Guarded `fuse_wgrad_accumulation=True` against overwriting `is_first_microbatch=True` on microbatch 0, and passed `COL_TRANSPOSED` explicitly in `ASTSource` for Triton `3.9.0 abi3`.
3. **Fused Triton `128×4` (`SWIZZLE_32_4_4`) MXFP8 Preswizzle Store (`17d4e73`)**:
   - Added backward-compatible `SWIZZLE_32_4_4: tl.constexpr = False` in `core/kernels/step_device.py` and `core/kernels/shells.py` (with shared `int64`-safe `_swizzle_32_4_4_idx`), matching `NVIDIA/TransformerEngine@v3.0.0-rc.1` `transformer_engine/common/swizzle/swizzle.cu` for both rowwise and columnwise (`COL_TRANSPOSED=True` and `False`) scales.
   - Added `swizzle_mxfp8_scales_32_4_4_ref`, `unswizzle_mxfp8_scales_32_4_4_ref`, and `swizzle_32_4_4: bool = False` in `kernels/triton_fp8_epilogue.py` plus opt-in `swizzle_te_scales: bool = False` in `runtime/fp8_cache.py` (mutually exclusive with `unswizzle_te_scales=True`), exact 2D padded-shape checks, stale `_unswizzle_te_workspace` cleanup, and `grad_accum` `allow_pad_zero` protection so `is_first_microbatch=False` microbatches never wipe live cached scales on padded shapes.
   - Offline Triton compilation verified `0` spills across `sm_89`, `sm_90`, and `sm_120` for single and dual (`COL_TRANSPOSED=True`/`False`) `SWIZZLE_32_4_4=True` kernels.
4. **Blackwell `num_stages=1` Config Hygiene & Core LOC**:
   - Set `num_stages=1` for CUDA `major >= 10` (`sm_100`/`sm_103`/`sm_120`) where fused kernels contain no `tl.dot` software pipelining (`major < 10` unchanged at `num_stages=2`; `num_warps=1` unchanged).
   - `optim.py = 661`, `core_non_kernels_loc = 7,417`, `core_total_loc = 12,875 / 13,000`.
5. **Formal TLA+ Supply-Chain Pin Update**:
   - Refreshed pinned `tla2tools.jar v1.8.0` SHA-256 in `formal/check_tla.sh` and `tests/cpu/test_formal_tla_specs.py` to match the `tlaplus/tlaplus` `v1.8.0` stable release published `2026-12-24T01:06:33Z` (`146093074e502bcb04763af8c32bb70d29f7ce7bc1a0f1107b139725385dcf89`).

## Disclosed Validation Boundaries

- `SWIZZLE_32_4_4=True` Triton stores, `TE v3.0.0-rc.1` `grad_accum > 1` integration, Blackwell `num_stages=1` runtime latency, and CDNA3 (`gfx942`/`MI300X`) Wave64 execution are verified via CPU reference/mock suites and offline Triton compilation (`0` spills), not yet on live `SM100`/`SM120`/`CDNA3` silicon.
- Multi-node IB/RoCE (`16–32` GPU) scaling traces and enterprise NVMe FDP (`DTYPE=2`) SMART WAF measurements remain reserved for `v0.3.0`.
