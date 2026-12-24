# ZipSR-AdamW `v0.2.8.3` Release Notes

**Release Date**: 2026-12-25  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.3"`)  
**Defaults (unchanged from `v0.2.8.2`)**: `DEFAULT_PHILOX_ROUNDS=7`, `m_codebook="nf4"`, `storage_backend="posix"`, `num_warps=1` (CUDA/RDNA3/4), `num_warps=2` (CDNA3/CDNA2 Wave64), `num_stages=1` (CUDA `major >= 10` Blackwell, ROCm, XPU, CPU)

`v0.2.8.3` ships the `O(N)` incremental `HostPolyakEMA` sliding window, span-safe weighted `mode="swa"`, dense `EPILOGUE_MONITOR = 3` telemetry wiring, `ZipSRAdamW.switch_mode()`, Refactor v2 Phase 1 (`core` LOC slim-down, `runtime/ema/` 4-module split, PEP 562 `FutureWarning` shim governance), the standalone GPT-2 `124M` `4k` WSD benchmark script, and `arXiv:2612.32866v2` paper links. **Structural `v0.3.0` work (`distributed/` -> `distributed/` + `offload/` + `storage/`, frozen dataclass configs, multi-node IB/RoCE, and enterprise NVMe FDP `DTYPE=2` evidence) remains a separate milestone.**

## Highlights

1. **`HostPolyakEMA` `O(N)` `polyak_window` & Span-Safe Weighted `SWA` (`fae3f37`)**:
   - Replaced `O(W·N)` per-update full-window CPU recomputation with a persistent running-sum accumulator (`S += new_snap - popped_oldest`, periodic full refresh against drift).
   - Added `mode="swa"` (`1×` Host RAM, zero snapshot deque) with merged piecewise-constant `_swa_weight_spans` so weighted updates stay exact across unaligned multi-chunk GPU staging slabs.
   - Added `self.wait()` before `report_memory_bytes()` to eliminate in-flight accounting races.
2. **Dense `EPILOGUE_MONITOR = 3` Telemetry & `opt.switch_mode()` (`fae3f37`)**:
   - Wired `monitor_row` / `monitor_cnt` into dense single-tensor and multi-tensor launch branches inside `core/step_dispatch.py`, restoring non-zero `sub_ulp_update_ratio`, `cautious_active_rate`, and `step_weight_flip_ratio` telemetry.
   - Added `ZipSRAdamW.switch_mode()` for in-place WSD cooldown transitions (`bf16_sr_noeco <-> bf16_int8_kahan`) with lazy zero-initialized `kahan_i8`, DTensor/FSDP guards, and `_mt_cache` invalidation.
3. **Refactor v2 Phase 1 — `core` Slim-Down, `runtime/ema/` Split & PEP 562 Governance (`d8e8962`)**:
   - **`core` slim-down without relaxing AST ceilings** (`core_total_loc`: `12,971 -> 12,657 / 13,000`, `core_non_kernels_loc`: `7,580 / 8,000`, `optim.py`: `710`):
     - Moved the `triton_emb_rowv` kernel body (`460` LOC) to `runtime/kernels/triton_emb_rowv.py` behind a typed `core/plugin.py` registry (`register_emb_rowv_ops` / `get_emb_rowv_ops`, zero `core -> runtime` imports) and moved pure config helpers to `core/grouping_policy.py`.
     - Extracted shared `kernels/_epilogue_launch.py` (`115` LOC) deduplicating `triton_fp8_epilogue.py` (`576 -> 554`), `triton_delta_epilogue.py` (`486 -> 479`), and `triton_target_ema_epilogue.py` (`364 -> 346`).
     - Slimmed `kernels/triton_muon_int8.py` (`49 -> 26` LOC) and `kernels/triton_emb_rowv.py` (`511 -> 40` LOC) into PEP 562 `FutureWarning` compatibility shims.
   - **`ema.py` 4-module split**: reduced `src/zipsr_adamw/ema.py` (`2,064 -> 51` LOC silent public facade) into `runtime/ema/{__init__, schedules, aggregators, engine, dcp}.py` with a `ShadowAggregator` protocol; all pinned memory, streams, and events remain exclusively inside `runtime/host_dma.py`.
   - **PEP 562 `FutureWarning(stacklevel=2)` governance**: switched `_COMPAT_EXPORTS`, `kernels/__init__.py` deprecated Muon exports, and deprecated shims to `FutureWarning` (hidden from `__all__` / `__dir__()` with `v0.3.0` migration paths); repointed 14 canonical `integrations/__init__.py` exports directly to `..runtime.*` to eliminate spurious warnings; added `tests/cpu/test_v029_refactor_governance.py`.
4. **WSD Benchmark & Paper Links (`a3adaf9`, `74600bf`, `c8fd27c`)**:
   - Added standalone `benchmarks/bench_gpt2_124m_wsd_4k.py` and documented A100 `124M` `4k` WSD `PASS_PARITY` results (`113.94` vs `115.23` LAMBADA PPL with `0 B` GPU `HostPolyakEMA`; `3.5151` vs `3.5221` FineWeb val with `bf16_int8_kahan` cooldown).
   - Updated paper links across docs and metadata to `arXiv:2612.32866v2`.

## Disclosed Validation Boundaries

- Verified on CPU (`527 passed, 3 skipped, 0 failed`), `ruff check` / `ruff format --check` (`186` files), dual offline `mypy 2.5.0` (`99` source files, `0` issues each), and live AMD RX 7800 XT ROCm `6.4` smoke checks (`emb_rowv`, unaligned-chunk `ema_swa`, `ema_polyak_window`, `delta_epilogue`, `fp8_epilogue` CPU ref, `target_ema_epilogue`, `0` spills).
- Live `SM100`/`SM120`/`CDNA3` silicon validation for `v0.2.8.2` MXFP8/Wave64 kernels, multi-node IB/RoCE (`16–32` GPU) scaling traces, and enterprise NVMe FDP (`DTYPE=2`) SMART WAF measurements remain reserved for `v0.3.0`.
