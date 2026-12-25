# ZipSR-AdamW `v0.2.8.5` Release Notes

**Release Date**: 2026-12-26  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.5"`)  
**Defaults**: `DEFAULT_PHILOX_ROUNDS=7` (**`Keep-7-Default`**), `m_codebook="nf4"`, `storage_backend="posix"`, `cold_wd_policy="lazy_exact"`, `fp32_non_emb_2d_ratio <= 0.05` (`warn`), `num_warps=1` (CUDA/RDNA3/4), `num_warps=2` (CDNA3/CDNA2 Wave64)

`v0.2.8.5` is the **API, safety, and reliability de-roughening release** built from two parallel F4 blueprint audits (8 OSS optimizer comparisons + numerical/RNG/PTX safety verification). It keeps `core_total_loc = 11,808 / 12,200` (`core_non_kernels_loc = 7,951 / 8,000`), cuts `NotImplementedError` sites from `16` to `7`, and preserves 100% backward compatibility for all legacy flat kwargs through `v0.4`.

## Highlights

1. **Typed Config Objects & `5` Modality `profile=` Presets (`core/config.py`, `optim.py`)**:
   - Frozen/slotted `PrecisionConfig`, `KernelConfig`, and `MoEConfig` (imported from `zipsr_adamw.core.config`; not in top-level `__all__`) stored strictly as instance attributes (never serialized into `defaults`, `param_groups`, `state`, or `zipsr_meta`).
   - Five curated profiles: `llm_pretrain`, `llm_sft`, `vla_continuous` (`bf16_int8_kahan`, `wd=0.01`, EMA hint), `rlvr_colocated` (`bf16_sr_noeco`, `nf4`, `emb_state_mode="fp32"`, `use_cautious=False`, `wd=0.0` — never defaulting to `row_v_int8_m`), and `moe_sparse` (`expert_chunked_3d`, `lazy_expert_step`, `cold_wd_policy="lazy_exact"`).
   - **`Keep-7-Default`**: `philox_rounds=7` remains the global default. `philox_rounds=4` fails lag-128 autocorrelation (`z = +8.15`), and in a 20,000-trial single-bit counter-flip SAC test `philox_rounds=5` leaks a `+43.02` sigma avalanche bias into `w3` low bits (the exact 16 bits Blackwell `cvt.rs.bf16x2.f32` consumes for lane `b`).
   - Mandatory Rank-0 `3`-line startup memory summary (`quiet_startup_summary=True` to silence).
2. **PyTorch `2.6` `weights_only=True` & DCP `flatten_optimizer_state_dict=True` Fix (`core/schema.py`)**:
   - Moved `param_shape` tuples out of `state[pid]` into JSON/pickle-safe `zipsr_meta["param_shapes"]` with backward-compatible loading.
3. **Structure-First Grouping, `FSDP2` MRO Penetration, MoE Router Protection & FLUX Guard (`core/grouping_policy.py`, `core/arch_profiles.json`, `grouping.py`)**:
   - Added `nn.RMSNorm` `isinstance`, MRO unwrapping (`_orig_class_names`) for `FSDP2` `FSDP<Orig>` dynamic subclasses, full `diffusers` AdaLN coverage (blocking promotion of large 2D linear blocks), explicit FP32 + cautious-exempt protection for 2D MoE `gate`/`router` weights (`min(shape) <= 256`), and `fp32_non_emb_2d_ratio <= 0.05` guard (`warn` default, `raise`/`ignore` opt-in).
4. **Streaming FP64 + HMT `rSVD` Delta Spectrum Diagnostics (`delta/svd.py`, `cli/export_delta.py`)**:
   - Reports exact Frobenius energy retention `rho_r`, relative error `eps_r`, `sigma_1`, exact `stable_rank`, explicitly truncated `erank_top_r`, and flat-tail `erank_upper_bound` (never mislabeling truncated entropy as true effective rank), with `<out>.spectrum.json` sidecar and calibrated severities (`>=0.95` PASS, `0.85–0.95` INFO, `0.70–0.85` WARN, `<0.70` RED).
5. **Tail-Weighted `1x` Host RAM `HostPolyakEMA` (`runtime/ema/`)**:
   - Zero-queue online `tail_uniform` (`u >= 0.75`), `poly_suffix` (`u^4`), and `inv_lr` (`u >= 0.50`) modes eliminating early high-LR plateau drag, plus `check_host_ram_for_ema` `MemoryError` precheck.
6. **MoE3D, Plugin Bridge & Docs Hardening**:
   - Fixed `triton_moe3d.py` negative/overflow Tensor `lr` advancing `expert_steps` / `log_decay_acc`, wrapped `_apply_lazy_wd_catchup_kernel` as `zipsr_adamw::moe3d_lazy_wd_catchup`, pre-allocated `log_decay_acc` / `expert_log_decay_acc` (with `Shard(0)` DCP reshard), and auto-flushed `lazy_exact` WD on `optim.py::state_dict()`.
   - Fixed `_KwMultiTensorBridge` Kahan/weight-mode/cautious passthrough & cache key; wired `ZipSRFlatArenaKernelBackend.step_flat_arena` dispatch hook.
   - Relocated `triton_delta_epilogue.py` to `runtime/kernels/` (PEP 562 `FutureWarning` shim through `v0.3.0`) and cleaned `NotImplementedError` sites `#1`–`#9` (`expert_pager` placeholders -> `ValueError` + `FutureWarning`).
   - Added `scripts/check_version_sync.py`, updated `README.md` (with `124M` 4k WSD & B200 dual-track tables), `docs/calculator/`, and `10/11` `docs/upstream_prs/` notes.

## Disclosed Validation Boundaries

- Pure CPU verification suite (`565 passed, 3 skipped, 0 failed`), `ruff check`, dual offline `mypy` (`3.10` / `3.12`), AST governance gates (`core_total_loc = 11,808`, `core_non_kernels_loc = 7,951`, `ema_engine = 650`), `scripts/check_version_sync.py` (`4` files), and isolated out-of-repo wheel build/import smoke test (`zipsr_adamw/core/arch_profiles.json` verified).
- Note on ROCm `gfx1101` (RX 7800 XT): Triton compiles RDNA3 as **Wave32** (CDNA3 `gfx942` is Wave64), measuring `2.52x` (`3.59` vs `9.05 ms`, `0` spills) and `2.974x` capturable MT CUDAGraph (`704 -> 2` nodes).
- Note on Blackwell B200 (`67.11M`): current 1D `[128]` Triton kernel runs `489.47 us` vs `309.28 us` FP32; external PTX via `ZipSRKernelBackend` runs `202.72 us` (`1.53x` faster than FP32), with hardware `cvt.rs.bf16x2.f32` vs software SR saving only `4.10 us` (`2.0%`, restricted to `sm_100a`/`sm_103a`, not `sm_120a`). Native 2D `[WARPS_PER_CTA, 128]` Triton optimization, `core < 10,000` LOC split, `INT8+UE8M0` `rint` alignment, live SM90+/SM100/SM120/CDNA3 silicon validation, and multi-node IB/RoCE traces remain reserved for `v0.2.9` / `v0.3.0`.
