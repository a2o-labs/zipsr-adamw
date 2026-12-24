# ZipSR-AdamW `v0.2.8.4` Release Notes

**Release Date**: 2026-12-25  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.4"`)  
**Defaults**: `DEFAULT_PHILOX_ROUNDS=7`, `m_codebook="nf4"`, `storage_backend="posix"`, `cold_wd_policy="lazy_exact"`, `num_warps=1` (CUDA/RDNA3/4), `num_warps=2` (CDNA3/CDNA2 Wave64), `num_stages=1` (CUDA `major >= 10` Blackwell, ROCm, XPU, CPU)

`v0.2.8.4` bundles the surgical core/EMA refactor (`394a440`), Four-Pillar features **F1–F4** (`bd1dfb3`) with an overflow-skip double-decay guard in `triton_moe3d.py`, and permanent TLA+ CI hardening pinned to immutable `tla2tools.jar v1.7.4`. **Structural `v0.3.0` work (`distributed/` -> `distributed/` + `offload/` + `storage/`, frozen dataclass configs, live SM90+/SM100/SM120/CDNA3 silicon validation, multi-node IB/RoCE, and enterprise NVMe FDP `DTYPE=2` evidence) remains a separate milestone.**

## Highlights

1. **Surgical Core & EMA Ownership Refactor (`394a440`)**:
   - Removed the 25-kwarg `kernels/_epilogue_launch.py` (`-115` LOC) and relocated `triton_fp8_epilogue.py` (`583` LOC) & `triton_target_ema_epilogue.py` (`371` LOC) to `runtime/kernels/` behind monkeypatch-safe `core/plugin.py` registries with PEP 562 `FutureWarning` shims (`core_total_loc`: `12,657 -> 11,749`, now `12,134 / 13,000` after F1–F4; `core_non_kernels_loc`: `7,870 / 8,000`).
   - Replaced shared-object coupling in `runtime/ema/aggregators.py` with real stateful `ShadowAggregator` ownership (`0` `HostPolyakEMA` refs in `aggregators.py`), extracted `runtime/ema/multi_ema.py` (`222` LOC), and shrunk `runtime/ema/engine.py` (`975 -> 648` LOC).
2. **F1 — Fail-Closed MoE Expert Layout Signature Guard (`bd1dfb3`, `0` core LOC)**:
   - Added deterministic FNV-1a-64 `compute_layout_signature`, `_UNSAFE_REPACKED_MOE_BACKENDS` (`FLASHINFER_CUTEDSL`, `FLASHINFER_CUTLASS`, `FLASHINFER_TRTLLM`, `AITER`), and fail-closed `validate_sparse_delta_layout` guarding against `NeMo-RL #5846/#5885` (`4.6%` silent `w13` expert layout corruption risk).
   - Wired across `VersionedDeltaRing`, `apply_vllm_sparse_patch`, `sglang_zipsr_sparse_weight_loader`, and `ZipSRWeightSync` (legacy unsigned payloads stay accepted on safe backends).
3. **F2 — SSM/GDN/Mamba2/MoE Router Precision Islands & VLA Continuous Presets (`bd1dfb3`)**:
   - Extended `core/grouping_policy.py`, `grouping.py`, and `integrations/verl.py` with `o_norm`/`g_norm`, context-scoped `.d`, `is_ssm_fp32_param_name`, `is_moe_router_param_name`, and `is_ssm_tier2_param_name` (default FP32 state + cautious-exempt, opt-in `promote_ssm_conv_fp32=True`).
   - Added `VLA_CONTINUOUS_TOKENS` metadata to `vla_finetune`/`diffusion_flow` and a new `looped_tied` (`bf16_int8_kahan`) preset.
4. **F3 — Zero-Scan `active_expert_mask`, `cold_wd_policy="lazy_exact"` & Overflow-Skip Guard (`bd1dfb3`)**:
   - Added `set_active_expert_mask(p, mask)` plus `group["active_expert_mask"]` / `group["tokens_per_expert"]` hooks bypassing `detect_active_expert_mask` scans.
   - Added default `cold_wd_policy="lazy_exact"` closed-form cold-expert weight decay catch-up (`flush_lazy_expert_decay()`, `_apply_lazy_wd_catchup_kernel` `0` spills on RX 7800 XT; `cold_wd_policy="skip"` opt-in preserved).
   - Guarded `catchup_t` in `kernels/triton_moe3d.py` with `eff_sc_ok` / `lr_ok_f` so skipped overflow steps (`lr_scale <= 0` / `inf` / `NaN` or non-finite `lr`) never double-apply weight decay on the next valid step, covered by `test_f3_lazy_exact_overflow_skip_does_not_double_decay`.
5. **F4 — Thin v2 Static Flat-Arena & Safe-PDL Contract (`bd1dfb3`)**:
   - Added `@runtime_checkable ZipSRFlatArenaKernelBackend`, `SUPPORTED_SCALAR_ABIS`, `get_backend_v2_capabilities`, and `is_triton_pdl_safe()` (strictly gated to non-HIP CUDA `capability >= (9, 0)`, Triton `>= 3.8`, `warp_specialize=False`; zero inline PTX / `gdc_wait` in `kernels/`).
6. **Permanent TLA+ CI Hardening**:
   - Repinned `formal/check_tla.sh`, `tests/cpu/test_formal_tla_specs.py`, `.github/workflows/ci-formal.yml`, and `formal/README.md` from mutable `tlaplus/tlaplus` `v1.8.0` (whose release asset was overwritten upstream on `2026-12-24`) to immutable **`tla2tools.jar v1.7.4`** (`936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`, published `2024-08-08`, `9/9` TLC checks PASS).

## Disclosed Validation Boundaries

- Verified on CPU (`537 passed, 3 skipped, 0 failed`), `ruff check` / `ruff format --check` (`189` files), dual offline `mypy 2.5.0` (`101` source files, `0` issues each), `9/9` TLC (`tla2tools.jar v1.7.4`), and live AMD RX 7800 XT ROCm `6.4` smoke checks (`pdl_safe_rocm=false`, `moe3d_lazy_exact_bf16_kahan` / `fp32` `ok=true`, `catchup_spills=0`, `moe3d_spills=0`, `single_shell_spills=0`, `vla_finetune` / `rlvr` presets `ok=true`).
- Live SM90+/Triton `>= 3.8` PDL launches, live SM100/SM120/CDNA3 silicon validation for `v0.2.8.2` MXFP8/Wave64 kernels, multi-node IB/RoCE (`16–32` GPU) scaling traces, and enterprise NVMe FDP (`DTYPE=2`) SMART WAF measurements remain reserved for `v0.3.0`.
