# ZipSR-AdamW `v0.2.6` Release Notes

**Release Date**: 2026-12-23  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`)  
**Public API**: `14` curated top-level exports in `__all__` (plus lazy PEP-562 `_COMPAT_EXPORTS`, `zipsr_adamw.__version__ == "0.2.6"`)

`v0.2.6` completes the **Wave 0–3 architectural refactor**, fixes **`lerobot` `safetensors` strict-key checkpoint resume**, adds **live `torchao.optim.AdamW4bit` A100/ROCm head-to-head RFC benchmarks**, and hardens **CI/CD & OpenSSF Scorecard supply-chain security** (`16 → 4` open Code Scanning alerts; `0` Pinned-Dependencies, `0` Vulnerabilities).

---

## 1. Fixes & Ecosystem Compatibility

- **LeRobot `safetensors` strict-key resume fix (`integrations/lerobot.py`)**: Fold dynamic `_zipsr_tuple_keys`, `_zipsr_scalar_keys`, and `_zipsr_float_keys` maps inside the always-present `param_groups[0]["_zipsr_meta_json"]` string envelope instead of adding post-step keys onto `param_groups[0]`. This satisfies LeRobot's strict recursive key equality check (`deserialize_json_into_object`) on `load_optimizer_state()` across both `bf16_sr_noeco` and `bf16_int8_kahan`, while maintaining backward-compatible loading of legacy `v0.2.3–v0.2.5` checkpoints.
- **PushT doc table fix (`docs/upstream_prs/lerobot_pr.md`)**: Corrected `lr=2.5e-5` `zipsr_bf16_int8_kahan` optimizer state typo (`153.12 → 153.86 MiB`).
- **LlamaFactory v1 plugin alignment & 11 upstream PR/RFC docs refreshed**: Updated `docs/upstream_prs/*.md` (including new `diffusers_pr.md`), and populated `pytorch_ao_rfc.md` with controlled A100-SXM4-80GB 3-seed convergence + A100/RX 7800 XT microbench results against `torchao.optim.AdamW4bit(bf16_stochastic_round=True)` (reporting all caveats honestly).

---

## 2. Architectural Refactor (Waves 0–3, Zero Numerics Drift)

- **Wave 0 (`202f0b1`)**: Added AST 6-layer DAG gate (`tests/cpu/test_ast_layer_boundaries.py`), cleared all true-`torch` `mypy` errors (`132 → 0`, enforced in CI), and trimmed top-level `__all__` to `14` exports.
- **Wave 1 (`7b60273`)**: Re-homed modules to achieve **`0` upward DAG edges** (`11 → 0`), eliminated all `_zipsr_*` monkey-patch writes on `nn.Parameter` (`core/runtime_meta.py` `param_groups` metadata + weakref `RuntimeAttachmentRegistry`) and `types.MethodType`, added `@runtime_checkable ZipSRPlugin` (`core/plugin.py`) implemented by 6 runtime extensions, and introduced unified `GradPipeline` (`runtime/grad_pipeline.py`).
- **Wave 2 (`f17248d`)**: Added structure-first declarative `GroupingPolicy` and data-only registrable `ArchProfile` (`core/grouping_policy.py`, 6 built-in profiles, `grouping.py` `1,276 → 724` LOC, `0` diffs against 10 frozen JSON parity fixtures). Added unified `runtime/host_dma.py` (`HostMemoryBudget`, 4KB-aligned `PinnedSlabArena`, `AsyncDMAEngine`, zero import-time CUDA init), migrated all host-DMA/pinning/stream/event paths, and removed 3 artificial mutual-exclusion guards in `fast_full_ft.py`.
- **Wave 3 (`0b76b64`)**: Unified all duplicated GPU AdamW update loops into a single canonical `@triton.jit` math core (`core/kernels/step_device.py`) × addressing shells (`core/kernels/shells.py`: `Single`, `MultiTensor`, `MoE3D`, `MXFP8` dual) × `tl.constexpr EPILOGUE` (`0..3`, reserving `DIRTY_XOR_DELTA = 4`). Relocated `triton_muon_int8.py` under `integrations/muon/`, moved MoE3D CPU ref into `core/step_cpu.py`, wrapped launchers in `torch.library.triton_op` + `wrap_triton` (`custom_op` fallback on PyTorch 2.4–2.5). Cut `kernels/` **`6,711 → 3,165` LOC (`-52.8%`)**, `core/` non-kernel `7,997 < 8,000` LOC, with `torch.equal` bitwise parity against frozen RX 7800 XT `.pt` fixtures, `0` register spills across `hip:gfx1101` (live 14/14, keeping `num_warps=1`) and offline `triton==3.9.0` (`cuda:80/89/90/120`, `hip:gfx1101`), and `124M opt.step()` `4.23 → 4.29 ms` (`+1.26%`, within `±3%`).

---

## 3. Security & Supply-Chain Hardening (`ac21dfe`, `1e76a20`)

- Added SHA-256 hash-pinned lockfiles (`.github/requirements/{zizmor,gpu-test}.txt`, `.clusterfuzzlite/requirements-fuzz.txt` with `torch==2.16.0+cpu` fixing `GHSA-rrmf-rvhw-rf47`), pinned `.clusterfuzzlite/Dockerfile` base image by `@sha256` digest, and hash-verified local wheel install in `.clusterfuzzlite/build.sh`.
- Configured visible `@a2o-labs/maintainers` team and tightened `main-protection` ruleset (`Branch-Protection` **`3/10 → 8/10`**; `Pinned-Dependencies` **`6/10 → 10/10`**; `Vulnerabilities` **`0` open**).
