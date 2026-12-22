# ZipSR-AdamW `v0.2.7` Release Notes

**Release Date**: 2026-12-23  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.7"`)

`v0.2.7` fixes a real **`_mt_cache` stale-gradient retention bug (`-2.18 GiB` peak alloc at `1.5B`)**, ships a **zero-`torch` `zipsr-calc rl-fleet` Async-RL fleet sizer** (synced live to GitHub Pages), widens **`ZipSRMonitor` to 16 GPU-resident slots** (`slot 8 = zipsr/step_weight_flip_ratio`), and publishes **two honest empirical diagnostics**: a `KILL` verdict on the Kahan `>=3×` step-sparsity claim and full root-cause attribution for the `torchao.optim.AdamW4bit` head-to-head caveats.

---

## 1. Real Memory Fix: `_mt_cache` Stale Gradient Release (`-2.18 GiB` @ `1.5B`)

- **Root cause (`src/zipsr_adamw/core/step_dispatch.py`)**: `build_or_get_mt_bucket` cached `bucket["entries"][i]["g"] = it["g_local"]` inside `optimizer._mt_cache` across optimizer steps, keeping dead gradient tensors alive even after `opt.zero_grad(set_to_none=True)`.
- **Fix**: Clear `entry["g"] = None` in `finally:` immediately after `launch_mt_fn(...)` returns (preserving compile-time behavior while dropping dead references). Added CPU regression test `tests/cpu/test_v027_mt_cache_grad_release.py`.
- **Verified impact (`RX 7800 XT`, `1.5B`, 3-step loop)**:
  - Peak alloc: **`11.7756 GiB → 9.5998 GiB` (`-2.1758 GiB`)** — now `-1.58 GiB` below the A100 `torchao C` reference (`11.1761 GiB`).
  - Post-`zero_grad` alloc: **`9.1112 GiB → 6.6913 GiB` (`-2.4199 GiB`, `169 → 0` stale grad refs)**.
  - *(Note: post-fix numbers measured on RX 7800 XT ROCm `6.4`; A100 `1.5B/3.5B` re-measurement is queued.)*

---

## 2. Async-RL Fleet Sizer & 16-Slot `ZipSRMonitor`

- **Zero-`torch` `zipsr-calc rl-fleet` (`src/zipsr_adamw/cli/{calc_spec.py,calc.py}` + GitHub Pages)**:
  - Presets for `glm53-750b` and `kimi-k3-2.8t` across `B200_192GB`, `H200_141GB`, `H100_80GB`, and `RTX_PRO_6000_96GB` at `10/100/400/3200` Gbps, comparing `fp32_adamw` (`16.0 B/p`), `zipsr_sr` (`3.0625 B/p`), and `zipsr_kahan` (`4.0625 B/p`) plus `full_bf16` / `sparse_xor_raw` / `sparse_xor_zstd` sync times.
  - Reproduces Baseten's `glm53-750b` baseline (`12.0 TB` = `88` B200 floor) vs `zipsr_sr` (`2.2969 TB` = `17` floor / `24` w/ `1.40×` headroom) and `zipsr_kahan` (`3.0469 TB` = `23` floor / `32` w/ `1.40×` headroom), `0.0 GB` host mirror.
  - Live interactive tab synced to `docs/calculator/index.html` (`--check-html-sync` PASS, zero external CDNs).
- **16-slot `ZipSRMonitor` (`src/zipsr_adamw/monitor.py`, `core/kernels/{step_device.py,shells.py}`)**:
  - Widened `[256, 8] → [256, 16]` FP32 ring buffer (`16 KB`), backward-compatible with legacy 8-column checkpoints, `0` `.item()` syncs.
  - Added `slot 8 = "zipsr/step_weight_flip_ratio"` inside compile-time `if EPILOGUE == 3:` (`0` register spills across `hip:gfx1101` live + offline `triton==3.9.0` `cuda:80/89/90/120`, exact `torch.equal` when disabled). `EPILOGUE_DIRTY_XOR_DELTA = 4` remains reserved (`NotImplementedError`).

---

## 3. Honest Empirical Verdicts

- **Kahan Step-Sparsity Kill Gate (`benchmarks/bench_step_flip_sparsity.py`, RX 7800 XT)**:
  - **`KILL`** on the claim that `bf16_int8_kahan` is `>=3.0×` sparser per step than pure `bf16_sr_noeco` (and `<=5%` at `lr=5e-6`). Measured median per-step flip ratios (`10..40` steps, GPT-2 `124M` synthetic GRPO): `lr=1e-6` `1.640%` vs `1.771%` (`sr/kahan = 1.080×`); `lr=5e-6` `6.605%` vs `6.580%` (`0.996×`). ZipSR's async-RL value remains trainer-island VRAM shrink (`3.0625–4.0625 B/p` vs `16 B/p`) + `0 B/p` baseline mirror.
- **`torchao.optim.AdamW4bit` Head-to-Head Root Causes (added to `docs/upstream_prs/pytorch_ao_rfc.md`)**:
  - **`17.8×` microbench vs `2.24×` in-loop**: `torchao/optim/adam.py:142` runs per-param `torch.compile(single_param_adam, fullgraph=True, dynamic=False)` inside the param loop; isolated microbench is 100% CPU-dispatch-bound (`24.2642 ms` CPU vs `24.2565 ms` GPU on RX 7800 XT), while backward overlaps Dynamo guards in-loop (`2.24×` remains our conservative headline).
  - **`D1` (`5.1772`) vs `torchao C` (`5.1455`, `+0.0317` nats)**: `torchao`'s unsigned linear `[0.0625..1.0]` `v` codebook has no `0.0` (`v_rel_rmse=0.63044` vs ZipSR `0.04939`), damping small-element steps in outlier blocks to `0.20843×` (`update_norm_ratio=0.41496×`). ZipSR `Dyn4-SR` faithfully tracks FP32 AdamW (`5.1772` vs `5.1758`, Δ=`+0.0014`).

---

## 4. Verification

- Static/lint/pins: `ruff check`, `ruff format --check`, zero-`torch` & true-`torch` `mypy`, `--check-html-sync`, `generate_golden_checkpoints.py --verify-only` all PASS.
- `tests/cpu/` full suite PASS (including `test_ast_layer_boundaries` `core_non_kernels_loc=7989 < 8000`, `test_v027_mt_cache_grad_release`, `test_v027_rl_fleet_calc`).
- `tests/gpu/` RX 7800 XT (`gfx1101`, ROCm `6.4`) PASS with `0` register spills; `124M opt.step()` `4.4447 → 4.4006 ms` (`-0.99%`).
