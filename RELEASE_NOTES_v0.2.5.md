# ZipSR-AdamW `v0.2.5` Release Notes

**Release Date**: 2026-12-22  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`)  
**Public API**: `103` lazy PEP-562 exports (`zipsr_adamw.__version__ == "0.2.5"`)

`v0.2.5` adds **three-domain real-model benchmarks** (LLM, Diffusion/Flow, and Robotics VLA), fixes **FLUX & Qwen3.5/Qwen3.6/Qwen4 grouping**, ships **`@ValsAI` (`Loch Ericht` + `Vals RSI Index`) hardening**, and closes **16/16 Red-Team P1 blockers** across 3 parallel security/numerics/schema audits.

---

## 1. Three-Domain Real-Model Benchmarks

### Domain 1 — LLM (`Qwen/Qwen3.5-4B`, `4.54B`, `3:1` GDN + `248K` vocab, SM120)
Micro-batch `bs=2`, `ga=2`, `seq_len=256`, `4,205,751,296` trainable params (`297` visual tensors frozen), receipt `cuda_sm120_qwen35_4b_h2h.json`:

| Arm | Peak Alloc / Resv | Opt State | Step Median | Target NLL | Forget Delta NLL |
| --- | --- | --- | --- | --- | --- |
| `fp32_adamw_full` | `73.474 / 76.264 GiB` | `31.335 GiB` | `581.09 ms` | `0.19990` | `+1.65548` |
| `lora_r16` | `10.811 / 11.412 GiB` | `0.227 GiB` | `532.71 ms` | `0.17538` | `+0.95897` |
| `lora_r64` | `12.235 / 13.203 GiB` | `0.908 GiB` | `535.18 ms` | `0.19076` | `+1.54377` |
| **`zipsr_full`** | **`34.678 / 39.031 GiB`** | **`4.150 GiB` (`7.55x`)** | **`497.25 ms` (fastest)** | `0.20890` | `+1.18269` |
| **`zipsr_low_forget_anchor` + WiSE-FT (`α=0.7`)** | `38.018 / 42.338 GiB` | `7.475 GiB` | `505.26 ms` | **`0.16807`** | **`+0.54989` (`1.74x` less vs LoRA `r=16`)** |

`zipsr-export-delta` (`8,021.83 MB` full trainable BF16):
- `peft_lora_r16`: **`58.24 MB`** (`0.0073x`)
- `peft_lora_r64`: **`232.62 MB`** (`0.0290x`, reconstructed target NLL `0.18212`, retention `2.60228`)
- `bitdelta`: **`507.71 MB`** (`0.0633x`)
- `ulp_diff` (`.zdelta`): **`2,710.09 MB`** (`0.3378x`, exact `0.0` max abs diff / `0-ULP`)

### Domain 2 — Diffusion / Flow Matching (`unsloth/FLUX.1-schnell`, `11.89B`, Apache-2.0, `imagenette2-320`, SM120)
`n_train=512`, `n_val=128`, `steps=150`, `bs=4`, `ga=2`, base val flow MSE `0.83371`, receipt `cuda_sm120_flux_schnell_imagenette.json`:

| Arm | Peak Alloc / Resv | Opt State | Step Median | Val Flow MSE | Artifact Size |
| --- | --- | --- | --- | --- | --- |
| `fp32_adamw_gpu_ema` | **OOM** (`93.964 / 94.289 GiB`) | — | — | — | — |
| `bnb_8bit_adamw_gpu_ema` | **OOM** (`93.460 / 94.293 GiB`) | — | — | — | — |
| `bnb_8bit_adamw_no_ema` | `70.042 / 72.291 GiB` | `22.501 GiB` | `2,878.05 ms` | `0.47941` | — |
| `diffusers_lora_r64` | `28.044 / 28.939 GiB` | `1.393 GiB` | `2,623.01 ms` | `0.47498` | `713.36 MB` native |
| **`zipsr_diffusion_flow`** (`0 B` GPU Host EDM2 EMA) | **`81.928 / 84.482 GiB`** | **`12.052 GiB`** | `2,727.96 ms` | **`0.46927` (best)** | **`356.76 MB` diffusers / `356.80 MB` ComfyUI (`2.00x` smaller)** |

FLUX grouping fix cut over-promoted FP32 params from **`5.065B` (`42.6%`)** to **`0.0442B` (`0.371%`)**.

### Domain 3 — Robotics VLA (`LeRobot DiffusionPolicy`, `76.07M`, `94.57%` Conv1d, `lerobot/pusht`, AMD RX 7800 XT ROCm `6.4`)
3-arm `lr=1e-4` run (`7,754` steps, `bs=64`, `50` physical `gym-pusht` rollouts per arm), receipt `rocm_rx7800xt_pusht_diffusion.json`:

| Arm | Peak Alloc | Opt State | Success (`n=50`) | Avg Max Reward | Avg Sum Reward | Nonfinite |
| --- | --- | --- | --- | --- | --- | --- |
| `fp32_adamw` | `2,276.17 MiB` | `580.34 MiB` | `2/50` (`4%`) | `0.6901` | `107.97` | `0` |
| `bf16_rtn` | `1,779.25 MiB` | `290.17 MiB` | `0/50` (`0%`) | `0.2668` | `20.24` | `0` |
| **`zipsr_bf16_int8_kahan`** | **`1,796.86 MiB`** | **`153.12 MiB` (`3.79x`)** | **`2/50` (`4%`)** | **`0.6811` (`98.7%` FP32 / `2.55x` RTN)** | **`110.19` (beats FP32 / `5.44x` RTN)** | **`0`** |

---

## 2. Grouping Fixes, `@ValsAI` Hardening & 3-Red-Team Remediation

- **FLUX / Diffusion / Qwen3.5 / Qwen3.6 / Qwen4 grouping**: Scoped `proj_out`/`norm_out` to non-repeating-block heads, added `adaln_fp32_max_numel=1_048_576` (forwarded through `build_zipsr_adamw`, `unfreeze_module_for_zipsr`, `split_zipsr_named_params`, `tag_zipsr_param_groups`), expanded `_REPEATING_BLOCK_TOKENS` (`double_blocks`, `single_blocks`, `joint_blocks`, `down_blocks`, `up_blocks`, `mid_block`), protected `diffusion_step_encoder`, and added `pre_fc_norm_embedding` / `pre_fc_norm_hidden`.
- **FNV-1a-64 signed-zero canonicalization**: `canonicalize_signed_zero=True` default across `triton_bf16_fnv64_hash_kernel`, `compute_tensor_fnv64_xor_ref`, `_compute_tensor_hash`, and `HSDPReplicaHashPatrol` (excludes `e4m3fnuz`/`e5m2fnuz` and integer tensors).
- **Canonical `< FP32_MAX` & non-finite / overflow guards**: Unified strict `< FP32_MAX` bounds and product-overflow checks across `step_dispatch.py`, `step_cpu.py`, `triton_v3.py`, `triton_fp8_epilogue.py` (with scratch `amax_buf` preservation on skipped `lr_scale` and CPU-ref parity), and `triton_target_ema_epilogue.py`. Restored zero-H2D CUDAGraph capture path for valid Python-float `lr`.
- **Zero-LR Kahan bit-exact no-op**: Fixed `step_cpu.py` (`wd == 0.0` → `decay == 1.0`) matching all Triton kernels.
- **`HostAnchorW0` & `moe_agent_posttrain`**: Added `skip_cold_experts=True` default, cross-device `states_only` + dual-paged `kahan_i8` pull, `wise_ft_blend` `flush_async()` + `_lru_cache` / `_bwd_weight_pin` invalidation, backward-compatible `load_state_dict` (optional `skip_cold_experts`), `preset="moe_agent_posttrain"` (alias `agent_posttrain`), `enable_fast_full_ft(anchor_decay=None)` preset default resolution, and early rejection of `HostAnchorW0` + `step_in_backward=True`.
- **Calculator specs**: Added `qwen3.5-4b` (`anchor_bs=2`, `zipsr_bpp=3.06`, honest `embed_tokens` note, 248K-vocab extrapolation warning) and `qwen3.6-35b-a3b` (MoE `--grad-ckpt auto` prefers `states_only` over `weights_and_states`, reconciled `105.6 GB` staging breakdown).

## 3. Verification Summary

- **CPU test suite**: `365/365` passing (`2` skipped), `ruff check` + `ruff format --check` clean, `scripts/build_calculator_html.py --check` `OK`.
- **AMD RX 7800 XT (`gfx1101`, ROCm `6.4`, post-Red-Team)**: `all_pass=True`, **`0` spills** across `12` compiled Triton variants (`triton_bf16_fnv64_hash_kernel`, `zipsr_adamw_4bit_single_v3_kernel`, `zipsr_adamw_4bit_target_ema_v3_kernel`), `28/32` cold experts bit-exact, cross-device `kahan_i8` pull `PASS`.
- **NVIDIA RTX PRO 6000 Blackwell (SM120, pre-RT1/2 `v0.2.5` check)**: `all_pass=True`, **`0` spills** across `16` compiled Triton variants across all 5 kernels including `fp8_epilogue` and `mxfp8_dual_epilogue`. *(Note: post-Red-Team SM120 re-run awaits host Colab OAuth scope refresh.)*
