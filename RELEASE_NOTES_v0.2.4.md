# Release Notes — `zipsr-adamw v0.2.4`

Release Date: 2026-12-22 · License: Apache-2.0 · Core Runtime Dependency: `torch>=2.4` only (zero `numpy`, zero C++ extensions).

`v0.2.4` consolidates all verified `v0.2.2` public CI/CD & governance polish (`6/6` GitHub workflows green, `CITATION.cff`, `llms.txt`, GitHub Pages), `v0.2.3` multimodal/DiT/World-Model/VLA capabilities, `v0.2.4` full-FT delta export / anti-forgetting / one-line fast full-FT stack, 3-Red-Team security hardening (`11/11` `P0` closed), and the new Cobalt-Obsidian brand identity.

## Brand & Docs
- Finalized **Cobalt-Obsidian** vector brand icon (`assets/zipsr-icon.svg`, `assets/zipsr-icon-1024.png`) and GitHub dark/light `<picture>` README hero (`assets/zipsr-hero-dark.svg`, `assets/zipsr-hero-light.svg`) with exact trunk math (`3.06 B/p` = `2.00B BF16 · 2×0.50B 4-bit · 0.06B Scale`).
- Updated `docs/index.html`, `docs/calculator/index.html`, `llms.txt`, `CITATION.cff`, and `pyproject.toml` metadata to `0.2.4`.

## New in `v0.2.4`
- **`zipsr-export-delta` CLI & `zipsr_adamw.delta`**: Pure-PyTorch HMT randomized SVD and lossless 0-ULP `.zdelta` (`ulp-diff`, synthetic `64×64` 1-ULP `0.1362×` zlib), `peft-lora` (with `vLLM MaxLoRARanks` guard), `diffusers-lora`, `comfyui-lora`, `bitdelta` (`0.125 B/p` packed sign + FP32 scale), and `lora-sparse`.
- **Zero-VRAM Anti-Forgetting (`HostAnchorW0`, `wise_ft_blend`, `sft_low_forget`)**: Pinned CPU-RAM `W₀` anchor (`0 B` GPU VRAM, BF16 or `nf4_block128`) with periodic proximal pull (`pull_every=16`), antipodal-safe SLERP/linear `wise_ft_blend`, and `preset="sft_low_forget"`.
- **`enable_fast_full_ft()` & `LayerPagedZipSR.for_consumer_gpu()`**: One-line integration combining `chunked_ce`, stream-safe `activation_offload_context`, lazy `Liger-Kernel` probing (CE conflict guard), consumer VRAM paging with fail-closed `85% MemAvailable` check, and optional `HostAnchorW0` / `HostPolyakEMA`.
- **7 Permissive Upstream PR Packs** (`docs/upstream_prs/`): `transformers`, `LLaMA-Factory`, `Axolotl`, `ms-swift`, `ai-toolkit`, `LeRobot`, and `HF TRL` (MIT/Apache-2.0 clean-room only).
- **3-Red-Team Security Hardening (`11/11` `P0` closed)**: Fail-closed `weights_only=True` deserialization (explicit `--allow-unsafe-pickle` opt-in), `.zdelta` decompression-bomb/truncation/symlink/atomic-write guards, `record_stream` & DMA event fences in `activation_offload_context` and `layer_pager.py`, and `NaN` LR / antipodal SLERP / `safe_globals` pop guards.

## Included from `v0.2.3`
- `ParamOverrideRule` / `lr_rules`, `tag_zipsr_param_groups()`, `unfreeze_module_for_zipsr()`, `53` verified DiT/VLA/VLM modality tokens + `AdaLayerNorm*`, size-gated dense Conv (`conv_fp32_max_numel=65536`), quiet odd-dim telemetry (`warn_non_multiple="summary"`).
- Clean-room `HostEDM2MultiEMA` (`0 B` GPU VRAM, `< 1e-13` cubic round-trip) and fused Triton GPU Target-Encoder EMA epilogue (`0` spills on `gfx1101` & `SM80`).
- Turnkey domain presets (`vla_finetune`, `diffusion_flow`, `world_model_jepa`, `vlm_multistage`, `llm_rlvr`/`rlvr`) and `diffusers`, `lerobot`, `llamafactory`, `ms_swift` adapters.

## Merged from `v0.2.2` Live Main (`5af7081`)
- `6/6` GitHub Actions workflows green (`py3.10` `torch 2.4/2.9`, `py3.11`, `py3.13`, `mypy`, `bandit`, `zizmor`, `ClusterFuzzLite`, `OpenSSF Scorecard`, PyPI OIDC Trusted Publishing + SLSA provenance).
- `emb_state_mode="row_v_int8_m"` + `preset="rlvr"` (`85%` Gemma-4-E2B GSM8K dev vs `89%` FP32 at `5.52×` less optimizer VRAM, `1.032 B/p` vocab state).
