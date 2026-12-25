# Discussion / Feature Proposal: Optional `--optimizer zipsr_adamw` for Full-Parameter DiT Fine-Tuning in `huggingface/diffusers`

- **Status**: Draft GitHub Discussion / Feature Issue (**Tier 3 — Discussion/Issue-first before any PR**; audited ref `6edb1d812d10133d`, `2026-12-22`, `Apache-2.0`)
- **Upstream Target**: `huggingface/diffusers`
  - `examples/dreambooth/train_dreambooth_flux.py` (`--optimizer zipsr_adamw` branch for full-parameter DiT fine-tuning; **do not** modify all ~45 LoRA scripts in one PR)
  - `docs/source/en/training/overview.md` (memory-optimization table/pointer)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `torch>=2.4` only, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft Discussion/Issue (unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Pre-Submission Governance Gate (`.github/PULL_REQUEST_TEMPLATE.md:21-27`)

- [ ] **Prior Discussion / Issue approval**: Confirm maintainer preference in a GitHub Discussion / Feature Issue before opening a code PR.
- [ ] **AI-agent usage disclosure checkbox**: Complete the PR template's explicit AI-agent usage disclosure checkbox accurately.
- [ ] **Environment & repro report**: Attach `diffusers-cli env` output and concise reproduction command for any GPU run.
- [ ] **Scope discipline**: Target only full-parameter DiT training (`train_dreambooth_flux.py`) + training overview docs — LoRA scripts already have minimal optimizer state memory and should remain untouched.

## Motivation & Verified Benchmarks (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

`diffusers` currently lacks a centralized optimizer registry; each training script handles `adamw` / `prodigy` / `--use_8bit_adam`. While LoRA fits comfortably on commodity GPUs, **full-parameter DiT fine-tuning** (e.g., FLUX.1-schnell `11.89B`) quickly exhausts VRAM under FP32 master weights + AdamW states (`12–16 B/p`, plus EMA).

- **`FLUX.1-schnell` (`11.89B`) Full-Parameter Fine-Tuning**: Verified on a single **`96 GB` GPU** in the **`36.75 GB`** regime (`ZipSRAdamW` masterless BF16 + 4-bit block-128 state at `3.0625 B/p` trunk, plus `HostPolyakEMA` / `diffusion_flow` preset), where FP32 master + EMA baselines OOM.
- **Verified `8/8` PushT DiffusionPolicy Parity (RX 7800 XT, ROCm 6.4)**:
  - `lr=1e-4`: `zipsr_bf16_sr_noeco` (`82.03 MiB` opt, `7.07x` smaller vs `580.34 MiB` FP32, `1/50`, `maxR 0.6675`, `sumR 106.53`), `kahan` (`153.12 MiB`, `2/50`, `maxR 0.6811`, `sumR 110.19`), `fp32` (`580.34 MiB`, `2/50`, `0.6901`, `107.97`), `bf16_rtn` (`0/50`, `0.2668`, `20.24`).
  - `lr=2.5e-5`: `kahan` (`0.2474 / 18.19`) > `fp32` (`0.2349 / 16.49`) > `sr_noeco` (`0.2254 / 14.99`) >> `bf16_rtn` (`0.1295 / 8.64`).
- **Standard LoRA compatibility**: When users want downstream LoRA distribution after full-FT, `zipsr-export-delta --format comfyui-lora` exports low-rank deltas directly without keeping a second FP32 checkpoint.

## Proposed Minimal Patch Sketch (`examples/dreambooth/train_dreambooth_flux.py`)

Add `"zipsr_adamw"` as an optional lazy choice under `--optimizer` (zero hard dependency added to `diffusers`):

```python
    elif args.optimizer.lower() == "zipsr_adamw":
        try:
            from zipsr_adamw import build_zipsr_preset
        except ImportError as exc:
            raise ImportError(
                "--optimizer=zipsr_adamw requires `pip install zipsr-adamw`."
            ) from exc

        bundle = build_zipsr_preset(
            transformer,
            "diffusion_flow",
            lr=args.learning_rate,
            weight_decay=args.adam_weight_decay,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
        )
        optimizer = bundle.optimizer
```

## Questions for Maintainers (Discussion-First)

1. Would you prefer `"zipsr_adamw"` in `examples/dreambooth/train_dreambooth_flux.py` alongside a short row in `docs/source/en/training/overview.md`, or documentation-only first?
2. Should `zipsr_adamw.integrations.diffusers` helper docs remain purely external while keeping `train_dreambooth_flux.py` minimal?

## Verification Checklist (Post-Discussion Approval)

- [ ] Attach `diffusers-cli env` + exact `FLUX.1-schnell` full-FT command and memory telemetry.
- [ ] CPU smoke test verifying lazy `ImportError` when `zipsr-adamw` is absent and clean `build_zipsr_preset(..., "diffusion_flow")` wiring when installed.
- [ ] Complete PR template AI-agent usage disclosure checkbox and lint checks (`ruff`).
