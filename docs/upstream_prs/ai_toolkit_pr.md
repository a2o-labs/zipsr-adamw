# PR Draft: Add Optional `zipsr` / `zipsr_adamw` Entry to `ostris/ai-toolkit`

> **HUMAN-ONLY PR WARNING (`.github/PULL_REQUEST_TEMPLATE.md`)**
> Live `ostris/ai-toolkit` `.github/PULL_REQUEST_TEMPLATE.md` enforces a strict prohibition against automated AI agent pull requests (*immediate block and report*). This draft is strictly local reference documentation; any real PR must be authored, tested end-to-end on a live `ai-toolkit` FLUX job, and submitted personally by a human maintainer.

- **Status**: Draft local reference (**HUMAN-ONLY submission**; audited ref `5686b55461cec35e`, `2026-12-21`, `MIT`)
- **Upstream Target**: `ostris/ai-toolkit` (`toolkit/optimizer.py:1-122`, `get_optimizer` branch before `L120`)
- **Reference Package & Paper**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`, `arXiv:2612.32866` [`cs.LG`])
- **Sync Note (2026-12-26)**: Current codebase baseline is `v0.2.8` patch `5` (`arXiv:2612.32866` `v2`; historical benchmarks below measured on `v0.2.5`). Upstream status: draft (HUMAN-ONLY submission; unsubmitted). `profile=` (`llm_pretrain` / `llm_sft` / `vla_continuous` / `rlvr_colocated` / `moe_sparse`) and `Keep-7-Default` (`philox_rounds=7`) landed in `v0.2.8` patch `5`; update API examples to `profile=` before opening.

## Human-Review Gate

- [ ] Human contributor personally authors, reviews, and submits the PR (zero automated AI PR submission).
- [ ] End-to-end live `ai-toolkit` FLUX job verified and attached by the submitting human contributor.
- [ ] Zero hard dependency added; lazy import inside `get_optimizer`.

## Why Diffusion / Flow Users Benefit (`zipsr-adamw==0.2.5`, `arXiv:2612.32866`)

`ostris/ai-toolkit` is a primary diffusion/flow full-FT and LoRA hub. Combining `zipsr_adamw` (`3.0625–4.0625 B/p` masterless BF16-SR/Kahan weights + 4-bit state, zero FP32 master copy) with `zipsr-export-delta --format comfyui-lora` lets users run full-parameter FLUX/Wan fine-tuning inside tight single-GPU VRAM budgets and still export standard LoRA files.

- **Verified `FLUX.1-schnell` (`11.89B`) Full-Parameter Fine-Tuning**: Runs cleanly on a single **`96 GB` GPU** in the **`36.75 GB`** optimizer/state regime, whereas standard FP32 master + EMA baselines OOM on the same GPU.
- **Verified `8/8` PushT DiffusionPolicy Parity (RX 7800 XT, ROCm 6.4)**: At `lr=1e-4`, `zipsr_bf16_sr_noeco` uses `82.03 MiB` opt state (`7.07x` smaller vs `580.34 MiB` FP32, `1/50`, `maxR 0.6675`, `sumR 106.53`) and `bf16_int8_kahan` uses `153.12 MiB` (`2/50`, `maxR 0.6811`, `sumR 110.19` vs FP32 `2/50`, `0.6901`, `107.97`, vs `bf16_rtn` `0/50`, `0.2668`, `20.24`). At `lr=2.5e-5`, `kahan` (`0.2474 / 18.19`) beats FP32 (`0.2349 / 16.49`) > `sr_noeco` (`0.2254 / 14.99`) >> `bf16_rtn` (`0.1295 / 8.64`).

## Minimal Patch Sketch (`~14 LOC`)

Insert in `toolkit/optimizer.py` inside `get_optimizer(params, optimizer_type='adam', learning_rate=1e-6, optimizer_params=None)` immediately before line `120`:

```python
    elif lower_type in ("zipsr", "zipsr_adamw"):
        try:
            from zipsr_adamw import ZipSRAdamW
        except ImportError as exc:
            raise ImportError(
                "optimizer='zipsr_adamw' requires `pip install zipsr-adamw`."
            ) from exc

        opt_kwargs = dict(optimizer_params or {})
        optimizer = ZipSRAdamW(
            params,
            lr=learning_rate,
            mode=opt_kwargs.pop("mode", "bf16_int8_kahan"),
            **opt_kwargs,
        )
```

*(Note: `get_optimizer` receives `params` as parameter groups/tensors rather than `nn.Module`; expose optional `conv_fp32_max_numel` pass-through if callers supply named parameter groups via `build_zipsr_preset(..., "diffusion_flow")`.)*

## Example Config Snippet

```yaml
optimizer: zipsr_adamw
lr: 1.0e-5
optimizer_params:
  mode: bf16_int8_kahan
  weight_decay: 0.01
```

## Verification Checklist

- [ ] CPU unit test calling `get_optimizer(..., optimizer_type="zipsr_adamw")` on a small linear/conv module and confirming lazy `ImportError` when absent.
- [ ] Confirm `conv_fp32_max_numel` keeps small conv/norm layers protected when using `build_zipsr_preset(..., "diffusion_flow")`.
- [ ] Attach live human-run `ai-toolkit` `FLUX.1-schnell` training logs before submitting.
