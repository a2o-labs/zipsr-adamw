# PR Draft: Add Optional `zipsr` / `zipsr_adamw` Entry to `ostris/ai-toolkit`

- **Status**: Draft PR package (for human review BEFORE opening on `ostris/ai-toolkit`)
- **Upstream Target**: `ostris/ai-toolkit` (audited ref `8aec1735c5db768e`, `MIT`)
- **Files Touched**: `toolkit/optimizer.py:4-122` (`get_optimizer`, add branch before `L120`)
- **Reference Package**: `a2o-labs/zipsr-adamw` (`Apache-2.0`, `zipsr-adamw==0.2.5`)

## Human-Review Gate

- [ ] Complete diff reviewed line-by-line by a human contributor.
- [ ] Zero hard dependency added; lazy import inside `get_optimizer`.
- [ ] Verify FLUX/diffusion config compatibility before claiming GPU validation.

## Why Diffusion / Flow Users Benefit

`ostris/ai-toolkit` is a primary diffusion/flow full-FT and LoRA hub. Combining `zipsr_adamw` (`3.0625–4.0625 B/p` masterless BF16-SR/Kahan weights + 4-bit state, zero FP32 master copy) with `zipsr-export-delta --format comfyui-lora` lets users run full-parameter FLUX/Wan fine-tuning inside tight single-GPU VRAM budgets and still export standard LoRA files.

## Minimal Patch Sketch (`~12 LOC`)

Insert in `toolkit/optimizer.py` inside `get_optimizer(...)` immediately before line `120`:

```python
    elif lower_type in ("zipsr", "zipsr_adamw"):
        try:
            from zipsr_adamw import ZipSRAdamW
        except ImportError as exc:
            raise ImportError(
                "optimizer='zipsr_adamw' requires `pip install zipsr-adamw`."
            ) from exc

        optimizer = ZipSRAdamW(
            params,
            lr=learning_rate,
            mode=optimizer_params.pop("mode", "bf16_int8_kahan"),
            **optimizer_params,
        )
```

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
- [ ] Explicitly note `CPU-checked only; FLUX/Wan GPU run pending` if untested on GPU.
