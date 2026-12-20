# Contributing to ZipSR-AdamW

Thank you for your interest in contributing.

## Development Setup

```bash
python -m pip install -e ".[dev]"
```

Run pure-CPU verification (no GPU required):

```bash
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" pytest tests/cpu/
ruff check src tests examples benchmarks
mypy src/zipsr_adamw
```

Run GPU tests (only on CUDA or ROCm hosts with Triton installed):

```bash
pytest tests/gpu/
```

## Coding Standards

- Keep core runtime dependencies minimal (`torch>=2.4` only; no hard `numpy` or `triton` imports).
- Preserve `state_dict` Schema v2 strict validation and `weights_only=True` compatibility.
- Keep `CUDA` and `ROCm` Triton launch parameter guards strict (`maxnreg` only on non-HIP CUDA when supported by the installed Triton version).
- Add CPU unit tests for every bug fix, and skip-guarded GPU tests for kernel changes.
- License all contributions under Apache-2.0.
