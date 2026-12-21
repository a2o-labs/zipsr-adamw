## Summary

Describe what changed and why.

## Verification

- [ ] `CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" pytest tests/cpu/` passes
- [ ] `ruff check src tests examples benchmarks scripts fuzz` passes
- [ ] `ruff format --check src tests examples benchmarks scripts fuzz` passes
- [ ] `mypy src/zipsr_adamw fuzz` passes (or note `not_checked` if unavailable locally)
- [ ] `PYTHONPATH=src python3 -B -m zipsr_adamw.cli.calc --check-html-sync` passes (zero-torch)
- [ ] Golden checkpoint compatibility (`pytest tests/cpu/test_golden_checkpoints.py`) passes
- [ ] Every commit carries a valid DCO trailer (`git commit -s` / `Signed-off-by:`)
- [ ] GPU tests (`pytest tests/gpu/`) run if kernel/distributed GPU paths changed (or state `not_checked`)
- [ ] Clean-room Apache-2.0 provenance confirmed (no copyleft code copied)

## AI Assistance

- [ ] None / minor editing
- [ ] Material AI assistance used (reviewed and verified locally)
