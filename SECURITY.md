# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

Do **not** open a public issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately via the repository's GitHub Security Advisory channel (or the maintainer security contact published at release time). Include:

- Affected package version and commit hash;
- PyTorch, Triton, CUDA/ROCm, and Python versions;
- Minimal reproduction steps and impact assessment (for example, unsafe deserialization via `torch.load`, out-of-bounds kernel indexing, or distributed memory corruption).

## Checkpoint Deserialization Safety

`ZipSRAdamW` checkpoints are designed for `torch.load(..., weights_only=True)`:

- Optimizer metadata (`zipsr_meta`) uses plain Python primitives (`int`, `bool`, `str`, `dict`).
- `ZipSRState4Bit` registers itself with `torch.serialization.add_safe_globals` when available.
- `load_state_dict` validates `zipsr_meta` strictly and fails closed with `ValueError` on schema or configuration mismatch.
