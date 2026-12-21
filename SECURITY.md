# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes (Active) |
| `0.3.x` | Upcoming / Preview |
| `0.1.x` | No (Upgrade to `0.2.x`) |

## Reporting a Vulnerability

Do **not** open a public issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately via GitHub Security Advisories at `https://github.com/a2o-labs/zipsr-adamw/security/advisories/new`. Include:

- Affected package version and commit hash;
- PyTorch, Triton, CUDA/ROCm, and Python versions;
- Minimal reproducible proof-of-concept (PoC) and impact assessment (for example, unsafe deserialization via `torch.load`, out-of-bounds kernel indexing, workflow privilege escalation, or distributed memory corruption).

### Duplicate & AI-Generated Report Triage

- Security advisories are credited to the first valid reporter only.
- Automated or AI-assisted reports without a reproducible PoC demonstrating concrete impact against a supported version will be closed without CVE assignment.

## Checkpoint Deserialization Safety

`ZipSRAdamW` checkpoints are designed for `torch.load(..., weights_only=True)`:

- Optimizer metadata (`zipsr_meta`) uses plain Python primitives (`int`, `bool`, `str`, `dict`).
- `ZipSRState4Bit` registers itself with `torch.serialization.add_safe_globals` when available.
- `load_state_dict` validates `zipsr_meta` strictly and fails closed with `ValueError` on schema or configuration mismatch.
