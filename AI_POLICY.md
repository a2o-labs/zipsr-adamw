# AI Assistance Policy

This repository welcomes carefully reviewed engineering contributions, including patches drafted with AI assistance, subject to the following rules:

1. **Human accountability**: The submitting author is responsible for every line of code, license compatibility, numerical correctness, and security implications.
2. **Clean-room provenance**: Never copy copyleft code (e.g., GPL/AGPL/LGPL) into this Apache-2.0 repository. Implement interoperability from public specifications and API semantics only.
3. **Disclosure**: Note material AI assistance in the pull request description so reviewers know where to focus verification.
4. **Verification**: All PRs must pass CPU unit tests (`pytest tests/cpu/`), linting (`ruff`), and type checking (`mypy`). Claims about GPU throughput, numerical parity, or VRAM savings must include reproducible scripts and environment details.
