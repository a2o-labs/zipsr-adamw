# Formal TLA+ Concurrency Safety Specs

Lightweight [TLA+ / TLC](https://github.com/tlaplus/tlaplus) model-checking gates wired into GitHub Actions (`.github/workflows/ci-formal.yml`) using SHA-256-verified `tla2tools.jar v1.8.0`.

Each specification ships with a **paired negative-control mutant** so CI proves the invariants are non-vacuous and catch the exact production bugs they model:

| Spec | Code / Design Target | Safe Model (MUST PASS) | Negative-Control Mutant (MUST VIOLATE) |
| --- | --- | --- | --- |
| `AsyncDCP.tla` | `src/zipsr_adamw/distributed/async_dcp.py` (`AsyncZipSRCheckpointAdapter`, double-buffered slab, `_install_one_shot_step_fence`, deep-copied `HostPolyakEMA`) | `AsyncDCP_safe.cfg` (`TypeOK`, `NoTornSnapshot`, `NoSlotOverwriteInFlight`, `CommittedEmaConsistent`, deadlock check) | `AsyncDCP_bug_nofence.cfg` (omits the one-shot pre-step event fence -> violates `NoTornSnapshot`) |
| `AsyncDeltaSync.tla` | `v0.2.8` `EPILOGUE_DIRTY_XOR_DELTA = 4` (zero-`W_old` in-register emitter, bounded `VersionedDeltaRing`, vLLM `check_sparse_plannable` layout guard) | `AsyncDeltaSync_safe.cfg` (`TypeOK`, `ExactWeightParity`, `NoLayoutCorruption`, `MonotonicBoundedVersion`, deadlock check) | `AsyncDeltaSync_bug_gap.cfg` (allows gapped delta application or unguarded sparse writes on `repacked_moe` -> violates `ExactWeightParity` / `NoLayoutCorruption`) |

## Running Locally

```bash
bash formal/check_tla.sh --download
```

Set `TLA2TOOLS_JAR=/path/to/tla2tools.jar` to reuse a local jar; the script still enforces the exact SHA-256 digest before executing TLC. All TLC metadata and logs are written to a temporary directory under `/tmp` and cleaned up on exit.
