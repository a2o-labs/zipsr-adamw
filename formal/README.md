# Formal TLA+ Concurrency Safety Specs

Lightweight [TLA+ / TLC](https://github.com/tlaplus/tlaplus) model-checking gates wired into GitHub Actions (`.github/workflows/ci-formal.yml`) using SHA-256-verified `tla2tools.jar v1.7.4` (immutable release since 2024-08-08) copied/downloaded into a private `0700` temp directory before execution.

Every invariant is paired with an **independent, unshadowed negative-control mutant** verified to exit with TLC safety code `12` and its exact invariant name:

| Spec | Code / Design Target | Safe Model (MUST PASS, `distinct > 1`) | Unshadowed Negative-Control Mutants (MUST exit `12`) |
| --- | --- | --- | --- |
| `AsyncDCP.tla` | `src/zipsr_adamw/distributed/async_dcp.py` (multi-device D2H events, double-buffered slab, `_install_one_shot_step_fence`, `AsyncSaveHandle.result()` ownership) | `AsyncDCP_safe.cfg` (`TypeOK`, `NoTornSnapshot`, `NoSlotOverwriteInFlight`, `CommittedEmaConsistent`, deadlock check) | `AsyncDCP_bug_nofence.cfg` (`NoTornSnapshot`) · `AsyncDCP_bug_overwrite.cfg` (`NoSlotOverwriteInFlight`) |
| `AsyncDeltaSync.tla` | `v0.2.8` `EPILOGUE_DIRTY_XOR_DELTA = 4` (true non-idempotent `BitXor`, bounded `VersionedDeltaRing`, vLLM `check_sparse_plannable` layout guard) | `AsyncDeltaSync_safe.cfg` (`TypeOK`, `ExactWeightParity`, `NoLayoutCorruption`, `MonotonicBoundedVersion`, deadlock check) | `AsyncDeltaSync_bug_gap.cfg` (`ExactWeightParity`) · `AsyncDeltaSync_bug_layout.cfg` (`NoLayoutCorruption`) · `AsyncDeltaSync_bug_xor_double.cfg` (`ExactWeightParity`) |

## Running Locally

```bash
bash formal/check_tla.sh --download
```

Set `TLA2TOOLS_JAR=/path/to/tla2tools.jar` (non-symlink) to reuse a local jar; the script copies it into the `0700` temp directory and verifies the exact SHA-256 digest before invoking TLC (`-Xmx512m`).
