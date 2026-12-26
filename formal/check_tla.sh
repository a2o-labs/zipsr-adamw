#!/usr/bin/env bash
# Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).
# Hardened TLC model-checking gate for formal/*.tla specs.
# Runs 3 positive proofs + 9 unshadowed paired negative-control mutants (12/12 checks).
set -euo pipefail

TLA_VERSION="v1.7.4"
TLA_URL="https://github.com/tlaplus/tlaplus/releases/download/${TLA_VERSION}/tla2tools.jar"
TLA_SHA256="936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
DOWNLOAD=0

if [ $# -gt 0 ]; then
  if [ $# -eq 1 ] && [ "$1" = "--download" ]; then
    DOWNLOAD=1
  else
    echo "usage: $0 [--download]" >&2
    exit 2
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/zipsr_tlc.XXXXXX")"
chmod 0700 "$WORK_DIR"
trap 'rm -rf "$WORK_DIR"' EXIT

PRIVATE_JAR="${WORK_DIR}/tla2tools.jar"

sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    echo "[formal] ERROR: neither sha256sum nor shasum found" >&2
    exit 1
  fi
}

if [ -n "${TLA2TOOLS_JAR:-}" ]; then
  if [ ! -f "$TLA2TOOLS_JAR" ] || [ -L "$TLA2TOOLS_JAR" ]; then
    echo "[formal] ERROR: TLA2TOOLS_JAR missing or is a symlink: ${TLA2TOOLS_JAR}" >&2
    exit 1
  fi
  cp "$TLA2TOOLS_JAR" "$PRIVATE_JAR"
elif [ "$DOWNLOAD" -eq 1 ]; then
  echo "[formal] downloading tla2tools.jar ${TLA_VERSION} into private workspace"
  curl -fsSL --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 \
    --connect-timeout 15 --max-time 120 -o "$PRIVATE_JAR" "$TLA_URL"
else
  echo "[formal] ERROR: pass --download or set TLA2TOOLS_JAR" >&2
  exit 1
fi

ACTUAL_SHA="$(sha256_file "$PRIVATE_JAR")"
if [ "$ACTUAL_SHA" != "$TLA_SHA256" ]; then
  echo "[formal] ERROR: SHA-256 mismatch: got ${ACTUAL_SHA}, expected ${TLA_SHA256}" >&2
  exit 1
fi
chmod 0400 "$PRIVATE_JAR"
echo "[formal] tla2tools.jar ${TLA_VERSION} SHA-256 verified inside 0700 temp dir (${ACTUAL_SHA:0:16}...)"

run_tlc() {
  local spec="$1"
  local cfg="$2"
  local expect="$3"
  local expect_pattern="$4"
  local metadir="${WORK_DIR}/meta_${cfg%.cfg}"
  local log="${WORK_DIR}/${cfg%.cfg}.log"
  mkdir -p "$metadir"
  cp "${SCRIPT_DIR}/${spec}" "${SCRIPT_DIR}/${cfg}" "$metadir/"

  set +e
  (
    cd "$metadir"
    java -Xmx512m -XX:+UseParallelGC -cp "$PRIVATE_JAR" tlc2.TLC \
      -workers 1 -cleanup -metadir "$metadir" \
      -config "$cfg" "$spec"
  ) >"$log" 2>&1
  local rc=$?
  set -e

  local states distinct
  states="$(grep -E "states generated, .* distinct states found" "$log" | tail -n 1 || true)"
  distinct="$(printf '%s\n' "$states" | sed -nE 's/.* ([0-9]+) distinct states found.*/\1/p')"
  if [ "$expect" = "pass" ]; then
    if [ "$rc" -eq 0 ] && grep -q "Model checking completed. No error has been found." "$log" \
       && [ -n "$distinct" ] && [ "$distinct" -gt 1 ]; then
      echo "  [PASS] ${cfg}: ${states}"
      return 0
    fi
    echo "  [FAIL] ${cfg}: expected clean non-vacuous pass (rc=${rc}, distinct=${distinct:-0})" >&2
    tail -n 30 "$log" >&2
    return 1
  else
    if [ "$rc" -eq 12 ] && grep -qE "$expect_pattern" "$log"; then
      local hit
      hit="$(grep -E "$expect_pattern" "$log" | head -n 1)"
      echo "  [CEX-OK] ${cfg}: ${hit} (${states:-ok})"
      return 0
    fi
    echo "  [FAIL] ${cfg}: expected TLC rc=12 matching '${expect_pattern}' (got rc=${rc})" >&2
    tail -n 30 "$log" >&2
    return 1
  fi
}

FAILS=0
run_tlc "AsyncDCP.tla" "AsyncDCP_safe.cfg" "pass" "" || FAILS=$((FAILS + 1))
run_tlc "AsyncDCP.tla" "AsyncDCP_bug_nofence.cfg" "cex" "^Error: Invariant NoTornSnapshot is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDCP.tla" "AsyncDCP_bug_overwrite.cfg" "cex" "^Error: Invariant NoSlotOverwriteInFlight is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDCP.tla" "AsyncDCP_bug_reuse_before_cqe.cfg" "cex" "^Error: Invariant NoSlotReuseBeforeCQE is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDCP.tla" "AsyncDCP_bug_rename_before_fsync.cfg" "cex" "^Error: Invariant NoTornRecoveryOnCrash is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_safe.cfg" "pass" "" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_bug_gap.cfg" "cex" "^Error: Invariant ExactWeightParity is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_bug_layout.cfg" "cex" "^Error: Invariant NoLayoutCorruption is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_bug_xor_double.cfg" "cex" "^Error: Invariant ExactWeightParity is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_eplb_safe.cfg" "pass" "" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_bug_eplb_nofence.cfg" "cex" "^Error: Invariant LinearizableSliceInvariant is violated\.$" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_bug_eplb_stale_epoch.cfg" "cex" "^Error: Invariant LinearizableSliceInvariant is violated\.$" || FAILS=$((FAILS + 1))

if [ "$FAILS" -ne 0 ]; then
  echo "[formal] FAILED (${FAILS} check(s))" >&2
  exit 1
fi
echo "[formal] ALL 12 TLC CHECKS PASSED (3 proofs + 9 unshadowed negative controls)"
