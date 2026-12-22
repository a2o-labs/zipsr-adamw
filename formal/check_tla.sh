#!/usr/bin/env bash
# Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).
# Lightweight TLC model-checking gate for formal/*.tla specs.
# Supports paired positive proofs and negative-control counterexample mutants.
set -euo pipefail

TLA_VERSION="v1.8.0"
TLA_URL="https://github.com/tlaplus/tlaplus/releases/download/${TLA_VERSION}/tla2tools.jar"
TLA_SHA256="b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7"
DEFAULT_JAR="/tmp/tla2tools_${TLA_VERSION}.jar"
JAR="${TLA2TOOLS_JAR:-$DEFAULT_JAR}"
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
WORK_DIR="$(mktemp -d /tmp/zipsr_tlc.XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

if [ "$DOWNLOAD" -eq 1 ] && [ ! -f "$JAR" ]; then
  echo "[formal] downloading tla2tools.jar ${TLA_VERSION} -> ${JAR}"
  curl -fsSL -o "$JAR" "$TLA_URL"
fi

if [ ! -f "$JAR" ]; then
  echo "[formal] ERROR: tla2tools.jar not found at ${JAR} (pass --download or set TLA2TOOLS_JAR)" >&2
  exit 1
fi

ACTUAL_SHA="$(sha256sum "$JAR" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$TLA_SHA256" ]; then
  echo "[formal] ERROR: SHA-256 mismatch for ${JAR}: got ${ACTUAL_SHA}, expected ${TLA_SHA256}" >&2
  exit 1
fi
echo "[formal] tla2tools.jar ${TLA_VERSION} SHA-256 verified (${ACTUAL_SHA:0:16}...)"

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
    java -XX:+UseParallelGC -cp "$JAR" tlc2.TLC \
      -workers 1 -cleanup -metadir "$metadir" \
      -config "$cfg" "$spec"
  ) >"$log" 2>&1
  local rc=$?
  set -e

  local states
  states="$(grep -E "states generated, .* distinct states found" "$log" | tail -n 1 || true)"
  if [ "$expect" = "pass" ]; then
    if [ "$rc" -eq 0 ] && grep -q "Model checking completed. No error has been found." "$log"; then
      echo "  [PASS] ${cfg}: ${states:-ok}"
      return 0
    fi
    echo "  [FAIL] ${cfg}: expected clean pass (rc=${rc})" >&2
    tail -n 30 "$log" >&2
    return 1
  else
    if [ "$rc" -ne 0 ] && grep -qE "$expect_pattern" "$log"; then
      local hit
      hit="$(grep -E "$expect_pattern" "$log" | head -n 1)"
      echo "  [CEX-OK] ${cfg}: ${hit} (${states:-ok})"
      return 0
    fi
    echo "  [FAIL] ${cfg}: expected counterexample matching '${expect_pattern}' (rc=${rc})" >&2
    tail -n 30 "$log" >&2
    return 1
  fi
}

FAILS=0
run_tlc "AsyncDCP.tla" "AsyncDCP_safe.cfg" "pass" "" || FAILS=$((FAILS + 1))
run_tlc "AsyncDCP.tla" "AsyncDCP_bug_nofence.cfg" "cex" "Invariant NoTornSnapshot is violated" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_safe.cfg" "pass" "" || FAILS=$((FAILS + 1))
run_tlc "AsyncDeltaSync.tla" "AsyncDeltaSync_bug_gap.cfg" "cex" "Invariant (ExactWeightParity|NoLayoutCorruption) is violated" || FAILS=$((FAILS + 1))

if [ "$FAILS" -ne 0 ]; then
  echo "[formal] FAILED (${FAILS} check(s))" >&2
  exit 1
fi
echo "[formal] ALL 4 TLC CHECKS PASSED (2 proofs + 2 paired negative controls)"
