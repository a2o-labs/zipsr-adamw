#!/usr/bin/env bash
# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Idempotent GitHub Repository Rulesets configurator for `a2o-labs/zipsr-adamw`.
# Default mode is `--dry-run` (zero mutations; prints validated JSON payloads).
# Pass `--apply` explicitly to send POST/PUT requests via `gh api`.
set -euo pipefail

REPO="a2o-labs/zipsr-adamw"
MODE="solo-maintainer"
APPLY=0
CREATE_TEAM=0
INCLUDE_MERGE_QUEUE=0

usage() {
  cat <<'EOF'
Usage: configure_github_rulesets.sh [OPTIONS]

Options:
  --repo OWNER/REPO       Target GitHub repository (default: a2o-labs/zipsr-adamw)
  --solo-maintainer       Solo admin PR-only bypass (actor_id=5, bypass_mode=pull_request)
                          keeping direct pushes blocked while preventing self-merge deadlock
  --team-mode             Zero bypass actors on main; requires 1 review + CODEOWNERS +
                          last-push approval + merge queue
  --with-merge-queue      Include merge_queue rule in --solo-maintainer mode too (org repos)
  --create-team           Also emit/apply creation of Visible `@ORG/maintainers` team with
                          explicit repository `maintain` permission
  --dry-run               Print REST payloads only without mutating GitHub (default)
  --apply                 Apply payloads via `gh api` (requires admin token)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)
      REPO="${2:?missing value for --repo}"
      shift 2
      ;;
    --solo-maintainer)
      MODE="solo-maintainer"
      shift
      ;;
    --team-mode)
      MODE="team-mode"
      INCLUDE_MERGE_QUEUE=1
      shift
      ;;
    --with-merge-queue)
      INCLUDE_MERGE_QUEUE=1
      shift
      ;;
    --create-team)
      CREATE_TEAM=1
      shift
      ;;
    --dry-run)
      APPLY=0
      shift
      ;;
    --apply)
      APPLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ORG="${REPO%%/*}"
REPO_NAME="${REPO##*/}"

if [[ -z "${ORG}" || -z "${REPO_NAME}" || "${ORG}" == "${REPO_NAME}" ]]; then
  echo "ERROR: --repo must be in OWNER/REPO format, got: ${REPO}" >&2
  exit 2
fi

build_payloads() {
  python3 - "${MODE}" "${INCLUDE_MERGE_QUEUE}" <<'PY'
import json
import sys

mode = sys.argv[1]
with_mq = sys.argv[2] == "1"

# GitHub Actions app ID binds required status checks exclusively to GitHub Actions.
GHA_INTEGRATION_ID = 15368

required_checks = [
    {"context": "lint-and-type", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py310-torch24-core)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py310-torch29)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py311-latest)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "cpu-tests (py313-latest)", "integration_id": GHA_INTEGRATION_ID},
    {"context": "package-smoke", "integration_id": GHA_INTEGRATION_ID},
    {"context": "triton-offline-compile", "integration_id": GHA_INTEGRATION_ID},
    {"context": "bandit", "integration_id": GHA_INTEGRATION_ID},
    {"context": "zizmor", "integration_id": GHA_INTEGRATION_ID},
    {"context": "dco-check", "integration_id": GHA_INTEGRATION_ID},
    {"context": "license-audit", "integration_id": GHA_INTEGRATION_ID},
]

if mode == "solo-maintainer":
    # Solo mode keeps required_approving_review_count=1 + require_code_owner_review=true
    # (enforced on external PRs and holding OpenSSF Branch-Protection=8) while allowing
    # ONLY Repository Admin (actor_id=5) to bypass on pull_request merges.
    main_bypass = [
        {"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "pull_request"}
    ]
    require_last_push = True
else:
    main_bypass = []
    require_last_push = True

main_rules = [
    {"type": "deletion"},
    {"type": "non_fast_forward"},
    {"type": "required_signatures"},
    {
        "type": "pull_request",
        "parameters": {
            "allowed_merge_methods": ["squash"],
            "dismiss_stale_reviews_on_push": True,
            "require_code_owner_review": True,
            "require_last_push_approval": require_last_push,
            "required_approving_review_count": 1,
            "required_review_thread_resolution": True,
        },
    },
    {
        "type": "required_status_checks",
        "parameters": {
            "strict_required_status_checks_policy": True,
            "do_not_enforce_on_create": False,
            "required_status_checks": required_checks,
        },
    },
]

if with_mq:
    main_rules.append(
        {
            "type": "merge_queue",
            "parameters": {
                "check_response_timeout_minutes": 30,
                "grouping_strategy": "ALLGREEN",
                "max_entries_to_build": 5,
                "max_entries_to_merge": 5,
                "merge_method": "SQUASH",
                "min_entries_to_merge": 1,
                "min_entries_to_merge_wait_minutes": 5,
            },
        }
    )

main_protection = {
    "name": "main-protection",
    "target": "branch",
    "enforcement": "active",
    "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"], "exclude": []}},
    "bypass_actors": main_bypass,
    "rules": main_rules,
}

# Ruleset 2: strict immutability AND cryptographic signatures for v* tags (no bypass even for admins).
release_tags_immutable = {
    "name": "release-tags-immutable",
    "target": "tag",
    "enforcement": "active",
    "conditions": {"ref_name": {"include": ["refs/tags/v*"], "exclude": []}},
    "bypass_actors": [],
    "rules": [
        {"type": "update"},
        {"type": "deletion"},
        {"type": "non_fast_forward"},
        {"type": "required_signatures"},
    ],
}

# Ruleset 3: restrict creation of new v* release tags to Repository Admins (signatures enforced above).
release_tags_create = {
    "name": "release-tags-create",
    "target": "tag",
    "enforcement": "active",
    "conditions": {"ref_name": {"include": ["refs/tags/v*"], "exclude": []}},
    "bypass_actors": [
        {"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}
    ],
    "rules": [
        {"type": "creation"},
    ],
}

print(json.dumps({
    "main-protection": main_protection,
    "release-tags-immutable": release_tags_immutable,
    "release-tags-create": release_tags_create,
}, indent=2))
PY
}

PAYLOAD_FILE="$(mktemp)"
EXISTING_FILE="$(mktemp)"
trap 'rm -f "${PAYLOAD_FILE}" "${EXISTING_FILE}"' EXIT
build_payloads > "${PAYLOAD_FILE}"

echo "# repo=${REPO} mode=${MODE} apply=${APPLY} create_team=${CREATE_TEAM} merge_queue=${INCLUDE_MERGE_QUEUE}"

if [[ "${CREATE_TEAM}" -eq 1 ]]; then
  TEAM_CREATE_JSON="$(python3 -c 'import json; print(json.dumps({"name": "maintainers", "description": "CODEOWNERS maintainers for zipsr-adamw", "privacy": "closed"}))')"
  TEAM_PATCH_JSON='{"privacy":"closed"}'
  TEAM_PERM_JSON='{"permission":"maintain"}'
  if [[ "${APPLY}" -eq 0 ]]; then
    echo "# [DRY-RUN] Would ensure Visible org team @${ORG}/maintainers with explicit maintain permission:"
    echo "# POST /orgs/${ORG}/teams (or PATCH privacy=closed if already present)"
    echo "${TEAM_CREATE_JSON}"
    echo "# PUT /orgs/${ORG}/teams/maintainers/repos/${ORG}/${REPO_NAME}"
    echo "${TEAM_PERM_JSON}"
  else
    command -v gh >/dev/null 2>&1 || { echo "ERROR: gh CLI required for --apply" >&2; exit 2; }
    if gh api "orgs/${ORG}/teams/maintainers" >/dev/null 2>&1; then
      gh api -X PATCH "orgs/${ORG}/teams/maintainers" --input - <<< "${TEAM_PATCH_JSON}" >/dev/null
    else
      gh api -X POST "orgs/${ORG}/teams" --input - <<< "${TEAM_CREATE_JSON}" >/dev/null
    fi
    gh api -X PUT "orgs/${ORG}/teams/maintainers/repos/${ORG}/${REPO_NAME}" --input - <<< "${TEAM_PERM_JSON}"
  fi
fi

if [[ "${APPLY}" -eq 0 ]]; then
  echo "# [DRY-RUN] Ruleset payloads (POST /repos/${REPO}/rulesets or PUT /repos/${REPO}/rulesets/<id>):"
  cat "${PAYLOAD_FILE}"
  exit 0
fi

command -v gh >/dev/null 2>&1 || { echo "ERROR: gh CLI required for --apply" >&2; exit 2; }

# Preflight: ensure @ORG/maintainers exists and is visible when require_code_owner_review=true.
TEAM_INFO_FILE="$(mktemp)"
trap 'rm -f "${PAYLOAD_FILE}" "${EXISTING_FILE}" "${TEAM_INFO_FILE}"' EXIT
if ! gh api "orgs/${ORG}/teams/maintainers" > "${TEAM_INFO_FILE}" 2>/dev/null; then
  echo "ERROR: org team @${ORG}/maintainers missing or inaccessible while require_code_owner_review=true." >&2
  echo "       Re-run with --create-team or replace @${ORG}/maintainers in CODEOWNERS with your GitHub handle." >&2
  exit 1
fi
TEAM_PRIVACY="$(python3 - "${TEAM_INFO_FILE}" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("privacy", ""))
PY
)"
if [[ "${TEAM_PRIVACY}" == "secret" ]]; then
  echo "ERROR: org team @${ORG}/maintainers has privacy=secret; CODEOWNERS requires Visible (privacy=closed)." >&2
  echo "       Re-run with --create-team to PATCH privacy=closed." >&2
  exit 1
fi

gh api --paginate --slurp "repos/${REPO}/rulesets" > "${EXISTING_FILE}"
for NAME in main-protection release-tags-immutable release-tags-create; do
  ONE_PAYLOAD="$(python3 - "${PAYLOAD_FILE}" "${NAME}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps(data[sys.argv[2]]))
PY
)"
  EXISTING_ID="$(python3 - "${EXISTING_FILE}" "${NAME}" <<'PY'
import json, sys
pages = json.load(open(sys.argv[1], encoding="utf-8"))
items = [item for page in pages for item in (page if isinstance(page, list) else [page])]
target = sys.argv[2]
for item in items:
    if isinstance(item, dict) and item.get("name") == target:
        print(item["id"])
        break
PY
)"
  if [[ -n "${EXISTING_ID}" ]]; then
    echo "# UPDATE ${NAME} (id=${EXISTING_ID})"
    gh api -X PUT "repos/${REPO}/rulesets/${EXISTING_ID}" --input - <<< "${ONE_PAYLOAD}"
  else
    echo "# CREATE ${NAME}"
    gh api -X POST "repos/${REPO}/rulesets" --input - <<< "${ONE_PAYLOAD}"
  fi
done
