#!/usr/bin/env bash
# Phase 5 — run all four scenario training runs sequentially.
#
# Each scenario YAML (application.<name>.yaml) is deep-merged on top of
# application.yaml so only overridden fields need to appear in the
# scenario file.  Checkpoints and logs land in the directories configured
# inside each scenario YAML.
#
# Usage:
#   ./scripts/batch_run.sh               # full run (rounds per YAML)
#   ROUNDS=50 ./scripts/batch_run.sh     # override rounds (quick trial)
#
set -euo pipefail
cd "$(dirname "$0")/.."

SCENARIOS=(equal_start resource_war dictator hunger)
ROUNDS="${ROUNDS:-5000}"   # optional env-var override; empty = use YAML value

FAILED=()

for SCENARIO in "${SCENARIOS[@]}"; do
    YAML="application.${SCENARIO}.yaml"
    if [ ! -f "${YAML}" ]; then
        echo "SKIP: ${YAML} not found" >&2
        continue
    fi

    echo ""
    echo "=================================================="
    echo ">>> Scenario: ${SCENARIO}"
    echo "=================================================="

    if [ -n "${ROUNDS}" ]; then
        # macOS mktemp requires X's at the END of the template; a .yaml suffix
        # after XXXXXX is treated literally and causes "File exists" on the
        # second iteration.  Use no extension — train.py reads YAML by content.
        MERGED="$(mktemp /tmp/dqn_arena_merged_XXXXXX)"
        trap 'rm -f "${MERGED}"' EXIT
        uv run python - "${YAML}" "${ROUNDS}" "${MERGED}" <<'PY'
import sys, yaml, pathlib

def deep_merge(base, over):
    result = dict(base)
    for k, v in over.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

base = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text()) or {}
override = {"run": {"rounds": int(sys.argv[2])}}
pathlib.Path(sys.argv[3]).write_text(yaml.dump(deep_merge(base, override)))
PY
        uv run python train.py --config "${MERGED}" || FAILED+=("${SCENARIO}")
    else
        uv run python train.py --config "${YAML}" || FAILED+=("${SCENARIO}")
    fi
done

echo ""
if [ ${#FAILED[@]} -eq 0 ]; then
    echo ">>> All ${#SCENARIOS[@]} scenarios completed successfully."
else
    echo ">>> ${#FAILED[@]} scenario(s) FAILED: ${FAILED[*]}" >&2
    exit 1
fi
