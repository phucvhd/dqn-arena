#!/usr/bin/env bash
# Train DQN agents in the Equal Start scenario.
#
# Usage:
#   ./scripts/train_equal_start.sh                                # 5000 rounds
#   ROUNDS=500  ./scripts/train_equal_start.sh                   # quick trial
#   RESUME=checkpoints/equal_start/round_002000 \
#     ./scripts/train_equal_start.sh                             # continue run
#   CKPT_INTERVAL=250 ./scripts/train_equal_start.sh             # denser saves
#
set -euo pipefail
cd "$(dirname "$0")/.."

SCENARIO="equal_start"
ROUNDS="${ROUNDS:-5000}"
RESUME="${RESUME:-}"
CKPT_INTERVAL="${CKPT_INTERVAL:-500}"

YAML="application.${SCENARIO}.yaml"
[ -f "${YAML}" ] || { echo "ERROR: ${YAML} not found" >&2; exit 1; }

# Merge scenario YAML + CLI overrides into a temp config.
# macOS mktemp requires X's at the END — no suffix extension.
TMP="$(mktemp /tmp/dqn_arena_XXXXXX)"
trap 'rm -f "${TMP}"' EXIT

uv run python - "${YAML}" "${TMP}" "${ROUNDS}" "${CKPT_INTERVAL}" "${RESUME}" <<'PY'
import sys, yaml, pathlib

def deep_merge(base, over):
    result = dict(base)
    for k, v in over.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

base          = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text()) or {}
rounds        = int(sys.argv[3])
ckpt_interval = int(sys.argv[4])
resume        = sys.argv[5] if sys.argv[5] else None
override = {
    "training": {"checkpoint_interval": ckpt_interval},
    "run":      {"rounds": rounds, "resume": resume},
}
pathlib.Path(sys.argv[2]).write_text(yaml.dump(deep_merge(base, override)))
PY

echo ">>> Training: ${SCENARIO}"
echo "    rounds=${ROUNDS}  ckpt_interval=${CKPT_INTERVAL}  resume=${RESUME:-none}"
echo "    checkpoints -> checkpoints/${SCENARIO}/"
echo "    metrics     -> logs/metrics_${SCENARIO}.csv"
echo "    step logs   -> logs/${SCENARIO}/"

uv run python train.py --config "${TMP}" "$@"
