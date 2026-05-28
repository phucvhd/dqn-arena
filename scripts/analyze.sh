#!/usr/bin/env bash
# Plot training curves from a metrics CSV.
#
# Usage:
#   ./scripts/analyze.sh                                     # newest CSV in logs/
#   ./scripts/analyze.sh logs/training_metrics_run01.csv     # specific file
#   ./scripts/analyze.sh logs/training_metrics_run01.csv 100 # custom window
#
set -euo pipefail
cd "$(dirname "$0")/.."

METRICS="${1:-}"
WINDOW="${2:-50}"

if [ -z "${METRICS}" ]; then
    METRICS=$(ls -1t logs/training_metrics_*.csv 2>/dev/null | head -1 || true)
    if [ -z "${METRICS}" ]; then
        echo "no metrics CSV found in logs/, pass one as the first argument" >&2
        exit 1
    fi
fi

NAME=$(basename "${METRICS}" .csv)
OUT="figs/${NAME}.png"

echo ">>> Plotting ${METRICS} -> ${OUT} (window=${WINDOW})"
uv run python -m analysis.training_curves "${METRICS}" \
    --window "${WINDOW}" \
    --out "${OUT}" \
    --no-show
