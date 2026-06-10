#!/usr/bin/env bash
# Phase 6 — generate analysis report for one training scenario.
#
# Reads logs/metrics_<scenario>.csv (per-round) and logs/<scenario>/
# (per-step CSVs) then writes a PNG figure + markdown findings to figs/.
#
# Usage:
#   ./scripts/report.sh hunger                 # report for the hunger scenario
#   ./scripts/report.sh equal_start 100        # custom smoothing window (unused
#                                              # by report.py but kept for parity
#                                              # with analyze.sh conventions)
#   ./scripts/report.sh resource_war --no-show # headless (CI-friendly)
#
set -euo pipefail
cd "$(dirname "$0")/.."

SCENARIO="${1:-}"
if [ -z "${SCENARIO}" ]; then
    echo "Usage: ./scripts/report.sh <scenario> [extra args for analysis.report]" >&2
    echo "  Available scenarios: equal_start  resource_war  dictator  hunger" >&2
    exit 1
fi
shift  # remaining args forwarded to analysis.report

METRICS="logs/metrics_${SCENARIO}.csv"
STEPS_DIR="logs/${SCENARIO}"
OUT_PNG="figs/${SCENARIO}_report.png"
OUT_MD="figs/${SCENARIO}_findings.md"

# Build the argument list — omit source flags if the path does not exist so
# the script degrades gracefully when only one data source is present.
ARGS=()
[ -f "${METRICS}" ]    && ARGS+=(--metrics "${METRICS}")
[ -d "${STEPS_DIR}" ]  && ARGS+=(--steps   "${STEPS_DIR}")

if [ ${#ARGS[@]} -eq 0 ]; then
    echo "No data found for scenario '${SCENARIO}'." >&2
    echo "  Expected: ${METRICS} or ${STEPS_DIR}/" >&2
    exit 1
fi

echo ">>> Generating Phase 6 report: ${SCENARIO}"
[ -f "${METRICS}" ]   && echo "    metrics  -> ${METRICS}"
[ -d "${STEPS_DIR}" ] && echo "    steps    -> ${STEPS_DIR}/"
echo "    figure   -> ${OUT_PNG}"
echo "    findings -> ${OUT_MD}"

uv run python -m analysis.report \
    "${ARGS[@]}" \
    --out      "${OUT_PNG}" \
    --markdown "${OUT_MD}" \
    --scenario "${SCENARIO}" \
    --no-show \
    "$@"
