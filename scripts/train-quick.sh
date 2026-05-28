#!/usr/bin/env bash
# Smoke-test training run — 50 rounds on a tiny grid, finishes in ~10s on CPU.
# Use to verify train.py end-to-end before committing to a multi-hour batch.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_TAG="${RUN_TAG:-smoke}"
CKPT_DIR="checkpoints/${RUN_TAG}"
METRICS_PATH="logs/training_metrics_${RUN_TAG}.csv"
STEP_LOG_DIR="logs/${RUN_TAG}"

echo ">>> Smoke training run"
echo "    checkpoints -> ${CKPT_DIR}"
echo "    metrics     -> ${METRICS_PATH}"
echo "    step logs   -> ${STEP_LOG_DIR}/"

uv run python train.py \
    --rounds 50 \
    --agents 4 \
    --grid 10 \
    --max-steps 200 \
    --buffer 5000 \
    --min-buffer 200 \
    --batch-size 32 \
    --target-update 50 \
    --epsilon-decay 0.95 \
    --checkpoint-interval 25 \
    --checkpoint-dir "${CKPT_DIR}" \
    --metrics "${METRICS_PATH}" \
    --step-log-dir "${STEP_LOG_DIR}" \
    --seed 42 \
    "$@"
