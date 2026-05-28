#!/usr/bin/env bash
# Full DQN training run with Phase 3 spec defaults.
#
# Defaults: 5000 rounds, 4 agents on a 20x20 grid, 1000 steps/round, all
# hyperparameters from GU_ARENA_MASTER_PROMPT.md.
#
# Override any flag by passing it through — argparse takes the last
# occurrence, so trailing args win:
#
#   ./scripts/train.sh                            # default 5000-round run
#   ./scripts/train.sh --rounds 1000              # shorter trial
#   ./scripts/train.sh --agents 6 --grid 25       # bigger arena
#
# Or override via env vars (cleaner when scripting multiple runs):
#
#   ROUNDS=2000 RUN_TAG=expA ./scripts/train.sh
#
# Resume from a previous run's checkpoint (point --checkpoint-dir somewhere
# new so you don't overwrite the source):
#
#   RUN_TAG=run01_cont ./scripts/train.sh \
#       --resume checkpoints/run01/round_005000 --rounds 5000
#
set -euo pipefail
cd "$(dirname "$0")/.."

ROUNDS="${ROUNDS:-5000}"
AGENTS="${AGENTS:-4}"
GRID="${GRID:-20}"
MAX_STEPS="${MAX_STEPS:-1000}"
SEED="${SEED:-42}"
RUN_TAG="${RUN_TAG:-run01}"
CKPT_INTERVAL="${CKPT_INTERVAL:-500}"

CKPT_DIR="checkpoints/${RUN_TAG}"
METRICS_PATH="logs/training_metrics_${RUN_TAG}.csv"

echo ">>> Training Gu-Arena DQN"
echo "    rounds=${ROUNDS} agents=${AGENTS} grid=${GRID}x${GRID} seed=${SEED}"
echo "    checkpoints -> ${CKPT_DIR}"
echo "    metrics     -> ${METRICS_PATH}"

uv run python train.py \
    --rounds "${ROUNDS}" \
    --agents "${AGENTS}" \
    --grid "${GRID}" \
    --max-steps "${MAX_STEPS}" \
    --buffer 50000 \
    --min-buffer 1000 \
    --batch-size 64 \
    --target-update 500 \
    --epsilon-decay 0.995 \
    --checkpoint-interval "${CKPT_INTERVAL}" \
    --checkpoint-dir "${CKPT_DIR}" \
    --metrics "${METRICS_PATH}" \
    --seed "${SEED}" \
    "$@"
