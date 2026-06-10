#!/usr/bin/env bash
# Smoke-test training run — 50 rounds on a tiny grid, finishes in ~10s on CPU.
# Use to verify train.py end-to-end before committing to a multi-hour batch.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_TAG="${RUN_TAG:-smoke}"
CKPT_DIR="checkpoints/${RUN_TAG}"
METRICS_PATH="logs/training_metrics_${RUN_TAG}.csv"
STEP_LOG_DIR="logs/${RUN_TAG}"
TMP_CFG="$(mktemp /tmp/dqn_arena_smoke_XXXXXX.yaml)"
trap 'rm -f "${TMP_CFG}"' EXIT

cat > "${TMP_CFG}" <<YAML
game:
  grid_height: 10
  grid_width: 10
  n_agents: 4
  max_steps: 200
  seed: 42

training:
  batch_size: 32
  buffer_capacity: 5000
  min_buffer: 200
  target_update_interval: 50
  epsilon_decay: 0.95
  checkpoint_interval: 25
  checkpoint_dir: ${CKPT_DIR}
  metrics_path: ${METRICS_PATH}
  step_log_dir: ${STEP_LOG_DIR}
  step_log_mode: full
  seed: 42

run:
  rounds: 50
YAML

echo ">>> Smoke training run"
echo "    checkpoints -> ${CKPT_DIR}"
echo "    metrics     -> ${METRICS_PATH}"
echo "    step logs   -> ${STEP_LOG_DIR}/"

uv run python train.py --config "${TMP_CFG}" "$@"
