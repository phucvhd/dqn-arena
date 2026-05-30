#!/usr/bin/env bash
# Full DQN training run with Phase 3 spec defaults.
#
# All parameters controlled via env vars (clean for scripting multiple runs):
#
#   ./scripts/train.sh                            # default 5000-round run
#   ROUNDS=1000 ./scripts/train.sh                # shorter trial
#   AGENTS=6 GRID=25 RUN_TAG=expA ./scripts/train.sh
#
# Pass --config <file> to bypass env vars entirely and use your own YAML:
#
#   ./scripts/train.sh --config my_run.yaml
#
# Resume from a previous checkpoint:
#
#   RUN_TAG=run01_cont RESUME=checkpoints/run01/round_005000 ./scripts/train.sh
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
RESUME="${RESUME:-}"

CKPT_DIR="checkpoints/${RUN_TAG}"
METRICS_PATH="logs/training_metrics_${RUN_TAG}.csv"
STEP_LOG_DIR="logs/${RUN_TAG}"

TMP_CFG="$(mktemp /tmp/gu_arena_train_XXXXXX.yaml)"
trap 'rm -f "${TMP_CFG}"' EXIT

cat > "${TMP_CFG}" <<YAML
game:
  grid_height: ${GRID}
  grid_width: ${GRID}
  n_agents: ${AGENTS}
  max_steps: ${MAX_STEPS}
  seed: ${SEED}

training:
  batch_size: 64
  buffer_capacity: 50000
  min_buffer: 1000
  target_update_interval: 500
  epsilon_decay: 0.995
  checkpoint_interval: ${CKPT_INTERVAL}
  checkpoint_dir: ${CKPT_DIR}
  metrics_path: ${METRICS_PATH}
  step_log_dir: ${STEP_LOG_DIR}
  step_log_mode: quick
  seed: ${SEED}

run:
  rounds: ${ROUNDS}
$([ -n "${RESUME}" ] && echo "  resume: ${RESUME}" || echo "  resume: null")
YAML

echo ">>> Training Gu-Arena DQN"
echo "    rounds=${ROUNDS} agents=${AGENTS} grid=${GRID}x${GRID} seed=${SEED}"
echo "    checkpoints -> ${CKPT_DIR}"
echo "    metrics     -> ${METRICS_PATH}"
echo "    step logs   -> ${STEP_LOG_DIR}/"

uv run python train.py --config "${TMP_CFG}" "$@"
