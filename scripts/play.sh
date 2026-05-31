#!/usr/bin/env bash
# Launch the pygame Gu-Arena window with RandomAgents.
# R or NEW ROUND button: restart, ESC / X: quit.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python main.py "$@"
