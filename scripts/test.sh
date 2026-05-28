#!/usr/bin/env bash
# Run the pytest suite. All arguments are forwarded to pytest.
#
# Usage:
#   ./scripts/test.sh                          # full suite
#   ./scripts/test.sh tests/test_phase3_*.py   # Phase 3 only
#   ./scripts/test.sh -k dqn -vv               # filter by name, verbose
#
set -euo pipefail
cd "$(dirname "$0")/.."

uv run pytest "$@"
