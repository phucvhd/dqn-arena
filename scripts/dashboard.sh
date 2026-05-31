#!/usr/bin/env bash
# Start the Vite + React log-viewer dashboard at http://127.0.0.1:5173.
# Installs npm dependencies on first run.
set -euo pipefail
cd "$(dirname "$0")/../dashboard"

if [ ! -d "node_modules" ]; then
    echo ">>> Installing dashboard dependencies (first run)..."
    npm install
fi

npm run dev "$@"
