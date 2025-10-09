#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXAMPLES_DIR="${ROOT_DIR}/examples"
PORT="${JUPYTER_PORT:-8888}"
IP="${JUPYTER_IP:-0.0.0.0}"

if ! command -v jupyter >/dev/null 2>&1; then
    echo "Error: jupyter command not found. Install via 'pip install .[jupyter]'." >&2
    exit 1
fi

echo "Starting Jupyter Lab at ${EXAMPLES_DIR} (port ${PORT})"
jupyter lab \
    --notebook-dir="${EXAMPLES_DIR}" \
    --ip="${IP}" \
    --port="${PORT}" \
    --no-browser
