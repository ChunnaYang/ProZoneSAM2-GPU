#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${1:-${ROOT_DIR}/.gpu-server.env}"
HOST="${GPU_SERVER_HOST:-0.0.0.0}"
PORT="${GPU_SERVER_PORT:-8000}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$ROOT_DIR"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing GPU env file: $ENV_FILE" >&2
  echo "Create it from gpu_server.env.example and set GPU_INFERENCE_API_KEY." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

"$PYTHON_BIN" scripts/download_models.py
exec "$PYTHON_BIN" -m uvicorn gpu_server.app:app --host "$HOST" --port "$PORT"
