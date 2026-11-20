#!/usr/bin/env bash
# Start the review API (port 8765) and the Angular dev server (http://127.0.0.1:4200) for frontend/.
# ComfyUI must be running at COMFYUI_URL to regenerate textures; listing and comparing work without it.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

"${PYTHON:-python3}" -u scripts/review_server.py --api-url "${COMFYUI_URL:-http://127.0.0.1:8189}" "$@" &
api_pid=$!
trap 'kill "$api_pid" 2>/dev/null || true' EXIT

cd frontend
npm start -- --host 127.0.0.1
