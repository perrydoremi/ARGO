#!/usr/bin/env bash
# Launch the headless Isaac Sim scene service that the renders and the physics check talk to over TCP.
# scripts/run_isaac.sh chooses Isaac's python.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# the port is SCENESIM_ISAAC_PORT when set (the pipeline picks a free one per run), else the one in scenesim/config.json
PORT="${SCENESIM_ISAAC_PORT:-$(python3 -c "import json;print(json.load(open('$PROJECT_ROOT/scenesim/config.json'))['isaac']['port'])")}"
export SCENESIM_ISAAC_PORT="$PORT"
echo "[run_isaac_service] starting Isaac Sim scene service on port $PORT ..."
exec "$PROJECT_ROOT/scripts/run_isaac.sh" "$PROJECT_ROOT/scenesim/isaac_service/isaac_scene_service.py"
