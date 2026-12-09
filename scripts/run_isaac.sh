#!/usr/bin/env bash
# Run one of the project's Isaac Sim scripts under Isaac's python:
#   scripts/run_isaac.sh scripts/isaac_render.py --scene outputs/o-sunny_row1/scenes/t0_default/scene.usd ...
#   scripts/run_isaac.sh ltreesim/tools/simulate_wind.py --scene scene.usd --wind-speed 12 --headless --record out
# Isaac is the pip install in .envs/isaac (ARGO_ISAAC_PYTHON names another interpreter) or, with ISAAC_SIM_PATH set, a
# standalone Isaac Sim's python.sh. Relative paths are resolved against the project root.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
absolute() { case "$1" in /*) echo "$1" ;; *) echo "$PROJECT_ROOT/$1" ;; esac; }
SCRIPT="$(absolute "$1")"; shift
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --scene|--cameras|--out|--record|--metrics-json|--still)
            ARGS+=("$1" "$(absolute "$2")"); shift 2 ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
pinned() { case "$1" in 6.0.1|6.0.1[.+-]*) ;; *) echo "Isaac Sim $1 here, but the pipeline is pinned to 6.0.1 (ISAACSIM_PIN in scenesim/isaac_service/render_cameras.py)" >&2; exit 1 ;; esac; }
ISAAC_PYTHON="${ARGO_ISAAC_PYTHON:-$PROJECT_ROOT/.envs/isaac/bin/python}"
if [ -z "${ISAAC_SIM_PATH:-}" ] && [ -x "$ISAAC_PYTHON" ]; then
    # system libraries Isaac needs for the MDL materials that the machine may lack (libGLU, libOpenGL). install.sh fetches them without root
    SYSLIB="$(dirname "$(dirname "$ISAAC_PYTHON")")/syslib"
    [ -d "$SYSLIB" ] && export LD_LIBRARY_PATH="$SYSLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    cd "$PROJECT_ROOT"
    v="$("$ISAAC_PYTHON" -c "import importlib.metadata as m; print(m.version('isaacsim'))")"
    pinned "$v"
    exec "$ISAAC_PYTHON" "$SCRIPT" "${ARGS[@]}"
fi
ISAAC_SIM_PATH="${ISAAC_SIM_PATH:-}"
[ -x "$ISAAC_SIM_PATH/python.sh" ] || { echo "no Isaac Sim: scripts/install.sh --only isaac, or ISAAC_SIM_PATH to a standalone install" >&2; exit 1; }
pinned "$(cat "$ISAAC_SIM_PATH/VERSION" 2>/dev/null || echo unknown)"
cd "$ISAAC_SIM_PATH"
exec ./python.sh "$SCRIPT" "${ARGS[@]}"
