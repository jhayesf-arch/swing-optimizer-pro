#!/bin/bash
# Starts the Swing Optimizer server at http://localhost:8000.
#
# The 3-D bone view needs the opensim package, which only installs on
# Python 3.11-3.13. So this prefers a Python that already has opensim:
#   1. $SWING_PYTHON, if you set it to a python executable
#   2. a conda env named "swing" (or $SWING_CONDA_ENV)
#   3. the local backend/venv (created on first run). Without opensim the
#      report still works, and the 3-D view falls back to the stick figure.
cd "$(dirname "$0")/backend" || exit 1

ENV_NAME="${SWING_CONDA_ENV:-swing}"
has_opensim() { "$1" -c "import opensim" >/dev/null 2>&1; }

PY=""
if [ -n "$SWING_PYTHON" ] && [ -x "$SWING_PYTHON" ]; then
    PY="$SWING_PYTHON"
else
    # Look for the conda env under the usual install locations.
    CONDA_ROOTS=()
    [ -n "$CONDA_EXE" ] && CONDA_ROOTS+=("$(dirname "$(dirname "$CONDA_EXE")")")
    CONDA_ROOTS+=("$HOME/miniforge3" "$HOME/mambaforge" "$HOME/miniconda3" "$HOME/anaconda3")
    for root in "${CONDA_ROOTS[@]}"; do
        cand="$root/envs/$ENV_NAME/bin/python"
        if [ -x "$cand" ] && has_opensim "$cand"; then PY="$cand"; break; fi
    done
fi

if [ -n "$PY" ]; then
    echo "Using $PY (OpenSim bone view enabled)"
else
    if [ ! -d "venv" ]; then
        echo "Creating virtual environment..."
        # opensim has wheels for 3.11-3.13 only; pick one of those if installed.
        BASE=python3
        for v in 3.13 3.12 3.11; do
            if command -v "python$v" >/dev/null 2>&1; then BASE="python$v"; break; fi
        done
        "$BASE" -m venv venv || exit 1
        venv/bin/pip install -r requirements.txt || exit 1
    fi
    PY="venv/bin/python"
    if has_opensim "$PY"; then
        echo "Using backend/venv (OpenSim bone view enabled)"
    else
        echo "Using backend/venv. OpenSim isn't installed, so the 3-D view shows the stick figure."
        echo "For the bone view: conda create -n swing python=3.13, then pip install -r backend/requirements.txt in it."
    fi
fi

# The coach: start a local Ollama for it if one is installed but not running.
# (Skipped when COACH_PROVIDER points somewhere else.)
if [ -z "$COACH_PROVIDER" ] || [ "$COACH_PROVIDER" = "auto" ] || [ "$COACH_PROVIDER" = "ollama" ]; then
    OLLAMA_BIN="$(command -v ollama || true)"
    [ -z "$OLLAMA_BIN" ] && [ -x "$HOME/.local/ollama/bin/ollama" ] && OLLAMA_BIN="$HOME/.local/ollama/bin/ollama"
    if [ -n "$OLLAMA_BIN" ] && ! curl -s -m 1 http://localhost:11434/api/version >/dev/null 2>&1; then
        echo "Starting Ollama for the coach (log: backend/tmp/ollama.log)..."
        mkdir -p tmp
        nohup "$OLLAMA_BIN" serve > tmp/ollama.log 2>&1 &
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            curl -s -m 1 http://localhost:11434/api/version >/dev/null 2>&1 && break
            sleep 0.5
        done
    fi
fi

echo "=================================================="
echo "    SWING OPTIMIZER PRO SERVER STARTING...        "
echo "    Access the dashboard at: http://localhost:8000"
echo "=================================================="

exec "$PY" -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
