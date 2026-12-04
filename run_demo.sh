#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [ -n "${PROJECT_PYTHON:-}" ]; then
    demo_python="$PROJECT_PYTHON"
elif [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    demo_python="$PROJECT_DIR/.venv/bin/python"
elif [ -x "$PROJECT_DIR/../projectphase2_riskscore_final/.venv/bin/python" ]; then
    demo_python="$PROJECT_DIR/../projectphase2_riskscore_final/.venv/bin/python"
else
    demo_python="python3"
fi

export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/projectphase-matplotlib"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/projectphase-cache"
export PYTHONDONTWRITEBYTECODE=1

if [ "$#" -eq 0 ]; then
    set -- --demo --organ ALL
fi

echo "Using Python: $demo_python"
exec "$demo_python" "$PROJECT_DIR/pipeline/predict_patient.py" "$@"
