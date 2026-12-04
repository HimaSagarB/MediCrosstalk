#!/bin/bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/projectphase-matplotlib"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/projectphase-cache"
export PYTHONDONTWRITEBYTECODE=1
exec "${PROJECT_PYTHON:-$PROJECT_DIR/.venv/bin/python}" -u "$PROJECT_DIR/app.py" "$@"
