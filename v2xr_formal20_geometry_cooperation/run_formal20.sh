#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
export PYTHONPATH="$root"
export PYTHONHASHSEED=20261017
export PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
export GPU_LIST=${GPU_LIST:-4,5,6,7}
export MODE=${MODE:-preflight}
export BATCH=${BATCH:-1}
export RESUME=${RESUME:-0}

if [[ $MODE == status ]]; then
    exec "$PYTHON" -B -u -m v2xr_formal20_geometry_cooperation.launcher
fi
log=$("$PYTHON" -B -c 'from v2xr_formal20_geometry_cooperation.contract import root_path; p=root_path(); p.mkdir(parents=True, exist_ok=True); print(p/"run_formal20.log")')
printf 'Formal20 log %s\n' "$log"
exec "$PYTHON" -B -u -m v2xr_formal20_geometry_cooperation.launcher >> "$log" 2>&1
