#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
E_ORIGINAL_SOURCE=${E_ORIGINAL_SOURCE:-"$HOME/v2xr_ctu_failure_diagnostics_src"}
E_OUT=${E_OUT:-"$HOME/cjm_logs/v2xr_ctu_failure_diagnostics"}
PYTHONHASHSEED=20261017
export E_ORIGINAL_SOURCE E_OUT PYTHONHASHSEED
test -d "$E_OUT/.supervisor"
test -f "$E_ORIGINAL_SOURCE/v2xr_ctu_failure_diagnostics/SOURCE_SHA256.json"
exec "$PYTHON" -B -u "$here/recover.py" >> "$E_OUT/run_all.log" 2>&1
