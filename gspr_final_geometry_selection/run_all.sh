#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
J_OUT=${J_OUT:-"$HOME/cjm_logs/gspr_final_geometry_selection"}
MODE=${MODE:-all}
TASK=${TASK:-all}
RESUME=${RESUME:-0}
GPU_LIST=${GPU_LIST:-4,5,6,7}
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${J_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export J_OUT MODE TASK RESUME GPU_LIST PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONPATH
J_OUT=$("$PYTHON" -B -c 'from gspr_final_geometry_selection.common import locations; print(locations()[0])')
export J_OUT
mkdir -p "$J_OUT"
exec >>"$J_OUT/run_all.log" 2>&1
child=
finish() {
    result=$?
    if [ "$result" -eq 0 ]; then event=COMPLETE; else event=STOP; fi
    printf '%s %s mode=%s task=%s launcher=%s supervisor=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$event" "$MODE" "$TASK" "$$" "${child:-none}" "$result"
}
stop() {
    if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit "$1"
}
trap finish 0
trap 'stop 143' TERM
trap 'stop 130' INT
"$PYTHON" -B -u -m gspr_final_geometry_selection.scheduler &
child=$!
wait "$child"
