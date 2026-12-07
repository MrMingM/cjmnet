#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
ATTR_OUT=${ATTR_OUT:-"$HOME/cjm_logs/gspr_center_reconstruction_attribution"}
MODE=${MODE:-all}
RESUME=${RESUME:-0}
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${ATTR_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export ATTR_OUT MODE RESUME PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONPATH
ATTR_OUT=$("$PYTHON" -B -c 'from gspr_center_reconstruction_attribution.common import paths; print(paths()[0])') || exit "$?"
export ATTR_OUT
mkdir -p "$ATTR_OUT"
exec >>"$ATTR_OUT/run_all.log" 2>&1
child=
finish() {
    result=$?
    if [ "$result" -eq 0 ]; then event=COMPLETE; else event=STOP; fi
    printf '%s %s mode=%s launcher=%s supervisor=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$event" "$MODE" "$$" "${child:-none}" "$result"
}
stop() {
    if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit "$1"
}
trap finish 0
trap 'stop 143' TERM
trap 'stop 130' INT
"$PYTHON" -B -u -m gspr_center_reconstruction_attribution.scheduler &
child=$!
wait "$child"
