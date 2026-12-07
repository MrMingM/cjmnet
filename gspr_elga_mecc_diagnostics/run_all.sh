#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
H_OUT=${H_OUT:-"$HOME/cjm_logs/gspr_elga_mecc_diagnostics"}
MODE=${MODE:-all}
RESUME=${RESUME:-0}
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${H_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export H_OUT MODE RESUME PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONPATH
H_OUT=$("$PYTHON" -B -c 'from gspr_elga_mecc_diagnostics.common import paths; print(paths()[0])') || exit "$?"
export H_OUT
mkdir -p "$H_OUT"
exec >>"$H_OUT/run_all.log" 2>&1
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
"$PYTHON" -B -u -m gspr_elga_mecc_diagnostics.scheduler &
child=$!
wait "$child"
