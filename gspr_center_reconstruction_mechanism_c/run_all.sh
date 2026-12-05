#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$here/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
C_OUT=${C_OUT:-"$HOME/cjm_logs/gspr_center_reconstruction_mechanism_c"}
MODE=${MODE:-all}
RESUME=${RESUME:-0}
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${C_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export C_OUT MODE RESUME PYTHONHASHSEED PYTHONPATH OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
C_OUT=$("$PYTHON" -B -c 'from gspr_center_reconstruction_mechanism_c.common import paths; print(paths()[0])')
export C_OUT
mkdir -p "$C_OUT"
exec >>"$C_OUT/run_all.log" 2>&1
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
trap 'stop 129' HUP
"$PYTHON" -B -u -m gspr_center_reconstruction_mechanism_c.scheduler &
child=$!
wait "$child"
