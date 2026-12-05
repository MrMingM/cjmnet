#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$here/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
M03_OUT=${M03_OUT:-"$HOME/cjm_logs/gspr_observation_guided_center_reconstruction"}
MODE=${MODE:-all}
RESUME=${RESUME:-0}
OMP_NUM_THREADS=${M03_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONHASHSEED=20261016
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export M03_OUT MODE RESUME PYTHONHASHSEED PYTHONPATH OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
# Validate output isolation before writing the first log.
M03_OUT=$("$PYTHON" -B -c 'from gspr_observation_guided_center_reconstruction.common import paths; print(paths()[0])')
export M03_OUT
mkdir -p "$M03_OUT"
exec >>"$M03_OUT/run_all.log" 2>&1
child=
finish() {
    status=$?
    if [ "$status" -eq 0 ]; then event=COMPLETE; else event=STOP; fi
    printf '%s %s mode=%s launcher=%s supervisor=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$event" "$MODE" "$$" "${child:-none}" "$status"
}
stop() {
    if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit "$1"
}
trap finish 0
trap 'stop 143' TERM
trap 'stop 130' INT
trap 'stop 129' HUP
case "$MODE" in preflight|smoke|train|eval|report|all) ;; *) echo "Invalid MODE=$MODE"; exit 2;; esac
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME=$RESUME"; exit 2;; esac
"$PYTHON" -B -u -m gspr_observation_guided_center_reconstruction.scheduler &
child=$!
wait "$child"
