#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$here/.."
PYTHON=${PYTHON:-python}
MODE=${MODE:-all}
RESUME=${RESUME:-0}
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODE RESUME PYTHONPATH
GEC_OUT=$("$PYTHON" -B -m gspr_evidential_geometry_cooperation.scheduler --output-path)
export GEC_OUT
mkdir -p "$GEC_OUT"
exec >> "$GEC_OUT/run_all.log" 2>&1
child=
finish() {
    status=$?
    if [ "$status" -eq 0 ]; then event=COMPLETE; else event=STOP; fi
    printf '%s %s mode=%s task=%s launcher=%s supervisor=%s exit=%s\n' \
        "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$event" "$MODE" "${TASK:-all}" "$$" "${child:-none}" "$status"
}
stop() {
    if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit "$1"
}
trap finish 0
trap 'stop 143' TERM
trap 'stop 130' INT
trap 'stop 129' HUP
case "$MODE" in preflight|smoke|diagnostics|train|report|all) ;; *) echo "Invalid MODE=$MODE"; exit 2;; esac
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME=$RESUME"; exit 2;; esac
OMP_NUM_THREADS=${GEC_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONHASHSEED=20261016
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONHASHSEED
printf '%s START mode=%s task=%s cards=%s resume=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$MODE" "${TASK:-all}" "${GPU_LIST:-${GPU:-CPU}}" "$RESUME"
"$PYTHON" -B -u -m gspr_evidential_geometry_cooperation.scheduler &
child=$!
wait "$child"
