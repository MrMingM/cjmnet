#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$here/.."
PYTHON=${PYTHON:-python}
TASK=${TASK:-preflight}
MODE=${MODE:-pilot}
RESUME=${RESUME:-0}
export TASK MODE RESUME
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
S2_OUT=$("$PYTHON" -B -m gspr_stage2_supervision_validation.runner --output-path)
export PYTHONPATH S2_OUT
mkdir -p "$S2_OUT"
exec >> "$S2_OUT/run_all.log" 2>&1
worker=
finish() {
    code=$?
    if [ "$code" -eq 0 ]; then action=COMPLETE; else action=STOP; fi
    printf '%s %s Stage2 task=%s mode=%s launcher=%s supervisor=%s exit=%s\n' \
        "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$action" "$TASK" "$MODE" "$$" "${worker:-none}" "$code"
}
terminate() {
    printf '%s STOP Stage2 task=%s mode=%s signal=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$TASK" "$MODE" "$1"
    if [ -n "$worker" ]; then
        kill -TERM "$worker" 2>/dev/null || :
        wait "$worker" || :
    fi
    exit "$2"
}
trap finish 0
trap 'terminate TERM 143' TERM
trap 'terminate INT 130' INT
trap 'terminate HUP 129' HUP
case "$MODE" in smoke|pilot) ;; *) echo "Invalid MODE $MODE"; exit 2 ;; esac
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME $RESUME"; exit 2 ;; esac
OMP_NUM_THREADS=${S2_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONHASHSEED=20261016
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONHASHSEED
printf '%s START Stage2 task=%s mode=%s launcher=%s resume=%s cards=%s\n' \
    "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$TASK" "$MODE" "$$" "$RESUME" "${GPU_LIST:-${GPU:-${ROCR_VISIBLE_DEVICES:-CPU}}}"
"$PYTHON" -B -u -m gspr_stage2_supervision_validation.runner &
worker=$!
wait "$worker"
