#!/bin/sh
set -eu
mode=${1:-}
case "$mode" in
  smoke|full) shift ;;
  *) echo 'Usage: sh run_all.sh smoke|full [--background]' >&2; exit 2 ;;
esac
case "$#:${1:-}" in
  0:) background=0 ;;
  1:--background) background=1 ;;
  *) echo 'Usage: sh run_all.sh smoke|full [--background]' >&2; exit 2 ;;
esac
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cd "$here/.."

prepare_output() {
  candidate=$1
  case "$candidate" in /*) ;; *) return 1 ;; esac
  resolved=$(realpath -m "$candidate") || return 1
  case "$resolved" in
    /data/new_disk/cjm_logs/v2xr-radar-geometric-complement-*|/data/cjm/datasets/logs/v2xr-radar-geometric-complement-*) ;;
    *) return 1 ;;
  esac
  mkdir -p "$resolved/logs" "$resolved/tmp" || return 1
  probe=$(mktemp "$resolved/.writable.XXXXXX") || return 1
  rm -f "$probe" || return 1
  out=$resolved
}
if [ -n "${D4G_OUT:-}" ]; then
  prepare_output "$D4G_OUT" || { echo "Cannot use requested output: $D4G_OUT" >&2; exit 1; }
else
  prepare_output /data/new_disk/cjm_logs/v2xr-radar-geometric-complement-v1 2>/dev/null ||
    prepare_output /data/cjm/datasets/logs/v2xr-radar-geometric-complement-v1 2>/dev/null ||
    { echo 'Neither experiment directory is writable. Set D4G_OUT to an independent writable experiment directory on one of the two data disks.' >&2; exit 1; }
fi
export D4G_OUT=$out
if [ "$background" -eq 1 ]; then
  log=$out/$mode.log
  : >>"$log"
  nohup sh "$here/run_all.sh" "$mode" >>"$log" 2>&1 </dev/null &
  echo "Started $mode PID $! LOG $log"
  exit 0
fi

# DTK's vendor environment is evaluated by its supported Bash shell.
dtk=${D4G_DTK_ENV:-/opt/dtk-25.04.2/env.sh}
if [ -z "${D4G_DTK_READY:-}" ] && [ -r "$dtk" ]; then
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-} LIBRARY_PATH=${LIBRARY_PATH:-}
  export C_INCLUDE_PATH=${C_INCLUDE_PATH:-} CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH:-}
  export D4G_DTK_ENV=$dtk
  exec /bin/bash -c 'set -e; . "$1"; export D4G_DTK_READY=1; exec sh "$2" "$3"' d4g "$dtk" "$here/run_all.sh" "$mode"
fi
exec 9>"$out/.lock"
flock -n 9 || { echo 'This output is already running' >&2; exit 1; }
export TMPDIR=$out/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENCV_OPENCL_RUNTIME=disabled
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
py=${D4G_PYTHON:-}
if [ -z "$py" ]; then
  for candidate in /home/cjm/miniconda3/envs/opencood/bin/python "$(command -v python 2>/dev/null || :)"; do
    if [ -x "$candidate" ] && "$candidate" -B -c 'import sys,torch; assert sys.version_info >= (3,10) and torch.version.hip' >/dev/null 2>&1; then
      py=$candidate
      break
    fi
  done
fi
[ -n "$py" ] && [ -x "$py" ] || { echo 'Set D4G_PYTHON to the restored HIP environment; no packages were installed' >&2; exit 1; }
export ROCR_VISIBLE_DEVICES=3
sh -n "$here/run_all.sh"
"$py" -B "$here/check_static.py" --package "$here"
"$py" -uB -m unittest -v v2xr_radar_geometric_complement.test_geometry >>"$out/logs/unit_tests.log" 2>&1
run() { "$py" -uB -m v2xr_radar_geometric_complement.cli "$@" --out "$out"; }
run init
pids=
cleanup() {
  for pid in $pids; do /bin/kill -TERM -- "-$pid" 2>/dev/null || :; done
  for pid in $pids; do wait "$pid" 2>/dev/null || :; done
}
trap cleanup 0
trap 'exit 130' INT
trap 'exit 143' TERM

stage() {
  phase=$1
  for role in shared local0 local1; do
    case "$role" in shared) card=3 ;; local0) card=0 ;; local1) card=4 ;; esac
    log=$out/logs/$phase-$role.log
    rm -f "$out/logs/$phase-$role.status"
    setsid sh -c '
      role=$1; card=$2; phase=$3; out=$4; py=$5
      export ROCR_VISIBLE_DEVICES=$card
      "$py" -uB -m v2xr_radar_geometric_complement.cli collect --role "$role" --stage "$phase" --out "$out"
      result=$?
      printf "%s\n" "$result" > "$out/logs/$phase-$role.status"
      exit "$result"
    ' gc "$role" "$card" "$phase" "$out" "$py" >>"$log" 2>&1 </dev/null &
    pids="$pids $!"
    echo "START $phase $role physical GPU $card PID $! LOG $log"
  done
  while :; do
    done_count=0
    for role in shared local0 local1; do
      status=$out/logs/$phase-$role.status
      if [ -s "$status" ]; then
        [ "$(cat "$status")" = 0 ] || { echo "FAILED $phase $role, see $out/logs/$phase-$role.log" >&2; exit 1; }
        done_count=$((done_count+1))
      fi
    done
    [ "$done_count" -ne 3 ] || break
    active=0
    for pid in $pids; do if kill -0 "$pid" 2>/dev/null; then active=1; fi; done
    [ "$active" -ne 0 ] || { echo 'A lane exited without committing its status' >&2; exit 1; }
    sleep 2
  done
  for pid in $pids; do wait "$pid"; done
  pids=
  export ROCR_VISIBLE_DEVICES=3
  run report --stage "$phase"
}
stage smoke
if [ "$mode" = full ]; then
  "$py" -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="passed"' "$out/PREFLIGHT.json"
  stage full
fi
echo "FINISHED $mode $out"
