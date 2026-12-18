#!/bin/sh
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261017
python_bin=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}

case "${1:-}" in
    preflight-main|preflight-a1|train-main|train-a1-a|train-a1-b)
        case " $* " in
            *" --dry-run "*) ;;
            *)
                out=$("$python_bin" -B -c 'from v2xr_formal20_evidential_phase2.contract import paths, validate_output; p=paths()[0]; validate_output(p); p.mkdir(parents=True, exist_ok=True); print(p)')
                printf 'Phase 2 log %s\n' "$out/run.log"
                exec "$python_bin" -B -u -m v2xr_formal20_evidential_phase2.launcher "$@" >> "$out/run.log" 2>&1
                ;;
        esac
        ;;
esac
exec "$python_bin" -B -u -m v2xr_formal20_evidential_phase2.launcher "$@"
