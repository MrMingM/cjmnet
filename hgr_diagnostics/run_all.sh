#!/bin/sh
set -eu

if [ -z "${HGR_RUN:-}" ]; then
    printf '%s\n' 'Set HGR_RUN to a dedicated absolute output directory.' >&2
    exit 2
fi
case "$HGR_RUN" in
    /*) ;;
    *) printf '%s\n' 'HGR_RUN must be absolute.' >&2; exit 2 ;;
esac

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here/.."
python=${HGR_PYTHON:-/home/cjm/miniconda3/envs/opencood/bin/python}
if [ ! -x "$python" ]; then
    printf 'Python interpreter missing or not executable: %s\n' "$python" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
mode=${1:-all}
if [ "$mode" = all ] || [ "$mode" = cache ] || [ "$mode" = smoke ]; then
    "$python" -B -m unittest discover -s hgr_diagnostics/tests
fi
exec "$python" -B -u -m hgr_diagnostics.orchestrate "$HGR_RUN" "$mode"
