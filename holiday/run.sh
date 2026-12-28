#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
repo="$(cd -- "$(dirname -- "$0")"/.. && pwd -P)"
cd "$repo"
export G02_REPO="$repo"
export PYTHONPATH="$repo/holiday:$repo/night:$repo/g05:$repo/wave:$repo/chain:$repo/audit042:$repo/series:$repo/g04:$repo/g02:$repo/g03${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset WAVE_OUT WAVE_ID OUT G05_OUT G05_ID G052_ID G052_OUT
for d in g02 g03 g04 series audit042 chain wave g05 night holiday; do (cd "$d"; sha256sum --quiet -c SHA256SUMS); done
case "${1:-}" in
 test)
    [[ $# == 1 ]]
    for d in audit042 chain wave g05 night holiday; do python -B -m unittest discover -s "$d" -q; done
    exec python -B holiday/dispatch6.py plan ;;
 plan|init|launch|status|finish|detail)
    exec python -B holiday/dispatch6.py "$@" ;;
 *) echo 'Usage: bash holiday/run.sh test|plan|init|launch INDEX|status|finish|detail' >&2; exit 2 ;;
esac
