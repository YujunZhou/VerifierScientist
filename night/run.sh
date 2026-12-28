#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
repo="$(cd -- "$(dirname -- "$0")"/.. && pwd -P)"
cd "$repo"
export G02_REPO="$repo"
export PYTHONPATH="$repo/night:$repo/g05:$repo/wave:$repo/chain:$repo/audit042:$repo/series:$repo/g04:$repo/g02:$repo/g03${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset WAVE_OUT WAVE_ID OUT G05_OUT G05_ID
for d in g02 g03 g04 series audit042 chain wave g05 night; do (cd "$d"; sha256sum --quiet -c SHA256SUMS); done
case "${1:-}" in
 test)
    [[ $# == 1 ]]
    for d in audit042 chain wave g05 night; do python -B -m unittest discover -s "$d" -q; done
    exec python -B night/dispatch_n.py plan ;;
 preflight|plan|launch|status|finish)
    exec python -B night/dispatch_n.py "$@" ;;
 *) echo 'Usage: bash night/run.sh test|preflight|plan|launch INDEX|status|finish' >&2; exit 2 ;;
esac
