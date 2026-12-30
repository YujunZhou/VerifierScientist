#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE PYTHONPATH
[[ $# == 1 ]]
sha256sum --quiet -c g07/SHA256SUMS
case "$1" in
 test|run)
    python -B -m unittest discover -s g07 -t . -q
    if [[ "$1" == test ]]; then exec python -B -m g07 plan; fi
    exec python -B -m g07 run ;;
 check|report|plan) exec python -B -m g07 "$1";;
 *) echo 'bash g07/run.sh test|run|report|check|plan' >&2;exit 2;;
esac
