#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c g10/SHA256SUMS
sha256sum --quiet -c g09/SHA256SUMS
case "${1:-}" in
 fetch|verify|plan) exec bash g09/run.sh "$@" ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ ${1:-} == test ]]; then
    bash g09/run.sh test
    exec python -B -m unittest discover -s g10 -t . -q
fi
exec python -B -m g10 "$@"
