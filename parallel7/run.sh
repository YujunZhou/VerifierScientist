#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c parallel7/SHA256SUMS
if [[ ${1:-} == fetch ]];then exec python -B -m parallel7.backend "$@";fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:-}" in
    test) python -B -m unittest discover -s g07 -t . -q
          python -B -m unittest discover -s parallel7 -t . -q ;;
    plan|verify) exec python -B -m parallel7.backend "$@" ;;
esac
exec python -B -m parallel7 "$@"
