#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c g08/SHA256SUMS
if [[ ${1:-} == fetch ]];then exec python -B -m parallel7.backend "$@";fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:-}" in
    test) bash parallel7/run.sh test
          exec python -B -m unittest discover -s g08 -t . -q ;;
    previous) exec python -B -m g08.previous ;;
    plan|verify) exec python -B -m parallel7.backend "$@" ;;
    brief) exec python -B -m g08.report ;;
esac
exec python -B -m g08 "$@"
