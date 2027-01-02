#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for lock in g11 g10 g09; do sha256sum --quiet -c "$lock/SHA256SUMS"; done
if [[ ${1:-} == fetch ]]; then exec python -B -m g11 "$@"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0
case "${1:-}" in
 test) exec python -B -m unittest discover -s g11 -t . -q ;;
 all) python -B -m g11 node "${2:?node index}"; exec python -B -m g11 sweep "$2" ;;
 *) exec python -B -m g11 "$@" ;;
esac
