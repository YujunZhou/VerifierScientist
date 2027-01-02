#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset PYTHONOPTIMIZE RAY_ADDRESS VERL_USE_EXTERNAL_MODULES
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for lock in g13 g11 g10 g09; do sha256sum --quiet -c "$lock/SHA256SUMS"; done
if [[ ${1:-} == fetch ]]; then exec python -B -m g13 fetch; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0
case "${1:-}" in
  test) export CUDA_VISIBLE_DEVICES=""; exec python -B -m unittest discover -s g13 -t . -v ;;
  *) exec python -B -m g13 "$@" ;;
esac
