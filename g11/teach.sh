#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export RAY_USAGE_STATS_ENABLED=0 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset RAY_ADDRESS
if [[ "${1:-}" == test ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec python -B -m unittest -v g11.test_teach
fi
: "${MODELS:?Set MODELS to the absolute directory of verified local models}"
exec python -B -m g11.teach "$@"
