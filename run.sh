#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
: "${RUN:?Set RUN to a new private absolute directory outside this checkout}"
[[ "$RUN" = /* ]] || { echo 'Use an absolute RUN directory' >&2; exit 1; }
case "${1:-help}" in
  check)
    unset HARNESS_ROOT
    export CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
    python3 - <<'PYTHON'
from importlib.metadata import version
for package, required in {"verl":"0.8.0","sglang":"0.5.12"}.items():
    if version(package)!=required:
        raise SystemExit(f"Expected {package}=={required} in the training environment")
PYTHON
    python3 -m unittest discover -s tests
    exec python3 -m vs demo --root "$RUN"
    ;;
  init)
    if [[ "${SCOPE:-screen}" != screen ]]; then
      echo "Use SCOPE=screen and unset old HOLDOUT options." >&2
      exit 1
    fi
    : "${MODEL:?local Qwen3.5-4B}" "${MAX_JOBS:?concurrent GPU groups}"
    for path in "$MODEL" "${SOURCES:-/}" "${HOLDOUT:-/}" "${ALTERNATE:-/}"; do
      [[ "$path" = /* && -d "$path" ]] || { echo 'Input directories must exist and be absolute' >&2; exit 1; }
    done
    flags=(--model "$MODEL" --max-jobs "$MAX_JOBS"
           --gpus-per-job "${GPUS_PER_JOB:-8}" --actor-gpus "${ACTOR_GPUS:-4}"
           --scope screen --screen-seed "${SCREEN_SEED:-11}"
           --screen-arms "${SCREEN_ARMS:-R,Open,Enhanced,Static}"
           --max-steps "${MAX_STEPS:-64}" --p-budget "${P_BUDGET:-1024}")
    if [[ -n "${GPU_HOURS:-}" ]]; then flags+=(--gpu-hours "$GPU_HOURS"); fi
    if [[ -n "${SOURCES:-}" ]]; then flags+=(--data "$SOURCES"); fi
    case "${BUNDLED_HOLDOUT:-0}" in
      0) ;;
      1) flags+=(--bundled-holdout) ;;
      *) echo "Use BUNDLED_HOLDOUT=0 or 1" >&2; exit 1 ;;
    esac
    if [[ -n "${DEADLINE:-}" ]]; then flags+=(--deadline "$DEADLINE"); fi
    if [[ -n "${HOLDOUT:-}" ]]; then flags+=(--holdout "$HOLDOUT"); fi
    if [[ -n "${ALTERNATE:-}" ]]; then flags+=(--alternate "$ALTERNATE"); fi
    exec python3 -m vs init --root "$RUN" "${flags[@]}"
    ;;
  start)
    : "${CUDA_VISIBLE_DEVICES:?Use only GPUs allocated to this job}"
    export CPUS_PER_JOB="${CPUS_PER_JOB:-24}"
    exec python3 -m vs launch --root "$RUN" --idle "${IDLE_SECONDS:-900}"
    ;;
  status|pause|resume)
    exec python3 -m vs.dispatch "$RUN" "$1"
    ;;
  report)
    exec python3 -m vs report --root "$RUN"
    ;;
  *) echo "usage: RUN=/absolute/private/path bash run.sh check|init|start|status|pause|resume|report" >&2
     exit 2 ;;
esac
