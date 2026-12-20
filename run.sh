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
    python3 -m unittest discover -s tests
    exec python3 -m vs demo --root "$RUN"
    ;;
  init)
    : "${MODEL:?local Qwen3.5-4B}" "${SOURCES:?prepared input parent}" "${MAX_WORKERS:?job cap}" "${GPU_HOURS:?aggregate hours}"
    for path in "$MODEL" "$SOURCES" "${HOLDOUT:-/}" "${ALTERNATE:-/}"; do
      [[ "$path" = /* && -d "$path" ]] || { echo 'Input directories must exist and be absolute' >&2; exit 1; }
    done
    flags=(--model "$MODEL" --data "$SOURCES" --max-workers "$MAX_WORKERS" --gpu-hours "$GPU_HOURS" --scope "${SCOPE:-full}")
    if [[ -n "${DEADLINE:-}" ]]; then flags+=(--deadline "$DEADLINE"); fi
    if [[ -n "${HOLDOUT:-}" ]]; then flags+=(--holdout "$HOLDOUT"); fi
    if [[ -n "${ALTERNATE:-}" ]]; then flags+=(--alternate "$ALTERNATE"); fi
    if [[ "${NO_RESERVE:-0}" = 1 ]]; then flags+=(--no-reserve); fi
    exec python3 -m vs init --root "$RUN" "${flags[@]}"
    ;;
  start)
    : "${CUDA_VISIBLE_DEVICES:?Use only GPUs allocated to this job}"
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
