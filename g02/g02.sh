#!/usr/bin/env bash
# 只在既有分配内执行。没有提交、停机、改旧作业或联网的命令。
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd -- "$here"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Always pair the launcher with its own source tree, even in a shell left over from v3.
export G02_REPO="$(cd -- "$here/.." && pwd -P)"
sha256sum --quiet -c SHA256SUMS
cmd=(python -B "$here/fleet.py")
case "${1:-}" in
    test)
        python -B -m unittest discover -q
        "${cmd[@]}" plan --repo "$G02_REPO"
        ;;
    prepare)
        : "${MODELS:?model parent}" "${OUT:?new external directory}" "${NODES:?1 to 12}"
        [[ "$MODELS" = /* && "$OUT" = /* ]] || exit 2
        python -B -m unittest discover -q
        "${cmd[@]}" prepare --repo "$G02_REPO" --models "$MODELS" --out "$OUT" --nodes "$NODES"
        ;;
    node)
        : "${OUT:?shared directory}"
        exec "${cmd[@]}" worker --out "$OUT" --index "${2:?zero-based group number}"
        ;;
    slurm)
        : "${OUT:?shared directory}" "${NODES:?number of assigned eight-card nodes}" "${SLURM_JOB_ID:?inside existing allocation only}"
        [[ "$NODES" =~ ^([1-9]|1[012])$ && "${SLURM_JOB_NUM_NODES:-0}" -ge "$NODES" ]] || exit 2
        srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --gpus-per-task=8 --kill-on-bad-exit=0 \
            bash -c 'exec bash "$1" node "$SLURM_PROCID"' g02 "$here/g02.sh"
        if [[ -e "$OUT/PAUSE" ]]; then
            echo 'PAUSED: no automatic collection'
            exit 0
        fi
        "${cmd[@]}" collect --out "$OUT"
        ;;
    status|collect)
        "${cmd[@]}" "$1" --out "${OUT:?shared directory}"
        ;;
    recover)
        [[ "${2:-}" == --all-stopped ]] || { echo 'All batch workers must have stopped.' >&2; exit 2; }
        "${cmd[@]}" recover --out "${OUT:?shared directory}" --all-stopped
        ;;
    *)
        echo 'bash g02.sh test|prepare|node INDEX|slurm|status|collect|recover --all-stopped' >&2
        exit 2
esac
