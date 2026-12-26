#!/usr/bin/env bash
# One local process per eight-card allocation. No GPU requests or model downloads.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd -- "$here"
export G02_REPO="$(cd -- .. && pwd -P)"
export PYTHONPATH="$G02_REPO/series:$G02_REPO/g04:$G02_REPO/g02:$G02_REPO/g03${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
(cd ../g02 && sha256sum --quiet -c SHA256SUMS)
(cd ../g03 && sha256sum --quiet -c SHA256SUMS)
(cd ../g04 && sha256sum --quiet -c SHA256SUMS)
cmd=(python -B "$here/launch.py")
if [[ "${1:-}" != test ]]; then
    : "${OUT:?export a separate absolute G04.2 OUT}"
    [[ "$OUT" = /* ]] || exit 2
fi
case "${1:-}" in
    test)
        python -B -m unittest discover -q
        "${cmd[@]}" plan --scope "${2:-all}"
        ;;
    prepare)
        : "${MODELS:?model parent}" "${NODES:?planned eight-card nodes}"
        [[ "$MODELS" = /* && "$NODES" =~ ^([1-9]|1[012])$ ]] || exit 2
        python -B -m unittest discover -q
        "${cmd[@]}" prepare --scope "${2:?all or extra}" --models "$MODELS" --out "$OUT" --nodes "$NODES"
        ;;
    node)
        exec "${cmd[@]}" node --out "$OUT" --index "${2:?zero-based group number}"
        ;;
    slurm)
        : "${NODES:?eight-card nodes}" "${SLURM_JOB_ID:?existing allocation only}"
        [[ "$NODES" =~ ^([1-9]|1[012])$ && "${SLURM_JOB_NUM_NODES:-0}" -ge "$NODES" ]] || exit 2
        srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --gpus-per-task=8 --kill-on-bad-exit=0 \
            bash -c 'exec bash "$1" node "$SLURM_PROCID"' series "$here/series.sh"
        if [[ -e "$OUT/PAUSE" ]]; then
            echo 'PAUSED: no automatic collection'
            exit 0
        fi
        if [[ ! -e "$OUT/SEALED.json" ]]; then "${cmd[@]}" collect --out "$OUT"; fi
        ;;
    status|collect)
        "${cmd[@]}" "$1" --out "$OUT"
        ;;
    recover)
        [[ "${2:-}" == --all-stopped ]] || { echo 'All G04 workers must have stopped.' >&2; exit 2; }
        "${cmd[@]}" recover --out "$OUT" --all-stopped
        ;;
    *)
        echo 'bash series/series.sh test [all|extra]|prepare all|prepare extra|node INDEX|slurm|status|collect|recover --all-stopped' >&2
        exit 2
esac
