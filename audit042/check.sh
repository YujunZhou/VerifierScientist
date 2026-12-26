#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
base="$(cd -- "$(dirname -- "$0")"/.. && pwd -P)"
cd "$base"
export G02_REPO="$base"
export PYTHONPATH="$base/audit042:$base/series:$base/g04:$base/g02:$base/g03${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in g02 g03 g04 series audit042; do (cd "$d"; sha256sum --quiet -c SHA256SUMS); done
case "${1:-}" in
    test) exec python -B -m unittest discover -s audit042 -q ;;
    inspect|probe)
        : "${SOURCE_OUT:?absolute original G04.2 output directory required}"
        [[ "$SOURCE_OUT" = /* && "$#" -eq 1 ]] || exit 2
        exec python -B audit042/start.py "$1"
        ;;
    *) echo 'usage: bash audit042/check.sh test|inspect|probe' >&2; exit 2 ;;
esac
