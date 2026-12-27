#!/usr/bin/env bash
# No scheduler or network access. One local program per existing allocation.
set -euo pipefail
umask 077
ulimit -c 0
base="$(cd -- "$(dirname -- "$0")"/.. && pwd -P)"
cd "$base"
export G02_REPO="$base"
export PYTHONPATH="$base/wave:$base/chain:$base/audit042:$base/series:$base/g04:$base/g02:$base/g03${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset OUT
for d in g02 g03 g04 series audit042 chain wave; do (cd "$d"; sha256sum --quiet -c SHA256SUMS); done
case "${1:-}" in
 test)
    [[ $# == 1 ]]
    python -B -m unittest discover -s audit042 -q
    python -B -m unittest discover -s chain -q
    python -B -m unittest discover -s wave -q
    exec python -B wave/dispatch44.py plan ;;
 extra)
    [[ $# == 1 ]]
    exec python -B wave/extra43.py ;;
 first|node|finish|status|plan|transition)
    exec python -B wave/dispatch44.py "$@" ;;
 *) echo 'usage: bash wave/run.sh test|extra|plan|first|node INDEX|status|finish|transition' >&2; exit 2 ;;
esac
