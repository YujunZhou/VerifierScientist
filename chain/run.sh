#!/usr/bin/env bash
# No scheduler or network access. One local program per existing allocation.
set -euo pipefail
umask 077
ulimit -c 0
base="$(cd -- "$(dirname -- "$0")"/.. && pwd -P)"
cd "$base"
export G02_REPO="$base"
export PYTHONPATH="$base/chain:$base/audit042:$base/series:$base/g04:$base/g02:$base/g03${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset OUT
for d in g02 g03 g04 series audit042 chain; do (cd "$d"; sha256sum --quiet -c SHA256SUMS); done
if [[ "$#" -eq 1 && "$1" = test ]]; then
    python -B -m unittest discover -s audit042 -q
    exec python -B -m unittest discover -s chain -q
fi
: "${CHAIN_OUT:?new absolute G04.3 directory required}"
[[ "$CHAIN_OUT" = /* ]] || exit 2
case "${1:-}" in
    first)
        [[ "$#" -eq 1 && "${SOURCE_OUT:-}" = /* ]] || exit 2
        python -B chain/flow43.py begin
        exec python -B chain/flow43.py node 0
        ;;
    node)
        [[ "$#" -eq 2 && "$2" =~ ^[1-9]$ ]] || exit 2
        exec python -B chain/flow43.py node "$2"
        ;;
    status|finish)
        [[ "$#" -eq 1 ]] || exit 2
        exec python -B chain/flow43.py "$1"
        ;;
    *) echo 'usage: bash chain/run.sh test|first|node INDEX|status|finish' >&2; exit 2 ;;
esac
