#!/usr/bin/env bash
# Fresh combined handoff. Existing campaigns continue with their own pinned launcher.
set -euo pipefail
umask 077
base=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$base"
: "${OUT02:?absolute G02 output}" "${OUT03:?absolute G03 output}"
[[ "$OUT02" = /* && "$OUT03" = /* ]] || exit 2
python -B - "$OUT02" "$OUT03" <<'PY'
from pathlib import Path
import sys
a, b = (Path(p).resolve() for p in sys.argv[1:])
if a.is_relative_to(b) or b.is_relative_to(a) or any(x.is_relative_to(Path.cwd()) for x in (a,b)):
    raise SystemExit('Use separate external OUT02 and OUT03 directories')
PY
first() { OUT="$OUT02" bash "$base/g02/g02.sh" "$@"; }
second() { OUT="$OUT03" bash "$base/g03/g03.sh" "$@"; }
case "${1:-}" in
  prepare)
    : "${MODELS:?absolute model store}" "${NODES:?1 to 12}"
    [[ "$MODELS" = /* && "$NODES" =~ ^([1-9]|1[012])$ ]] || exit 2
    for root in "$OUT02" "$OUT03"; do
      [[ ! -e "$root" && ! -L "$root" ]] || { echo 'Use new paths or resume each batch separately.' >&2; exit 2; }
    done
    # Validate both models before reserving a G02 output.
    second prepare
    first prepare
    ;;
  slurm|node)
    for root in "$OUT02" "$OUT03"; do
      [[ -f "$root/batch.json" && ! -e "$root/return.zip" ]] || {
        echo 'Use the individual launcher for a remaining batch.' >&2; exit 2;
      }
    done
    if [[ "$1" == node ]]; then : "${2:?zero-based group number}"; fi
    first "$@"
    if [[ -e "$OUT02/PAUSE" || -e "$OUT03/PAUSE" ]]; then
      echo 'PAUSED: check each batch before resuming'
      exit 0
    fi
    # On manual nodes, each host proceeds as soon as its own G02 processes exit.
    second "$@"
    ;;
  status)
    first status
    second status
    ;;
  collect)
    [[ -f "$OUT02/return.zip" || -e "$OUT02/PAUSE" ]] || first collect
    [[ -f "$OUT03/return.zip" || -e "$OUT03/PAUSE" ]] || second collect
    [[ -f "$OUT02/return.zip" && -f "$OUT03/return.zip" ]] || { echo 'INCOMPLETE'; exit 1; }
    echo 'Two result packages ready. Keep the G02 and G03 paths separate.'
    ;;
  *)
    echo 'bash both.sh prepare|node INDEX|slurm|status|collect' >&2
    exit 2
esac
