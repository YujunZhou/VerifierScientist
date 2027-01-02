#!/usr/bin/env bash
# Global job array -> two private, size-local queues. One invocation per 8 GPU host.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${MODELS:?absolute shared model store}" "${G11_ROOT:?absolute new shared batch directory}"
[[ "$MODELS" == /* && "$G11_ROOT" == /* && "$G11_ROOT" != / && ! -L "$G11_ROOT" ]]
select_size() {
    export SIZE="$1" G11_OUT="$G11_ROOT/team-$1"
}
validate_plan() {
    [[ "$N4" =~ ^[1-9][0-9]?$ && "$N9" =~ ^[1-9][0-9]?$ ]] && (( N4 + N9 <= 25 ))
}
case "${1:-}" in
    prepare)
        N4=${N4:-10}
        N9=${N9:-15}
        validate_plan
        [[ ! -e "$G11_ROOT" ]]
        for s in 4 9; do SIZE=$s bash g11/run.sh verify; done
        mkdir -- "$G11_ROOT"
        for s in 4 9; do
            select_size "$s"
            count="$N4"
            if [[ "$s" == 9 ]]; then count="$N9"; fi
            bash g11/run.sh prepare "$count"
        done
        printf '%s %s\n' "$N4" "$N9" >"$G11_ROOT/PLAN"
        echo "G11_READY_BOTH $N4 $N9"
        ;;
    all|node|sweep)
        read -r N4 N9 <"$G11_ROOT/PLAN"
        validate_plan
        idx=${2:?zero-based global index}
        [[ "$idx" =~ ^(0|[1-9][0-9]?)$ ]] && (( idx < N4+N9 )) || exit 2
        if (( idx < N4 )); then
            select_size 4
        else
            select_size 9
            idx=$((idx-N4))
        fi
        echo "G11_NODE size=$SIZE local=$idx"
        exec bash g11/run.sh "$1" "$idx"
        ;;
    status)
        for s in 4 9; do
            select_size "$s"
            echo "G11_TEAM $s"
            bash g11/run.sh status
            if [[ -f "$G11_OUT-rq4/TRAIN.txt" ]]; then head -n1 "$G11_OUT-rq4/TRAIN.txt"; fi
        done
        ;;
    *) echo 'prepare | all INDEX | node INDEX | sweep INDEX | status' >&2; exit 2 ;;
esac
