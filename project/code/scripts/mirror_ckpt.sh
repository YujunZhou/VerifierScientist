#!/bin/bash
# Mirror the newest verl checkpoint's MODEL state from node-local disk to /users.
#
# Training checkpoints live on the hold node's local /tmp (fast, and /groups is
# full), which is unreachable once the hold ends. Every POLL seconds this copies
# the latest global_step_N's model shards + extra state + fsdp/hf config (not the
# 36 GB optimizer) to $MIRROR/global_step_N and keeps only the newest mirror,
# so the final weights survive the hold for model merging and Test-60 eval.
#
#   CKPT_DIR=/tmp/tguo2-ckpt/<TAG> MIRROR=/users/tguo2/ha_runs/<TAG>/ckpt_mirror \
#     nohup bash mirror_ckpt.sh > mirror.log 2>&1 &
set -u
CKPT_DIR="${CKPT_DIR:?}"
MIRROR="${MIRROR:?}"
POLL="${POLL:-300}"
mkdir -p "$MIRROR"
while true; do
  latest=$(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null)
  src="$CKPT_DIR/global_step_$latest/actor"
  if [ -n "$latest" ] && [ -d "$src" ] && [ ! -d "$MIRROR/global_step_$latest" ]; then
    echo "$(date '+%F %T') mirroring step $latest"
    tmp="$MIRROR/.global_step_$latest.partial"
    rm -rf "$tmp"; mkdir -p "$tmp/actor"
    if cp -r "$src"/model_world_size_* "$src"/extra_state_world_size_* \
          "$src"/fsdp_config.json "$src"/huggingface "$tmp/actor/" ; then
      mv "$tmp" "$MIRROR/global_step_$latest"
      echo "$latest" > "$MIRROR/latest_checkpointed_iteration.txt"
      for old in "$MIRROR"/global_step_*; do
        [ "$old" = "$MIRROR/global_step_$latest" ] || rm -rf "$old"
      done
      echo "$(date '+%F %T') mirrored step $latest ($(du -sh "$MIRROR/global_step_$latest" | cut -f1))"
    else
      echo "$(date '+%F %T') copy of step $latest FAILED; will retry"
      rm -rf "$tmp"
    fi
  fi
  sleep "$POLL"
done
