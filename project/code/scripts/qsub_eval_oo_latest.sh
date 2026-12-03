#!/bin/bash
# SGE job: merge the newest mirrored outcome-only checkpoint to HF and run the
# Test-60 eval on it (protocol = qsub_eval_oo.sh, which this job runs as-is).
# The step is resolved when the job STARTS, so it can be queued behind the
# training job with -hold_jid and still pick up the final mirror.
#
#   qsub -hold_jid 1513124 scripts/qsub_eval_oo_latest.sh
#
# (not a100-004: the resume job is pinned there)
#$ -q gpu@qa-a100-003.crc.nd.edu,gpu@qa-a100-005.crc.nd.edu
#$ -l gpu=4
#$ -pe smp 16
#$ -N ha-eval-oo
#$ -j y
#$ -o /users/tguo2/ha_runs/sge_logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
cd "$HA_VERL_ROOT"

TRAIN_TAG="${TRAIN_TAG:-qwen3.5-4b-outcome-only}"
MIRROR="/users/tguo2/ha_runs/$TRAIN_TAG/ckpt_mirror"
step="${STEP:-$(cat "$MIRROR/latest_checkpointed_iteration.txt" 2>/dev/null)}"
src="$MIRROR/global_step_$step/actor"
if [ -z "$step" ] || [ ! -d "$src" ]; then
  echo "FATAL: no mirrored checkpoint at $src" >&2
  exit 1
fi

# Merged weights (~9 GB) go to /users: /groups is full.
MERGED="/users/tguo2/ha_runs/$TRAIN_TAG/merged/global_step_$step"
if [ ! -f "$MERGED/config.json" ]; then
  echo "merging step $step: $src -> $MERGED"
  mkdir -p "$(dirname "$MERGED")"
  mkdir -p /tmp/tguo2-tmp; TMPDIR=/tmp/tguo2-tmp "$VENV/bin/python" -m verl.model_merger merge --backend fsdp \
    --local_dir "$src" --target_dir "$MERGED" || { echo "FATAL: merge failed" >&2; exit 1; }
fi

export MODEL_PATH="$MERGED"
export TAG="${TAG:-$TRAIN_TAG-eval-s$step}"
echo "eval: MODEL_PATH=$MODEL_PATH TAG=$TAG"
exec bash scripts/qsub_eval_oo.sh
