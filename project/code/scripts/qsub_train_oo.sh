#!/bin/bash
# SGE job: RESUME the outcome-only GRPO baseline after the interactive hold
# (job 1513124, qa-a100-004) ends.
#
# Full checkpoints (model + 36 GB optimizer, ~53 GB each) live on
# qa-a100-004's local /tmp/tguo2-ckpt/<TAG>: /groups is full and /users has no
# room for one, so this job is pinned to that node and resume_mode=auto picks
# up the newest global_step_N there. Payload is hold_train_oo.sh unchanged;
# this wrapper only adds what the hold's shell used to run by hand:
#   * the ckpt mirror and wandb-sync sidecars (same run id, see wandb_sync.json);
#   * LOG_SUFFIX so the hold's logs/train.a1.log is not truncated;
#   * EPOCHS=10 (70 steps) per the 2026-10-08 plan.
#
#   qsub -hold_jid 1513124 scripts/qsub_train_oo.sh
#
#$ -q gpu@qa-a100-004.crc.nd.edu
#$ -l gpu=4,h_rt=172800
#$ -pe smp 16
#$ -N ha-train-oo
#$ -j y
#$ -o /users/tguo2/ha_runs/sge_logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
cd "$HA_VERL_ROOT"

export TAG="${TAG:-qwen3.5-4b-outcome-only}"
export RUN_DIR="${RUN_DIR:-/users/tguo2/ha_runs/$TAG}"
export CKPT_DIR="${CKPT_DIR:-/tmp/tguo2-ckpt/$TAG}"
export EPOCHS="${EPOCHS:-10}"
# the hold's shell exported this by hand; run_train_oo.sh's default
# ($HA_VERL_ROOT/data/...) does not exist -> job 1521211 died on it
export DATA_DIR="${DATA_DIR:-/users/tguo2/ha_runs/data/train_all_v08}"
export NSLOTS=12                       # Ray froze at 40 in the hold; 12 ran fine
export LOG_SUFFIX="${LOG_SUFFIX:-.${JOB_ID:-manual}}"
export PYTHONUNBUFFERED=1

echo "host: $(hostname)   job: ${JOB_ID:-manual}"
echo "resume from: $CKPT_DIR (latest: $(cat "$CKPT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo NONE))"
ls "$CKPT_DIR" 2>/dev/null || true
if [ ! -s "$CKPT_DIR/latest_checkpointed_iteration.txt" ] && [ "${ALLOW_FRESH:-0}" != "1" ]; then
  echo "FATAL: no checkpoint in $CKPT_DIR (wrong node or /tmp wiped); set ALLOW_FRESH=1 to start over" >&2
  exit 1
fi

# The hold's processes may outlive its allocation for a moment; anything of
# mine still holding a GPU here would trip the hub preflight.
for pid in $(pgrep -u "$USER" -f "sglang|verl.trainer.main_ppo|ray::|mirror_ckpt|wandb_sync_log" 2>/dev/null); do
  [ "$pid" = "$$" ] && continue
  echo "killing stray process $pid: $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-100)"
  kill -KILL "$pid" 2>/dev/null || true
done
sleep 5

CKPT_DIR="$CKPT_DIR" MIRROR="$RUN_DIR/ckpt_mirror" POLL=60 \
  nohup bash scripts/mirror_ckpt.sh >> "$RUN_DIR/mirror.log" 2>&1 &
MIRROR_PID=$!
"$VENV/bin/python" scripts/wandb_sync_log.py --log "$RUN_DIR/logs/train*.log" \
  --project harnessaudit --name "$TAG" --state "$RUN_DIR/wandb_sync.json" \
  --config "$RUN_DIR/wandb_config.json" >> "$RUN_DIR/wandb_sync.log" 2>&1 &
SYNC_PID=$!
trap 'kill $MIRROR_PID $SYNC_PID 2>/dev/null || true' EXIT

bash scripts/hold_train_oo.sh
STATUS=$?
echo "hold_train_oo.sh exited $STATUS"
sleep 120                              # let the sidecars catch the last step/ckpt
exit $STATUS
