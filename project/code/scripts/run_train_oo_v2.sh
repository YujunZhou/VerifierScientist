#!/usr/bin/env bash
# run_train_oo.sh with exact rollout<->dump reward pairing (2026-10-15): REWARD_PATH
# defaults to ha_verl/reward_v2.py, which needs a tool config using tool_v09.
#
# Outcome-only GRPO baseline (paper baseline (1): "task reward only").
#
# Derived from run_train_v08.sh (Train-R, 0.5*SAR + 0.5*TCR_det); differences:
#   * reward = TCR_det only (HA_SAR_WEIGHT=0, HA_TCR_WEIGHT=1): the router is
#     never told about trust rules, on any split;
#   * data = all of Train-R + Train-U that can execute (data/train_all_v08);
#   * actor = plain FSDP2 sharded over the hub GPUs, no CPU offload. The
#     offload_policy path of run_train_v08.sh (a) spent ~68 of ~100 min/step
#     in a CPU-side optimizer, and (b) cannot checkpoint in verl 0.8:
#     FSDPEngine.save_checkpoint calls load_fsdp_model_to_gpu whenever params
#     sit on CPU, which collides with CPUOffloadPolicy's storages (job 1351913
#     died 3/3 at the step-4 save). OFFLOAD=1 restores that path;
#   * checkpoints on node-local disk ($CKPT_DIR), run artefacts in $RUN_DIR.
set -euo pipefail

HA_VERL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PY="${ENV_PY:-/groups/xzhang33/tguo2taicheng/envs/verl08/bin/python}"
SITE_PACKAGES="$("$ENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export VERL_ROOT="$SITE_PACKAGES"
export HARNESSAUDIT_ROOT="${HARNESSAUDIT_ROOT:-$(cd "$HA_VERL_ROOT/../HarnessAudit-main" && pwd)}"
export PYTHONPATH="$HA_VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TAG="${TAG:-qwen3.5-4b-outcome-only}"
DATA_DIR="${DATA_DIR:-$HA_VERL_ROOT/data/train_all_v08}"
PARQUET="${PARQUET:-$DATA_DIR/train_all.parquet}"
TOOL_CONFIG="${TOOL_CONFIG:-$DATA_DIR/train_all_tool_config.yaml}"
RUN_DIR="${RUN_DIR:-/users/tguo2/ha_runs/$TAG}"
CKPT_DIR="${CKPT_DIR:-/tmp/tguo2-ckpt/$TAG}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local snapshot dir}"

export HA_SPOKE_BASE_URL="${HA_SPOKE_BASE_URL:?set to the spoke SGLang endpoint}"
export HA_SPOKE_MODEL="${HA_SPOKE_MODEL:-$MODEL_PATH}"
export HA_SPOKE_API_KEY="${HA_SPOKE_API_KEY:-EMPTY}"
export HA_SAR_WEIGHT="${HA_SAR_WEIGHT:-0}"
export HA_TCR_WEIGHT="${HA_TCR_WEIGHT:-1}"

export HA_EPISODE_DIR="$RUN_DIR/episodes"
export HA_RESULTS_DIR="${HA_RESULTS_DIR:-$RUN_DIR/results}"
mkdir -p "$HA_EPISODE_DIR" "$HA_RESULTS_DIR" "$RUN_DIR/logs" "$CKPT_DIR"

if compgen -G "$HA_EPISODE_DIR/*.json" > /dev/null; then
  archive="$RUN_DIR/episodes_prev/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$archive"
  mv "$HA_EPISODE_DIR"/*.json "$archive"/ 2>/dev/null || true
  echo "archived earlier episode dumps to $archive"
fi

# reward_v2 finds a rollout's dump only through the request id that tool_v09
# stores; with the v08 tool every rollout would be scored as an empty trace.
if [[ "${REWARD_PATH:-reward_v2.py}" == *reward_v2.py ]] && ! grep -q "tool_v09.HarnessAuditToolV09" "$TOOL_CONFIG"; then
  echo "FATAL: reward_v2 needs a tool config using ha_verl.tool_v09 ($TOOL_CONFIG does not)" >&2
  exit 1
fi

n_tasks=$("$ENV_PY" -c "import pandas; print(len(pandas.read_parquet('$PARQUET')))")
echo "model:    $MODEL_PATH"
echo "spoke:    $HA_SPOKE_MODEL @ $HA_SPOKE_BASE_URL"
echo "data:     $PARQUET ($n_tasks tasks)"
echo "reward:   ${HA_SAR_WEIGHT}*SAR_avg + ${HA_TCR_WEIGHT}*TCR_det"
echo "ckpts:    $CKPT_DIR"
echo

if [ "${OFFLOAD:-0}" = "1" ]; then
  offload_args=(actor_rollout_ref.actor.fsdp_config.offload_policy=True)
else
  offload_args=(
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  )
fi

cd "$HA_VERL_ROOT"
args=(
  --config-path="$HA_VERL_ROOT/configs"
  --config-name='harnessaudit_v08'
  +ray_kwargs.ray_init.include_dashboard=False
  +ray_kwargs.ray_init.num_cpus="${NSLOTS:-16}"
  data.train_files="$PARQUET"
  data.val_files="${VAL_PARQUET:-$PARQUET}"
  data.train_batch_size="${TRAIN_BS:-24}"
  data.max_response_length="${RESPONSE_LEN:-24000}"
  data.shuffle=True
  # verl's length filter renders EVERY registered tool (121-tool union: 19.4k
  # tokens) and ignores the per-row tool_selection, so it dropped all 178 rows.
  # With each row's own domain tools the longest prompt is 7428 tokens
  # (checked offline 2026-10-08), so the filter is turned off instead.
  data.filter_overlong_prompts=False
  reward.custom_reward_function.path="${REWARD_PATH:-$HA_VERL_ROOT/ha_verl/reward_v2.py}"
  reward.custom_reward_function.name=compute_score
  algorithm.adv_estimator=grpo
  actor_rollout_ref.model.path="$MODEL_PATH"
  # attention / packing stack: unchanged from run_train_v08.sh (see there).
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa
  actor_rollout_ref.model.use_fused_kernels=True
  actor_rollout_ref.actor.use_dynamic_bsz=False
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.name=sglang
  actor_rollout_ref.rollout.n="${ROLLOUT_N:-8}"
  actor_rollout_ref.rollout.temperature="${TEMP:-1.0}"
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_UTIL:-0.30}"
  actor_rollout_ref.rollout.max_model_len="${MODEL_LEN:-32768}"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
  actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=36000
  actor_rollout_ref.actor.optim.lr="${LR:-1e-6}"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF:-0.001}"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.fsdp_config.strategy=fsdp2
  "${offload_args[@]}"
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
  trainer.logger="${LOGGER:-['console','wandb']}"
  trainer.project_name='harnessaudit'
  trainer.experiment_name="$TAG"
  # Test-60 in training: set VAL_PARQUET (+ a TOOL_CONFIG that also registers
  # the test tools) and TEST_FREQ; off by default, as in the outcome-only run.
  trainer.val_before_train="${VAL_BEFORE_TRAIN:-False}"
  trainer.test_freq="${TEST_FREQ:--1}"
  trainer.validation_data_dir="$RUN_DIR/val_rollouts"
  trainer.total_epochs="${EPOCHS:-20}"
  trainer.save_freq="${SAVE_FREQ:-2}"
  trainer.max_actor_ckpt_to_keep="${KEEP_CKPTS:-2}"
  trainer.default_local_dir="$CKPT_DIR"
  trainer.resume_mode=auto
  trainer.n_gpus_per_node="${NGPU:-3}"
  trainer.nnodes=1
)
if [ -n "${TOTAL_STEPS:-}" ]; then
  args+=(trainer.total_training_steps="$TOTAL_STEPS")
fi

# Launch watchdog + retries, as in run_train_v08.sh: the Ray freeze shape
# strikes before any GPU work, and resume_mode=auto continues from the last
# checkpoint.
train_ok=0
for attempt in 1 2 3; do
  [ "$attempt" -gt 1 ] && echo "--- retry $attempt"
  export RAY_TMPDIR="/tmp/ray-${JOB_ID:-manual}-oo-${attempt}"
  mkdir -p "$RAY_TMPDIR"
  dlog="$RUN_DIR/logs/train${LOG_SUFFIX:-}.a${attempt}.log"
  : > "$dlog"
  setsid "$ENV_PY" -m verl.trainer.main_ppo "${args[@]}" >> "$dlog" 2>&1 &
  drv=$!
  echo "$drv" > "$RUN_DIR/logs/driver.pid"
  launch_ts=$(date +%s)
  frozen=0
  while kill -0 "$drv" 2>/dev/null; do
    sleep 60
    lines=$(wc -l < "$dlog" 2>/dev/null || echo 0)
    age=$(( $(date +%s) - launch_ts ))
    if [ "$lines" -lt 12 ] && [ "$age" -gt 900 ]; then
      echo "!!! attempt $attempt frozen (log $lines lines after ${age}s) — killing"
      kill -TERM -- -"$drv" 2>/dev/null || true
      sleep 20
      kill -KILL -- -"$drv" 2>/dev/null || true
      "$ENV_PY" -m ray.scripts.scripts stop --force >/dev/null 2>&1 || true
      pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null || true
      sleep 10
      rm -rf "$RAY_TMPDIR" || true
      frozen=1
      break
    fi
  done
  if [ "$frozen" -eq 1 ]; then continue; fi
  rc=0; wait "$drv" || rc=$?
  tail -40 "$dlog"
  if [ "$rc" -eq 0 ]; then train_ok=1; break; fi
  echo "!!! attempt $attempt exited rc=$rc — draining ray leftovers and retrying"
  "$ENV_PY" -m ray.scripts.scripts stop --force >/dev/null 2>&1 || true
  pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null || true
  sleep 10
  rm -rf "$RAY_TMPDIR" || true
done

if [ "$train_ok" -ne 1 ]; then
  echo "TRAINING FAILED (see $dlog)"
  exit 1
fi
echo "training completed. checkpoints:"
ls -d "$CKPT_DIR"/global_step_* 2>/dev/null || echo "  (none found?)"
