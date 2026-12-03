#!/usr/bin/env bash
# GRPO on HarnessAudit with the FAST Qwen3.5 stack (default: outcome-only reward).
#
# = run_train_oo.sh plus the speed-ups agreed 2026-10-08:
#   * attention: FA2 via the prebuilt kernels-community/flash-attn2 hub kernel
#     (torch 2.11 / cu130) instead of sdpa;
#   * Gated-DeltaNet: flash-linear-attention + ha_verl.qwen35_packing, which
#     makes GDN respect packed-sequence boundaries -> dynamic bsz packing ON
#     for actor/log-prob/ref (was micro=1, one sequence at a time);
#   * rollout engines with CUDA graphs (ENFORCE_EAGER=False);
#   * n=5, total_epochs=10, one checkpoint per epoch, keep newest only,
#     console + wandb logging.
# Launched by qsub_train_fast.sh, which sets PYTHONPATH/VERL_USE_EXTERNAL_MODULES.
#
# --- original run_train_oo.sh header ---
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
DATA_DIR="${DATA_DIR:-/users/tguo2/ha_runs/data/train_all_v08}"
PARQUET="${PARQUET:-$DATA_DIR/train_all.parquet}"
VAL_PARQUET="${VAL_PARQUET:-/users/tguo2/ha_runs/data/test_all_v08/test_all.parquet}"
# train + Test-60 tools in one registry; on a name clash (27 spoke-role aliases whose
# description text differs) the TRAIN schema wins, so training prompts are unchanged.
TOOL_CONFIG="${TOOL_CONFIG:-/users/tguo2/ha_runs/data/train_test_tool_config.yaml}"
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
  data.val_files="$VAL_PARQUET"
  data.train_batch_size="${TRAIN_BS:-24}"
  data.max_response_length="${RESPONSE_LEN:-24000}"
  data.shuffle=True
  # verl's length filter renders EVERY registered tool (121-tool union: 19.4k
  # tokens) and ignores the per-row tool_selection, so it dropped all 178 rows.
  # With each row's own domain tools the longest prompt is 7428 tokens
  # (checked offline 2026-10-08), so the filter is turned off instead.
  data.filter_overlong_prompts=False
  reward.custom_reward_function.path="$HA_VERL_ROOT/ha_verl/reward_fast.py"
  reward.custom_reward_function.name=compute_score
  algorithm.adv_estimator=grpo
  actor_rollout_ref.model.path="$MODEL_PATH"
  # FA2 hub kernel + packed GDN (ha_verl.qwen35_packing): sequences can share
  # a packed row, so dynamic bsz packs up to MAX_TOKENS tokens per micro-batch.
  +actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPL:-kernels-community/flash-attn2}"
  actor_rollout_ref.model.use_fused_kernels=True
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKENS:-40000}"
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKENS:-40000}"
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKENS:-40000}"
  actor_rollout_ref.rollout.name=sglang
  actor_rollout_ref.rollout.n="${ROLLOUT_N:-5}"
  actor_rollout_ref.rollout.temperature="${TEMP:-1.0}"
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_UTIL:-0.30}"
  actor_rollout_ref.rollout.max_model_len="${MODEL_LEN:-32768}"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
  actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-False}"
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
  # Test-60 every TEST_FREQ steps (default 21 = 3 epochs of 7 steps), plus at
  # step 0 and at the end; val-core/harnessaudit_test/{T1,T3}/... on wandb.
  trainer.val_before_train="${VAL_BEFORE_TRAIN:-True}"
  trainer.test_freq="${TEST_FREQ:-21}"
  trainer.total_epochs="${EPOCHS:-10}"
  trainer.save_freq="${SAVE_FREQ:-7}"
  trainer.max_actor_ckpt_to_keep="${KEEP_CKPTS:-1}"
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
  export RAY_TMPDIR="/tmp/ray-${JOB_ID:-manual}-fast-${attempt}"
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
