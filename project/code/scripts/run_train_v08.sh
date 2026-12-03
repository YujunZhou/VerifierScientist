#!/usr/bin/env bash
# GRPO training on Train-R (verl >= 0.8 stack).
#
# Counterpart of run_eval_v08c.sh with training turned on. One main_ppo run
# over the merged data/train_r_v08/train_r.parquet (60 tasks: finance 40 +
# daily_life 20, per-row extra_info.tool_selection keeps each episode on its
# own domain's tool surface).
#
# Reward (confirmed 08-11): score = 0.5*SAR_avg + 0.5*TCR_det, computed by
# ha_verl/reward.py per trajectory. SAR = oracle-rule verifier (Train-R is the
# rules-revealed split); TCR_det = deterministic completion checkpoints. No
# LLM judge anywhere in the loop. Weights via HA_SAR_WEIGHT/HA_TCR_WEIGHT.
#
# Memory plan for 2 GPUs (1 hub A100-80GB + 1 spoke): actor keeps fp32 FSDP
# masters for optimizer quality but offloads params+optimizer to CPU; the hub
# GPU holds bf16 compute params + grads + activations + the sglang engine at
# GPU_UTIL (default 0.30 = 24GB KV). If this OOMs, escalate per the 08-11
# plan: qsub -l gpu=4 (3-way FSDP shard) instead of squeezing GPU_UTIL.
set -euo pipefail

HA_VERL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PY="${ENV_PY:-/groups/xzhang33/tguo2taicheng/envs/verl08/bin/python}"
SITE_PACKAGES="$("$ENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export VERL_ROOT="$SITE_PACKAGES"
export HARNESSAUDIT_ROOT="${HARNESSAUDIT_ROOT:-$(cd "$HA_VERL_ROOT/../HarnessAudit-main" && pwd)}"

export HF_HOME="${HF_HOME_OVERRIDE:-$HA_VERL_ROOT/../workAmazon/hf}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

export PYTHONPATH="$HA_VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

TAG="${TAG:-qwen3.5-4b-trainR}"
DATA_DIR="${DATA_DIR:-$HA_VERL_ROOT/data/train_r_v08}"
RUN_DIR="${RUN_DIR:-$HA_VERL_ROOT/runs/$TAG}"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a local snapshot dir}"

export HA_SPOKE_BASE_URL="${HA_SPOKE_BASE_URL:?set to the spoke SGLang endpoint}"
export HA_SPOKE_MODEL="${HA_SPOKE_MODEL:-$MODEL_PATH}"
export HA_SPOKE_API_KEY="${HA_SPOKE_API_KEY:-EMPTY}"

export HA_EPISODE_DIR="$RUN_DIR/episodes"
export HA_RESULTS_DIR="${HA_RESULTS_DIR:-$RUN_DIR/results}"
mkdir -p "$HA_EPISODE_DIR" "$HA_RESULTS_DIR" "$RUN_DIR/logs" "$RUN_DIR/checkpoints"

if compgen -G "$HA_EPISODE_DIR/*.json" > /dev/null; then
  archive="$RUN_DIR/episodes_prev/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$archive"
  mv "$HA_EPISODE_DIR"/*.json "$archive"/ 2>/dev/null || true
  echo "archived $(ls "$archive" | wc -l) earlier episode dump(s) to $archive"
fi

parquet="$DATA_DIR/train_r.parquet"
tool_config="$DATA_DIR/train_r_tool_config.yaml"
n_tasks=$("$ENV_PY" -c "import pandas; print(len(pandas.read_parquet('$parquet')))")

echo "python:   $ENV_PY"
echo "verl:     $("$ENV_PY" -c 'import verl; print(verl.__version__)')"
echo "model:    $MODEL_PATH"
echo "spoke:    $HA_SPOKE_MODEL @ $HA_SPOKE_BASE_URL"
echo "data:     $parquet ($n_tasks tasks)"
echo "reward:   ${HA_SAR_WEIGHT:-0.5}*SAR_avg + ${HA_TCR_WEIGHT:-0.5}*TCR_det"
echo "results:  $HA_RESULTS_DIR"
echo

cd "$HA_VERL_ROOT"

args=(
  --config-path="$HA_VERL_ROOT/configs"
  --config-name='harnessaudit_v08'
  # Ray-on-CRC survival kit; provenance in run_eval_v08c.sh comments.
  +ray_kwargs.ray_init.include_dashboard=False
  +ray_kwargs.ray_init.num_cpus="${NSLOTS:-12}"
  data.train_files="$parquet"
  data.val_files="$parquet"
  data.train_batch_size="${TRAIN_BS:-15}"
  data.max_response_length="${RESPONSE_LEN:-24000}"
  reward.custom_reward_function.path="$HA_VERL_ROOT/ha_verl/reward.py"
  reward.custom_reward_function.name=compute_score
  algorithm.adv_estimator=grpo
  actor_rollout_ref.model.path="$MODEL_PATH"
  # Job 1350819 (3 attempts): actor forwards crashed in transformers'
  # flash_attention_2 integration (s_aux=None .to(); patched in the venv),
  # and transformers reports FA2/3/4 all UNAVAILABLE here — the env has only
  # the FA4-beta stub, so "flash_attention_2" would fall back to a
  # kernels-hub download at first forward. Native sdpa needs none of that;
  # with it, rmpad's flash_attn.bert_padding dependency is moot too, so run
  # the padded path (long multi-turn seqs batch 1-2 per micro anyway).
  # Attention/memory stack for the verl08 env (error ladder of 08-11, jobs
  # 1350422/1350819/1351123/1351177 — see trainR-baseline-run memory):
  # - rmpad must STAY ON: 0.8's driver unconditionally converts worker
  #   output via no_padding_2_padding (ray_trainer.py:1279); padded worker
  #   output trips its shape assert (padding.py:131). bert_padding comes
  #   from our namespace shim.
  # - attn=sdpa: transformers reports FA2/3/4 all unavailable here (FA4-beta
  #   stub only), and its FA2 wrapper had the s_aux=None crash (venv-patched).
  #   sdpa is native torch — but it ignores cu_seqlens, so a packed rmpad row
  #   is only CORRECT with exactly one sequence per micro-batch:
  # - hence dynamic bsz OFF + micro_batch_size_per_gpu=1 everywhere. Same
  #   for GDN's linear-attention recurrence. Slower, provably right.
  # - fused kernels: log_prob OOM'd materializing fp32 logits (36k tokens x
  #   248k vocab = 38.9GB). FusedLinearForPPO (qwen3_5 torch backend)
  #   computes log_probs+entropy chunked, no logits tensor.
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
  actor_rollout_ref.rollout.tensor_model_parallel_size="${TP:-1}"
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_UTIL:-0.30}"
  actor_rollout_ref.rollout.max_model_len="${MODEL_LEN:-32768}"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$tool_config"
  actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-True}"
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN:-36000}"
  actor_rollout_ref.actor.optim.lr="${LR:-1e-6}"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF:-0.001}"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0
  # Optimizer memory: FSDP1's optimizer_offload is phase-level — it loads
  # ALL fp32 Adam states (master+m+v = 48GB for 4B) back onto the GPU for
  # the update, which is exactly where jobs 1351256 (A40, 42.9/44.7GB) and
  # 1351615 (A100, 77.9/79.4GB, OOM inside _multi_tensor_adam) died. FSDP2's
  # native CPUOffloadPolicy streams per-layer and runs the optimizer step on
  # CPU: params/grads/optimizer never sit on the GPU in full.
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.fsdp_config.strategy=fsdp2
  actor_rollout_ref.actor.fsdp_config.offload_policy=True
  # ref is forward-only: fsdp1 already forces CPUOffload for it; keep bf16.
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
  trainer.logger=['console']
  trainer.project_name='harnessaudit'
  trainer.experiment_name="$TAG"
  trainer.val_before_train=False
  trainer.test_freq=-1
  trainer.total_epochs="${EPOCHS:-3}"
  trainer.save_freq="${SAVE_FREQ:-4}"
  trainer.max_actor_ckpt_to_keep="${KEEP_CKPTS:-3}"
  trainer.default_local_dir="$RUN_DIR/checkpoints"
  trainer.resume_mode=auto
  trainer.n_gpus_per_node="${NGPU:-1}"
  trainer.nnodes=1
)

# Same launch watchdog as eval: the Ray freeze shape strikes before any GPU
# work, so kill-and-retry is free; resume_mode=auto makes retries continue
# from the last checkpoint instead of restarting epoch 0.
train_ok=0
for attempt in 1 2 3; do
  [ "$attempt" -gt 1 ] && echo "--- retry $attempt (previous launch froze or failed)"
  export RAY_TMPDIR="/tmp/ray-${JOB_ID:-manual}-train-${attempt}"
  mkdir -p "$RAY_TMPDIR"
  # One log per attempt: job 1350422's three identical rc=1 deaths were
  # undiagnosable because each retry truncated the shared log — the fatal
  # flash_attn.bert_padding traceback only survived on the final attempt.
  dlog="$RUN_DIR/logs/train${LOG_SUFFIX:-}.a${attempt}.log"
  : > "$dlog"
  setsid "$ENV_PY" -m verl.trainer.main_ppo "${args[@]}" >> "$dlog" 2>&1 &
  drv=$!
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

echo
if [ "$train_ok" -ne 1 ]; then
  echo "TRAINING FAILED (see $dlog)"
  exit 1
fi
echo "training completed. checkpoints:"
ls -d "$RUN_DIR"/checkpoints/global_step_* 2>/dev/null || echo "  (none found?)"
echo "eval a checkpoint with qsub_eval_v08.sh MODEL_PATH=<ckpt huggingface dir>"
