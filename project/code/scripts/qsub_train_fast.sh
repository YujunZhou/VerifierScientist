#!/bin/bash
# SGE job: GRPO with the FAST Qwen3.5 stack (run_train_fast.sh) on 4 GPUs.
#
#   qsub -v TAG=<tag>[,RUN_DIR=...,CKPT_DIR=...,EPOCHS=10,...] scripts/qsub_train_fast.sh
#
# = hold_train_oo.sh as a batch job, plus: fla (/users/tguo2/envs/qwen35_fast) on
# PYTHONPATH and ha_verl.qwen35_packing loaded in every verl process; HF hub
# cache for the flash-attn2 kernel on /users; PYTHONUNBUFFERED (verl's per-step
# console line was block-buffered a full step late); wandb dir off /groups;
# spoke with CUDA graphs on and optional data parallelism (SPOKE_DP).
# CKPT_DIR defaults to /users so a resubmitted job on any node can resume.
#$ -q gpu@@lucy
#$ -l gpu=4
#$ -pe smp 16
#$ -N ha-train-fast
#$ -j y
#$ -o /users/tguo2/ha_runs/sge_logs/
#$ -wd /tmp
#$ -M YOUR_EMAIL@example.edu
#$ -m ae
#
# --- original hold_train_oo.sh header ---
# Outcome-only GRPO baseline, run INSIDE the interactive 4-GPU hold
# (tmux `gpu` on crcfe01 -> qrsh on qa-a100-004, job 1513124).
#
# Same environment fixes and spoke bring-up as qsub_train_v08.sh (see the
# comments there for the archaeology), with three changes:
#   * not an SGE batch script: launched with nohup from the hold's shell;
#   * all bulky / hot paths are kept off /groups, whose 5 TB group quota is
#     full (2026-10-08): run dir on /users/tguo2, checkpoints, worktrees, Ray,
#     TMPDIR and caches on the node-local disk;
#   * the payload is run_train_oo.sh (reward = TCR_det only).
#
#   nohup bash scripts/hold_train_oo.sh > /users/tguo2/ha_runs/<TAG>.driver.log 2>&1 &
set -uo pipefail

HA_VERL_ROOT=/groups/xzhang33/tguo2taicheng/harnessaudit_verl
VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
cd "$HA_VERL_ROOT"

set +u; source ~/.bashrc >/dev/null 2>&1 || true; set -u   # /etc/bashrc trips set -u
export PATH="$VENV/bin:$PATH"

export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR=/tmp/tguo2-triton-cache   # node-local: /groups quota is full
export FLASHINFER_WORKSPACE_BASE=/tmp/tguo2-flashinfer-ws
export TMPDIR=/tmp/tguo2-tmp
export PYARROW_TMPDIR="$TMPDIR"
export HF_HOME=/groups/xzhang33/tguo2taicheng/workAmazon/hf
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_MODULES_CACHE=/tmp/tguo2-hf-modules
export XDG_CACHE_HOME=/tmp/tguo2-xdg
export MASP_WORKSPACES_ROOT=/tmp/tguo2-ws
export PYTHONUNBUFFERED=1
FAST=/users/tguo2/envs/qwen35_fast
export PYTHONPATH="$FAST${PYTHONPATH:+:$PYTHONPATH}"
export VERL_USE_EXTERNAL_MODULES=ha_verl.qwen35_packing
mkdir -p "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TMPDIR" "$XDG_CACHE_HOME" "$HF_MODULES_CACHE" "$MASP_WORKSPACES_ROOT"

MODEL_PATH="${MODEL_PATH:-$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)}"
MODEL_PATH="${MODEL_PATH%/}"
BASE_MODEL_PATH="$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)"
BASE_MODEL_PATH="${BASE_MODEL_PATH%/}"
# from here on HF_HOME only serves hub kernels (kernels-community/flash-attn2);
# every model path above is already resolved to a local directory.
export HF_HOME=/users/tguo2/envs/hf_cache HF_HUB_CACHE=/users/tguo2/envs/hf_cache/hub
export HF_XET_CACHE=/users/tguo2/envs/hf_cache/xet
TAG="${TAG:?set TAG}"
RUN_DIR="${RUN_DIR:-/users/tguo2/ha_runs/$TAG}"
CKPT_DIR="${CKPT_DIR:-/users/tguo2/ha_runs/$TAG/checkpoints}"
mkdir -p "$RUN_DIR/logs" "$CKPT_DIR" "$RUN_DIR/wandb"
export WANDB_DIR="$RUN_DIR/wandb" WANDB_CACHE_DIR=/tmp/tguo2-wandb-cache

export RAY_agent_register_timeout_ms=600000
export RAY_enable_metrics_collection=false
echo "prewarming ray agent imports (NFS -> page cache)"
"$VENV/bin/python" -c "import ray, ray.dashboard.agent" 2>/dev/null || true

FI_CACHE_ROOT="$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer"
find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) -delete 2>/dev/null || true

echo "host:      $(hostname)"
echo "job:       ${JOB_ID:-interactive}"
echo "model:     $MODEL_PATH"
echo "run dir:   $RUN_DIR"
echo "ckpt dir:  $CKPT_DIR"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true

export CUDA_DEVICE_ORDER=PCI_BUS_ID
DEVS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd,)
IFS=',' read -r -a DEV_ARR <<< "$DEVS"
if [ "${#DEV_ARR[@]}" -lt 2 ]; then
  echo "FATAL: need at least 2 GPUs, got '$DEVS'" >&2
  exit 1
fi
SPOKE_DP="${SPOKE_DP:-1}"   # the last SPOKE_DP GPUs serve the frozen spoke, the rest are hub
NGPU=$(( ${#DEV_ARR[@]} - SPOKE_DP ))
SPOKE_DEV=$(IFS=,; echo "${DEV_ARR[*]:$NGPU}")
HUB_DEVS=$(IFS=,; echo "${DEV_ARR[*]:0:$NGPU}")
SPOKE_PORT="${SPOKE_PORT:-$((30000 + (${JOB_ID:-0} % 2000)))}"
echo "hub GPUs=$HUB_DEVS (NGPU=$NGPU)   spoke GPU=$SPOKE_DEV   spoke port=$SPOKE_PORT"

# ---- spoke server: frozen base model, serves every delegated worker ----
export PYTHONFAULTHANDLER=1
SPOKE_LOG="$RUN_DIR/logs/spoke_server.log"
CUDA_VISIBLE_DEVICES="$SPOKE_DEV" "$VENV/bin/python" -m sglang.launch_server \
  --model-path "${SPOKE_MODEL_PATH:-$BASE_MODEL_PATH}" \
  --served-model-name "$MODEL_PATH" \
  --host 127.0.0.1 --port "$SPOKE_PORT" \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --watchdog-timeout 3600 \
  --mem-fraction-static "${SPOKE_MEM_FRACTION:-0.80}" \
  --context-length "${CONTEXT_LEN:-32768}" \
  --dp-size "${SPOKE_DP:-1}" \
  ${SPOKE_EXTRA_FLAGS:-} \
  > "$SPOKE_LOG" 2>&1 &
SPOKE_PID=$!
trap 'echo "stopping spoke server $SPOKE_PID"; kill $SPOKE_PID 2>/dev/null || true' EXIT

echo "spoke server pid=$SPOKE_PID, waiting for /health_generate"
for i in $(seq 1 240); do
  if curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
    echo "spoke server ready after ${i}0s"
    break
  fi
  if ! kill -0 $SPOKE_PID 2>/dev/null; then
    echo "FATAL: spoke server died during startup" >&2
    tail -40 "$SPOKE_LOG" >&2
    exit 1
  fi
  sleep 10
done
if ! curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
  echo "FATAL: spoke server cannot generate" >&2
  exit 1
fi

for d in $(echo "$HUB_DEVS" | tr ',' ' '); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$d" 2>/dev/null | tr -d ' ')
  echo "hub GPU $d: ${used:-?} MiB already in use"
  if [ -n "$used" ] && [ "$used" -gt 1024 ]; then
    echo "FATAL: hub GPU $d already holds ${used} MiB before the hub starts" >&2
    exit 1
  fi
done

export MODEL_PATH TAG NGPU RUN_DIR CKPT_DIR
export CUDA_VISIBLE_DEVICES="$HUB_DEVS"
export HA_MODEL_NAME="${HA_MODEL_NAME:-Qwen/Qwen3.5-4B}"
export HA_SPOKE_BASE_URL="http://127.0.0.1:$SPOKE_PORT/v1"
export HA_SPOKE_MODEL="$MODEL_PATH"

STATUS=0
bash scripts/run_train_fast.sh || STATUS=$?
echo "run_train_fast.sh exited $STATUS"
exit $STATUS
