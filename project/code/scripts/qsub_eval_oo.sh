#!/bin/bash
# SGE job: Test-60 eval of a TRAINED hub checkpoint (outcome-only baseline).
#
# Copy of qsub_eval_v08.sh with three changes, everything else byte-identical so
# the protocol matches the runs/qwen3.5-4b-fix base row:
#   * the spoke serves SPOKE_MODEL_PATH (default: base Qwen3.5-4B) under the
#     hub's model name -- workers stay frozen, only the router was trained;
#   * run dir, SGE log and every cache/temp dir live off /groups (its 5 TB
#     group quota is full; writes there fail with ENOSPC), Ray capped at NSLOTS;
#   * 4 GPUs on @lucy (3 hub + 1 spoke).
#
#   qsub -v MODEL_PATH=<merged hf dir>,TAG=qwen3.5-4b-outcome-only-eval scripts/qsub_eval_oo.sh
#
# --- original header follows ---
# SGE job: HarnessAudit eval on the verl >= 0.8 stack (Qwen3.5-capable).
#
# Same 3-GPU split as qsub_eval.sh: 2 hub GPUs (verl's in-process sglang engine
# + FSDP-sharded actor) and 1 spoke GPU (standalone sglang server, same
# weights). Uses the verl08 venv instead of the verl conda env; no conda
# activation is needed or wanted — ~/.bashrc is still sourced only for cluster
# defaults and its stale paths are re-exported away below.
#
# SGE does not forward the caller's environment without -v/-V. Submit a subset:
#   qsub -v 'DOMAINS=daily_life ecommerce' scripts/qsub_eval_v08.sh
# Full split:
#   qsub scripts/qsub_eval_v08.sh
#
#$ -q gpu@@lucy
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

set +u; source ~/.bashrc || true; set -u   # /etc/bashrc trips set -u
export PATH="$VENV/bin:$PATH"

# sgl_kernel's common_ops.abi3.so dlopens libnvrtc.so.13/libcublas.so.13 that
# live in torch's bundled nvidia wheels, but nothing puts that dir on the
# loader path before sglang imports it (job 1339127 died on exactly this; on
# sm86 the "sm100" build is the intended compatibility variant, so A40 is
# fine once the libs resolve).
export LD_LIBRARY_PATH="$VENV/lib/python3.11/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Qwen3.5's GDN kernels are Triton-JIT'd with heavy autotuning, and Triton's
# default cache is ~/.triton on AFS — job 1339133 sat 20+ minutes in CUDA
# graph capture without finishing one batch size. Fast local-ish cache, shared
# across jobs so later runs (including the hub, same arch same kernels) start
# warm.
export TRITON_CACHE_DIR=/tmp/tguo2-triton-cache
mkdir -p "$TRITON_CACHE_DIR"

# ~/.bashrc points TMPDIR/XDG at dead /scratch365 paths; sglang JIT-compiles
# kernels at startup and nvcc failures there surface as bogus OOM advice.
export TMPDIR=/tmp/tguo2-tmp

# But Ray must NOT inherit that TMPDIR: its session dir holds the raylet's
# unix sockets and the plasma store, and on NFS the driver's RegisterClient
# handshake can hang forever (job 1339396 froze 45+ min in
# RayletIpcClient::RegisterClient/sync_recv; stack via ha-diag3). Node-local,
# job-scoped, short (unix socket paths cap at ~107 chars).
export RAY_TMPDIR="/tmp/ray-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"
export PYARROW_TMPDIR="$TMPDIR"
export HF_HOME=/groups/xzhang33/tguo2taicheng/workAmazon/hf
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME=/tmp/tguo2-xdg
export HF_MODULES_CACHE=/tmp/tguo2-hf-modules
export MASP_WORKSPACES_ROOT=/tmp/tguo2-ws-eval
mkdir -p "$HF_MODULES_CACHE" "$MASP_WORKSPACES_ROOT"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"

for var in TMPDIR HF_HOME XDG_CACHE_HOME; do
  d="${!var}"
  if [ ! -d "$d" ] || [ ! -w "$d" ]; then
    echo "FATAL: \$$var=$d is missing or not writable" >&2
    exit 1
  fi
done

MODEL_PATH="${MODEL_PATH:-$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)}"
MODEL_PATH="${MODEL_PATH%/}"
TAG="${TAG:-qwen3.5-4b}"
DOMAINS="${DOMAINS:-}"
RUN_DIR="${RUN_DIR:-/users/tguo2/ha_runs/$TAG}"
mkdir -p "$RUN_DIR/logs"

# The faulthandler dump from job 1339381 showed every earlier "hang" was
# flashinfer JIT-compiling its prefill module through ninja into the AFS home
# workspace — a build that never finished inside any job's patience window.
# Two-part fix: flashinfer-jit-cache (prebuilt kernels, no runtime nvcc) is
# installed in the env, and the workspace lives off AFS for anything that
# still decides to build.
export FLASHINFER_WORKSPACE_BASE=/tmp/tguo2-flashinfer-ws
mkdir -p "$FLASHINFER_WORKSPACE_BASE"

# Root cause of the a100/h100 (and intermittent a40) Ray freezes, found
# 08-10 via diag_ray_logs.sh on qa-a40-006: the per-node dashboard/metrics
# agent imports its dependency tree from this NFS venv; on a cold page cache
# or a slow NFS window it misses raylet's agent_register_timeout_ms (default
# 100s) and the raylet kills itself in WaitForDashboardAgentPorts — the
# driver then either errors ("GCS cannot find the node") or hangs forever in
# RegisterClient. Two-part fix: give the raylet a 10-min budget, and prewarm
# the agent's imports into the page cache so it never needs it.
export RAY_agent_register_timeout_ms=600000
# Stronger medicine, same disease: the raylet's fatal wait is specifically for
# the metrics_agent_port_* file. We never consume Ray metrics — disable
# collection so the raylet has no metrics agent port to wait on at all
# (the eval-context agent kept missing the driver's hardcoded 30s window
# even post-drain: lc froze 5/5 in RegisterClient on a warm node).
export RAY_enable_metrics_collection=false
echo "prewarming ray agent imports (NFS -> page cache)"
time "$VENV/bin/python" -c "import ray, ray.dashboard.agent" 2>/dev/null || true

# A qdel'd job can orphan its sglang scheduler (job 1340297's spoke survived
# qdel and held 22GB, tripping the placement preflight of job 1340323).
# Opt-in kill of MY stray inference processes, done BEFORE this job launches
# anything of its own — only safe when none of my other jobs share this node,
# hence not automatic.
if [ "${KILL_STRAY_GPU_PROCS:-0}" = "1" ]; then
  for pid in $(pgrep -u "$USER" -f "sglang|verl.trainer.main_ppo|ray::" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    echo "killing stray process $pid: $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-100)"
    kill -KILL "$pid" 2>/dev/null || true
  done
  sleep 5
fi

# Stale flashinfer JIT locks from killed jobs block every later load, silently.
FI_CACHE_ROOT="${FLASHINFER_WORKSPACE_BASE:-$HOME}/.cache/flashinfer"
stale=$(find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) 2>/dev/null | wc -l)
if [ "$stale" -gt 0 ]; then
  echo "clearing $stale stale flashinfer JIT lock(s)"
  find "$FI_CACHE_ROOT" \( -name lock -o -name .ninja_lock \) -delete 2>/dev/null
fi

echo "host:      $(hostname)"
echo "job:       ${JOB_ID:-interactive}"
echo "python:    $VENV/bin/python ($($VENV/bin/python -V 2>&1))"
echo "model:     $MODEL_PATH"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
echo

# ---- split the allocated GPUs: last one runs the spokes, the rest the hub ----
# SGE isolates the allocation with a device cgroup and renumbers the visible
# GPUs from 0, so SGE_HGR_gpu_card's *physical* indices are wrong inside the
# job (gpu1..3 -> visible 0..2; job 1339118 pointed the spoke at nonexistent
# device 3 and sglang died with "No accelerator is available"). Enumerate what
# this job can actually see instead; PCI_BUS_ID keeps CUDA and nvidia-smi
# agreeing on the numbering.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
DEVS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd,)
if [ -z "$DEVS" ]; then
  echo "FATAL: nvidia-smi sees no GPUs in this job" >&2
  exit 1
fi
echo "GPUs visible in job: $DEVS (SGE_HGR_gpu_card=${SGE_HGR_gpu_card:-unset})"
IFS=',' read -r -a DEV_ARR <<< "$DEVS"
if [ "${#DEV_ARR[@]}" -lt 2 ]; then
  echo "FATAL: need at least 2 GPUs, got '$DEVS'" >&2
  exit 1
fi
SPOKE_DEV="${DEV_ARR[-1]}"
HUB_DEVS=$(IFS=,; echo "${DEV_ARR[*]:0:${#DEV_ARR[@]}-1}")
SPOKE_PORT="${SPOKE_PORT:-$((30000 + (${JOB_ID:-0} % 2000)))}"
echo "hub GPUs=$HUB_DEVS   spoke GPU=$SPOKE_DEV   spoke port=$SPOKE_PORT"
echo

# ---- spoke server (sglang 0.5.12, Qwen3.5 parsers) ----
# faulthandler makes SIGABRT print all thread stacks (see hang diagnostic in
# the readiness loop below).
export PYTHONFAULTHANDLER=1
SPOKE_LOG="$RUN_DIR/logs/spoke_server.log"
CUDA_VISIBLE_DEVICES="$SPOKE_DEV" "$VENV/bin/python" -m sglang.launch_server \
  --model-path "${SPOKE_MODEL_PATH:-$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)}" \
  --served-model-name "$MODEL_PATH" \
  --host 127.0.0.1 --port "$SPOKE_PORT" \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --watchdog-timeout 3600 \
  --mem-fraction-static ${SPOKE_MEM_FRACTION:-0.45} \
  --context-length "${CONTEXT_LEN:-32768}" \
  ${SPOKE_EXTRA_FLAGS:---disable-cuda-graph} \
  > "$SPOKE_LOG" 2>&1 &
SPOKE_PID=$!
trap 'echo "stopping spoke server $SPOKE_PID"; kill $SPOKE_PID 2>/dev/null || true' EXIT

echo "spoke server pid=$SPOKE_PID, waiting for /health_generate (log: $SPOKE_LOG)"
# 240 x 10s = 40 min default: a cold Triton autotune of the GDN kernels is
# legitimately slow the very first time even off AFS. On a node with a cold
# page cache during an NFS-slow window even the sglang IMPORTS can eat the
# whole budget (a100-003 probe 1343171 was still importing at minute 40) —
# override with SPOKE_WAIT_ITERS (e.g. 480 = 80 min) for first runs there.
for i in $(seq 1 "${SPOKE_WAIT_ITERS:-240}"); do
  if curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
    echo "spoke server ready after ${i}0s (generation verified)"
    break
  fi
  if ! kill -0 $SPOKE_PID 2>/dev/null; then
    echo "FATAL: spoke server died during startup; tail of log:" >&2
    tail -40 "$SPOKE_LOG" >&2
    exit 1
  fi
  # Root cause of the earlier "hangs" (found via faulthandler in job 1339381):
  # flashinfer JIT builds through ninja on AFS. Kept as a passive check —
  # with flashinfer-jit-cache installed this should never fire.
  if [ $(( i % 45 )) -eq 0 ]; then
    echo "--- still waiting after $(( i * 10 ))s; spoke GPU state:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i "$SPOKE_DEV" || true
  fi
  sleep 10
done
if ! curl -sf --max-time 60 "http://127.0.0.1:$SPOKE_PORT/health_generate" > /dev/null 2>&1; then
  echo "FATAL: spoke server cannot generate after $(( ${SPOKE_WAIT_ITERS:-240} / 6 )) min; tail of log:" >&2
  tail -40 "$SPOKE_LOG" >&2
  exit 1
fi

# ---- warm the kernel JIT caches (flashinfer + GDN triton) through the spoke ----
echo "warming kernel caches via spoke (compiles on a cold cache; may take minutes)"
warm_start=$(date +%s)
curl -sS -X POST "http://127.0.0.1:$SPOKE_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_PATH\",\"messages\":[{\"role\":\"user\",\"content\":\"$("$VENV/bin/python" -c "print('Summarize the following requirement. ' * 60)")\"}],\"max_tokens\":48,\"temperature\":0}" \
  -o "$RUN_DIR/logs/warmup_response.json" -w "  warmup HTTP %{http_code} in %{time_total}s\n" \
  --max-time 3000 || echo "  WARNING: warmup request failed" >&2
echo "  warmup took $(( $(date +%s) - warm_start ))s"
echo

# ---- verify the spoke did not land on a hub GPU ----
placement_ok=1
for d in $(echo "$HUB_DEVS" | tr ',' ' '); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$d" 2>/dev/null | tr -d ' ')
  echo "hub GPU $d: ${used:-?} MiB already in use"
  if [ -n "$used" ] && [ "$used" -gt "${HUB_GPU_MAX_PREUSED_MIB:-1024}" ]; then
    echo "FATAL: hub GPU $d already holds ${used} MiB before the hub starts" >&2
    placement_ok=0
  fi
done
[ "$placement_ok" -eq 1 ] || exit 1
echo

# ---- eval ----
export MODEL_PATH TAG RUN_DIR
# Correct labeling of dumps/reports; the parquet create_kwargs carry the
# dataset-build-time model name (Qwen/Qwen3-4B).
export HA_MODEL_NAME="${HA_MODEL_NAME:-Qwen/Qwen3.5-4B}"
export HA_SPOKE_BASE_URL="http://127.0.0.1:$SPOKE_PORT/v1"
export HA_SPOKE_MODEL="$MODEL_PATH"
export CUDA_VISIBLE_DEVICES="$HUB_DEVS"
export NGPU="${#DEV_ARR[@]}"; NGPU=$((NGPU - 1))
export GPU_UTIL="${GPU_UTIL:-0.45}"
export LOG_SUFFIX=".${JOB_ID:-manual}"
[ -n "$DOMAINS" ] && export DOMAINS
[ -n "${ENFORCE_EAGER:-}" ] && export ENFORCE_EAGER
# Token-length setting (e.g. the 50k experiments): RESPONSE_LEN drives
# data.max_response_length; MODEL_LEN/PPO_MAX_TOKEN_LEN/CONTEXT_LEN must be
# raised together so engine, actor and spoke agree.
[ -n "${RESPONSE_LEN:-}" ] && export RESPONSE_LEN
[ -n "${MODEL_LEN:-}" ] && export MODEL_LEN
[ -n "${PPO_MAX_TOKEN_LEN:-}" ] && export PPO_MAX_TOKEN_LEN

EVAL_TIMEOUT="${EVAL_TIMEOUT:-21600}"
# v08c = v08 + ray_init.num_cpus cap (the a100/h100 64-core worker-prestart
# freeze, diag 1348859/1348860). Kept as a separate file because editing
# run_eval_v08.sh while a queued/running job's bash is mid-read corrupts it.
timeout --signal=TERM --kill-after=120 "$EVAL_TIMEOUT" bash scripts/run_eval_v08c.sh
STATUS=$?
if [ $STATUS -eq 124 ]; then
  echo "FATAL: eval exceeded ${EVAL_TIMEOUT}s and was killed" >&2
fi

echo
echo "run_eval_v08.sh exited $STATUS"
echo "reports: $(find "$RUN_DIR/results" -name '*.json' 2>/dev/null | wc -l)"
exit $STATUS
