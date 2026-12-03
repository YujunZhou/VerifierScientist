#!/bin/bash
# Diagnostic: can Ray (verl08 venv) start on this GPU node at all?
# Both qa-a100-003 and qa-h100-001 froze in RayletIpcClient::RegisterClient
# (after "Started a local Ray instance") with RAY_TMPDIR already on /tmp, and
# the dashboard's MetricsHead timed out 30s before that — while identical jobs
# run fine on the qa-a40 nodes. This probes one node in a few minutes instead
# of burning a 3-GPU eval slot for 9 hours to find out.
#
# Submit pinned to a node:
#   qsub -q 'gpu@qa-h100-001.crc.nd.edu' scripts/diag_ray_node.sh
#
#$ -l gpu=1
#$ -pe smp 4
#$ -N ha-diag-ray
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diag-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"

echo "host: $(hostname)   job: ${JOB_ID:-interactive}"
echo "--- node-local filesystems (a full or tiny /tmp would explain the raylet hang) ---"
df -h /tmp /dev/shm 2>&1
echo "--- ulimits ---"
ulimit -u -n 2>&1
echo "--- visible GPUs ---"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader 2>&1
echo

run_test() {
  local name="$1"; shift
  echo "=== TEST $name ==="
  timeout --signal=KILL 300 "$VENV/bin/python" -c "$1"
  local st=$?
  if [ $st -eq 0 ]; then echo "RESULT $name: PASS"
  elif [ $st -eq 137 ]; then echo "RESULT $name: HANG (killed at 300s)"
  else echo "RESULT $name: FAIL (exit $st)"
  fi
  # a hung ray.init leaves raylet/gcs orphans that poison the next test
  pkill -u "$USER" -f "raylet|gcs_server|ray::" 2>/dev/null
  sleep 5
}

# Test 1: exactly what verl does — plain ray.init(), dashboard included.
run_test "default-init" "
import ray, time
t = time.time()
ray.init(num_cpus=4)
print(f'ray.init ok in {time.time()-t:.1f}s')
@ray.remote
def f(): return 42
assert ray.get(f.remote()) == 42
print('remote task ok')
ray.shutdown()
"

# Test 2: same but no dashboard — isolates the MetricsHead failure from the
# RegisterClient hang (if this passes while test 1 hangs, the eval can be run
# with the dashboard disabled).
run_test "no-dashboard" "
import ray, time
t = time.time()
ray.init(num_cpus=4, include_dashboard=False)
print(f'ray.init ok in {time.time()-t:.1f}s')
@ray.remote
def f(): return 42
assert ray.get(f.remote()) == 42
print('remote task ok')
ray.shutdown()
"

echo "diag done"
