#!/bin/bash
# Diagnostic: does ray.init() WITHOUT num_cpus (verl's style — autodetects all
# 64 cores on a100/h100) hang on qa-a100-003 while num_cpus=4 passes in 6.8s
# (diag 1348859)? Hypothesis: worker prestart = ncpu python processes doing
# cold-NFS imports of the verl08 venv → raylet swamped → driver stuck in
# CoreWorkerProcess::Initialize (the exact 3/3 freeze shape of probe 1343767).
# If ray-auto hangs here and ray-capped passes, the fix is passing
# +ray_kwargs.ray_init.num_cpus=$NSLOTS in run_eval_v08.sh.
#
#   qsub -q 'gpu@qa-a100-003.crc.nd.edu' scripts/diag_ray_autodetect.sh
#
#$ -l gpu=1
#$ -pe smp 8
#$ -N ha-diag-rayauto
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diagauto-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"
export RAY_agent_register_timeout_ms=600000

echo "host: $(hostname)   job: ${JOB_ID:-interactive}   time: $(date +%H:%M:%S)"
taskset -cp $$ || true
python - <<'EOF'
import multiprocessing, os
print("multiprocessing.cpu_count:", multiprocessing.cpu_count())
print("sched_getaffinity:", len(os.sched_getaffinity(0)))
EOF

# prewarm as the eval does, so import cost isn't the confound for the driver
python -c "import ray, ray.dashboard.agent" 2>/dev/null || true

echo "=== ray.init() AUTODETECT, include_dashboard=False, 480s timeout ==="
timeout -s KILL 480 python - <<'EOF'
import ray, time
t = time.time()
ray.init(include_dashboard=False)
res = ray.cluster_resources()
print(f"ray.init ok in {time.time()-t:.1f}s  cluster CPUs={res.get('CPU')}")
ray.shutdown()
EOF
rc=$?
if [ $rc -eq 137 ]; then echo "RESULT ray-auto: HUNG (killed at 480s) — hypothesis CONFIRMED"
elif [ $rc -eq 0 ]; then echo "RESULT ray-auto: PASS — hypothesis REJECTED, look elsewhere"
else echo "RESULT ray-auto: exit $rc"; fi

echo "=== raylet.out tail (worker spawn count) ==="
for s in "$RAY_TMPDIR"/ray/session_*; do
  [ -d "$s/logs" ] || continue
  grep -c 'Started worker process' "$s/logs/raylet.out" 2>/dev/null | xargs echo "workers started:"
  tail -5 "$s/logs/raylet.err" 2>/dev/null
done
pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null || true
echo "diag done"
