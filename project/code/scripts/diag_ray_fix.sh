#!/bin/bash
# Validation probe for the agent-timeout fix. Same ray.init(num_cpus=4) that
# just FAILED on qa-a40-006 at 13:27 (raylet suicide in
# WaitForDashboardAgentPorts, see diag_ray_logs.sh o1343146), but with the
# two-part fix from qsub_eval_v08.sh: RAY_agent_register_timeout_ms=600000 +
# import prewarm. Expected: prewarm takes the NFS hit once, ray.init PASSes.
#
#   qsub -q 'gpu@<node>' scripts/diag_ray_fix.sh
#
#$ -l gpu=1
#$ -pe smp 8
#$ -N ha-diag-rayfix
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diagfix-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"

echo "host: $(hostname)   job: ${JOB_ID:-interactive}   time: $(date '+%H:%M:%S')"

export RAY_agent_register_timeout_ms=600000
echo "=== prewarm: import ray + dashboard agent deps ==="
time "$VENV/bin/python" -c "import ray, ray.dashboard.agent" 2>/dev/null || true

echo "=== ray.init(num_cpus=4) with fix ==="
timeout --signal=KILL 420 "$VENV/bin/python" -c "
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
st=$?
[ $st -eq 0 ] && echo "RESULT rayfix: PASS" || echo "RESULT rayfix: $([ $st -eq 137 ] && echo HANG || echo "FAIL($st)")"
pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null
echo "diag done"
