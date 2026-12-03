#!/bin/bash
# Why does the dashboard agent still miss the driver's hardcoded 30s window
# at eval time when the 13:35 rayfix probe passed on the same node? This
# repeats the fixed-env ray.init AND, pass or fail, dumps the session's
# dashboard_agent.log / agent .err files — the one piece of evidence the
# eval's retry loop rm -rf's away.
#
#   qsub -q 'gpu@<node>' scripts/diag_agent_log.sh
#
#$ -l gpu=1
#$ -pe smp 8
#$ -N ha-diag-agent
#$ -j y
#$ -o logs/
#$ -wd /groups/xzhang33/tguo2taicheng/harnessaudit_verl
set -uo pipefail

VENV=/groups/xzhang33/tguo2taicheng/envs/verl08
source ~/.bashrc || true
export PATH="$VENV/bin:$PATH"
export TMPDIR=/groups/xzhang33/tguo2taicheng/tmp
export RAY_TMPDIR="/tmp/ray-diagagent-${JOB_ID:-manual}"
mkdir -p "$RAY_TMPDIR"
export RAY_agent_register_timeout_ms=600000

echo "host: $(hostname)   job: ${JOB_ID:-interactive}   time: $(date '+%H:%M:%S')"
echo "=== prewarm ==="
time "$VENV/bin/python" -c "import ray, ray.dashboard.agent" 2>/dev/null || true

echo "=== ray.init(num_cpus=4) timing ==="
timeout --signal=KILL 300 "$VENV/bin/python" -c "
import ray, time
t = time.time()
ray.init(num_cpus=4, include_dashboard=False)
print(f'ray.init ok in {time.time()-t:.1f}s')
ray.shutdown()
"
st=$?
[ $st -eq 0 ] && echo "RESULT agentdiag: PASS" || echo "RESULT agentdiag: $([ $st -eq 137 ] && echo HANG || echo "FAIL($st)")"

echo
echo "=== agent-related session logs (pass or fail) ==="
for sess in "$RAY_TMPDIR"/ray/session_2*; do
  [ -d "$sess/logs" ] || continue
  for lf in dashboard_agent.log agent.err agent.out raylet.err; do
    f="$sess/logs/$lf"
    [ -s "$f" ] && { echo "--- $lf (last 20) ---"; tail -20 "$f"; }
  done
done
pkill -u "$USER" -f "$RAY_TMPDIR" 2>/dev/null
echo "diag done"
