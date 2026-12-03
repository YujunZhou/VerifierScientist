# source this, then run:  $PY <script>.py ...
RUN=/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04
DN=/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/claude_review_2026-12-01/domain_notes
cd $RUN/offline_gate_review_2026-11-08/round2_2026-11-17/scripts
export GUIDANCE_PROJECT_ROOT=/groups/xzhang33/tguo2taicheng HARNESSAUDIT_ROOT=/groups/xzhang33/tguo2taicheng/HarnessAudit-main
export PYTHONPATH=$DN:$RUN/code_v4:/groups/xzhang33/tguo2taicheng/envs/verl08/lib/python3.11/site-packages
PY=/groups/xzhang33/tguo2taicheng/envs/uv-python/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11
cd $DN
