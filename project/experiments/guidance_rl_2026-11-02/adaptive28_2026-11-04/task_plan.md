# One authorized adaptive 28-step run

Explicit user authorization: one 28-update adaptive run, total OpenAI cap $50 including historical spend. Guidance optimization after 7/14/21. User authorizes autonomous verified fixes and rescheduling; no further confirmation. Earlier review hold is superseded for this run only. No new seeds, arms, or budget increase.

1. [done] Released idle job 1675549 at user instruction; executable job 1680587 queued for four A100/H100 GPUs, 72h. READY absent until checks pass.
2. [done] Runtime/checkpoint independent review; real TorchData epoch resume fixed. Complete offline suite: 151 tests run, one GPU integration skipped, remaining pass. Final retention/PATH fixes validated; final suite154 run,153 pass,1 GPU skip.
3. [done] Freeze code_v4/config; all 720 E1 receipts independently verified, full 13302-call plan fits $50 using p95 plus margins; final inventory/preflight/approval and independent launch review passed. READY published.
4. [in_progress] Publish checked job-bound manager/task/READY. Test-0 then one real update; engineering acceptance checks gradients, rewards and full checkpoint before later steps.
5. [pending] Remaining training, calibration/optimization, final evaluation under same cap. Allocation manager retains GPU on task failure. Explicit recovery uses verified checkpoint and artifact; failures retain evidence.

## Checkpoint requirement
Shared storage. Every update publishes latest_complete.json only after complete model/optimizer/RNG/data and SHA verification. Retain 7/14/21/28 in milestones using hard links independent of rolling names. Global rolling retention two after successful publication, never deleting milestones. Sunday cluster termination must not destroy shared checkpoints; partial saves do not replace latest. Resumption requires validated exact data/model/artifact/optimizer identity.

## Research boundaries
Weak noisy judge and mechanism evidence remain limitations. First update proves engineering only, not quality. Empty aligned guidance at start; fixed predeclared selection/confirmation gates. No posthoc gate relaxation. Three prompt-optimization rounds may retain the incumbent if no candidate passes.

## Cost / runtime
API estimate includes five training stages and three optimization rounds; $50 shared hard cap includes prior ~$5.996. Cost source timestamp unchanged; 120h validity ends 2026-11-09 06:51 UTC. Queue delay consumes validity. No unlimited transport retries. Hardware 3 actor/rollout GPUs + 1 frozen worker. Budget or validation failure stops paid work with saved evidence, no automatic budget increase.
