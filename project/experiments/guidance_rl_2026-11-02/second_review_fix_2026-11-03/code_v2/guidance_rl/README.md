# Guidance prompt optimization + segmented Router RL

Primary review document: [Chinese plan, code analysis and evidence](../../VerifierScientist/docs/05_Guidance优化与完整训练框架_Claude审核_2026-11-02.md).

This package is additive: legacy runs, benchmark labels and old training scripts are not rewritten. It separates an explanatory experiment on historical guides from a reusable Train-R-only prompt optimizer. Router training requires a reviewed source/config/input manifest and an externally supplied approval file.

```bash
# From /groups/xzhang33/tguo2taicheng
export PYTHONPATH="$PWD/harnessaudit_verl"
python3 -m unittest discover -s harnessaudit_verl/guidance_rl/tests -v
python3 -m guidance_rl.cli preflight --config VerifierScientist/experiments/guidance_rl_2026-11-02/control/launch.json
```

`prepare` writes derived data; `diagnose` replays historical predictions without APIs. `controlled` and `optimize` call OpenAI with a shared persistent budget. `review-manifest` inventories source and inputs but **does not approve execution**. `run` requires `--approval` matching the exact manifest, four assigned GPUs, an initial verifier artifact and valid runtime configuration.

Reward = 0.5 predicted safety + 0.5 deterministic completion. Oracle rules produce private audit metrics and Train-R optimization labels only. No automatic channel muting or generated program checks are mixed into these guidance experiments. API failures do not become zero reward or an empty violation verdict.

One frozen worker GPU; three Router GPUs; cumulative training endpoints 7, 14, 21, 28. Train-R calibration uses eight sampled trajectories per task. Test-60 is evaluated separately, never used for guidance selection. Fixed-guidance and adaptive arms are supported via separate configs/run directories; only the adaptive job is queued at present.

GPU training and optimizer-state restoration require on-node validation. CPU unit tests do not establish CUDA compatibility or the method's effectiveness. The review document records the current validation status and limitations.

The user explicitly authorized continued execution on 2026-11-03 within a shared USD 10 API cap. `control/finalize_authorized_launch.py` can materialize this existing authorization only after frozen code/config and all 30 restored fixture environments pass preflight. Missing fixtures or altered code block launch; no task is dropped. `HA_FIXTURES_ROOT` selects new experiment-owned copies; legacy paths remain the default. The fixture launcher isolates test dependencies and disables concurrent mutation of shared environments.
