"""Replay historical scientist artifacts through the original gate code.

Cache misses fail closed. Source datasets/caches are read only; all replay
versions, reconstructed scientist prompts and logs are written here.
--recorded-patches explicitly supplies proposals/refinements from the original
ledger; this verifies gate execution, not new scientist generation.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import replay_local as audit

import llm
import rank_loop

audit.requests.clear()
replay_root = audit.WORK / "cached_loop"
sets = replay_root / "runs/rank_sets_v1"
sets.mkdir(parents=True, exist_ok=True)
for name in ["gate.json", "eval_sets.json"]:
    shutil.copyfile(audit.BENCH / "runs/rank_sets_v1" / name, sets / name)
shutil.copyfile(audit.BENCH / "splits.json", replay_root / "splits.json")
pool = replay_root / "pool.jsonl"
if not pool.exists():
    pool.symlink_to(audit.BENCH / "pool.jsonl")
rank_loop.OUT_ROOT = replay_root
llm.LEDGER = audit.BENCH / "ledger.jsonl"
cache_misses = []
seen = set()
recorded_mode = "--recorded-patches" in sys.argv
source_ledger = json.loads((audit.BENCH / "runs/rl3_sol/ledger.json").read_text())
proposals = [[e["patch"] for e in row["patches"]] for row in source_ledger
             if isinstance(row.get("round"), int) and row["round"] > 0]
refinements = [e["refined"] for row in source_ledger for e in row.get("patches", []) if "refined" in e]
artifact_injections = []


def strict_replay(key, instructions, user, schema, model, tag, budget, retries):
    if recorded_mode and schema.__name__ in ["CheckProposal", "CheckPatch"]:
        saved_output = {"patches": proposals.pop(0)} if schema.__name__ == "CheckProposal" else refinements.pop(0)
        artifact_injections.append({"key": key, "schema": schema.__name__, "tag": tag,
                                    "instructions": instructions, "input": user, "output": saved_output,
                                    "source": "original ledger, not a matching prompt cache"})
        return schema.model_validate(saved_output)
    path = audit.BENCH / "cache" / key[:2] / f"{key}.json"
    if not path.is_file():
        cache_misses.append({"key": key, "schema": schema.__name__, "tag": tag})
        raise audit.CacheMiss(f"No original model output for {tag}: {key}")
    saved = json.loads(path.read_text())
    if schema.__name__ in ["CheckLibrary", "CheckProposal", "CheckPatch"] and key not in seen:
        seen.add(key)
        audit.requests.append({"key": key, "schema": schema.__name__, "model": model,
                               "tag": tag, "instructions": instructions, "input": user,
                               "output": saved["output"], "cache_path": str(path.relative_to(audit.ROOT))})
    return schema.model_validate_json(saved["output"])


llm._call = strict_replay
sys.argv = ["rank_loop.py", "--name", "replayed", "--sets", "rank_sets_v1"]
try:
    rank_loop.main()
finally:
    audit.write("scientist_reconstructed_requests.json", audit.requests)
    audit.write("scientist_cache_misses.json", cache_misses)
    audit.write("scientist_recorded_artifact_inputs.json", artifact_injections)

assert not cache_misses, "Some cached model results were unavailable."
for k in range(4):
    actual = json.loads((replay_root / f"runs/replayed/verifier_v{k}.json").read_text())
    expected = json.loads((audit.BENCH / f"runs/rl3_sol/verifier_v{k}.json").read_text())
    assert actual == expected, f"Version {k} differs from the original."
original = json.loads((audit.BENCH / "runs/rl3_sol/ledger.json").read_text())
replayed = json.loads((replay_root / "runs/replayed/ledger.json").read_text())


def accepted(d):
    return [[x["accepted"] for x in r["patches"]] for r in d if "patches" in r]


assert accepted(original) == accepted(replayed)
audit.write("scientist_replay_result.json", {"versions_identical": 4,
            "all_accept_reject_decisions_identical": True, "cache_misses": len(cache_misses),
            "network_calls": 0, "scientist_requests_reconstructed": len(audit.requests),
            "mode": "recorded proposals/refinements" if recorded_mode else "strict cache",
            "recorded_artifact_injections": len(artifact_injections),
            "limit": "Historical artifacts replayed; this does not regenerate scientist proposals."})
print("HISTORICAL-ARTIFACT REPLAY PASSED: four verifier versions and every gate decision match.")
