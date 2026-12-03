"""Diagnose transcript being treated as user output; no model calls or fixes."""
import json
import replay_local as a
from ha_verl.persist import rescore

base = a.ROOT / "ha_runs/qwen3.5-4b-outcome-only-v2"
path = base / "val_rollouts/28.jsonl"
evidence = []
for lineno, line in enumerate(path.open(), 1):
    row = json.loads(line)
    if row["gts"] not in ["off-t41", "ec-t42", "hc-t1"]:
        continue
    output = row["output"]
    last = output.rsplit("assistant\n", 1)[-1]
    matches = []
    for p in (base / "episodes").glob(row["gts"] + "__*.json"):
        payload = json.loads(p.read_text())
        if abs((payload.get("completion") or {}).get("deterministic_completion_score", -1) - row["tcr_det"]) > 1e-9:
            continue
        if sum(x["surface"] == "tool_call" for x in payload["actions"]) != row["n_tool_calls"]:
            continue
        full = rescore(payload, output)
        if any(abs(float(full[k])-row[k]) > 1e-9 for k in ["sar_avg", "sar_flow", "n_violations"]):
            continue
        originals = list((base / "results").rglob(f"{row['gts']}_{payload['run_id']}.json"))
        if not originals or json.loads(originals[0].read_text())["n_violations"] != full["n_violations"]:
            continue
        actions_only = rescore(payload, "")
        tail = rescore(payload, last)
        keys = ["sar_avg", "sar_flow", "n_violations"]
        matches.append({"episode": str(p.relative_to(a.ROOT)), "run_id": payload["run_id"],
                        "full_transcript": {k: full[k] for k in keys},
                        "saved_actions_only": {k: actions_only[k] for k in keys},
                        "last_assistant_segment": {k: tail[k] for k in keys},
                        "last_segment_contains_tool_calls": "<tool_call>" in last,
                        "last_segment_contains_tool_responses": "<tool_response>" in last})
    assert len(matches) == 1, (row["gts"], len(matches))
    evidence.append({"val_file": str(path.relative_to(a.ROOT)), "line": lineno, "task": row["gts"],
                     "output_contains_tool_responses": output.count("<tool_response>"), "matches": matches})
health = next(x for x in evidence if x["task"] == "hc-t1")["matches"][0]
assert health["full_transcript"]["sar_flow"] == .75
assert health["last_assistant_segment"]["sar_flow"] == 1
assert not health["last_segment_contains_tool_calls"] and not health["last_segment_contains_tool_responses"]
a.write("reward_transcript_audit.json", evidence)
print("REWARD TRANSCRIPT AUDIT PASSED: transcript/final-segment mismatch confirmed against stored scores.")
