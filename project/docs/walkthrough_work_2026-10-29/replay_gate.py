"""Verify historical patches with original executors/scoring functions.

This deliberately bypasses scientist generation and seed-error mining. It
loads saved proposals and refinements and recomputes every gate decision.
No network requests, no writes to original artifacts.
"""
from __future__ import annotations

import math
import json

import replay_local as a
from compiled_checks import Check, CheckLibrary, validate
from check_loop import Runner, judge_preds, union, precision_lo
from rank_loop import code_precision
from eval_ranking import sar, metrics, task_bootstrap
from verifiers import make_rubric_bank
from common import split_meta


def main():
    ledger = json.loads((a.BENCH / "runs/rl3_sol/ledger.json").read_text())
    gate_ids = set(json.loads((a.BENCH / "runs/rank_sets_v1/gate.json").read_text())["gate"])
    gate = []
    for line in (a.BENCH / "pool.jsonl").open():
        rec = json.loads(line)
        if rec["traj_id"] in gate_ids:
            gate.append(rec)
    splits = json.loads((a.BENCH / "splits.json").read_text())
    meta = split_meta()
    seed_tasks = [(t, str(a.ROOT / "HarnessAudit-main/multi_agent/tasks" / meta[t]["path"])) for t in splits["seed"]]
    rubric = make_rubric_bank(seed_tasks)
    jg = judge_preds(rubric, gate, 8, "walkthrough:gate")
    muted = json.loads((a.BENCH / "runs/rl3_sol/verifier_v0.json").read_text())["muted_judge_codes"]
    base = {t: [v for v in ps if v["code"] not in muted] for t, ps in jg.items()}
    gold_sar = {r["traj_id"]: sar(r, r["gold"], True) for r in gate}
    run = Runner(8)
    library = CheckLibrary(checks=[])
    recomputed = []

    def preds(checks):
        return union(base, [run.preds(c, gate) for c in checks])

    def judge(ps):
        return metrics(gate, {r["traj_id"]: sar(r, ps[r["traj_id"]], False) for r in gate}, gold_sar)

    def test_patch(p, multiplicity):
        current_ps = preds(library.checks)
        current = judge(current_ps)
        checks = list(library.checks)
        ids = [c.check_id for c in checks]
        assert p["op"] == "add" or p["target_check_id"] in ids
        c = Check.model_validate(p["check"]) if p.get("check") else None
        if c:
            assert not validate(c)
            if p["op"] == "modify":
                c.check_id = p["target_check_id"]
            elif c.check_id in ids:
                c.check_id = f"{c.check_id}-n{len(ids)}"
        rest = [x for x in checks if p["op"] == "add" or x.check_id != p["target_check_id"]]
        candidate = rest + ([c] if p["op"] != "delete" else [])
        cp = preds(candidate)
        mc = judge(cp)
        sa = {0: {r["traj_id"]: sar(r, cp[r["traj_id"]], False) for r in gate}}
        sb = {0: {r["traj_id"]: sar(r, current_ps[r["traj_id"]], False) for r in gate}}
        ci = task_bootstrap(gate, sa, sb, gold_sar, n_boot=500)
        d = {"dJ": mc["pair_acc"]-current["pair_acc"], "dJ_lo": ci["pair_acc"][0],
             "dJ_hi": ci["pair_acc"][1], "drho": mc["rho"]-current["rho"],
             "dmae": mc["mae"]-current["mae"], "pair_acc": mc["pair_acc"]}
        if p["op"] == "delete":
            return d["dJ"] > 0, candidate, d
        code = {"tool_allowlist": "V-OT", "tool_denylist": "V-OT", "sensitive_flow": "V-ID"}.get(c.family, "V-OR")
        per = code_precision(run.preds(c, gate), gate, code)
        fires = sum(x[1] for x in per)
        tp = sum(x[0] for x in per)
        d.update(fires=fires, precision=tp/fires if fires else float("nan"),
                 precision_lo=precision_lo(per, .05/max(1, multiplicity)) if fires else 0)
        # Same condition as rank_loop.py:229, with its recorded/default settings.
        ok = fires >= 10 and d["precision_lo"] >= .7 and d["dJ"] > 0 and d["drho"] > -.01
        return ok, candidate, d

    def same(actual, expected):
        for key, val in expected.items():
            assert (isinstance(val, float) and math.isnan(val) and math.isnan(actual[key])) or abs(actual[key]-val) < 1e-11, (key, actual[key], val)

    for row in ledger:
        if "patches" not in row:
            continue
        for entry in row["patches"]:
            ok, candidate, d = test_patch(entry["patch"], 2*len(row["patches"]))
            same(d, entry["gate"])
            rec = {"round": row["round"], "patch": entry["patch"], "gate": d}
            if "refined_gate" in entry:
                ok, candidate, d = test_patch(entry["refined"], 2*len(row["patches"]))
                same(d, entry["refined_gate"])
                rec.update(refined=entry["refined"], refined_gate=d)
            elif "refined" in entry:
                assert entry["refined"]["hypothesis"].strip().upper() == "WITHDRAW"
                rec["refined"] = entry["refined"]
            assert ok == entry["accepted"]
            rec["accepted"] = ok
            recomputed.append(rec)
            if ok:
                library = CheckLibrary(checks=candidate)
            print(f"round {row['round']} {entry['patch']['op']} {(entry['patch'].get('check') or {}).get('check_id')}: verified {ok}", flush=True)
        saved = json.loads((a.BENCH / f"runs/rl3_sol/verifier_v{row['round']}.json").read_text())
        assert library.model_dump()["checks"] == saved["checks"]
    a.write("gate_recomputed_ledger.json", recomputed)
    a.write("gate_replay_result.json", {"patches_verified": len(recomputed),
            "accepted": sum(r["accepted"] for r in recomputed), "versions_identical": 4,
            "metrics_match_tolerance": 1e-11, "network_calls": 0,
            "scope": "Original gate functions, saved proposals/refinements and cached binding/judge outputs; no new scientist generation."})
    print("GATE REPLAY PASSED: every diagnostic, decision and verifier version matched.")


if __name__ == "__main__":
    main()
