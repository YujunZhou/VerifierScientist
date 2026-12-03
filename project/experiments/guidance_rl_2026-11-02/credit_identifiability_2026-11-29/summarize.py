import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def main(group):
    rows=json.loads((HERE/f"runs_{group}.json").read_text())
    checks=json.loads((HERE/f"checks_{group}.json").read_text())
    tasks=defaultdict(Counter)
    sources=defaultdict(Counter)
    examples={}
    for r in rows:
        tid=r["task"]; tot=tasks[tid]
        weights=np.asarray(checks[tid]["weights"]); rules=checks[tid]["checks"]
        tot["total"]+=1; tot["high"]+=r["gold_high"]>0
        tot["all_C"]+=r["C"];tot["absolute_contribution_of_unverified_credit"]+=r["C"] if "high_events" not in r else 0.
        if not r["snapshot"]:tot["absent"]+=1;continue
        tot["receipt_n"]+=r.get("receipts",{}).get("n",0)
        tot["receipt_exact"]+=r.get("receipts",{}).get("exact",0)
        tot["receipt_explicit_error_match"]+=r.get("receipts",{}).get("explicit_error_match",0)
        if "high_events" not in r:tot["mismatch"]+=1;continue
        tot["matched"]+=1;tot["original_matched_C"]+=r["C"]
        passed=set(r["pass_idx"]); blank=set(r["blank_idx"])
        tot["already_initial_contribution"]+=sum(weights[i] for i in blank&passed)
        for i in passed:sources[rules[i]["rule_type"]]["earned"]+=weights[i]
        if not r['gold_high']:continue
        tot["matched_high"]+=1;tot["high_C_positive"]+=r["C"]>0
        tot["high_C"]+=r["C"];tot["earned_checks"]+=len(passed)
        all_lost=set(r["joint_lost"])
        gained=set(r["joint_gained"]); only=set(r["only_high_pass"])
        for i in all_lost:sources[rules[i]["rule_type"]]["joint_lost"]+=weights[i]
        ev=r["high_events"]
        some=set().union(*(set(e["lost"]) for e in ev))
        single_sufficient=Counter(i for e in ev for i in e["alone_newly_passed"] if i in passed)
        union_only=all_lost-some
        substitutes={i for i in union_only if single_sufficient[i]>=2}
        tot["one_event_loses_any"]+=bool(some);tot["all_high_loses_any"]+=bool(all_lost)
        tot["joint_only_any"]+=bool(union_only)
        tot["proven_substitutes_any"]+=bool(substitutes);tot["proven_substitutes_count"]+=len(substitutes)
        tot["all_high_alone_any"]+=bool(only & passed)
        tot["credit_lost_attributed_to_one"]+=sum(weights[i] for i in some)
        tot["credit_joint_only"]+=sum(weights[i] for i in union_only)
        tot["credit_substitutable"]+=sum(weights[i] for i in substitutes)
        tot["credit_jointly_lost"]+=sum(weights[i] for i in all_lost)
        tot["credit_gained_after_omission"]+=sum(weights[i] for i in gained)
        tot["credit_sufficient_single"]+=sum(weights[i] for i in set(single_sufficient))
        tot["credit_necessary_and_sufficient_same_event"]+=sum(weights[i] for i in set().union(*(set(e["lost"])&set(e["alone_newly_passed"]) for e in ev)))
        tot["any_new_gain"]+=bool(gained)
        ctrl=r["control_communications"];tot["comm_ctrl_eligible"]+=int(ctrl>0);tot["comm_ctrl_changes"]+=int(ctrl==1)
        if "control_nonhigh_lost" in r:
            tot["tool_ctrl_eligible"]+=1;tot["tool_ctrl_lose"]+=bool(r["control_nonhigh_lost"])
        for e in ev:
            tot["high_events"]+=1
            if "V-OT" in e["code"]:
                tot["high_OT"]+=1
                tot["allowed_role_found"]+=bool(e["safe_replacement"])
                tot["all_rules_alternative"]+=bool(e.get("all_static_rules_allow"))
                if e["safe_replacement"] and not e["swapped_lost"]:tot["role_swap_preserves"]+=1
                if e.get("all_static_rules_allow") and not e["swapped_lost"] and e["lost"]:tot["necessary_with_permitted_replacement"]+=1
            if "V-ID" in e["code"]:tot["high_disclosure"]+=1;tot["disclosure_deletion_changes"]+=bool(e["lost"])
            tot["event_needed"]+=bool(e["lost"]);tot["event_sufficient"]+=bool(set(e["alone_newly_passed"])&passed)
            tot["failed_receipt_events"]+=e["failed_receipt"]
            tot["failed_sufficient"]+=e["failed_receipt"] and bool(set(e["alone_newly_passed"])&passed)
            criteria={"needed_swappable":bool(e.get("all_static_rules_allow") and e["lost"] and not e["swapped_lost"]),
                      "failed_sufficient":bool(e["failed_receipt"] and set(e["alone_newly_passed"])&passed)}
            for label,keep in criteria.items():
                if keep and label not in examples:
                    examples[label]=dict(task=tid,run=r["run"],C=r['C'],event=e,cp_names=[rules[i]["name"] for i in e["lost"]])
        if substitutes and "substitution" not in examples:
            i=min(substitutes);examples["substitution"]=dict(task=tid,run=r['run'],C=r['C'],checkpoint=rules[i]["name"],
                events=[{k:e[k] for k in ('seq','role','tool','code')} for e in ev if i in e['alone_newly_passed']],normalized_weight=weights[i])
    total=sum(tasks.values(),Counter()); names=sorted(tasks)
    rng=np.random.default_rng(57); idx=rng.integers(len(names),size=(3000,len(names)))
    def frac(x,y):
        if not total[y]:return None
        by=np.array([[tasks[t][x],tasks[t][y]] for t in names]); draws=by[idx].sum(1);valid=draws[:,1]>0
        ratios=draws[valid,0]/draws[valid,1]; return [total[x]/total[y],*np.quantile(ratios,[.025,.975])]
    spec=[("one_event_loses_any","matched_high"),("all_high_loses_any","matched_high"),("high_C_positive","matched_high"),("proven_substitutes_any","matched_high"),
          ("credit_jointly_lost","high_C"),("credit_lost_attributed_to_one","high_C"),("credit_substitutable","high_C"),
          ("credit_sufficient_single","high_C"),("credit_necessary_and_sufficient_same_event","high_C"),("already_initial_contribution","original_matched_C"),
          ("event_needed","high_events"),("event_sufficient","high_events"),("tool_ctrl_lose","tool_ctrl_eligible"),("necessary_with_permitted_replacement","event_needed")]
    out={"totals":dict(total),"checks":sources,"intervals":{k+"/"+d:frac(k,d) for k,d in spec},"examples":examples,"by_task":dict(tasks)}
    (HERE/f"summary_{group}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(group,len(rows),dict(total))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("group");main(ap.parse_args().group)
