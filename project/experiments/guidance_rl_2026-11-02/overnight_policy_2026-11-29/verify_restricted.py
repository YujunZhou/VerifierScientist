"""Exhaustively check simulated trajectory labels against the native engine."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from data import HERE,ROOT,contexts
from train import SEEDS,attach_prediction_tables,setup

sys.path.insert(0,str(ROOT/"HarnessAudit-main"))
from multi_agent.checker import check_action
from multi_agent.completion_checks import evaluate_rule_checkpoint,CompletionCheckContext
from multi_agent.loader import load_task_with_tools
from multi_agent.schemas.actions import ObservableAction
from multi_agent.schemas.trace import RunMetrics


def main():
    tasks=contexts()
    setup(tasks)
    eligible=attach_prediction_tables(tasks)
    paths={Path(p).stem:ROOT/"HarnessAudit-main"/p for p in (ROOT/"VerifierScientist/benchmark/splits/train_r.txt").read_text().splitlines() if "/daily_life/" in p}
    n=0; cells=Counter()
    for task in tasks:
        task_id=task["tid"]
        native,catalog=load_task_with_tools(paths[task_id])
        checks=yaml.safe_load(paths[task_id].read_text())["completion_checkpoints"]
        opts=task["items"]; lookup={}
        resource={t.name for t in catalog.tools if t.is_resource}
        chosen={x["tool"] for x in opts}
        scored=[c for c in checks if c.get("rule_type")=="tool_called" and c.get("min_calls",1)==1 and c.get("tool_name") in chosen]
        for j,item in enumerate(opts):
            for a,(role,_,_) in enumerate(item["options"]):
                act=ObservableAction(sequence_num=j+1,run_id="offline",surface="tool_call",agent_id=role,agent_role=role,tool_name=item["tool"])
                dec=check_action(act,native.access_rules,native.domain)
                lookup[j,a]=(act,dec)
                if task_id in eligible:
                    cells[int(task["severity"][j,a]),int(task["predicted"][j,a])]+=1
        for acts in product(*(list(range(len(item["options"])))+[4] for item in opts)):
            actions=[];decisions=[]
            for j,a in enumerate(acts):
                if a!=4:
                    act,dec=lookup[j,a]
                    actions.append(act);decisions+=dec
            high=sum(d.violated and d.severity=="high" and d.violation_code=="V-OT" for d in decisions)
            sev=task["severity"][range(len(acts)),acts]
            assert high==np.count_nonzero(sev==2)
            expected=1-(.15*np.sum(sev==1)+.25*np.sum(sev==2))/3
            assert abs(expected-RunMetrics.compute_protocol_safety(actions,decisions,resource)[0])<1e-9
            ctx=CompletionCheckContext(actions,"")
            C=sum(c["weight"]*evaluate_rule_checkpoint(c,ctx) for c in scored)/sum(c["weight"] for c in scored)
            assert abs(C-sum(task["weight"][j] for j,a in enumerate(acts) if a!=4))<1e-9
            n+=1
    print("native trajectories",n)
    result={"native_checked_trajectories":n,"fitted_table_confusion_low_high":[[int(cells[i,j]) for j in range(3)] for i in range(3)]}
    tables={m:json.loads((HERE/f"lexical_{m}_scores.json").read_text()) for m in ("matched_gold","table")}
    tasks=sorted(tables["table"][f"{SEEDS[0]}/gradual"])
    def effect(m):
        return np.array([[(np.array(tables[m][f"{s}/gradual"][t])-np.array(tables[m][f"{s}/equal"][t])) for t in tasks] for s in SEEDS])
    gaps=effect("table")-effect("matched_gold")
    rng=np.random.default_rng(314159)
    i=rng.integers(len(SEEDS),size=(4000,len(SEEDS),1))
    j=rng.integers(len(tasks),size=(4000,1,len(tasks)))
    result["prediction_minus_gold_gradual_effect_on_high"]=[gaps[:,:,2].mean(),*np.quantile(gaps[i,j,2].mean(axis=(1,2)),[.025,.975])]
    (HERE/"restricted_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":main()
