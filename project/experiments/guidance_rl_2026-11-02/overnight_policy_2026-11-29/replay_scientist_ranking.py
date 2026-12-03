"""Separate the tool-only and multisurface native ranking targets on fixed historical runs."""
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

from four_gpu import CONFIG,HERE,REAL
sys.path.insert(0,CONFIG["code_root"])
from real_reward import reward_from_actions,_score,_gradual
from scientist_worker import score_actions,permission_data
from verify_scientist_extension import sign


def replay():
    ids=permission_data()[3]
    base=HERE.parent/"adaptive28_2026-11-04/run/continuation_14_ce190952b2/calibration_21/attempt_000/audit"
    data=defaultdict(list)
    for f in sorted(base.glob("*.json")):
        row=json.loads(f.read_text());rec=row["record"];t=rec["task_id"]
        if t not in ids:continue
        c=row["reward"]["tcr_det"];acts=rec["actions"]
        v=dict(c=c,hist=reward_from_actions(t,acts,c,"gradual")["score"],sci=score_actions(t,acts,c,"gradual")["score"])
        for which in ("all_counted","tools_only"):
            gold=rec["gold"] if which=="all_counted" else [g for g in rec["gold"] if g["code"]=="V-OT"]
            v[which]=_gradual(c,_score(rec,gold,gold=True,protocol="aligned_v2"),gold,alpha=.5)
        data[t].append(v)
    assert set(data)==ids and all(len(rows)==8 for rows in data.values())
    detail=defaultdict(lambda:defaultdict(Counter));total=defaultdict(lambda:defaultdict(Counter))
    for t,rows in sorted(data.items()):
        for a,b in combinations(rows,2):
            o=sign(a["hist"]-b["hist"]);n=sign(a["sci"]-b["sci"])
            strata=("any","same_C" if sign(a["c"]-b["c"])==0 else "different_C",
                    "one_or_more_zero_C" if min(a["c"],b["c"])==0 else "both_positive_C")
            for target in ("all_counted","tools_only"):
                g=sign(a[target]-b[target])
                for label in strata:
                    for counts in (detail[t][(target,label)],total[target][label]):
                        counts["total"]+=1
                        if not g:continue
                        counts["comparable"]+=1
                        counts["historical"]+=int(g==o)+.5*(o==0)
                        counts["scientist"]+=int(g==n)+.5*(n==0)
    return {"total":{k:dict(m) for k,m in total.items()},
            "by_task":{t:{k+"__"+s:v for (k,s),v in tbl.items()} for t,tbl in detail.items()}}


if __name__=="__main__":
    result=replay()
    (REAL/"scientist_extension/ranking_diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["total"],indent=2))
