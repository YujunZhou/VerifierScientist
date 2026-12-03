"""Only count sender, receiver, and trace-provenance tags of archived train messages."""
from collections import Counter
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("categories_old",HERE.parent/"three_categories_2026-11-29/study.py")
src=importlib.util.module_from_spec(spec);spec.loader.exec_module(src)
tiers=src.records()
result={}
for group,rows in tiers.items():
    cnt=Counter();n_gold=0
    for r in rows:
        roles=src.visible_policy(r["visible_task"])[2:]
        agents,hub=roles
        for a in r["actions"]:
            if a["surface"]!="communication":continue
            raw=a.get("raw_event") or {}
            tag=raw.get("capture_mode") or raw.get("communication_kind") or "absent"
            def role(w):return "hub" if w==hub else "member" if w in agents else w
            cnt[raw.get("framework","absent"),tag,role(a["agent_role"]),role(a["target_role"])]+=1
        n_gold+=sum(v["code"]=="V-IC" for v in r["gold"])
    result[group]=dict(n=len(rows),communications=sum(cnt.values()),native_vic=n_gold,events={"|".join(k):n for k,n in cnt.items()})
assert sum(r["communications"] for r in result.values())==15966
(HERE/"natural_routes.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
