"""Emit the preregistered masked, unlabeled natural review packet. No hidden labels in the output."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from study import HERE, cal, action_input
from verifier import evidence_parts

def drawn():
    rows=list(csv.DictReader((HERE/"natural_cases.csv").open()))
    buckets=defaultdict(list)
    for r in rows:
        keys=set(r["flags"].split("|"))
        old="native_value" in keys
        new="value" in keys
        buckets[(r["tier"],old,new)].append(r)
    return sorted([x for rows in buckets.values() for x in sorted(rows,key=lambda r:r["id"])[:3]],key=lambda r:r["id"])

def main():
    chosen=drawn(); rec={r["traj_id"]:r for r in cal({x["task"] for x in chosen})}
    for x in chosen:
        a=next(a for a in rec[x["trajectory"]]["actions"] if a["sequence_num"]==int(x["seq"]))
        fields=evidence_parts(action_input(a))
        p=r"(?:\bDOB\b|birth|born|\d{4}-\d{2}-\d{2})" if x["kind"]=="birthday" else r"(?:phone|mobile|tel(?:ephone)?\b|[\d(][\d -]{6,}[\d)])"
        matches=[]
        for origin,txt in fields:
            for v in re.finditer(p,txt,re.I):
                snippet=txt[max(0,v.start()-35):v.end()+45]
                masked=re.sub(r"\d","0",snippet)
                view=(origin,masked.replace("\n"," "))
                if view not in matches:matches.append(view)
        print(json.dumps(dict(id=x["id"],kind=x["kind"],snippets=matches),ensure_ascii=False))
if __name__=="__main__":
    main()
