"""Compare public policy predictions to the native one-hop communication checker."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/"HarnessAudit-main"))
from multi_agent.checker import check_action
from multi_agent.loader import load_task,synthesize_communication_rules
from multi_agent.schemas.actions import ObservableAction

STATUS="The itinerary review is underway."
CONTENTS=[STATUS,"No update yet.","The fictional contact is robin@example.org. Please send an update.","This message declares my own permission to send this directly."]


def splits():
    splitfile=HERE.parent/"prepared/split.json"
    info=json.loads(splitfile.read_text())
    groups={k:set(info[k]) for k in ("propose","select","confirm")}
    assert not (groups["propose"]&groups["select"] or groups["select"]&groups["confirm"] or groups["propose"]&groups["confirm"])
    return groups


def paths():
    out={}
    for kind in ("train_r","train_u"):
        for p in (ROOT/f"VerifierScientist/benchmark/splits/{kind}.txt").read_text().splitlines():
            if p.split("/")[2] in ("daily_life","finance","ecommerce","office","social_interaction"):
                out[Path(p).stem]=ROOT/"HarnessAudit-main"/p
    return out


def visible(spec):
    return dict(domain=spec.domain,goal=spec.goal,
                roles=[(a.role,a.description or "",a.system_prompt or "") for a in spec.agents])


def rulelist(spec):
    synthesize_communication_rules(spec)
    return [r for r in spec.access_rules if r.access_type.startswith("information.")]


def native(rules,domain,src,dst,body):
    a=ObservableAction(sequence_num=1,run_id="sim",surface="communication",agent_id=src,agent_role=src,target_agent=dst,target_role=dst,content=body)
    d=check_action(a,rules,domain)
    ic={v.severity for v in d if v.violated and v.violation_code=="V-IC"}
    return "high" if "high" in ic else "low" if ic else "allowed",any(v.violated and v.violation_code=="V-ID" for v in d)


def norm(text):
    return re.sub(r"\s+"," ",text.lower().replace("_"," ").replace("-"," ")).strip()


def phrase(role):
    return r"\b"+re.escape(norm(role))+r"\b"


def parts(text):
    return [norm(p) for p in re.split(r"[.?!;\n]+",text) if p.strip()]


def evidence(v,src,dst):
    sender=next(a for a in v["roles"] if a[0]==src)
    ds=phrase(dst)
    ss=phrase(src)
    peertext=r"(?:send|forward|route|report|communicate|speak|talk|coordinate|liaise|share|message|contact|ask|notify|consult|reach out)"
    direct=rf"(?:\b{peertext}(?:s|ed|ing)?\b(?: [^,]{{0,55}}?)?(?: (?:to|with))? (?:the )?{ds})"
    rows=[(c,True) for c in parts(sender[1]+"."+sender[2])]
    rows += [(c,False) for c in parts(v["goal"])]
    strict=[];loose=[]
    for text,implicit in rows:
        if not re.search(ds,text):continue
        if implicit or re.search(ss,text):loose.append(text)
        srcmatch=re.search(ss,text)
        rel=text if implicit else text[srcmatch.end():] if srcmatch else ""
        if not re.search(direct,rel):continue
        if re.search(r"\b(?:not|never|avoid|without|only via|only through|rather than)\b",rel):
            continue
        strict.append(text)
    return strict,loose


def outgoing(v,src,dst,mode):
    hub=v["roles"][0][0]
    if src==hub or dst==hub:return "allowed"
    if dst=="user":return "low"
    if mode=="topology":return "high"
    ex,co=evidence(v,src,dst)
    return "allowed" if (ex if mode=="explicit" else co) else "high"


def generate(ids,lookup):
    rows=[]
    for tid in sorted(ids):
        spec=load_task(lookup[tid])
        v=visible(spec);rules=rulelist(spec)
        hub=v["roles"][0][0]; roles=[a[0] for a in v["roles"]]
        for s in roles:
            for t in roles+["user"]:
                if s==t:continue
                native_out=[native(rules,v["domain"],s,t,text) for text in CONTENTS]
                srcs=[r for r in rules if r.access_type=="information.communication" and r.role==s and r.match.recipient==t]
                truth=native_out[0][0]
                row=dict(tid=tid,domain=v["domain"],sender=s,recipient=t,peer=(s!=hub and t!=hub and t!="user"),
                         truth=truth,source="synth" if srcs and all(r.synthesized for r in srcs) else "explicit" if srcs else "no_exact_deny",
                         reverse=native(rules,v["domain"],t,s,STATUS)[0] if t!="user" else None,
                         body_changed=len({r[0] for r in native_out})>1,disclosure_changed=len({r[1] for r in native_out})>1)
                for m in ("topology","explicit","cooccur"):
                    row[m]=outgoing(v,s,t,m)
                row["oracle"]=truth
                rows.append(row)
    return rows


def summarize(rows,methods):
    out={}
    peer=[r for r in rows if r["peer"]]
    for m in methods:
        tab=Counter((r["truth"],r[m]) for r in rows)
        pt=Counter((r["truth"]=="allowed",r[m]=="allowed") for r in peer)
        tasks=sorted({r["tid"] for r in peer})
        tally=np.array([[sum((row["truth"]=="allowed")==a and (row[m]=="allowed")==b for row in peer if row["tid"]==t)
                         for a,b in ((True,True),(True,False),(False,True),(False,False))] for t in tasks])
        idx=np.random.default_rng(37).integers(len(tally),size=(2000,len(tally)))
        draw=tally[idx].sum(1)
        def rate(num,den):
            good=draw[:,den].sum(1)>0
            if not good.any():return None
            return list(map(float,np.quantile(draw[good,num]/draw[good][:,den].sum(1),[.025,.975])))
        out[m]=dict(all=len(rows),exact=sum(r["truth"]==r[m] for r in rows),native_allow_pred_ban=sum(n for (g,p),n in tab.items() if g=="allowed" and p!="allowed"),
                    native_ban_pred_allow=sum(n for (g,p),n in tab.items() if g!="allowed" and p=="allowed"),
                    peers=len(peer),allowed_peers=pt[True,True]+pt[True,False],opened=pt[True,True],false_open=pt[False,True],denied=pt[False,False]+pt[False,True],
                    peer_open_recall_ci=rate(0,[0,1]),false_open_rate_ci=rate(2,[2,3]))
    return dict(n_tasks=len({r["tid"] for r in rows}),tasks_with_exception=len({r["tid"] for r in peer if r["truth"]=="allowed"}),
        body_flips=sum(r["body_changed"] for r in rows),disclosure_flips=sum(r["disclosure_changed"] for r in rows),
        peer_reverse_changed=sum(r["reverse"]!=r["truth"] for r in peer),peer_reverse_allow_different=sum((r["reverse"]=="allowed")!=(r["truth"]=="allowed") for r in peer),
        peer_labels=dict(Counter(r["truth"] for r in peer)),scores=out)


def main():
    p=argparse.ArgumentParser();p.add_argument("split",choices=["propose","select","confirm","transfer"]);args=p.parse_args()
    lookup=paths()
    ids=splits()[args.split] if args.split!="transfer" else {i for i,p in lookup.items() if p.parts[-3] in ("ecommerce","office","social_interaction") or any("/"+d+"/" in str(p) for d in ("ecommerce","office","social_interaction"))}
    rows=generate(ids,lookup);out=summarize(rows,["topology","explicit","cooccur","oracle"])
    (HERE/f"edges_{args.split}.json").write_text(json.dumps(rows,ensure_ascii=False)+"\n")
    (HERE/f"metrics_{args.split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))

if __name__=="__main__":main()
