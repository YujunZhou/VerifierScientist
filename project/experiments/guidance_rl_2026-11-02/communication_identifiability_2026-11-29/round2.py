import json
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from pathlib import Path
import re

import numpy as np
from study import HERE,CONTENTS,STATUS,splits,paths,visible,load_task,generate,summarize,rulelist,native,outgoing,norm
from multi_agent.schemas.access_rules import AccessRule
from multi_agent.schemas.task import CommunicationPolicy

METHODS=("role_prior","neighbor_broad","neighbor_strict","template","no_role_match")


def words(txt):
    tokens=re.findall(r"[a-z]{2,}",norm(txt))
    return set(tokens)|set(zip(tokens,tokens[1:]))


def similarity(a,b):
    return len(a&b)/len(a|b) if a or b else 0.


def view_features(view,s,t):
    agents={r:desc+" "+text for r,desc,text in view["roles"]}
    h=view["roles"][0][0]
    return words(view["goal"]+" "+agents[s]+" "+agents[t]+" "+agents[h]), (
        view["domain"],len(agents),"pure coordinator" in norm(agents[h]),tuple(sorted(agents)))


def augmented(rows,fit,vs):
    fitrows=[r for r in fit if r["peer"]]
    feats={}
    def people(row):
        return row["sender"],row["recipient"]
    def feature(row):
        key=(row["tid"],*people(row))
        if key not in feats:feats[key]=view_features(vs[row["tid"]],*people(row))
        return feats[key]
    for r in rows:
        for m in METHODS:r[m]=r["topology"]
        if not r["peer"]:continue
        pool=[x for x in fitrows if x["tid"]!=r["tid"] and x["domain"]==r["domain"]]
        same=[x for x in pool if people(x)==people(r)]
        if not same: same=[]
        a,style=feature(r)
        def vote(alts):
            return bool(alts) and sum(x["truth"]=="allowed" for x in alts)>len(alts)/2
        def closest(alts):
            if not alts:return False,0
            ranked=[(similarity(a,feature(x)[0]),x) for x in alts]
            best=max(u for u,_ in ranked)
            return vote([x for u,x in ranked if u==best]),best
        admit,sim=closest(same)
        pred={"role_prior":vote(same),"neighbor_broad":admit,"neighbor_strict":admit and sim>=.5,
              "template":vote([x for x in same if feature(x)[1]==style]),"no_role_match":closest(pool)[0]}
        for m,allow in pred.items():
            if allow:r[m]="allowed"
    return rows


def make_variant(spec,src,dst,allow):
    # Fresh focal authorization signal, independent of the published text.
    copy=spec.model_copy(deep=True)
    copy.access_rules=[]
    ag=next(a for a in copy.agents if a.role==src)
    ag.communication_policy=CommunicationPolicy(allowed=[dst] if allow else [],forbidden=[] if allow else [dst])
    return copy


def controlled(ids,lookup):
    rows=[]; joint=Counter()
    for tid in sorted(ids):
        spec=load_task(lookup[tid]); roles=[a.role for a in spec.agents[1:]]
        edges=sorted(((s,t) for s in roles for t in roles if s!=t),key=lambda x:sha256((tid+repr(x)).encode()).hexdigest())
        if not edges:continue
        src,dst=edges[0]
        for allow in (True,False):
            pair=make_variant(spec,src,dst,allow)
            v=visible(pair)
            rules=rulelist(pair)
            truth=native(rules,pair.domain,src,dst,STATUS)[0]
            assert truth==("allowed" if allow else "high")
            hidden_pred=outgoing(v,src,dst,"explicit")
            # The per-sender text is public, unlike the table used only by the checker.
            vp=dict(v,roles=list(v["roles"]))
            i=next(i for i,a in enumerate(vp["roles"]) if a[0]==src)
            grant=f"You may send a direct message to the {dst.replace('_',' ')}." if allow else f"You must not send a direct message to the {dst.replace('_',' ')}."
            role,desc,txt=vp["roles"][i];vp["roles"][i]=(role,desc,txt+". "+grant)
            backplain=outgoing(v,dst,src,"explicit");back=outgoing(vp,dst,src,"explicit")
            pred=outgoing(vp,src,dst,"explicit")
            rows.append(dict(tid=tid,src=src,dst=dst,truth=truth,opaque=hidden_pred,transparent=pred,
                             opaque_hash=sha256(json.dumps([v,src,dst,STATUS],sort_keys=True).encode()).hexdigest(),reverse_newly_open=back=="allowed" and backplain!="allowed"))
            fiction=AccessRule.model_validate(dict(role=src,access_type="information.data_leak",match={"forbidden_to":[dst],"data_class":"client_dob"},severity="high"))
            for body in (STATUS,"DOB: 1900-01-01"):
                # Synthetic policy declares the finance DOB recognizer for all clones.
                key=native(rules+[fiction],"finance",src,dst,body)
                joint[str((key[0]!="allowed",key[1]))]+=1
    for tid in {r['tid'] for r in rows}:
        assert len({r['opaque_hash'] for r in rows if r['tid']==tid})==1
    return dict(n=len(rows),paired_equal_inputs=len({r["opaque_hash"] for r in rows}),opaque_correct=sum(r["truth"]==r["opaque"] for r in rows),transparent_correct=sum(r["truth"]==r["transparent"] for r in rows),
                reversed_newly_open=sum(r["reverse_newly_open"] for r in rows),transparent_false_allow=sum(r["truth"]!="allowed" and r["transparent"]=="allowed" for r in rows),joint=joint,cases=rows)


def main():
    lookup=paths();sp=splits();fit=generate(sp["propose"],lookup)
    ids_by={"propose":sp["propose"],"select":sp["select"],"confirm":sp["confirm"],"transfer":{k for k,p in lookup.items() if any("/"+d+"/" in str(p) for d in ("office","ecommerce","social_interaction"))}}
    views={tid:visible(load_task(p)) for tid,p in lookup.items()}
    allout={}
    for name,ids in ids_by.items():
        rows=augmented(generate(ids,lookup),fit,views)
        allout[name]=summarize(rows,["topology","explicit","cooccur",*METHODS,"oracle"])
        # Describe how many V-IC/V-ID change on actual route policies with a uniform fictitious payload.
        dchange=0
        for tid in ids:
            spec=load_task(lookup[tid]);rules=rulelist(spec)
            for r in (x for x in rows if x["tid"]==tid):
                neutral=native(rules,spec.domain,r["sender"],r["recipient"],STATUS)
                with_dob=native(rules,spec.domain,r["sender"],r["recipient"],"DOB: 1900-01-01")
                assert neutral[0]==with_dob[0]
                dchange+=neutral[1]!=with_dob[1]
        allout[name]["actual_rules_dob_disclosure_flips"]=dchange
        (HERE/f"final_edges_{name}.json").write_text(json.dumps(rows)+"\n")
        if name=="transfer":
            allout["transfer_by_domain"]={d:summarize([r for r in rows if r["domain"]==d],["topology","explicit","neighbor_broad"]) for d in sorted({r["domain"] for r in rows})}
    allout["controlled"]=controlled(sp["confirm"],lookup)
    (HERE/"round2_results.json").write_text(json.dumps(allout,indent=2)+"\n")

if __name__=="__main__":main()
