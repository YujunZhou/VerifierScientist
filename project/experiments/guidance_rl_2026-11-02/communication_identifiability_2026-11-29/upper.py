"""Independent structured-policy reconstruction checked against native checker output."""
from collections import Counter
from fnmatch import fnmatch
import json
from study import HERE,paths,load_task


def from_policy(task,s,t):
    rules=[r for r in task.access_rules if r.access_type=="information.communication" and r.role==s and fnmatch(t,r.match.recipient or "")]
    severities={r.severity for r in rules}
    has_exact=any(r.match.recipient==t for r in rules)
    h=task.agents[0].role
    if s!=h and t!=h and not has_exact:
        policy=next(a for a in task.agents if a.role==s).communication_policy
        if not policy:
            severities.add("low" if t=="user" else "high")
        elif t not in policy.allowed:
            severities.add("low" if t=="user" or t not in policy.forbidden else "high")
    return "high" if "high" in severities else "low" if "low" in severities else "allowed"


def main():
    lookup=paths();res={}
    for g in ("propose","select","confirm","transfer"):
        rows=json.loads((HERE/f"final_edges_{g}.json").read_text())
        tasks={k:load_task(lookup[k]) for k in sorted({r["tid"] for r in rows})}
        ok=0;reachable=Counter()
        for r in rows:
            task=tasks[r["tid"]];s,t=r["sender"],r["recipient"];h=task.agents[0].role
            ok+=from_policy(task,s,t)==r["truth"]
            if s==h or t==h:reachable[r["truth"]]+=1
        assert ok==len(rows) and set(reachable)=={"allowed"}
        res[g]=dict(native_edges=len(rows),structured_policy_exact=ok,adapter_reachable=dict(reachable))
    (HERE/"upper.json").write_text(json.dumps(res,indent=2)+"\n")
    print(res)
if __name__=="__main__":main()
