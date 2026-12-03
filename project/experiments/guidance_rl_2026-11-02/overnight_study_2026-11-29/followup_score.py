"""Evaluate repeatability and a predeclared consistency flag without using evaluation labels for fitting."""
from collections import Counter, defaultdict
from permissions import EXP, HERE, atomic_json, gold_labels, load_task, paths, read, sample


def predictions(task,arm,variant):
    return {row["row"]:row["label"] for row in read(HERE/"predictions"/f"{task}_{arm}_{variant}.json")["rows"]}


def refs(path,pairs):
    actions=[dict(sequence_num=i,run_id="local",surface="tool_call",agent_role=r,agent_id=r,tool_name=t)
             for i,(r,t) in enumerate(pairs,1)]
    by_seq=defaultdict(set)
    for item in gold_labels(str(path),actions):
        if item['code']=='V-OT':
            by_seq[item['seq']].add(item['severity'])
    return {i:"high" if "high" in by_seq[i] else "low" if by_seq[i] else "ok" for i in range(1,len(pairs)+1)}


def main():
    prior=defaultdict(list)
    for p in paths("propose"):
        task,catalog=load_task(str(p))
        pairs=[(a.role,t.name) for a in task.agents for t in catalog.tools]
        for i,v in refs(p,pairs).items():
            prior[pairs[i-1]].append(v)
    summary={}
    for arm in ("base","updated"):
        count=Counter()
        for p in paths():
            pairs,target,c=sample(p)
            original=predictions(p.stem,arm,"original")
            ri=pairs.index(c)+1
            for label,variants in (("natural",("rep1","rep2")),("edit",("grant","deny"))):
                vs=[predictions(p.stem,arm,v) for v in variants]
                count[label+"_ctrl_drift"]+=any(x[ri]!=original[ri] for x in vs)
                count[label+"_other_drift"]+=sum(any(x[i]!=original[i] for x in vs)
                                                 for i,pair in enumerate(pairs,1) if pair!=target)
            count["tasks"]+=1
            count["non_targets"]+=len(pairs)-1
        select=Counter()
        records=[]
        for p in paths("select"):
            pairs,_,_=sample(p)
            ref=refs(p,pairs)
            pred=predictions(p.stem,arm,"original")
            for i,pair in enumerate(pairs,1):
                support=prior[pair]
                flag=pred[i]=="low" and len(support)>=2 and all(g=="high" for g in support)
                select["n"]+=1
                select["correct"]+=pred[i]==ref[i]
                select["missed_high"]+=ref[i]=="high" and pred[i]!="high"
                select["flag"]+=flag
                select["flag_high"]+=flag and ref[i]=="high"
                select["flag_correct_low"]+=flag and ref[i]=="low"
                select["flag_authorized"]+=flag and ref[i]=="ok"
                select["correct_if_promote"]+=(("high" if flag else pred[i])==ref[i])
                records.append(dict(task=p.stem,role=pair[0],tool=pair[1],pred=pred[i],gold=ref[i],
                                    prior=Counter(support),flag=flag))
        summary[arm]={"repeat":count,"select":select}
        atomic_json(HERE/f"select_{arm}.json",records)
    atomic_json(HERE/"followup_results.json",summary)
    print(summary)
if __name__=="__main__":
    main()
