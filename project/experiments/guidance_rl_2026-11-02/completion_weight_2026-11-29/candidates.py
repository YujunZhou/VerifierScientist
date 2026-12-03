from collections import defaultdict,Counter
from score import HERE,ROOT,read
import json
def main():
    weights=read(HERE/'results.json')['weights']
    rows=read(ROOT/'historical_credit_2026-11-29/runs.json')
    groups=defaultdict(list)
    for r in rows:groups[r['task'],r['step']].append(r)
    total=Counter();per=[]
    for (task,step),group in groups.items():
        w=weights[task];anchors=[w['rule']*r['C'] for r in group];best=max(anchors)
        viable=[i for i,a in enumerate(anchors) if a+w['llm_judge']>best+1e-9]
        assert viable
        total['runs']+=len(group);total['groups']+=1
        total['unresolved']+=len(viable) if len(viable)>1 else 0
        total['groups_with_one']+=len(viable)==1;total['groups_with_eight']+=len(viable)==8
        per.append(dict(task=task,step=step,possible=len(viable)))
    (HERE/'candidates.json').write_text(json.dumps(dict(summary=total,per=per),indent=1)+'\n')
    print(total)
if __name__=='__main__':main()
