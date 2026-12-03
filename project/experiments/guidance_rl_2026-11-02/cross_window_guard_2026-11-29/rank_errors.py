"""List erroneous robust orderings, including changes introduced by buying two other labels."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import numpy as np
from analyze import HERE, EXP, read, EPS, signed, best_width2, query_answers, compact

def main():
    rows=read(HERE/'states.json');old={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    g=defaultdict(list)
    for r in rows:g[r['task'],r['window'],r['fold']].append(r)
    examples=[]
    for (t,w,f),rs in g.items():
        other=g[t,w,1-f]
        ais=best_width2(t,other,old)
        answers={}
        for r in other:answers.update(query_answers(r,ais))
        for a,policy,v in [('baseline','none',{}),('legacy_guard','width2',answers),('full_guard','none',{}),('public_route','none',{})]:
            for left,right in combinations(rs,2):
                cols1,v1,_=compact(left,a,v);cols2,v2,_=compact(right,a,v)
                union=sorted(set(cols1)|set(cols2));mask=np.arange(1<<len(union))
                def apply(cols,vals):
                    local=np.zeros_like(mask)
                    for j,k in enumerate(cols):local|=((mask>>union.index(k))&1)<<j
                    return vals[local]
                dif=left['C']-apply(cols1,v1)-right['C']+apply(cols2,v2)
                lo,hi=float(min(dif)),float(max(dif));nat=left['C']-left['y']-right['C']+right['y']
                direction=1 if lo>EPS else -1 if hi< -EPS else 0 if max(abs(lo),abs(hi))<EPS else None
                if direction is not None and direction!=signed(nat):
                    examples.append(dict(arm=a,policy=policy,task=t,window=w,fold=f,left=left['run'],right=right['run'],interval=[lo,hi],truth_difference=nat,judgment=direction))
    (HERE/'rank_errors.json').write_text(json.dumps(examples,indent=1)+'\n')
if __name__=='__main__':main()
