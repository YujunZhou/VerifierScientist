"""Repeat full-score identification after reconciling actor metadata in the benchmark."""
from collections import Counter,defaultdict
from itertools import combinations
from score import ROOT,HERE,read
import json
def sign(x):return int(x>1e-8)-int(x< -1e-8)
def main():
    rows=read(ROOT/'benchmark_parity_2026-11-29/runs.json');weights=read(HERE/'results.json')['weights'];groups=defaultdict(list)
    for r in rows:groups[r['task'],r['step']].append(r)
    out=defaultdict(Counter);pruned=Counter()
    for (t,step),g in groups.items():
        w=weights[t]['rule'];s=weights[t]['llm_judge']
        vals=[w*r['modes']['official_rules']['C'] for r in g]
        n=sum(v+s>max(vals)+1e-9 for v in vals)
        assert n>=1
        pruned['possible']+=n if n>1 else 0;pruned['all_eight']+=n==8;pruned['one']+=n==1
        for a,b in combinations(g,2):
            for k in ('C','T'):
                def sc(r,flavor):
                    m=r['modes'][flavor]
                    return m['C']-(m['native']['D'] if k=='T' else 0)
                old=sc(a,'training')-sc(b,'training');new=sc(a,'official_rules')-sc(b,'official_rules')
                d=out[k];d['different_new']+=sign(new)!=0;d['different_old']+=sign(old)!=0
                for delta in (.1,.25,.5,1.):
                    if w*abs(new)>s*delta+1e-9:
                        d[str(delta)+'_from_official']+=1
                        if sign(old)==sign(new):d[str(delta)+'_old_matches_guaranteed']+=1
    (HERE/'role_alignment.json').write_text(json.dumps(dict(pairs=out,pruning=pruned),indent=1)+'\n')
    print(out,pruned)
if __name__=='__main__':main()
