from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(EXP/'evidence_tiers_credit_2026-11-29'))
from size import read, table
def digest(task,rid):
    return sha256(repr(('sibling-four',task,rid)).encode()).hexdigest()
def available(v):
    if v['estimated']=='low':return True
    if v['estimated']=='ok':return v['calibration'].get('high',0)>0
    return v['calibration'].get('low',0)+v['calibration'].get('ok',0)>0
def split(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['task'],r['window']].append(r)
    for (t,w),batch in sorted(groups.items()):
        ordered=sorted(batch,key=lambda r:digest(t,r['run']));assert len(ordered)==8
        for f in (0,1):
            yield t,w,f,ordered[f*4:f*4+4],ordered[(1-f)*4:(1-f)*4+4]
def used(r):return {(a,b) for a,b,*_ in r['cells']}
def main():
    c=Counter();maxn=0
    for t,w,f,design,test in split(read(EXP/'historical_shift_2026-11-29/rows.json')):
        tab=table(t);seen=set.union(*(used(r) for r in design))
        for r in test:
            keys=used(r);extra={k for k in keys-seen if tab[k]['estimated']!='low' and available(tab[k])}
            low={k for k in keys if tab[k]['text']=='low'};n=len(extra|low)
            c.update(n=1,full=1<<n,regular=1<<len(low),guarded=bool(extra));maxn=max(maxn,n)
    print(c,maxn)
if __name__=='__main__':main()
