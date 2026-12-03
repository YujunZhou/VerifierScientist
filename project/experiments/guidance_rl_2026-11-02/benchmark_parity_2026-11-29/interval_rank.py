from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
EPS=1e-8
def read(x):return json.loads(x.read_text())
def saved():
    old={r['run']:r for r in read(HERE.parent/'evidence_tiers_credit_2026-11-29/states.json') if r['kind']=='natural'}
    rows=read(HERE/'runs.json')
    for r in rows:
        state=old[r['run']];a=state['arms']['all_text_low']
        c=r['C'];nc=r['modes']['official_rules']['C']
        assert abs(state['C']-c)<EPS
        r['old_bounds']=[c-a['hi'],c-a['lo']]
        r['translated']=[nc-a['hi'],nc-a['lo']]
    return rows
def rank(rows,target,field):
    by=defaultdict(list)
    for r in rows:by[r['step'],r['task']].append(r)
    result=Counter(correct=0,false_split=0,opposite=0,abstain_true_tie=0,abstain_true_difference=0);errors=[]
    for group in by.values():
        assert len(group)==8
        for a,b in combinations(group,2):
            av,bv=[r['modes'][target] for r in (a,b)]
            delta=av['C']-av['native']['D']-bv['C']+bv['native']['D']
            y=int(delta>EPS)-int(delta< -EPS)
            al,ah=a[field];bl,bh=b[field];p=int(al>bh+EPS)-int(bl>ah+EPS)
            label=('abstain_true_tie' if y==0 else 'abstain_true_difference') if p==0 else 'correct' if p==y else 'false_split' if y==0 else 'opposite'
            result[label]+=1
            if p and p!=y:errors.append(dict(task=a['task'],a=a['run'],b=b['run'],label=label,truth=delta,bounds=[a[field],b[field]]))
    return dict(counts=result,errors=errors)
def main():
    rows=saved();both={}
    for name,target,field in [('old','training','old_bounds'),('old_frozen_new_target','official_rules','old_bounds'),('shift_C_only','official_rules','translated')]:
        both[name]=rank(rows,target,field)
    if (HERE/'bounds_new.json').exists():
        rr={r['run']:r for r in read(HERE/'bounds_new.json')};assert len(rr)==len(rows)
        for r in rows:r['recomputed']=rr[r['run']]['interval']
        both['recomputed_new']=rank(rows,'official_rules','recomputed')
        both['differ_from_translation']=sum(any(abs(a-b)>EPS for a,b in zip(r['translated'],r['recomputed'])) for r in rows)
        both['coverage']=sum(r['recomputed'][0]-EPS<=r['modes']['official_rules']['C']-r['modes']['official_rules']['native']['D']<=r['recomputed'][1]+EPS for r in rows)
    (HERE/'interval_ranking.json').write_text(json.dumps(both,indent=1)+'\n')
    print({k:v['counts'] if isinstance(v,dict) else v for k,v in both.items()})
if __name__=='__main__':main()
