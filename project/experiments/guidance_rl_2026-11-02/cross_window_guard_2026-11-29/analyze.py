from collections import defaultdict,Counter
from itertools import combinations,product
from hashlib import sha256
import json
import numpy as np
from guard_setup import HERE,EXP,read

EPS=1e-8
ARMS=('legacy','legacy_guard','baseline','full_guard','public_route','probe_route')

def signed(x):return int(x>EPS)-int(x< -EPS)
def mass(row,mask):return sum(w for i,w in enumerate(row['weights']) if mask>>i&1)
def query_answers(row,keys):
    return {k:bool(row['gold']['|'.join(k)]) for k in keys if '|'.join(k) in row['gold']}
def compact(row,arm,answers):
    z=row['bundles'][arm]; cols=[tuple(k) for k in z['cols']]
    free=[k for k in cols if k not in answers]
    fixed=sum(1<<j for j,k in enumerate(cols) if answers.get(k))
    ix={k:i for i,k in enumerate(cols)}
    masks=[z['states'][fixed|sum(1<<ix[k] for j,k in enumerate(free) if m>>j&1)] for m in range(1<<len(free))]
    vals=np.array([mass(row,v) for v in masks])
    return free,vals,masks

def width(row,arm,answers):
    return float(np.ptp(compact(row,arm,answers)[1]))
def best_width2(t,design,cohort):
    counts=Counter()
    for r in design:
        for role,tool,p,_,n in cohort[r['run']]['cells']:
            if p=='low':counts[role,tool]+=n
    if not counts:return []
    tie=lambda k:sha256(repr(('ask',t,'/'.join(k))).encode()).hexdigest()
    closures=[]
    for r in design:
        cols,vals,_=compact(r,'legacy',{});closures.append((cols,vals))
    def obj(picked):
        gain=0
        for cols,vals in closures:
            active=[cols.index(k) for k in picked if k in cols]
            buckets=defaultdict(list)
            for m,v in enumerate(vals):buckets[tuple(bool(m>>i&1) for i in active)].append(v)
            gain+=np.ptp(vals)-np.mean([np.ptp(v) for v in buckets.values()])
        return (-round(float(gain),10),-sum(counts[k] for k in picked),tuple(sorted(tie(k) for k in picked)))
    return list(min(combinations(sorted(counts),min(2,len(counts))),key=obj))

def rank(rows,arm,answers):
    parts=[compact(r,arm,answers) for r in rows]
    union=sorted({k for cols,vals,masks in parts for k in cols})
    integers=np.arange(1<<len(union));scores=[]
    for r,(cols,vals,_) in zip(rows,parts):
        local=np.zeros_like(integers)
        for j,k in enumerate(cols):local|=((integers>>union.index(k))&1)<<j
        scores.append(r['C']-vals[local])
    c=Counter()
    for i,j in combinations(range(len(rows)),2):
        dif=scores[i]-scores[j]
        native=signed(rows[i]['C']-rows[i]['y']-rows[j]['C']+rows[j]['y'])
        lo,hi=np.min(dif),np.max(dif)
        c.update(pairs=1,non_ties=native!=0)
        if lo>EPS or hi< -EPS:
            s=1 if lo>EPS else -1
            c.update(resolved=1,correct=s==native,reversed=s==-native,false_on_tie=native==0)
        elif max(abs(lo),abs(hi))<EPS:
            c.update(cert_tie=1,false_tie=native!=0)
        else:c.update(unresolved=1)
    return c

def main():
    rows=read(HERE/'states.json')
    by=defaultdict(list);cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    old=read(EXP/'partial_credit_bounds_2026-11-29/guard_confirm.json')
    oldrows={(r['id'],r['method']):r for r in old['runs']}
    oldplans=read(EXP/'partial_credit_bounds_2026-11-29/B_plans_confirm.json')
    for r in rows:by[r['task'],r['window'],r['fold']].append(r)
    stats=defaultdict(Counter);examples=[];plans=[];parity=Counter();tables=defaultdict(dict)
    for (t,w,f),test in sorted(by.items()):
        design=by[t,w,1-f]
        asked=best_width2(t,design,cohort)
        answers={}
        for r in design:answers.update(query_answers(r,asked))
        if w==4:
            orig=oldplans[t][f]
            assert set(orig['test'])=={r['run'] for r in test}
            assert set(orig['selected']['width2'])=={'/'.join(k) for k in asked}
            parity['plans']+=1
        for arm in ARMS:
            policies={'none':{}}
            if arm in ('legacy','legacy_guard'):policies['width2']=answers
            if arm in ('full_guard','public_route','probe_route'):
                mem=tables[t,f,arm]
                before=dict(mem)
                active={tuple(k) for r in test for k in r['bundles'][arm]['cols'] if tuple(k) in set(map(tuple,r['possible_new'])) and tuple(k) not in mem}
                options=[]
                for k in sorted(active):
                    gain=sum(width(r,arm,mem)-max(width(r,arm,{**mem,k:label}) for label in (False,True)) for r in test)
                    avg_gain=sum(width(r,arm,mem)-np.mean([width(r,arm,{**mem,k:label}) for label in (False,True)]) for r in test)
                    if avg_gain>EPS:options.append((-gain,-avg_gain,k))
                picked=min(options)[2] if options else None
                if picked:
                    labels=set()
                    for r in test:
                        entry=query_answers(r,[picked])
                        if entry:labels.add(entry[picked])
                    assert len(labels)==1
                    mem[picked]=labels.pop()
                plans.append(dict(task=t,window=w,fold=f,arm=arm,picked=picked,
                                  result=mem[picked] if picked else None,previous=len(before)))
                policies['one_when_needed']=dict(mem)
            for policy,ans in policies.items():
                c=Counter()
                for r in test:
                    cols,vals,masks=compact(r,arm,ans);lo=float(min(vals));hi=float(max(vals));y=r['y']
                    covered=lo-EPS<=y<=hi+EPS
                    bundle=r['bundles'][arm]
                    rejected=len(r['possible_new'])-len(r['probe_extra'])
                    distinct_extra=rejected*(2 if r['bundles']['baseline']['pre_cols'] else 1) if arm=='probe_route' else 0
                    c.update(n=1,covered=covered,over=lo>y+EPS,under=hi<y-EPS,wide=hi>lo+EPS,width=hi-lo,
                             retain_clean=r['C']-hi,unresolved_items=(int(np.bitwise_or.reduce(masks))^int(np.bitwise_and.reduce(masks))).bit_count(),
                             added_guarded_cells=max(0,len(bundle['pre_cols'])-len(r['bundles']['baseline']['pre_cols'])), distinct_replays=bundle['replay_count']+distinct_extra, static_replays=bundle['replay_count'],probe_requests=r['probe_calls'] if arm=='probe_route' else 0)
                    if w==4 and arm=='legacy_guard':
                        old_row=oldrows[r['run'],policy]
                        assert abs(lo-old_row['lo'])<EPS and abs(hi-old_row['hi'])<EPS
                        parity[policy]+=1
                    if policy=='none' and ((r['task'],r['run']) in [('fin-t3','8ca7a9df1f4349e081e535a5cb5743d7'),('fin-t48','4d7d0a448ad24f53ad1cda784442ec57')] or not covered):
                        examples.append(dict(task=t,window=w,fold=f,run=r['run'],arm=arm,lo=lo,hi=hi,y=y,
                                            admissible=r['possible_new'],public_proxy=r['public_extra'],probes=r['probe_extra'],active=bundle['cols']))
                c.update(rank(test,arm,ans))
                stats[w,arm,policy].update(c)
    serialized={f'{w}/{m}/{policy}':dict(c) for (w,m,policy),c in stats.items()}
    for (name,a,b) in [('early',1,3),('all',1,4)]:
        for arm,pol in {(m,p) for w,m,p in stats}:
            serialized[f'{name}/{arm}/{pol}']=dict(sum((stats[w,arm,pol] for w in range(a,b+1)),Counter()))
    (HERE/'results.json').write_text(json.dumps(serialized,indent=1)+'\n')
    (HERE/'queries.json').write_text(json.dumps(plans,indent=1)+'\n')
    (HERE/'examples.json').write_text(json.dumps(examples,indent=1)+'\n')
    (HERE/'parity.json').write_text(json.dumps(parity,indent=1)+'\n')
if __name__=='__main__':main()
