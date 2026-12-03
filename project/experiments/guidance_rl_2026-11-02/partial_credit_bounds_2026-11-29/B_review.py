from collections import Counter,defaultdict
from itertools import combinations,product
from functools import lru_cache
import argparse
from A_bounds import scan
from common import *

def available(info):
    h=info['calibration']
    if info['estimated']=='low':return True
    if info['estimated']=='ok':return h.get('high',0)>0
    return h.get('low',0)+h.get('ok',0)>0

def subset_states(row,answers):
    keys=row['unknown']
    fixed=[(i,int(answers[k])) for i,k in enumerate(keys) if k in answers]
    idx=[m for m in range(len(row['states'])) if all((m>>i)&1==z for i,z in fixed)]
    result=[row['states'][m] for m in idx]
    return [k for k in keys if k not in answers],result

def expected_gain(row,keys):
    cols=[k for k in keys if k in row['unknown']]
    if not cols:return 0.
    vals=row['amounts'];bins=defaultdict(list)
    ix=[row['unknown'].index(k) for k in cols]
    for m,v in enumerate(vals):bins[tuple((m>>i)&1 for i in ix)].append(v)
    return max(vals)-min(vals)-np.mean([max(x)-min(x) for x in bins.values()])

def sensitivities(e,raw,records,tab):
    by={cell(k):v for k,v in tab.items()};out={}
    for row in records:
        r=raw[row['run']];events=trace(row);certain={k for k in r['used'] if by[k]['estimated']=='high'}
        knownlow=set(r['unknown']);scores={}
        for k in r['used']:
            if k in knownlow or not available(by[k]):continue
            diffs=[]
            for m,lows in [(0,set()),(-1,knownlow)]:
                removed=(certain^ {k})|lows
                kept=[a for a in events if a.surface!='tool_call' or cell(key(a)) not in removed]
                z=r['full']&~bits(e.run(kept))
                diffs.append(abs(value(z,r['w'])-value(r['states'][m],r['w'])))
            scores[k]=sum(diffs)/2
        out[row['run']]=scores
    return out

def make_plans(task,rs,infos,sens):
    counts=Counter()
    for r in rs:counts.update(r['used'])
    cand=sorted(k for k in counts if available(infos[k]))
    lows=[k for k in cand if infos[k]['estimated']=='low']
    tie=lambda k:digest('ask',task,k)
    random_order=sorted(cand,key=tie)
    frequency=sorted(cand,key=lambda k:(-counts[k],tie(k)))
    def optimize(keys,K,extended):
        def objective(subset):
            gain=sum(expected_gain(r,subset) for r in rs)
            if extended:gain+=sum(sens[r['id']].get(k,0.) for r in rs for k in subset)
            return (-round(float(gain),10),-sum(counts[k] for k in subset),tuple(sorted(tie(k) for k in subset)))
        return list(min(combinations(keys,min(K,len(keys))),key=objective))
    return {f'{arm}{k}':chosen for k in (1,2) for arm,chosen in
            [('random',random_order[:k]),('frequency',frequency[:k]),('width',optimize(lows,k,False)),('mixed',optimize(cand,k,True))]}

def prepare(group):
    original=read(f'A_states_{group}.json');plans={}
    for t,records in groups(group).items():
        tab,_=tables(t);infos={cell(k):v for k,v in tab.items()};e=Evaluator(paths()[t])
        try:
            # Whitelist only scoring-side fields before selection; no reference or diagnostics.
            raw={r['id']:{k:r[k] for k in ['id','unknown','states','w','full','used']} for r in original[t]}
            for r in raw.values():r['amounts']=[value(s,r['w']) for s in r['states']]
            sens=sensitivities(e,raw,records,tab)
        finally:e.base.close()
        order=sorted(raw,key=lambda rid:digest('sibling-four',t,rid));plans[t]=[]
        for fold in range(2):
            train=order[fold*4:fold*4+4];test=[k for k in order if k not in train]
            plans[t].append({'train':train,'test':test,'selected':make_plans(t,[raw[k] for k in train],infos,sens)})
    save(f'B_plans_{group}.json',plans)

def evaluate(group):
    original=read(f'A_states_{group}.json');plans=read(f'B_plans_{group}.json');output={};queries=[]
    for t,records in groups(group).items():
        raw={r['id']:r for r in original[t]};tab,_=tables(t);ref={}
        e=Evaluator(paths()[t]);output[t]=[]
        try:
            ref={k:severity(e,*k) for k in tab}
            for fold,p in enumerate(plans[t]):
                seen={k for rid in p['train'] for k in raw[rid]['used']}
                assert set(p['train']).isdisjoint(p['test'])
                for method,asked in {'none':[],**p['selected']}.items():
                    assert set(asked)<=seen
                    answers={k:ref[tuple(k.split('/'))]=='high' for k in asked}
                    queries.append({'task':t,'fold':fold,'method':method,'asked':len(asked),
                                    'transferred':len(set(asked)&{k for rid in p['test'] for k in raw[rid]['used']})})
                    for row in records:
                        rid=row['run']
                        if rid not in p['test']:continue
                        r=raw[rid];overrides={tuple(k.split('/')):'high' if ans else 'reviewed_nonhigh' for k,ans in answers.items() if k in r['used']}
                        changed=any(tab[k]['estimated']!='low' and (tab[k]['estimated']=='high')!=(v=='high') for k,v in overrides.items())
                        if changed:
                            z=scan(e,row,tab,ref,overrides);unknown,states=z['unknown'],z['states']
                        else:unknown,states=subset_states(r,answers)
                        result={'id':rid,'fold':fold,'method':method,'unknown':unknown,'states':states,'w':r['w'],'C':r['C'],
                                'y':value(r['diagnostic']['truth'],r['w']),'fixed_corrected':changed}
                        lo,hi=limits(result);result.update(lo=lo,hi=hi)
                        if method=='none':
                            eligible=[k for k in r['unknown'] if k in seen]
                            for budget in (1,2):
                                options=combinations(eligible,min(budget,len(eligible)))
                                best=hi-lo
                                for ks in options:
                                    _,ss=subset_states(r,{k:ref[tuple(k.split('/'))]=='high' for k in ks})
                                    vals=[value(s,r['w']) for s in ss];best=min(best,max(vals)-min(vals))
                                result[f'oracle_width{budget}']=best
                        output[t].append(result)
        finally:e.base.close()
    save(f'B_states_{group}.json',output);save(f'B_queries_{group}.json',queries)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','evaluate']);p.add_argument('group',choices=['select','confirm'])
    a=p.parse_args();(prepare if a.mode=='prepare' else evaluate)(a.group)
