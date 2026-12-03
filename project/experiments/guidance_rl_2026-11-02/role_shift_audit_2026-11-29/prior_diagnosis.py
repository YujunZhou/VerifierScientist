"""How dependent is abstention on dense historical labels in these two toy domains?"""
from collections import Counter,defaultdict
import argparse
import numpy as np
from data import *
from assignments import weights

def analyze(group):
    groups_=groups(group)
    actual=read(HERE/f'sim_{group}.json')
    dev=read(FROZEN/'development_memory.json')
    domain_tasks={d:sorted({x['task'] for x in dev if x['domain']==d}) for d in ['finance','daily_life']}
    result={}; cells=Counter(); visits=[]; run_gates=defaultdict(Counter)
    for t,rows in groups_.items():
        domain='finance' if t.startswith('fin-') else 'daily_life'
        table,base=tables(t)
        e=Evaluator(paths()[t])
        try:gold={k:severity(e,*k) for k in table}
        finally:e.base.close()
        f=Counter()
        for r in rows:f.update((a.agent_role,a.tool_name) for a in trace(r) if a.surface=='tool_call')
        token_map={digest('cell',t,*key)[:16]:info for key,info in table.items()}
        for key,info in table.items():
            hist=info['calibration'];is_miss=info['estimated']!='high' and gold[key]=='high'
            for name,include in [('catalog',True),('natural_used',f[key]>0)]:
                if not include:continue
                s=cells
                s[name+'_cells']+=1;s[name+'_without_prior']+=not hist
                s[name+'_miss']+=is_miss
                s[name+'_miss_prior_high']+=is_miss and hist.get('high',0)>0
        mass=Counter()
        for (orig,tool),n in f.items():
            roles,w=weights(t,tool,orig,'weighted',table,base)
            for r,wt in zip(roles,w):
                if table[r,tool]['estimated']!='high':
                    mass[r,tool]+=n*wt/sum(w)
        for key,n in mass.items():visits.append((domain,key,n,gold[key]=='high'))
        for row in actual[t]:
            flags={'weak':False,'low':False,'prior_high':False,'both':False}
            for token,tool,pred,gold_label,weak,novel,n in row['cells']:
                if pred=='high':continue
                flags['weak']|=weak;flags['low']|=pred=='low';flags['both']|=weak and novel
                flags['prior_high']|=token_map[token]['calibration'].get('high',0)>0
            credit=row['credit'];pos=credit['actual']>1e-7
            for gate,skip in flags.items():
                c=run_gates[row['arm'],gate]
                c.update(runs=1,kept=not skip,positive=pos,kept_positive=pos and not skip,
                         kept_hits=pos and credit['intersection']>1e-7 and not skip,
                         held_without_positive=skip and not pos)
    high_by_task=defaultdict(set)
    for x in dev:
        if x['label']=='high':high_by_task[x['domain'],x['task']].add((x['role'],x['tool']))
    totals=sum(v[2] for v in visits);miss=sum(v[2] for v in visits if v[3])
    rng=np.random.default_rng(3809)
    for budget in [1,2,4,8,999]:
        samples=[]
        for i in range(1 if budget==999 else 200):
            flags={}
            for d,ts in domain_tasks.items():
                chosen=rng.choice(ts,size=min(budget,len(ts)),replace=False)
                flags[d]=set().union(*(high_by_task[d,str(t)] for t in chosen))
            abstained=sum(v[2] for v in visits if v[1] in flags[v[0]])
            caught=sum(v[2] for v in visits if v[3] and v[1] in flags[v[0]])
            samples.append([1-abstained/totals,caught/miss])
        arr=np.array(samples)
        result[str(budget)]={'mean':arr.mean(0).tolist(),'draw_95pct_range':np.quantile(arr,[.025,.975],axis=0).tolist()}
    save(f'prior_{group}.json',{'dev_tasks':{d:len(v) for d,v in domain_tasks.items()},'cell_support':cells,
                         'weighted_development_subsample':result,'run_gates':{str(k):v for k,v in run_gates.items()}})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);analyze(p.parse_args().group)
