"""Keep marginal role occupancy fixed and change within-episode dependence only."""
from collections import Counter
import argparse
import numpy as np
from data import *
from assignments import weights,sample,SEEDS
def main(group):
    by={}
    for t,rows in groups(group).items():
        tb,base=tables(t);e=Evaluator(paths()[t])
        try:
            truth={k:severity(e,*k) for k in tb}
            per={}
            for r in rows:
                events=trace(r)
                other={v['seq'] for v in r['high_events'] if set(v['code'])&{'V-IC','V-ID'}}
                for arm in ('uniform','weighted'):
                    c=per.setdefault(arm,Counter())
                    for seed in SEEDS:
                        assigned=[];pred=set();gold=set(other)
                        for a in events:
                            if a.surface=='tool_call':
                                tool=a.tool_name
                                roles=weights(t,tool,a.agent_role,arm,tb,base)
                                role=sample(roles,t,r['run'],(tool,a.sequence_num),seed)
                                a=a.model_copy(update={'agent_role':role,'agent_id':role})
                                y=truth[role,tool]=='high';p=tb[role,tool]['estimated']=='high'
                                if y:gold.add(a.sequence_num)
                                if p:pred.add(a.sequence_num)
                                c.update(call=1,high=y,tp=y and p)
                            assigned.append(a)
                        full=e.run(assigned)
                        assert np.isclose(full@e.w,r['C'])
                        def lost(mask):
                            return full&~e.run([a for a in assigned if a.sequence_num not in mask]) if mask else np.zeros_like(full)
                        actual,charged=lost(gold),lost(pred)
                        c.update(runs=1,positive=bool(actual.any()),hit=bool((actual&charged).any()),
                                 actual=float(actual@e.w),intersection=float((actual&charged)@e.w))
            by[t]=per
        finally:e.base.close()
    standard=read(HERE/f'result_{group}.json')['tasks']
    tids=sorted(by);index=np.random.default_rng(493).integers(len(tids),size=(5000,len(tids)))
    out={}
    for arm in ('uniform','weighted'):
        tot=sum((by[t][arm] for t in tids),Counter())
        deltas={}
        for name,new_keys,old_keys in [('positive_rate',('positive','runs'),('positive','runs')),
                                      ('credit_recall',('hit','positive'),('same_hit','positive')),
                                      ('weight_recall',('intersection','actual'),('intersection','actual'))]:
            pair=[]
            for source,keys in [(by,new_keys),(standard,old_keys)]:
                x=np.array([[source[t][arm].get(k,0) for k in keys] for t in tids])
                z=x[index].sum(1)
                pair.append(z[:,0]/z[:,1])
            deltas[name]=np.quantile(pair[0]-pair[1],[.025,.975]).tolist()
        out[arm]={'total':tot,'paired_delta_ci':deltas}
    save(f'occurrence_{group}.json',{'by_task':by,'summary':out})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['select','confirm']);main(p.parse_args().group)
