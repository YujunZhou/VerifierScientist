"""Recompute small-policy summaries and rerun a single shared-seed trial with held labels blank during updates."""
from collections import defaultdict
from pathlib import Path
import json,sys
import numpy as np
from audit import HERE,SRC,EXP,read,save,close
sys.path.insert(0,str(SRC));sys.path.insert(0,str(EXP/'overnight_study_2026-11-29'))
import soft_reward as base
from credit import evaluate,rewards

def main():
    rows=read(SRC/'full_tables/policy_rows.json');ref=read(SRC/'full_tables/policy_results.json')
    ids=ref['fit'];held=ref['held'];seeds=ref['seeds']
    assert len(ids)==len(held)==7 and not set(ids)&set(held) and len(seeds)==16
    guide=read(SRC/'scientist/frozen.json');assert not set(held)&set(guide['dev']+guide['review'])
    raw=base.contexts()
    for t in raw:t['split']='fit'
    have=base.attach_prediction_tables(raw);tasks=[t for t in raw if t['tid'] in have];assert {t['tid'] for t in tasks}==set(ids+held)
    base.setup(tasks)
    saved={(r['source'],r['arm'],r['tid'],r['seed'],r['step']):r['metrics'] for r in rows};assert len(rows)==len(saved)==4*4*7*16*4
    fit=[t for t in tasks if t['tid'] in ids];hold=[t for t in tasks if t['tid'] in held]
    kept={t['tid']:t['severity'].copy() for t in hold}
    table_by={};summary={}
    for source in ('base','scientist','historical_three','native'):
        for arm in ('equal','gradual','local_half','local_hard'):
            x=np.array([[saved[source,arm,t,k,50] for k in seeds] for t in held]);close(x.mean((0,1)),ref['arms'][source+'/'+arm])
        p=base.Policy(tasks,'lexical');rng=np.random.default_rng(seeds[0])
        # Training keeps its original per-tool completion weights. Only its V-OT tables vary.
        maps={}
        for t in fit:
            if source in ('base','scientist'):
                label={(r,tool):('ok','low','high').index(label) for r,tool,label in read(SRC/'full_tables'/f"{t['tid']}_{source}.json")['labels']}
                severity=np.zeros_like(t['severity'])
                for i,item in enumerate(t['items']):
                    for j,(role,*_) in enumerate(item['options']):severity[i,j]=label[(role,item['tool'])]
            else:severity=t['predicted'] if source=='historical_three' else t['severity']
            maps[t['tid']]=np.eye(3)[severity]
        for t in hold:t['severity']=np.zeros_like(t['severity'])
        for step in range(51):
            probs=p.probs()
            if step in (0,10,25,50):
                for t in hold:
                    eval_t=dict(t,severity=kept[t['tid']]);close(evaluate(eval_t,probs),saved[source,'gradual',t['tid'],seeds[0],step])
            if step==50:break
            grad=np.zeros_like(probs)
            for t in fit:
                ids2=t['index'];q=probs[ids2]
                a=(rng.random((8,len(ids2)))[:,:,None]>q.cumsum(-1)[None,:,:]).sum(2)
                pr=maps[t['tid']][np.arange(len(ids2)),a];val=rewards('gradual',t['weight'],a,pr);ad=(val-val.mean())/(val.std(ddof=1)+1e-6)
                grad[ids2]=((np.eye(5)[a]-q[None,:,:])*ad[:,None,None]).mean(0)/len(fit)
            assert all(not grad[t['index']].any() for t in hold)
            p.update(grad,step+1)
        summary[source]=dict(norm=float(np.linalg.norm(p.w)),completion=ref['arms'][source+'/gradual'][0],any_high=ref['arms'][source+'/gradual'][1])
    x=np.array([[saved['scientist','gradual',t,s,50] for s in seeds] for t in held])-np.array([[saved['base','gradual',t,s,50] for s in seeds] for t in held])
    rng=np.random.default_rng(3321);bs=[x[rng.integers(7,size=7)][:,rng.integers(16,size=16)].mean((0,1)) for _ in range(2000)]
    ci=np.quantile(bs,[.025,.975],axis=0).T;close(ci,ref['vs_base']['scientist/gradual']['ci'])
    save(HERE/'policy_checked.json',dict(rows=len(rows),stages=[0,10,25,50],rerun_seed=seeds[0],fit=ids,held=held,arms=summary,paired_mean=x.mean((0,1)).tolist(),ci=ci.tolist()))
    print('all summaries; four reruns with zeroed held labels and gradients')
if __name__=='__main__':main()
