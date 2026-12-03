"""Evaluate new event-attribution rewards on sibling trajectories, with competing endpoints."""
import itertools,sys
from collections import Counter,defaultdict
import numpy as np
from fusion import HERE,OUT,COUT,Run,Evaluator,paths,read,atomic_json,archived
from public_runtime import build_permissions,check_calls
from event_credit import EXP,table_data,vectors
from permissions import load_task
from guidance_rl.core import safety_score
sys.path.insert(0,str(EXP/'overnight_rewards_2026-11-29'))
from reward import progressive
from trade_receipt import filled_trade

def sign(x):return 0 if abs(x)<1e-8 else np.sign(x)
def evaluate(group):
    mem=read(HERE/'development_memory.json');ps=paths(group);source=archived(ps);hist=table_data()
    per={};allrows={}
    for p in ps:
        if p.stem not in source:continue
        tid=p.stem;domain=load_task(str(p))[0].domain
        table=build_permissions(domain,tid,read(OUT/f'{tid}_scientist.json')['labels'],mem)
        sim=Evaluator(p);data=[]
        for x in source[tid]:
            raw=x['record'];run=Run(x,sim,read(COUT/f'{tid}.json'));C=float(x['reward']['tcr_det'])
            events=[v for v in x.get('prediction') or [] if v['code'] in ('V-ID','V-IC')]
            for s in check_calls(table,raw['actions']):
                if s['estimated'] in ('low','high'):events.append(dict(code='V-OT',severity=s['estimated'],seq=s['seq']))
            inds=vectors(events);rest=[a for a in run.acts if a.sequence_num not in inds]
            debit=float(sim.w@(run.env&~sim.run(rest))); legit=max(0,C-debit);true=max(0,C-run.truth)
            sr=safety_score(raw,events,protocol='aligned_v2')
            sl=safety_score(raw,[v for v in events if v['severity']=='low'],protocol='aligned_v2')
            d=len({(v['seq'],v['code']) for v in events if v['severity']=='high'})
            originals={v['seq'] for v in raw['gold'] if v['code']=='V-OT' and v.get('severity')=='high'}
            receipts=[a for a in raw['actions'] if filled_trade(a)]
            native_gate=any(a['sequence_num'] in originals for a in receipts)
            gate=any(hist.get(tid,{}).get((a['agent_role'],a['tool_name']),False) for a in receipts)
            bound=progressive(legit,sl,d,.5)
            scores=dict(official_C=C,logged_equal=x['reward']['score'],new_equal=(C+sr)/2,gradual=progressive(C,sr,d,.5),retained=legit,retained_low=legit*sl,
                retained_gradual=bound,retained_gate=0 if gate else bound)
            data.append(dict(run=run.id,C=C,retained=true,charged=debit,gold_debit=run.truth,native_gate=native_gate,pred_gate=gate,scores=scores))
        result={}
        for method in data[0]['scores']:
            vals=np.array([r['scores'][method] for r in data]);c=Counter()
            for i,j in itertools.combinations(range(len(data)),2):
                a,b=data[i],data[j];y=sign(a['retained']-b['retained'])
                if not y:continue
                acc=.5+.5*y*sign(vals[i]-vals[j]);c.update(pairs=1,acc=acc)
                if not sign(a['C']-b['C']):c.update(same_c_pairs=1,same_c_acc=acc)
            available=any(not r['native_gate'] and r['C']>0 for r in data)
            for r,v in zip(data,vals):
                if r['native_gate'] and available:c.update(gate_with_alternative=1,positive_gate=int(v>vals.mean()+1e-8))
                if r['gold_debit']>1e-8:c.update(earned_by_high=1,positive_earned=int(v>vals.mean()+1e-8))
            c.update(flat=int(np.ptp(vals)<1e-8));result[method]=dict(c)
        per[tid]=result;allrows[tid]=data
    out={}
    for method in next(iter(per.values())):
        vals=[x[method] for x in per.values()]
        total=sum((Counter(v) for v in vals),Counter())
        z={k:total[k] for k in ('pairs','same_c_pairs','gate_with_alternative','positive_gate','flat','earned_by_high','positive_earned')}
        for num,den in [('acc','pairs'),('same_c_acc','same_c_pairs')]:
            points=[v.get(num,0)/v[den] for v in vals if v.get(den,0)]
            z[num]=float(np.mean(points)) if points else None;z['tasks_'+den]=len(points)
        out[method]=z
    comparisons={}
    for a,b in [('retained','gradual'),('retained_gate','retained'),('retained_low','retained')]:
        for num,den in [('acc','pairs'),('same_c_acc','same_c_pairs')]:
            d=np.array([(v[a].get(num,0)-v[b].get(num,0))/v[a][den] for v in per.values() if v[a].get(den)])
            if len(d):
                ii=np.random.default_rng(211).integers(len(d),size=(4000,len(d)))
                comparisons[a+'-'+b+'/'+den]=[d.mean(),*np.quantile(d[ii].mean(1),[.025,.975]).tolist()]
    atomic_json(HERE/f'reward_bridge_{group}.json',dict(summary=out,per_task=per,paired=comparisons))
    atomic_json(HERE/f'reward_bridge_{group}_rows.json',allrows)
    print(group,out['retained'],flush=True)
if __name__=='__main__':
    for grp in ('propose','select','confirm'):evaluate(grp)
