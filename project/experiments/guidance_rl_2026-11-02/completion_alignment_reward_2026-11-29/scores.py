from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
from replay_credit import match_records
def read(p):return json.loads(p.read_text())
def sign(v):return int(v>1e-8)-int(v< -1e-8)
def main():
    data={r['run']:r for r in read(ROOT/'benchmark_parity_2026-11-29/runs.json')};samples=defaultdict(list);out={}
    for r,s,_ in match_records(data):
        v=s['reward'];c=r['C'];S=v['verifier_sar'];G=v['oracle_sar_aligned'];R=v['score']
        assert abs(c-v['tcr_det'])<1e-8 and abs(R-(c+S)/2)<1e-8
        official=r['modes']['official_rules']['C']
        samples[r['task'],r['step']].append(dict(run=r['run'],step=r['step'],task=r['task'],C=c,S=S,G=G,R=R,new_C=official,new_R=(official+S)/2))
    allrows=[];groupstats=Counter();events=[];moments={}
    for (task,step),rows in samples.items():
        assert len(rows)==8
        ct=Counter();rr=np.array([[r[k] for k in ('C','new_C','R','new_R','S','G')] for r in rows]);diff=rr[:,1]-rr[:,0]
        ct['changed']=int(max(diff)>1e-8);ct['uniform_gain']=int(max(diff)>1e-8 and np.ptp(diff)<1e-8)
        ct['nonuniform_gain']=int(np.ptp(diff)>1e-8)
        centered=rr-rr.mean(axis=0);allrows.extend(centered.tolist())
        moments[task]=moments.get(task,np.zeros((6,6)))+centered.T@centered
        for idx,(a,b) in enumerate(centered[:,2:4]):
            if sign(a)!=sign(b):
                ct['different_advantage']+=1;ct['strict_flip']+=sign(a)*sign(b)<0
                events.append(dict(run=rows[idx]['run'],task=task,step=step,old_adv=float(a),new_adv=float(b)))
        for i,j in combinations(range(8),2):
            old=sign(rr[i,2]-rr[j,2]);new=sign(rr[i,3]-rr[j,3])
            ct['old_or_new_tie']+=old!=new and old*new==0
            ct['pair_reverse']+=old*new<0
        ct['changed_group_different_signs']=int(ct['different_advantage']>0)
        ct['changed_group_same_signs']=int(ct['changed'] and not ct['different_advantage'])
        out[task+'/'+str(step)]=dict(ct);groupstats.update(ct)
    allrows=np.array(allrows); corr={}
    for i,k in enumerate(('C','new_C','R','new_R','S')):
        corr[k]=float(np.corrcoef(allrows[:,i],allrows[:,-1])[0,1])
    m=np.stack([moments[t] for t in sorted(moments)]);idx=np.random.default_rng(7714).integers(len(m),size=(5000,len(m)));draw=m[idx].sum(1)
    def cr(i):return draw[:,i,5]/np.sqrt(draw[:,i,i]*draw[:,5,5])
    change=np.quantile(cr(3)-cr(2),[.025,.975]).tolist()
    (HERE/'results.json').write_text(json.dumps(dict(n=len(data),groups=len(samples),totals=groupstats,group_centered_pearson_to_G=corr,correlation_change_ci=change,groups_detail=out,changed_examples=events),indent=1)+'\n')
    print(groupstats,corr)
if __name__=='__main__':main()
