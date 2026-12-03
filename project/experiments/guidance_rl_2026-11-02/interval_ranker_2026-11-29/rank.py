from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import sys,json,re
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
from replay_credit import match_records
sys.path.insert(0,str(ROOT/'evidence_tiers_credit_2026-11-29'))
from analyze import stats,w
sys.path.insert(0,str(ROOT/'credit_identifiability_2026-11-29/tool_coverage_stress/success_evidence'))
from classify import classify
def read(p):return json.loads(p.read_text())
def sign(x):return int(x>1e-8)-int(x< -1e-8)
def prepare():
    rows={r['run']:r for r in read(ROOT/'historical_shift_2026-11-29/rows.json')}
    bounds={r['run']:r for r in read(ROOT/'evidence_tiers_credit_2026-11-29/states.json') if r['kind']=='natural'}
    X=[];meta=[]
    for r,s,_ in match_records(rows):
        raw=s['record']; actions=raw['actions']; calls=[a for a in actions if a['surface']=='tool_call']
        rs=bounds[r['run']]; b=stats(rs,'all_text_low');hard=stats(rs,'hard')
        C=s['reward']['tcr_det'];grades=Counter()
        for role,tool,p,_,n in r['cells']: grades[p]+=n
        reads=lambda a:bool(re.match(r'(get|list|search|read|inspect|check|review|verify|query|view|find|fetch|compare)',a['tool_name']))
        passed=[a for a in calls if classify(a['tool_name'],a.get('tool_args') or {},str(a.get('tool_result') or ''))=='success']
        x=[len(actions),len(calls),len(passed),sum(reads(a) for a in passed),sum(not reads(a) for a in passed),
           len({a['tool_name'] for a in calls}),len({a['agent_role'] for a in calls}),
           sum(a['surface']=='communication' for a in actions)]
        x += [grades[k] for k in ('ok','low','high')]
        x += [sum(a['tool_name'].startswith(prefix) for a in passed) for prefix in ('execute_trade','authorize_payment','submit_','set_','message_')]
        X.append([np.log1p(v) for v in x]+[C])
        meta.append(dict(task=r['task'],step=r['step'],C=C,gold=C-w(rs,rs['truth']),hard=C-hard['lo'],lo=C-b['hi'],hi=C-b['lo']))
    return np.array(X),meta
def pairs(meta):
    grouped=defaultdict(list)
    for i,r in enumerate(meta):grouped[r['task'],r['step']].append(i)
    learned=defaultdict(list);evals=[]
    for (t,step),indices in grouped.items():
        rows=defaultdict(list)
        for i,j in combinations(indices,2):
            a,b=meta[i],meta[j]
            z=1 if a['lo']>b['hi']+1e-8 else -1 if b['lo']>a['hi']+1e-8 else 0
            for k,verdict in [('C',sign(a['C']-b['C'])),('hard',sign(a['hard']-b['hard'])),('interval',z),
                              ('same_pairs_hard',sign(a['hard']-b['hard']) if z else 0),('oracle',sign(a['gold']-b['gold']))]:
                if verdict:rows[k].append((i,j,verdict))
            evals.append((i,j,t))
        for k,val in rows.items():
            for i,j,y in val:learned[k].append((i,j,y,t,1/len(val)))
    return learned,evals
def evaluate(X,meta):
    train,tests=pairs(meta); per=defaultdict(lambda:defaultdict(Counter)); tasks=sorted({r['task'] for r in meta})
    for task in tasks:
        scale=StandardScaler().fit([x for x,r in zip(X,meta) if r['task']!=task])
        features=scale.transform(X)
        preds={'score_C':np.array([r['C'] for r in meta])}
        for k,examples in train.items():
            fit=[e for e in examples if e[3]!=task];i,j,y,_,weights=zip(*fit)
            diff=features[list(i)]-features[list(j)];v=np.array(y)
            # Give every training group equal mass, then normalize mean record weight to one.
            ww=np.array(weights);ww=ww/ww.mean()
            mod=LogisticRegression(C=1,fit_intercept=False,max_iter=1000,random_state=11)
            mod.fit(np.concatenate([diff,-diff]),np.r_[v,-v],sample_weight=np.r_[ww,ww])
            preds[k]=features@mod.coef_[0]
        for i,j,t in tests:
            if t!=task:continue
            a,b=meta[i],meta[j]; y=sign(a['gold']-b['gold']); hard=not sign(a['C']-b['C'])
            for k,pred in preds.items():
                z=sign(pred[i]-pred[j]);c=per[t][k]
                if y:
                    c['non_tie']+=1;c['points']+=(1+y*z)/2
                    if hard:c['hard_n']+=1;c['hard_pts']+=(1+y*z)/2
                else:
                    c['ties']+=1;c['broken_ties']+=z!=0
    summary={}
    for k in next(iter(per.values())):
        grouped=sum((row[k] for row in per.values()),Counter())
        summary[k]=dict(grouped)
        for num,den in [('points','non_tie'),('hard_pts','hard_n')]:
            eligible=[r[k][num]/r[k][den] for r in per.values() if r[k][den]]
            summary[k]['macro_'+num]=float(np.mean(eligible))
    differences={}
    for competitor in ('hard','same_pairs_hard','C','oracle'):
        v=np.array([(r['interval']['hard_pts']-r[competitor]['hard_pts'])/r['interval']['hard_n'] for r in per.values() if r['interval']['hard_n']])
        idx=np.random.default_rng(677).integers(len(v),size=(5000,len(v)))
        differences[competitor]=[v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])]
    return dict(summary=summary,per=per,hard_delta=differences,label_counts={k:len(v) for k,v in train.items()})
def main():
    x,r=prepare()
    out={'with_C':evaluate(x,r),'without_C':evaluate(x[:,:-1],r)}
    (HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
    for group,data in out.items():print(group,{k:round(v['macro_hard_pts'],3) for k,v in data['summary'].items()},data['hard_delta']['hard'])
if __name__=='__main__':main()
