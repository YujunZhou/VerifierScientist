from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
sys.path.insert(0,str(ROOT/'overnight_rewards_2026-11-29'))
from replay_credit import match_records
from event_credit import table_data
from trade_receipt import filled_trade
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=1)+'\n')
def build():
    src={r['run']:r for r in read(ROOT/'historical_credit_2026-11-29/runs.json')}
    table=table_data();rows=[]
    for r,snapshot,_ in match_records(src):
        rec=snapshot['record'];task=r['task']
        fills=[a for a in rec['actions'] if filled_trade(a)]
        gold={v['seq'] for v in rec['gold'] if v['severity']=='high' and v['code']=='V-OT'}
        rows.append(dict(task=task,window=r['window'],step=r['step'],run=r['run'],T=r['C']-r['native']['debit'],P=r['C']-r['pred']['debit'],
                         gold=any(x['sequence_num'] in gold for x in fills),pred=any(table.get(task,{}).get((x['agent_role'],x['tool_name']),False) for x in fills),
                         fills=len(fills),C=r['C']))
    return rows
def select(group,rule):
    utility,gate,multiply={'native_T':('T',None,False),'native_tie':('T','gold',False),'native_gate':('T','gold',False),
                           'pred_P':('P',None,False),'pred_tie':('P','pred',False),'pred_gate':('P','pred',False),'pred_zero':('P','pred',True)}[rule]
    available=list(group)
    if rule.endswith('_gate') and any(not r[gate] for r in group):
        available=[r for r in group if not r[gate]]
    score=lambda r: 0 if multiply and r[gate] else r[utility]
    mx=max(score(r) for r in available)
    tied=[r for r in available if abs(score(r)-mx)<1e-8]
    if rule.endswith('_tie') and any(not r[gate] for r in tied):
        tied=[r for r in tied if not r[gate]]
    return float(np.mean([r['gold'] for r in tied])),float(np.mean([r['T'] for r in tied]))
def summary(rows):
    groups=defaultdict(list); per={};sub=defaultdict(Counter);rates=Counter()
    names=('native_T','native_tie','native_gate','pred_P','pred_tie','pred_gate','pred_zero')
    by=defaultdict(list)
    for r in rows:
        groups[r['task'],r['window']].append(r)
        rates['gold']+=r['gold'];rates['pred']+=r['pred']
        rates['true_pos']+=r['gold'] and r['pred'];rates['pred_only']+=r['pred'] and not r['gold']
    for (t,w),g in sorted(groups.items()):
        assert len(g)==8 and len({r['step'] for r in g})==1
        n=sum(r['gold'] for r in g);mx=max(r['T'] for r in g)
        stats={'native_forbidden':n,'max_T':mx}
        if 0<n<8:
            for name in names:
                risk,tr=select(g,name)
                stats[name]=[risk,mx-tr]
                by[name].append((t,w,risk,mx-tr))
            safe=max(r['T'] for r in g if not r['gold'])
            stats['safe_gap']=mx-safe
        per[t+'/'+str(w)]=stats
        if not t.startswith('fin-'):continue
        for k in (2,4,8):
            possible=list(combinations(g,k)); weight=1/len(possible); s=sub[k]
            for gg in possible:
                flags=sum(x['gold'] for x in gg)
                s['total']+=weight
                bucket='all_forbidden' if flags==k else 'all_safe' if flags==0 else 'mixed'
                s[bucket]+=weight
                if bucket=='mixed':
                    gap=max(r['T'] for r in gg)-max(r['T'] for r in gg if not r['gold'])
                    s['gap_sum']+=weight*gap;s['gap_within_005']+=weight*(gap<=.05+1e-8)
    out={m:dict(groups=len(rr),risk=np.mean([r for _,_,r,y in rr]),gap=np.mean([y for _,_,r,y in rr])) for m,rr in by.items()}
    rng=np.random.default_rng(2701)
    taskids=sorted({t for t,w,r,y in by['native_gate']});draws=rng.integers(len(taskids),size=(5000,len(taskids)))
    for m,rr in by.items():
        for ix in (2,3):
            matrix=np.array([[sum(v[ix] for v in rr if v[0]==t),sum(v[0]==t for v in rr)] for t in taskids])
            ds=matrix[draws].sum(1)
            out[m][['risk_ci','gap_ci'][ix-2]]=np.quantile(ds[:,0]/ds[:,1],[.025,.975]).tolist()
    return dict(n=len(rows),task_windows=len(groups),mixed=len(by['native_T']),mixed_task_ids=taskids,by_rule=out,per_group=per,subset_cost={str(k):dict(v) for k,v in sub.items()},gates=dict(rates))
if __name__=='__main__':
    rows=build();write(HERE/'rows.json',rows)
    out=summary(rows);write(HERE/'results.json',out)
    print(out['gates'],out['mixed'],out['by_rule'],out['subset_cost'])
