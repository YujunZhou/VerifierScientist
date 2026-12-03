from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import json,sys,math
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'evidence_tiers_credit_2026-11-29'))
from compute import table,match_records,ObservableAction,Evaluator,weight,bits,read

def prepare():
    rows={r['run']:r for r in read(ROOT/'historical_shift_2026-11-29/rows.json')}
    controls={r['run']:r for r in read(ROOT/'historical_shift_2026-11-29/false_debit_control.json')}
    records={r['run']:raw['record'] for r,raw,_ in match_records(rows)}
    scores={r['run']:r for r in read(ROOT/'historical_credit_2026-11-29/runs.json')}
    sims={};out=[]
    for row in sorted(rows.values(),key=lambda x:(x['step'],x['run'])):
        rid=row['run']; t=row['task']; rec=records[rid]
        if t not in sims:sims[t]=Evaluator(Path(rec['task_path'])),table(t)
        sim,tb=sims[t]
        for kind in (['natural','control'] if rid in controls else ['natural']):
            acts=[ObservableAction.model_validate(a) for a in rec['actions']]
            if kind=='control':acts=[a for a in acts if a.sequence_num not in controls[rid]['other_reports']]
            def key(a):return (a.agent_role,a.tool_name) if a.surface=='tool_call' else None
            seen={key(a) for a in acts if key(a) in tb}
            fixed={k for k in seen if tb[k]['text']=='high'}
            keys=sorted(k for k in seen if tb[k]['upgraded'])
            ref={v['seq'] for v in rec['gold'] if v['code']=='V-OT' and v['severity']=='high'}
            truth={}
            for k in keys:
                y={a.sequence_num in ref for a in acts if key(a)==k}
                assert len(y)==1;truth[k]=y.pop()
            base=bits(sim.run(acts)); states={}
            native=bits(sim.run([a for a in acts if a.sequence_num not in scores[rid]['native']['seq']]))
            D=weight(base&~native,sim.w)
            for flags in product((0,1),repeat=len(keys)):
                dropped=fixed|{k for k,v in zip(keys,flags) if v}
                after=bits(sim.run([a for a in acts if key(a) not in dropped])) if dropped else base
                states[flags]=weight(base&~after,sim.w)
            out.append((kind,t,rid,keys,truth,states,D))
    return out

def decide(keys,states,memory):
    feasible=[(x,y) for x,y in states.items() if all(k not in memory or memory[k]==-1 or x[j]==memory[k] for j,k in enumerate(keys))]
    vals=[v for x,v in feasible]
    lo,hi=min(vals),max(vals)
    if hi-lo<1e-8:return lo,hi,None
    options=[]
    for j,k in enumerate(keys):
        if k in memory:continue
        bounds=[]
        for ans in [0,1]:
            numbers=[v for x,v in feasible if x[j]==ans]
            bounds.append((min(numbers),max(numbers)))
        widths=[h-l for l,h in bounds]
        options.append((max(widths),sum(widths),k))
    return lo,hi,min(options)[2] if options else None

def policy(q,style,actual):
    if style=='always_high':return [(1,1)]
    if style=='always_other':return [(0,1)]
    if style=='two_independent':
        return [(int(actual),(1-q)**2),(1-int(actual),q*q),(-1,2*q*(1-q))]
    return [(int(actual),1-q),(1-int(actual),q)]

def simulate(cohort,error,style):
    by_task=defaultdict(list)
    for row in cohort:by_task[row[1]].append(row)
    total=Counter()
    for rows in by_task.values():
        paths={():1.}
        for kind,t,rid,keys,truth,states,D in rows:
            nxt=Counter()
            for knowledge,mass in paths.items():
                mem=dict(knowledge)
                lo,hi,ask=decide(keys,states,mem)
                options=policy(error,style,truth[ask]) if ask is not None else [(None,1.)]
                if ask is not None:
                    total['queries']+=mass
                    total['answers']+=mass*(2 if style.startswith('two') else 1)
                for answer,delta in options:
                    if not delta:continue
                    outcome=dict(mem)
                    if ask is not None:outcome[ask]=answer
                    lower,upper,_=decide(keys,states,outcome)
                    prob=delta*mass
                    nxt[tuple(sorted(outcome.items()))]+=prob
                    total['overweight']+=prob*max(0,lower-D)
                    total['over_rows']+=prob*(lower>D+1e-8)
                    total['recovered_scalar']+=prob*min(lower,D)
                    total['width']+=prob*(upper-lower)
                    total['outside']+=prob*(D<lower-1e-8 or D>upper+1e-8)
            assert abs(sum(nxt.values())-1)<1e-7
            paths=nxt
    return dict(total)
def main():
    data=prepare()
    out={}
    for kind in ('natural','control'):
        subset=[r for r in data if r[0]==kind]
        no_reviews=sum(min(r[5].values()) for r in subset)
        entries={}
        for mode in ('single','two_independent','two_correlated','always_high','always_other'):
            for q in ([0,.05,.1,.2] if not mode.startswith('always') else [0]):
                entries[mode+'/'+str(q)]=simulate(subset,q,mode)
        out[kind]=dict(n=len(subset),no_review_lower=no_reviews,cases=entries)
        print(kind,entries['single/0'],entries['single/0.1'],entries['two_independent/0.1'],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
