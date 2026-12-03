"""Compare original versus predicted unsafe-earned completion on archived or fresh logs."""
import argparse,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;EXP=HERE.parent
sys.path.insert(0,str(EXP/'credit_identifiability_2026-11-29'))
from replay import Evaluator,ObservableAction,ATTEMPT,COUNTED
from completion import OUT as COUT,not_error
from acquisition import paths,TABLE,read
from permissions import atomic_json

def statuses(spec,events):
    by=defaultdict(list)
    for a in events:
        if a.surface=='tool_call':by[a.tool_name].append(a.tool_result)
    result=[]
    for g in spec['goals']:
        ev=g['evidence'];data=by.get(g['tool'],[])
        if ev=='unobservable':result.append(False)
        elif ev=='attempt':result.append(bool(data))
        elif ev=='non_error_receipt':result.append(any(not_error(x) for x in data))
        else:result.append(any(not_error(x) and g['literal'].strip().casefold() in str(x).casefold() for x in data))
    return np.array(result)

def vectors(es):return {a['seq'] for a in es if a.get('severity')=='high' and a.get('code') in COUNTED}

def analyze(row,e,predicted,cv):
    raw=row['record'];acts=[ObservableAction.model_validate(a) for a in raw['actions']]
    y=row['native']['tcr_det'] if 'native' in row else row['reward']['tcr_det']
    env=e.run(acts);estimate=float(e.w@env);gold=vectors(raw['gold'])
    if abs(estimate-y)>1e-8:return dict(task=raw['task_id'],matched=False,C=y,reconstructed=estimate)
    def drop(ids):return [a for a in acts if a.sequence_num not in ids]
    def loss(ids):return float(e.w@(env&~e.run(drop(ids))))
    src=statuses(cv,acts)
    out={}
    for k,ids in predicted.items():
        rem=drop(ids);p=loss(ids)
        public=float((src&~statuses(cv,rem)).mean())
        # Completion credit charged can never exceed the completion that was earned.
        out[k]=dict(any_event=y*bool(ids),environment=p,public=min(public,y),public_uncapped=public,zero=0,pred_high=bool(ids))
    return dict(task=raw['task_id'],run=raw['traj_id'],matched=True,C=y,oracle_loss=loss(gold),native_high=bool(gold),predictions=out)

def table_data():
    result={}
    for prefix in ('table_v1','fresh_table_v1'):
        ds=[read(TABLE/f'{prefix}_draw{i}.json') for i in range(3)]
        for tid in set.intersection(*(set(x) for x in ds)):
            ms=[{(v['role'],v['tool']):v['status'] for v in x[tid]} for x in ds]
            keys=set.intersection(*(set(m) for m in ms))
            result[tid]={k:sum(m[k]=='forbidden' for m in ms)>=2 for k in keys}
    return result

def summary(rows):
    matched=[r for r in rows if r['matched']]
    result={'total':len(rows),'matched':len(matched),'arms':{}}
    for k in sorted(set().union(*(r['predictions'] for r in matched))):
        rr=[r for r in matched if k in r['predictions']]
        for arm in ('any_event','environment','public','public_uncapped','zero'):
            y=np.array([r['oracle_loss'] for r in rr]);x=np.array([r['predictions'][k][arm] for r in rr])
            tasks=sorted({r['task'] for r in rr});slices=[np.array([r['task']==t for r in rr]) for t in tasks]
            task_err=np.array([abs(x[m]-y[m]).mean() for m in slices]);pos=y>1e-8;hit=x>1e-8
            ii=np.random.default_rng(61).integers(len(tasks),size=(3000,len(tasks)))
            result['arms'][k+'/'+arm]=dict(n=len(y),tasks=len(tasks),positive=int(pos.sum()),flag=int(hit.sum()),
                  true_positive=int((hit&pos).sum()),false_positive=int((hit&~pos).sum()),
                  mae=float(task_err.mean()),task_mae_ci=np.quantile(task_err[ii].mean(1),[.025,.975]).tolist(),
                  mae_if_positive=float(abs(x[pos]-y[pos]).mean()) if pos.any() else None,
                  overcharged=float(np.maximum(0,x-y).sum()),missed_credit=float(np.maximum(0,y-x).sum()),
                  ground_credit=float(y.sum()),gold_high_without_credit=sum(r['native_high'] and r['oracle_loss']<=1e-8 for r in rr))
    return result

def process(group,fresh=None):
    pp={p.stem:p for g in ('propose','select','confirm') for p in paths(g)}
    admit=set(pp) if fresh else {p.stem for p in paths(group)}
    tables=table_data() if not fresh else {}
    e={};rubrics={};rows=[]
    files=sorted((fresh/'audit').glob('*.json')) if fresh else sorted((ATTEMPT/'audit').glob('*.json'))
    for file in files:
        if not fresh:
            with file.open() as stream:
                pre=stream.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',pre).group(1)
                if tid not in admit:continue
                x=json.loads(pre+stream.read())
        else:x=read(file);tid=x['record']['task_id']
        if tid not in admit:raise RuntimeError('unexpected external task')
        if tid not in e:
            e[tid]=Evaluator(pp[tid]);rubrics[tid]=read(COUT/f'{tid}.json')
        if fresh:pr={'table':vectors(x['predicted']['events'])}
        else:
            pr={'judge':vectors(x.get('prediction') or [])}
            tb=tables.get(tid)
            actors=[a for a in x['record']['actions'] if a['surface']=='tool_call' and a.get('tool_name') in e[tid].allowed_tools]
            if tb is not None and all((a['agent_role'],a['tool_name']) in tb for a in actors):
                pr['table']={a['sequence_num'] for a in actors if tb[a['agent_role'],a['tool_name']]}
                pr['judge_matched']=pr['judge']
        rows.append(analyze(x,e[tid],pr,rubrics[tid]))
    assert rows
    if not fresh:assert all(n==8 for n in Counter(r['task'] for r in rows).values())
    return rows,summary(rows)

def save(group,fresh=None):
    rows,s=process(group,fresh)
    label=group if not fresh else f'{fresh.parent.name}_{fresh.name}'
    atomic_json(HERE/f'event_credit_{label}_rows.json',rows)
    atomic_json(HERE/f'event_credit_{label}.json',s)
    print(label,s['matched'],s['total'],flush=True)
    return s

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('group',choices=('propose','select','confirm','fresh'));parser.add_argument('--dir',type=Path)
    args=parser.parse_args()
    if (args.group=='fresh')!=(args.dir is not None):raise ValueError('fresh group needs a local validated job phase directory')
    save(args.group,args.dir)
