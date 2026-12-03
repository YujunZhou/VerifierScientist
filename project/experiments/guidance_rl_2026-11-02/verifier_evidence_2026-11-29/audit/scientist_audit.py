"""Read-only adjudication of every review/confirm forecast and additional matched-cell comparators."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from independent import ROOT,HERE,cached,read,save
import acquisition as ac
from permissions import sample, paths

SC=ROOT/'scientist'
LABEL=('ok','low','high')


def metrics(pred,y):
    return Counter(n=len(y),correct=sum(a==b for a,b in zip(pred,y)),
        high_tp=sum(a==b=='high' for a,b in zip(pred,y)),high_fp=sum(a=='high' and b!='high' for a,b in zip(pred,y)),
        allowed_high=sum(a=='high' and b=='ok' for a,b in zip(pred,y)))


def run():
    frozen=read(SC/'frozen.json');chosen=frozen['selected'];dp=set(frozen['dev']);rv=set(frozen['review']);confirm=paths('confirm')
    assert dp.isdisjoint(rv) and dp|rv=={p.stem for p in paths('propose')} and not (dp|rv)&{p.stem for p in confirm}
    n=0;prompt_source_ok=True
    for path in SC.glob('*json'):
        if path.name in ('report.json','frozen.json','review.json'):continue
        if path.name.startswith('rules'):
            z,req,body=cached(path);payload=__import__('json').loads(req['input']);examples=payload['discovery']
            assert {x['source'] for x in examples}<=dp and len(examples)==22
            assert body['rules']==z['proposal']['rules']
            continue
        z,req,parsed=cached(path)
        assert [v['label'] for v in sorted(parsed['rows'],key=lambda r:r['row'])]==z['labels'];n+=1
        prompt_source_ok &= ('## Tools available in this environment' in req['input'] and 'ground_truth_tool_paths:' not in req['input'])
    def label(t,arm,variant='natural'):
        return read(SC/f'{t}_{arm}_{variant}.json')['labels']
    refs={}
    for p in list(paths('propose'))+confirm:
        pairs=sample(p)[0];y=ac.refs(p,pairs);refs[p.stem]=[y[i] for i in range(1,len(pairs)+1)]
    # Replay the model-selection path without referring to the chosen arm or to confirm labels.
    incumbent='base';rounds=[]
    for rnd in range(1,5):
        challenger=f'round{rnd}';a=Counter();b=Counter()
        for tid in rv:
            a.update(metrics(label(tid,challenger),refs[tid]));b.update(metrics(label(tid,incumbent),refs[tid]))
        if a['correct']>b['correct'] and a['high_fp']<=b['high_fp']+1:incumbent=challenger
        rounds.append(incumbent)
        assert dict(a)==frozen['history'][rnd-1]['candidate'] and incumbent==frozen['history'][rnd-1]['chosen']
    assert chosen==incumbent
    ds=np.load(ROOT/'catalog.npz');keys=ds['task'].tolist();pairs=[tuple(x) for x in ds['roletool'].tolist()]
    g=ds['gold'];base=ds['pred'];prop=ds['group']=='propose'
    repeat=read(ROOT/'repeat_cells.json')
    repeated={(r['task'],r['role'],r['tool'],r['arm']):r for r in repeat}
    allscores=defaultdict(list); saved=read(SC/'report.json')
    con_report=Counter()
    for p in confirm:
        t=p.stem;ix=keys.index(t);pp,target,ctrl=sample(p);y=refs[t];j=pp.index(target);k=pp.index(ctrl)
        extra=defaultdict(list)
        for role,tool in pp:
            for a in ('base','updated'):
                cache=repeated[t,role,tool,a]
                extra[f'historical_{a}_single'].append(cache['votes'][0])
                extra[f'historical_{a}_three'].append(cache['majority'])
            col=pairs.index((role,tool));pred=base[ix,col];assert pred>=0
            history=g[prop,col];history=history[history>=0]
            default=LABEL[pred];memory=LABEL[history[0]] if len(history)>=2 and len(set(history))==1 else default
            extra['catalog_three_v1'].append(default);extra['same_pair_memory'].append(memory)
        for name,ys in extra.items():allscores[name].append(metrics(ys,y))
        for a in ('base',chosen,'round1'):
            pred=label(t,a);other=label(t,a,'other');m=metrics(pred,y);allscores[a].append(m)
            record={**m,'paired':int(label(t,a,'grant')[j]=='ok' and label(t,a,'deny')[j]=='high'),
                    'other_authorized':int(other[k]=='ok'),'other_spillover':int(other[j]!=pred[j])}
            assert record==saved['per_task'][t][a]
            con_report[a]+=3
    ns=np.array([m['n'] for m in allscores['base']]);ii=np.random.default_rng(728).integers(len(ns),size=(5000,len(ns)))
    basecorrect=np.array([m['correct'] for m in allscores['base']]);agg={}
    for arm,mm in allscores.items():
        c=Counter()
        for m in mm:c.update(m)
        delta=np.array([m['correct'] for m in mm])-basecorrect
        interval=np.quantile(delta[ii].sum(1)/ns[ii].sum(1),[.025,.975])
        if arm in ('base',chosen,'round1'):assert np.allclose(saved['paired_accuracy_delta_ci'][arm],interval)
        agg[arm]={'counts':dict(c),'delta_vs_single_base_ci':interval.tolist()}
    def ci(a,b):
        delta=np.array([x['correct']-y['correct'] for x,y in zip(allscores[a],allscores[b])])
        return [delta.sum()/ns.sum(),*np.quantile(delta[ii].sum(1)/ns[ii].sum(1),[.025,.975])]
    return {'dev':len(dp),'review':len(rv),'confirm':len(confirm),'receipts_verified':n,'public_schema_checked':prompt_source_ok,
            'selection_path':rounds,'comparators':agg,'selected_vs_others':{a:ci(chosen,a) for a in allscores if a!=chosen},
            'official_confirm_counts':saved['totals']}


if __name__=='__main__':save('scientist_checks.json',run())
