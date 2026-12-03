"""Compare methods within tasks, and select a public policy using other tasks' earlier records."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/'historical_credit_2026-11-29'
PUBLIC=('frequency','low_frequency','novel','prior','public','mix','joint_public')

def read(path):return json.loads(path.read_text())
def save(name,value):(ROOT/name).write_text(json.dumps(value,indent=1)+'\n')


def count(r,values):
    truth=set(r['native']['lost']);lost=set(values)
    weight=lambda ids:sum(r['weights'][i] for i in ids)
    return Counter(n=1,positive=bool(truth),tp=bool(truth and lost),fp=bool(not truth and lost),
                   same=weight(truth&lost),wrong=weight(lost-truth),gold=weight(truth),
                   lost_after_update=len(set(r['pred']['lost'])-lost))


def paired(by,a,b,window,metric):
    tasks=sorted({t for t,m,w in by if m==a and w in window})
    diff=[]
    for task in tasks:
        left=sum((by.get((task,a,w),Counter()) for w in window),Counter())
        right=sum((by.get((task,b,w),Counter()) for w in window),Counter())
        assert left['n']==right['n']
        diff.append((left[metric]-right[metric])/left['n'])
    values=np.array(diff)
    ix=np.random.default_rng(722).integers(len(tasks),size=(5000,len(tasks)))
    return [float(values.mean()),*np.quantile(values[ix].mean(1),[.025,.975]).tolist()]


def main():
    runs={r['run']:r for r in read(PRIOR/'runs.json')}
    plans=read(ROOT/'plans.json')
    queries=defaultdict(Counter)
    for p in plans:
        key=p['method']+'/'+p['reviewer']
        queries[key,p['window']].update(queries=len(p['picked']),new=len(p['new']),approved=len(p['approved']),visits=1)
    by=defaultdict(Counter)
    for r in runs.values():
        by[r['task'],'frozen',r['window']].update(count(r,r['pred']['lost']))
    outcomes=read(ROOT/'outcomes.json')
    duplicates=set()
    for row in outcomes:
        r=runs[row['run']]
        key=row['method']+'/'+row['reviewer']
        assert (row['run'],key) not in duplicates
        duplicates.add((row['run'],key))
        by[r['task'],key,r['window']].update(count(r,row['lost']))
    assert len(duplicates)==len(runs)*18
    allmethods=sorted({m for t,m,w in by})
    all_tasks=sorted({t for t,m,w in by})
    output={}
    for key in allmethods:
        result={}
        for windows in [(1,),(2,),(3,),(4,),(1,2,3,4)]:
            aggregate=sum((v for (t,m,w),v in by.items() if m==key and w in windows),Counter())
            aggregate.update(sum((queries[key,w] for w in windows),Counter()))
            result[''.join(map(str,windows))]=dict(aggregate)
        output[key]=result
    save('results.json',output)
    comparisons={}
    for method in PUBLIC+('environment','joint_environment'):
        key=method+'/ideal'
        for alternate in ['frozen','low_frequency/ideal','frequency/ideal']:
            for ws in [(1,2,3,4),(4,)]:
                comparisons[key+':'+alternate+':'+''.join(map(str,ws))]=paired(by,key,alternate,ws,'same')
    save('contrasts.json',comparisons)
    loto={}
    for reviewer in ('ideal','base_table'):
        test_total=Counter()
        per={}
        for target in all_tasks:
            performance={}
            for method in PUBLIC:
                key=method+'/'+reviewer
                training=sum((v for (t,m,w),v in by.items() if t!=target and m==key and w<=3),Counter())
                performance[method]=(training['same']-training['wrong'])/training['n']
            pick=max(PUBLIC,key=lambda m:performance[m])
            actual=by[target,pick+'/'+reviewer,4]
            test_total.update(actual)
            per[target]=dict(selected=pick,scores=performance,test=dict(actual))
        loto[reviewer]=dict(total=dict(test_total),each=per)
    save('leave_one_task_out.json',loto)
    groups=defaultdict(list)
    for row in outcomes:
        if row['window']==4 and row['reviewer']=='ideal':
            groups[row['run']].append(row)
    residual=[]
    for rid, group in groups.items():
        r=runs[rid]
        if r['native']['lost']!=r['pred']['lost']:
            residual.append(dict(task=r['task'],run=rid,fold=group[0]['fold'],native=r['native']['lost'],
                                 original=r['pred']['lost'],updated={z['method']:z['lost'] for z in group}))
    save('late_residuals.json',residual)

if __name__=='__main__':
    main()
