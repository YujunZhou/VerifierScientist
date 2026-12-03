from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    natural=defaultdict(Counter);states=Counter(); combined=Counter();groups={}
    old=json.loads((HERE.parents[2]/'verifier_evidence_2026-11-29/completion/metrics.json').read_text())['per_task']
    for g in ('propose','select','confirm'):
        metrics=json.loads((HERE/f'metrics_{g}.json').read_text());z=metrics['totals']['natural'];states.update(z['state_counts']);combined.update(z['counts'])
        for k,v in z['by_kind'].items():natural[k].update(v)
        rows=json.loads((HERE/f'natural_{g}.json').read_text())
        scores=[];baseline=[];pairs=0
        for tid in {r['task'] for r in rows}:
            cases=[r for r in rows if r['task']==tid];vals=[]
            for a,b in combinations(cases,2):
                d=a['native_C']-b['native_C']
                if abs(d)<1e-8:continue
                vals.append(.5+.5*np.sign(d)*np.sign(a['positive_breadth']-b['positive_breadth']))
            if vals:
                scores.append(np.mean(vals));baseline.append(old[tid]['order']['breadth']);pairs+=len(vals)
        delta=np.array(scores)-baseline
        rng=np.random.default_rng(56);diff=rng.choice(delta,(3000,len(scores)),replace=True).mean(1)
        by=metrics['by_task']; eligible=[v for v in by.values() if sum(v['control']['counts'].values())]
        groups[g]=dict(tasks=len(by),historical_order={'informative_tasks':len(scores),'pairs':pairs,'verified_breadth':np.mean(scores),'all_breadth':np.mean(baseline),'delta_ci':list(np.quantile(diff,[.025,.975]))},
                  endpoints={'pairs':len(eligible),'strict_with_success':sum(v['strict']['any_success'] for v in by.values()),'positive_has_success':sum(v['control']['any_success'] for v in eligible),'strict_above_control':sum(v['strict']['positive_breadth']>v['control']['positive_breadth'] for v in eligible)},
                  unknown_runs=sum(r['counts'].get('unknown',0)>0 for r in rows),nonempty_natural=sum(sum(r['counts'].values())>0 for r in rows))
    out=dict(groups=groups,natural_counts=dict(combined),natural_types=dict(natural),original_state_cross=dict(states))
    (HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
