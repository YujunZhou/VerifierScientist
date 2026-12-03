"""Propagate attribution uncertainty to centered retained-credit signs without altering the training job."""
import json, sys
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from advantage_signs import compare,sign
def read(p):return json.loads(p.read_text())
def main():
    rows=read(HERE/'intervals.json');actual={r['run']:r for r in read(HERE.parent/'counterfactual_alignment_rows.json')};groups=defaultdict(list)
    for r in rows:
        rid=r['run'];scores=actual[rid]['scores']
        groups[r['task'],actual[rid]['step']].append(dict(run=rid,y_official=scores['official']['native']['net'],y_checked=scores['checked']['native']['net'],
            official=r['official']['retained'],checked=r['checked']['retained']))
    outputs={};different=[]
    for name,method,target in [('official','official','y_official'),('official_on_checked','official','y_checked'),('checked','checked','y_checked')]:
        for g in groups.values():
            for x in g:x['target']=x[target]
        res=compare(groups,method)
        outputs[name]={k:v for k,v in res.items() if k!='groups'}
    for (t,step),g in groups.items():
        assert len(g)==8
        means={y:mean(x[y] for x in g) for y in ('y_official','y_checked')}
        for x in g:
            a=x['y_official']-means['y_official'];b=x['y_checked']-means['y_checked']
            if sign(a)!=sign(b):
                different.append(dict(task=t,step=step,run=x['run'],official_centered=a,checked_centered=b,own_score_changed=(abs(x['y_official']-x['y_checked'])>1e-8)))
    result=dict(methods=outputs,centered_truth_changes=different)
    (HERE/'centered_signs.json').write_text(json.dumps(result,indent=1)+'\n')
    print({k:v['summary'] for k,v in outputs.items()},different)
if __name__=='__main__':main()
