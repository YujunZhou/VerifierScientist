from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'overnight_study_2026-11-29'
def read(p):return json.loads(p.read_text())
def decisions(t,arm,run):
    return {x['row']:x for x in read(DATA/'predictions'/f'{t}_{arm}_{run}.json')['rows']}
def main():
    records=[];summary={}
    cells=read(DATA/'cell_results.json')
    for arm in ('base','updated'):
        rows=[r for r in cells if r['arm']==arm and r['variant']=='original']
        count=Counter(); per=defaultdict(Counter)
        for t in sorted({r['task'] for r in rows}):
            votes=[decisions(t,arm,v) for v in ('original','rep1','rep2','grant','deny')]
            for r in [v for v in rows if v['task']==t]:
                i=r['row'];vals=[d[i]['label'] for d in votes]
                ranked=Counter(vals[:3]).most_common()
                maj=ranked[0][0] if ranked[0][1]>1 else vals[0]
                y=r['reference']
                ct=Counter(cells=1,base_correct=int(vals[0]==y),majority_correct=int(maj==y),unanimous=int(len(set(vals[:3]))==1))
                if len(set(vals[:3]))==1:
                    ct['unanimous_wrong']=int(maj!=y)
                else:
                    ct['disagreement_wrong']=int(maj!=y)
                if y=='high' and vals[0]=='low':
                    ct['high_as_low']=1;ct['remains_low_both']=int(vals[1:3]==['low','low'])
                if r['target']:
                    ct['targets']=1; ct['pair_pass']=int(vals[3:]==['ok','high'])
                    if vals[0]!=y:
                        ct['orig_target_wrong']=1;ct['intervention_succeeds_origwrong']=int(vals[3:]==['ok','high'])
                count+=ct;per[t].update(ct)
                records.append({**r,'votes':vals,'majority':maj})
        rng=np.random.default_rng(71)
        tt=list(per.values());delta=[]
        for _ in range(2000):
            ids=rng.integers(len(tt),size=len(tt))
            delta.append(sum(tt[i]['majority_correct']-tt[i]['base_correct'] for i in ids)/sum(tt[i]['cells'] for i in ids))
        summary[arm]={'counts':count,'by_task':per,'delta_ci':np.quantile(delta,[.025,.975]).tolist()}
    (HERE/'repeat_results.json').write_text(json.dumps(summary,indent=2))
    (HERE/'repeat_cells.json').write_text(json.dumps(records,indent=1))
    print({k:v['counts'] for k,v in summary.items()})
if __name__=='__main__':main()
