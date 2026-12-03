"""Paired changes on common tasks; each task contributes eight trajectories per period."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent


def main():
    rows=json.loads((HERE/'runs.json').read_text())
    by=defaultdict(list)
    for r in rows:
        if r['matched']:
            by[r['task'],r['window']].append(r)
    methods={'C':lambda r:r['C'], 'retained':lambda r:r['C']-r['native']['debit'],
             'debit':lambda r:r['native']['debit'], 'any_debit':lambda r:bool(r['native']['lost']),
             'high_events':lambda r:r['n_high'], 'estimated_debit':lambda r:r['pred']['debit'],
             'unrecognized_debit':lambda r:r['native']['debit']-r['pred']['debit']}
    out={}
    for first,last in [(1,4),(1,2),(2,3),(3,4)]:
        tids=sorted({r['task'] for r in rows if (r['task'],first) in by and (r['task'],last) in by})
        result={'tasks':len(tids)}
        for name,fn in methods.items():
            pairs=np.array([[np.mean([fn(r) for r in by[t,w]]) for w in (first,last)] for t in tids])
            dif=pairs[:,1]-pairs[:,0]
            ix=np.random.default_rng(430).integers(len(tids),size=(5000,len(tids)))
            lo,hi=np.quantile(dif[ix].mean(1),[.025,.975])
            result[name]=dict(means=list(pairs.mean(0)),delta=float(dif.mean()),ci=[lo,hi],up=int((dif>1e-8).sum()),down=int((dif< -1e-8).sum()))
        out[f'{first}-{last}']=result
    (HERE/'change.json').write_text(json.dumps(out,indent=1)+'\n')


if __name__=='__main__':
    main()
