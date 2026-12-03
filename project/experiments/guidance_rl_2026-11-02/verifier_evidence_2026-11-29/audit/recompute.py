"""Verify stored outputs from their original local inputs. No generation, no new labels or network."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))


def read(f):return json.loads(f.read_text())


def same(left,right,path=''):
    if isinstance(left,dict):
        assert left.keys()==right.keys(),path
        for k in left:same(left[k],right[k],path+'.'+k)
    elif isinstance(left,list):
        assert len(left)==len(right),path
        for i,(x,y) in enumerate(zip(left,right)):same(x,y,path+f'[{i}]')
    elif isinstance(left,(int,float)):assert np.isclose(left,right,atol=2e-12,rtol=2e-12), (path,left,right)
    else:assert left==right,(path,left,right)


def reproduce(part):
    from importlib import import_module
    output={'stage':part,'verified':[]}
    if part=='transfer':
        import transfer as t
        inp=t.get_inputs();h,ty,rf=t.fit(inp)
        for group in ('select','confirm','train_u'):
            v=t.evaluate(group,inp,h,ty,rf)
            p=ROOT/f'transfer_{group}.json';same(v,read(p),p.name);output['verified'].append(p.name)
    else:
        module=import_module(part)
        module.HERE=HERE
        module.main()
        files={'acquisition':['acquisition_results.json'],'veto':['veto_results.json'],'repeats':['repeat_results.json','repeat_cells.json'],
               'credit':['credit_results.json','credit_rows.json'],'low_mechanism':['low_mechanism_results.json']}
        for fn in files[part]:
            same(read(HERE/fn),read(ROOT/fn),fn);output['verified'].append(fn)
        if part=='acquisition':
            a=np.load(HERE/'catalog.npz');b=np.load(ROOT/'catalog.npz')
            for f in a.files:assert np.array_equal(a[f],b[f])
            output['verified'].append('catalog.npz')
    (HERE/f'replay_{part}.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':reproduce(sys.argv[1])
