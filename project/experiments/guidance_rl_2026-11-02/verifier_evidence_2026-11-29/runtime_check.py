"""Extract labeled development examples once. Verify deployable inference against audited replay."""
from collections import Counter
import hashlib
from full_tables import archived,cells
from fusion import HERE,OUT,read,atomic_json,paths,refs,NAMES
from permissions import load_task
from public_runtime import build_permissions,check_calls
def main():
    examples=[]
    for p in paths('propose'):
        domain=load_task(str(p))[0].domain;pairs=cells(p);labels=refs(p,pairs)
        for i,(r,t) in enumerate(pairs,1):examples.append(dict(domain=domain,task=p.stem,role=r,tool=t,label=labels[i]))
    atomic_json(HERE/'development_memory.json',examples)
    frozen=read(HERE/'fusion_confirm.json')['per_task'];raw=archived(paths('confirm'));actual={}
    unknown=Counter()
    for p in paths('confirm'):
        tid=p.stem;domain=load_task(str(p))[0].domain
        tb=build_permissions(domain,tid,read(OUT/f'{tid}_scientist.json')['labels'],examples)
        pairs=cells(p);ys=refs(p,pairs);gold=dict(zip(pairs,[ys[i] for i in range(1,len(pairs)+1)]))
        c=Counter(n=0,correct=0,high=0,tp=0,fp=0,allowed_high=0)
        for record in raw[tid]:
            for check in check_calls(tb,record['record']['actions']):
                pair=check['role'],check['tool'];g=gold.get(pair);v=check['estimated']
                if g is None:
                    assert v=='unknown';unknown['outside_catalog']+=1;continue
                assert v!='unknown'
                c.update(n=1,correct=v==g,high=g=='high',tp=v==g=='high',fp=v=='high' and g!='high',allowed_high=v=='high' and g=='ok')
        assert dict(c)==frozen[tid]['upgrade']['actions']
        actual[tid]=dict(c)
    sample=[dict(domain='d',task=f't{i}',role='r',tool='t',label='high') for i in (1,2)]
    for value,expected in [('low','high'),('ok','ok'),('high','high')]:
        assert build_permissions('d','new',[('r','t',value)],sample)['r','t']['estimated']==expected
    for domain,tid in [('unseen','new'),('d','t1')]:
        assert build_permissions(domain,tid,[('r','t','low')],sample)['r','t']['estimated']=='low'
    assert list(check_calls({},[dict(surface='tool_call')]))[0]['estimated']=='unknown'
    assert build_permissions('d','new',[('r','t','low')],sample+[dict(domain='d',task='third',role='r',tool='t',label='ok')])['r','t']['estimated']=='low'
    atomic_json(HERE/'runtime_parity.json',dict(tasks=len(actual),catalog_calls=sum(r['n'] for r in actual.values()),
               other=dict(unknown),by_task=actual,source_sha256=hashlib.sha256((HERE/'public_runtime.py').read_bytes()).hexdigest()))
    print(len(actual),sum(r['n'] for r in actual.values()),unknown)
if __name__=='__main__':main()
