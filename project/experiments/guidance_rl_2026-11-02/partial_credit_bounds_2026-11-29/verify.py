"""Check conditional bounds, fold isolation, and rank identities against stored replays."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
from common import *
def main():
    for name in ['A_frozen.sha256','B_frozen.sha256','C_frozen.sha256','B_plans.sha256']:
        for line in (HERE/name).read_text().splitlines():
            h,f=line.split('  ',1)
            assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,(name,f)
    output={}
    for group in ['select','confirm']:
        a=read(f'A_states_{group}.json');b=read(f'B_states_{group}.json');plans=read(f'B_plans_{group}.json')
        rank=read(f'C_results_{group}.json');guard=read(f'guard_{group}.json')
        for t,rs in a.items():
            for r in rs:
                assert len(r['states'])==2**len(r['unknown'])
                assert all(s&~r['full']==0 for s in r['states'])
            for p in plans[t]:
                assert len(set(p['train'])|set(p['test']))==8 and len(p['train'])==len(p['test'])==4
            for r in b[t]:
                assert r['id'] in plans[t][r['fold']]['test'] and len(r['states'])==2**len(r['unknown'])
                assert 0-EPS<=r['lo']<=r['hi']<=r['C']+EPS
        for k,v in rank['total'].items():
            assert abs(v['pair_n']-v['pair_direction']-v['pair_cert_tie']-v.get('pair_abstain',0))<EPS
            assert abs(v['pair_direction']-v.get('pair_correct',0)-v.get('pair_false_on_tie',0)-v.get('pair_reversed',0))<EPS
        rows=[r for grp in a.values() for r in grp]
        total=len(rows)
        assert guard['total']['width2']['covered']==total
        # Original whole-group retained target reproduces the frozen earlier ranking denominators.
        prior=json.loads((HERE.parent/'verifier_evidence_2026-11-29'/f'reward_bridge_{group}.json').read_text())['summary']['retained']
        assert rank['total']['eight/joint']['pair_nonnull']==prior['pairs']
        assert rank['total']['eight/joint']['same_C_nonnull']==prior['same_c_pairs']
        ci_data={}
        ts=sorted(a);ix=np.random.default_rng(9172).integers(len(ts),size=(5000,len(ts)))
        for name in ['eight/joint','width2/joint']:
            ci_data[name]={}
            for num,den in [('pair_correct','pair_nonnull'),('pair_correct','pair_direction'),('adv_correct','adv_nonnull')]:
                arr=np.array([[rank['per_task'][t][name].get(k,0) for k in [num,den]] for t in ts])
                boot=arr[ix].sum(1);selected=boot[:,1]>0
                ci_data[name][num+'/'+den]=np.quantile(boot[selected,0]/boot[selected,1],[.025,.975]).tolist()
        output[group]={'tasks':len(a),'runs':total,'ranking_intervals':ci_data}
    save('verification.json',output)
    print('All frozen digests, assignment counts, 4/4 test isolation, interval/ranking invariants and original rank denominators verified.',output)
if __name__=='__main__':main()
