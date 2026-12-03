from itertools import product
from random import Random
from public_views import *
from ceiling import sign,optimum
def verify():
    rng=Random(20261129);checks=0
    for _ in range(18):
        gs=[[(rng.randrange(4),rng.randrange(3)) for _ in range(5)] for _ in range(3)]
        for keep_ties in (False,True):
            edges=[(i,j,sign(a-b)) for g in gs for (i,a),(j,b) in combinations(g,2) if keep_ties or a!=b]
            best=max(sum(sign(order[i]-order[j])==y for i,j,y in edges) for order in product(range(4),repeat=4))
            value=optimum(gs,keep_ties)
            assert value['correct']==value['upper']==best
            checks+=1
    evidence={'exhaustive_small_rank_checks':checks}
    for g,n,ng in [('select',72,9),('confirm',616,77)]:
        vs=read_local('views_'+g+'.json');bs=read_local('book_'+g+'.json');res=read_local('audit_'+g+'.json')
        assert len({r['run'] for r in vs})==n and len(bs)==ng
        assert {r['run'] for r in vs}=={i for b in bs for i in b['ids']}
        assert all(len(b['ids'])==8 and len(b['blind']['goal'])==28 for b in bs)
        counts=[res['levels'][k]['counts'].get('exact',0) for k in LEVELS]
        assert counts==sorted(counts,reverse=True)
        assert all(res['ceilings'][k]['all']['upper']==res['ceilings'][k]['all']['correct'] for k in LEVELS)
        assert res['pareto']['goal']['called']==sum(res['pareto']['goal'][k] for k in ['correct','reverse','wrong_tie'])
        field=read_local('fields_'+g+'.json');eligible=len(field['controls'])
        assert all(len(q['cases'])==4 and q['target_exists_gains']==[1,0] and sum(x['truth'] for x in q['cases'])==1 and sum(x['truth']==x['c_only'] for x in q['cases'])==3 and sum(x['truth']==x['p_only'] for x in q['cases'])==3 for q in field['controls'].values())
        evidence[g]={'runs':n,'groups':ng,'pairs':ng*28,'field_control_tasks':eligible}
    assert set(r['task'] for r in read_local('views_confirm.json')).isdisjoint(r['task'] for r in read_local('views_select.json'))
    write('verification.json',evidence)
if __name__=='__main__':verify()
