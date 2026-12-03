from itertools import combinations
from B_review import available
from A_bounds import scan
from common import *
def main(group):
    raw=read(f'A_states_{group}.json');plans=read(f'B_plans_{group}.json')
    out=[]
    for t,rows in groups(group).items():
        table,_=tables(t)
        for r,row in zip(raw[t],rows):
            assert r['id']==row['run']
            lo,hi=limits(r);dg=r['diagnostic'];y=value(dg['truth'],r['w'])
            if lo-EPS<=y<=hi+EPS:continue
            p=next(p for p in plans[t] if r['id'] in p['test'])
            seen=set().union(*(set(s['used']) for s in raw[t] if s['id'] in p['train']))
            wrong=dg['wrong_ok']+dg['wrong_high'];e=Evaluator(paths()[t])
            ref={k:severity(e,*k) for k in table};results=[]
            try:
                for n in (1,2):
                    for ks in combinations(wrong,n):
                        changes={tuple(k.split('/')):('high' if ref[tuple(k.split('/'))]=='high' else 'reviewed_nonhigh') for k in ks}
                        z=scan(e,row,table,ref,changes);l,h=limits(z)
                        results.append({'cells':list(ks),'reachable':all(k in seen and available(table[tuple(k.split('/'))]) for k in ks),
                                        'lo':l,'hi':h,'covers':l-EPS<=y<=h+EPS})
            finally:e.base.close()
            out.append({'task':t,'id':r['id'],'actual':y,'initial':[lo,hi],'reviewed_mixed2':p['selected']['mixed2'],'repairs':results})
    save(f'B_failures_{group}.json',out)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
