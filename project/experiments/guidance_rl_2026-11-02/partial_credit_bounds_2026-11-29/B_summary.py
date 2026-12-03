from collections import Counter,defaultdict
from common import *
def run(group):
    raw=read(f'B_states_{group}.json');qs=read(f'B_queries_{group}.json')
    per={};examples=[]
    for t,rs in raw.items():
        by=defaultdict(Counter);baseline={r['id']:r for r in rs if r['method']=='none'}
        for q in qs:
            if q['task']==t:by[q['method']].update(asked=q['asked'],transferred=q['transferred'])
        for r in rs:
            lo,hi,y=r['lo'],r['hi'],r['y'];z=by[r['method']];base=baseline[r['id']]
            covered=lo-EPS<=y<=hi+EPS
            z.update(n=1,covered=covered,width=hi-lo,wide=hi>lo+EPS,over=lo>y+EPS,under=hi<y-EPS,
                     pos=y>EPS,pos_covered=y>EPS and covered,pos_detected=lo>EPS and y>EPS,
                     zero_over=y<EPS and lo>EPS,over_amount=max(0.,lo-y),fixed_corrected=r['fixed_corrected'],
                     shrunk=hi-lo<base['hi']-base['lo']-EPS,shifted=abs(lo-base['lo'])>EPS or abs(hi-base['hi'])>EPS)
            if r['method']=='none':
                for k in [1,2]:z[f'oracle_width{k}']+=r[f'oracle_width{k}']
            if not covered or r['fixed_corrected']:examples.append({k:r[k] for k in ['id','method','y','lo','hi','fixed_corrected']}|{'task':t})
        per[t]=dict(by)
    methods=next(iter(per.values())).keys();tot={m:sum((v[m] for v in per.values()),Counter()) for m in methods}
    pairs={}
    for m in methods:
        for other in ['none','frequency'+m[-1]] if m!='none' else []:
            pairs[m+'-'+other]={k:ci([(v[m][k]-v[other][k])/v[m]['n'] for v in per.values()]) for k in ['width','covered','over']}
    save(f'B_summary_{group}.json',{'total':tot,'paired':pairs,'per_task':per,'exceptions':examples})
    for m,v in tot.items():print(m,v['covered'],v['n'],v['width']/v['n'],v['over'],v['transferred'],v['asked'])
if __name__=='__main__':
    import sys
    run(sys.argv[1])
