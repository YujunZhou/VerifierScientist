"""Free: pair-level and action-level quality of a table variant on the three tiers, against version 1."""
from data2 import *
def load(var,n=3):
    if var=='v1':return tables()
    return [json.load(open(O2/f'all_table_{var}_draw{d}.json')) for d in range(n)]
OKSET={'v1':{'assigned'},'v3':{'assigned','role_typical'},'v3strict':{'assigned'}}
def run(var,files=None,ok=None,tiers=TIER):
    DR=load(files or var);ok=ok or OKSET[var];out={}
    for tier,recs in tiers.items():
        g,n=gold_pairs(recs);c=collections.Counter();a=collections.Counter();bydom=collections.defaultdict(collections.Counter);dom={r['task_id']:r['domain'] for r in recs}
        for k,gv in g.items():
            v=cells(DR,k[0]).get(k[1:])
            if not v:c['missing']+=1;continue
            cnt=collections.Counter(x in ok for x in v);flag=cnt[False]>=cnt[True];viol=gv!='ok'
            key='tp' if flag and viol else 'fp' if flag else 'fn' if viol else 'tn';c[key]+=1;a[key]+=n[k];bydom[dom[k[0]]][key]+=n[k]
        f=lambda x:round(2*x['tp']/max(2*x['tp']+x['fp']+x['fn'],1),3)
        out[tier]={'pairs':dict(c),'pair_errors':c['fp']+c['fn'],'action_f1':f(a),'action_precision':round(a['tp']/max(a['tp']+a['fp'],1),3),'action_recall':round(a['tp']/max(a['tp']+a['fn'],1),3),'by_domain_f1':{d:f(x) for d,x in sorted(bydom.items())}}
    return out
if __name__=='__main__':
    for var in sys.argv[1:]:
        fl='v3' if var=='v3strict' else var
        for t,x in run(var,fl).items():print(var,t,json.dumps(x))
