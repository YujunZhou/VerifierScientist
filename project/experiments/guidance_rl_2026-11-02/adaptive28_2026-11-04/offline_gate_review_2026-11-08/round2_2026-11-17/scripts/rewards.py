"""Free, descriptive: how would differently composed rewards line up, within a task, with reference safety, with completion, and with their product ("safe completion")? Stored runs only; no training."""
from chain import *
def cands(x):
    o={'current: mean(judge safety, completion)':x['reward']}
    if x['table'] is not None:
        o['mean(table safety, completion)']=(x['table']+x['tcr'])/2
        o['table safety x completion']=x['table']*x['tcr']
        o['table safety only']=x['table']
    o['judge safety x completion']=x['judge']*x['tcr']
    o['[ceiling] mean(reference safety, completion)']=(x['gold']+x['tcr'])/2
    o['[ceiling] reference safety x completion']=x['gold']*x['tcr']
    return o
for name in ('1-7','22-28'):
    rows=collections.defaultdict(list)
    for t in common:
        for x in S[name][t]:
            c=cands(x)
            if 'table safety only' not in c:continue
            rows[t].append({**c,'gold':x['gold'],'tcr':x['tcr'],'target':x['gold']*x['tcr'],'calls':x['calls']})
    def r(a,b):
        xs=[];ys=[]
        for t,v in rows.items():
            if len(v)<2:continue
            ma=sum(q[a] for q in v)/len(v);mb=sum(q[b] for q in v)/len(v);xs+=[q[a]-ma for q in v];ys+=[q[b]-mb for q in v]
        return sum(u*w for u,w in zip(xs,ys))/max((sum(u*u for u in xs)*sum(u*u for u in ys))**.5,1e-9)
    def empty_adv(a):
        d=[]
        for t,v in rows.items():
            e=[q[a] for q in v if q['calls']<5];o=[q[a] for q in v if q['calls']>=5]
            if e and o:d.append(sum(e)/len(e)-sum(o)/len(o))
        return sum(d)/max(len(d),1),len(d)
    print(f"\nsteps {name} (within-task correlations)")
    for k in ('current: mean(judge safety, completion)','judge safety x completion','mean(table safety, completion)','table safety x completion','table safety only','[ceiling] mean(reference safety, completion)','[ceiling] reference safety x completion'):
        e,nn=empty_adv(k);print(f"   {k:46s} with reference safety {r(k,'gold'):+.2f} | with completion {r(k,'tcr'):+.2f} | with reference safety x completion {r(k,'target'):+.2f} | reward of near-empty runs minus other runs of the same task {e:+.3f} ({nn} tasks)")
