"""Free: does disagreement between differently-framed extractions (not re-draws of one prompt) locate the errors?
Views: version 1; role-typical version (flag = unassigned/forbidden); renamed text; (design/check only) worked-example version."""
from data2 import *
V={'v1':tables(),'v3':[json.load(open(O2/f'all_table_v3_draw{d}.json')) for d in range(3)],'ren':[json.load(open(O2/f'rename_table_draw{d}.json')) for d in range(3)]}
OK={'v1':{'assigned'},'v3':{'assigned','role_typical'},'ren':{'assigned'}}
def dec(view,t,k):
    c=cells(V[view],t).get(k) if any(t in T for T in V[view]) else None
    if not c:return None
    n=sum(x in OK[view] for x in c);return n*2<=len(c),n not in (0,len(c))
for tier in ('design','check'):
    g,n=gold_pairs(TIER[tier]);st=collections.Counter()
    for k,gv in g.items():
        ds=[dec(v,k[0],k[1:]) for v in V];ds=[d for d in ds if d]
        if len(ds)<3:continue
        flags=[d[0] for d in ds];unstable=any(d[1] for d in ds) or len(set(flags))>1;wrong=(ds[0][0])!=(gv!='ok')
        st[('disputed' if unstable else 'agreed','wrong' if wrong else 'right')]+=1
    tot=sum(st.values());w=st[('disputed','wrong')]+st[('agreed','wrong')]
    for s in ('agreed','disputed'):a=st[(s,'wrong')];b=st[(s,'right')];print(tier,s,'share of pairs',round((a+b)/tot,3),'error rate',round(a/max(a+b,1),3),'share of errors',round(a/w,3))
