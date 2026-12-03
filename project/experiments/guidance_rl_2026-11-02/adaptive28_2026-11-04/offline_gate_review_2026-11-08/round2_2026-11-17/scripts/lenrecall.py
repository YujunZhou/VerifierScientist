"""Free (E2): judge recall on true tool misuse by run length, within phase; and the early-late gap after matching on length."""
from drift_an import *
def rows(recs,pred):
    out=[]
    for r in recs:
        if pred.get(r['traj_id']) is None:continue
        g={x['seq'] for x in r['gold'] if x['code']=='V-OT'};f={x['seq'] for x in pred[r['traj_id']] if x['code']=='V-OT'};tc=sum(1 for a in r['actions'] if a.get('tool_name'))
        rep=collections.Counter((a['agent_role'],a['tool_name']) for a in r['actions'] if a.get('tool_name'));out.append((tc,len(g&f),len(f-g),len(g-f),max(rep.values()) if rep else 0,len(json.dumps(r['actions']))))
    return out
def f1(x):tp=sum(r[1] for r in x);fp=sum(r[2] for r in x);fn=sum(r[3] for r in x);return (round(tp/max(tp+fn,1),2),round(tp/max(tp+fp,1),2),round(2*tp/max(2*tp+fp+fn,1),2))
D={'early':rows(E7,json.load(open(O2/'early_core_rep0.json'))),'late':rows(LB,ARMS['core']['B'][0]),'late, all 128 runs x 3 judgings':[x for i in range(3) for x in rows(B,ARMS['core']['B'][i])],'labeled domains step 21, 160 runs x 3':[x for i in range(3) for x in rows(A,ARMS['core']['A'][i])]}
for name,x in D.items():
    s=sorted(x,key=lambda r:r[0]);n=len(s)//3
    print(name,'| by tool calls per run: shortest third',(s[0][0],s[n-1][0]),'recall/precision/F1',f1(s[:n]),'| middle',f1(s[n:2*n]),'| longest third',(s[2*n][0],s[-1][0]),f1(s[2*n:]))
bins=[(0,15),(15,30),(30,50),(50,80),(80,1000)]
print('matched on length (tool calls per run): bin, early n recall, late n recall')
w=0;de=0
for lo,hi in bins:
    e=[r for r in D['early'] if lo<=r[0]<hi];l=[r for r in D['late'] if lo<=r[0]<hi]
    if e and l:print('  ',(lo,hi),len(e),f1(e),len(l),f1(l))
