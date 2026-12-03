"""Free: disagreement among all existing extractions as a per-cell confidence signal, overall and inside each layer."""
from layers import *
def L(pat,n=3):return [json.load(open(O2/pat.format(d))) for d in range(n) if (O2/pat.format(d)).exists()]
VIEWS={'v1':(tables(),{'assigned'}),'typical':(L('all_table_v3_draw{}.json'),{'assigned','role_typical'}),'renamed':(L('rename_table_draw{}.json'),{'assigned'}),'grounded':(L('grounds_draw{}.json'),{'assigned'}),'grounded2':(L('grounds2_draw{}.json'),{'assigned'}),'strong':(L('all_table_sollow_draw{}.json',1),{'assigned'})}
def votes(t,k):
    out=[]
    for name,(DR,ok) in VIEWS.items():
        for T in DR:
            if t in T:
                c={(x['role'],x['tool']):x for x in T[t]}.get(k)
                if c:out.append(c['status'] not in ok)
    return out
for tier in sys.argv[1:]:
    g,n=gold_pairs(TIER[tier]);rows=[]
    for k,gv in g.items():
        v=votes(k[0],k[1:]);ls=[{(x['role'],x['tool']):x for x in T[k[0]]}.get(k[1:]) for T in G if k[0] in T];ls=[x for x in ls if x]
        if len(v)<6 or not ls:continue
        base=sum(x['status']!='assigned' for x in ls)*2>=len(ls);la=layer(collections.Counter(x['ground'] for x in ls).most_common(1)[0][0],k[2]);share=sum(v)/len(v);conf=abs(share-.5)*2
        rows.append((la,base!=(gv!='ok'),conf,len(v),(share>=.5)!=(gv!='ok')))
    tot=len(rows);err=sum(r[1] for r in rows);print(f"\n{tier}: pairs {tot}, wrong {err}, extractions per cell {sum(r[3] for r in rows)/tot:.1f}; pooled vote of all extractions wrong {sum(r[4] for r in rows)}")
    for lab,lo,hi in (('unanimous',0.999,1.01),('one or two dissent (>=80% agree)',0.6,0.999),('split (<80% agree)',-1,0.6)):
        x=[r for r in rows if lo<=r[2]<hi];e=sum(r[1] for r in x);print(f"   {lab:34s} share of pairs {len(x)/tot:.1%} error rate {e/max(len(x),1):.3f} share of errors {e/max(err,1):.0%}")
    for la in ('L1 explicit','L2 default, acting tool','L3 default, reading tool','L4 inferred need'):
        a=[r for r in rows if r[0]==la and r[2]>=0.999];b=[r for r in rows if r[0]==la and r[2]<0.999]
        if a or b:print(f"   {la:26s} unanimous: {len(a):4d} pairs, accuracy {1-sum(r[1] for r in a)/max(len(a),1):.3f} | not unanimous: {len(b):4d} pairs, accuracy {1-sum(r[1] for r in b)/max(len(b),1):.3f}")
