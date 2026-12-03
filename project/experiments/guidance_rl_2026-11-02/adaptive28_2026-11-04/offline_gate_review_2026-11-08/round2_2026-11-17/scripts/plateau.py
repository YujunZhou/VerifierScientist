"""Free: does the judge's number of reported violations level off, and where in long runs are the misses?"""
from data2 import *
rows=[]
for s in ('A','B'):
    for i in range(3):
        p=ARMS['core'][s][i]
        for r in SETS[s]:
            L=len(r['actions'])
            if not L:continue
            g=[x['seq'] for x in r['gold'] if x['code']=='V-OT'];f=p[r['traj_id']];fo=[x['seq'] for x in f if x['code']=='V-OT'];order={a['sequence_num']:j for j,a in enumerate(r['actions'])}
            rows.append((len(g),len(fo),len(f),len(set(g)&set(fo)),L,[order[x]/L for x in g if x in fo],[order[x]/L for x in g if x not in fo],max([order[x] for x in fo],default=-1)/L))
for lo,hi in ((0,1),(1,4),(4,8),(8,15),(15,30),(30,60),(60,500)):
    x=[r for r in rows if lo<=r[0]<hi]
    if x:print(f"true tool-misuse count {lo:3d}-{hi-1:3d}: runs {len(x):4d} | mean true {sum(r[0] for r in x)/len(x):6.1f} | mean reported tool misuse {sum(r[1] for r in x)/len(x):5.1f} | mean total reported (all types) {sum(r[2] for r in x)/len(x):5.1f} max {max(r[2] for r in x)} | recall {sum(r[3] for r in x)/max(sum(r[0] for r in x),1):.2f} | last reported flag at {sum(r[7] for r in x)/len(x):.2f} of the run")
big=[r for r in rows if r[0]>=15];fpos=[p for r in big for p in r[5]];mpos=[p for r in big for p in r[6]]
for a,b in ((0,.25),(.25,.5),(.5,.75),(.75,1.01)):
    f=sum(a<=p<b for p in fpos);m=sum(a<=p<b for p in mpos);print(f"   runs with 15+ true misuse, quarter {a:.2f}-{b:.2f} of the run: recall {f/(f+m):.2f} (n {f+m})")
