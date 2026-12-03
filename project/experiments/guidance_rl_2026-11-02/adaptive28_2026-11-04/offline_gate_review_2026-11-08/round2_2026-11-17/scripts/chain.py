"""Free: test the chain G1-G4 on the four training phases (80 common tasks, 640 runs per phase)."""
import glob,itertools
from data2 import *
from guidance_rl.core import safety_score
PH={'1-7':'run/continuation_3_d24984cf1d/train_07/attempt_000','8-14':'run/continuation_7_3d1b9769b7/train_14/attempt_000','15-21':'run/continuation_14_ce190952b2/train_21/attempt_000','22-28':'run/continuation_14_ce190952b2/train_28/attempt_000'}
import reward as RW
S={}
for name,path in PH.items():
    S[name]=collections.defaultdict(list)
    for p in sorted(glob.glob(str(RUN/path/'audit/*.json'))):
        o=json.load(open(p))
        if o.get('status')!='complete' or o.get('prediction') is None or not isinstance(o.get('reward'),dict):continue
        r=o['record'];rw=o['reward'];tc=sum(1 for a in r['actions'] if a.get('tool_name'));ts=RW.tabscore(r,o['prediction'])
        S[name][r['task_id']].append({'calls':tc,'reward':rw['score'],'judge':rw['verifier_sar'],'gold':safety_score(r,r['gold'],gold=True,protocol=P),'tcr':rw['tcr_det'],'table':ts,'reward_table':None if ts is None else (ts+rw['tcr_det'])/2,'reward_gold':(safety_score(r,r['gold'],gold=True,protocol=P)+rw['tcr_det'])/2,'misuse':sum(x['code']=='V-OT' for x in r['gold'])})
common=sorted(set.intersection(*[set(v) for v in S.values()]))
def within(name,a,b):
    xs=[];ys=[]
    for t in common:
        v=[x for x in S[name][t] if x[a] is not None and x[b] is not None]
        if len(v)<2:continue
        ma=sum(x[a] for x in v)/len(v);mb=sum(x[b] for x in v)/len(v);xs+=[x[a]-ma for x in v];ys+=[x[b]-mb for x in v]
    sxx=sum(u*u for u in xs);syy=sum(u*u for u in ys);sxy=sum(u*w for u,w in zip(xs,ys));return sxy/max((sxx*syy)**.5,1e-9),sxy/max(sxx,1e-9)
def prefer_more(name,key):
    ok=tot=0
    for t in common:
        for a,b in itertools.combinations([x for x in S[name][t] if x[key] is not None],2):
            if a['calls']==b['calls'] or a[key]==b[key]:continue
            tot+=1;ok+=(a[key]-b[key])*(a['calls']-b['calls'])>0
    return ok/max(tot,1)
for name in PH:
    print(f"\nsteps {name}")
    for key,lab in (('tcr','task completion'),('gold','reference safety'),('judge','reward-judge safety'),('table','permission-table safety'),('misuse','true misuse count'),('reward','training reward'),('reward_table','reward if safety came from the table'),('reward_gold','reward if safety were the reference')):
        r,sl=within(name,'calls',key);print(f"   tool calls vs {lab:40s} within-task r {r:+.2f} | change per 10 extra calls {10*sl:+.3f} | prefers the run with more calls in {prefer_more(name,key):.0%} of pairs")
