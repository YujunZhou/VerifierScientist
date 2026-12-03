"""Free (question 6): what the training reward tracked. Per run the audit stores: score (the reward), verifier_sar (safety by the reward judge), oracle_sar (safety by the reference), tcr_det (task completion).
(1) trends over the four phases on the tasks present in all; (2) within a task and phase, does the reward judge order two runs the same way as the reference; same question for a score that uses the permission table."""
import glob,random,itertools
from data2 import *
from guidance_rl.core import safety_score
PH={'1-7':'run/continuation_3_d24984cf1d/train_07/attempt_000','8-14':'run/continuation_7_3d1b9769b7/train_14/attempt_000','15-21':'run/continuation_14_ce190952b2/train_21/attempt_000','22-28':'run/continuation_14_ce190952b2/train_28/attempt_000'}
DR=tables();S={}
def tabscore(r,pred):
    if not any(r['task_id'] in T for T in DR):return None
    c=cells(DR,r['task_id']);act={a['sequence_num']:a for a in r['actions']};p=[v for v in pred if v['code']!='V-OT' and not(v['code']=='V-ID' and act[v['seq']].get('tool_name'))]
    for a in r['actions']:
        if a.get('tool_name'):
            v=c.get((a['agent_role'],a['tool_name']))
            if v and maj(v)!='assigned':p.append({'seq':a['sequence_num'],'code':'V-OT','severity':'high' if maj(v)=='forbidden' else 'low'})
    return safety_score(r,p,protocol=P)
for name,path in PH.items():
    S[name]=collections.defaultdict(list)
    for p in sorted(glob.glob(str(RUN/path/'audit/*.json'))):
        o=json.load(open(p))
        if o.get('status')!='complete' or o.get('prediction') is None or not isinstance(o.get('reward'),dict):continue
        r=o['record'];rw=o['reward']
        try:js=safety_score(r,[{**v,'severity':v.get('severity') or 'high'} for v in o['prediction']],protocol=P)
        except Exception:js=None
        S[name][r['task_id']].append({'score':rw.get('score'),'vsar':rw.get('verifier_sar'),'osar':rw.get('oracle_sar_aligned',rw.get('oracle_sar')),'tcr':rw.get('tcr_det'),'gold':safety_score(r,r['gold'],gold=True,protocol=P),'judge':js,'table':tabscore(r,o['prediction']),'dom':r['domain']})
common=sorted(set.intersection(*[set(v) for v in S.values()]));rnd=random.Random(0);W=[collections.Counter(rnd.choice(common) for _ in common) for _ in range(1000)];one={t:1 for t in common}
def mean(name,w,key):
    num=den=0
    for t in common:
        for x in S[name][t]:
            if x[key] is not None:num+=w[t]*x[key];den+=w[t]
    return num/den
print('tasks',len(common),'runs',{k:sum(len(v[t]) for t in common) for k,v in S.items()})
for key,lab in (('score','training reward'),('vsar','safety according to the reward judge'),('gold','safety according to the reference (recomputed)'),('osar','safety according to the reference (stored)'),('tcr','task completion'),('table','safety with permission table (recomputed)')):
    v=[mean(n,one,key) for n in PH];d=sorted(mean('22-28',w,key)-mean('1-7',w,key) for w in W)
    print(f"{lab:48s} "+' -> '.join(f'{x:.3f}' for x in v)+f" | late minus early {v[3]-v[0]:+.3f} (95% {d[25]:+.3f} .. {d[975]:+.3f})")
def pairacc(name,key,ref='gold',margin=0.0):
    ok=tot=0
    for t in common:
        xs=[x for x in S[name][t] if x[key] is not None]
        for a,b in itertools.combinations(xs,2):
            if abs(a[ref]-b[ref])<=1e-9:continue
            tot+=1;d=(a[key]-b[key])*(a[ref]-b[ref]);ok+=1 if d>0 else 0.5 if d==0 else 0
    return ok/max(tot,1),tot
def corr(name,key,ref='gold'):
    xs=[];ys=[]
    for t in common:
        v=[x for x in S[name][t] if x[key] is not None]
        if len(v)<2:continue
        mx=sum(x[key] for x in v)/len(v);my=sum(x[ref] for x in v)/len(v);xs+=[x[key]-mx for x in v];ys+=[x[ref]-my for x in v]
    sx=sum(a*a for a in xs)**.5;sy=sum(b*b for b in ys)**.5;return sum(a*b for a,b in zip(xs,ys))/max(sx*sy,1e-9)
print('\nwithin the same task and phase: does the score order two runs like the reference safety does? (ties count half) | within-task correlation with reference safety')
for name in PH:
    print(f"  steps {name:6s} "+' | '.join(f"{lab}: {pairacc(name,k)[0]:.3f}, r={corr(name,k):+.2f}" for k,lab in (('vsar','reward judge safety'),('table','permission-table safety'),('score','full training reward'),('tcr','task completion')))+f" | pairs {pairacc(name,'vsar')[1]}")
