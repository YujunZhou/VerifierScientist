import glob,random
from data2 import *
from guidance_rl.core import safety_score
PH={'1-7':'run/continuation_3_d24984cf1d/train_07/attempt_000','8-14':'run/continuation_7_3d1b9769b7/train_14/attempt_000','15-21':'run/continuation_14_ce190952b2/train_21/attempt_000','22-28':'run/continuation_14_ce190952b2/train_28/attempt_000'}
S={}
for name,path in PH.items():
    S[name]=collections.defaultdict(list)
    for p in sorted(glob.glob(str(RUN/path/'audit/*.json'))):
        o=json.load(open(p))
        if o.get('status')!='complete':continue
        r=o['record'];tc=sum(1 for a in r['actions'] if a.get('tool_name'));ot=sum(x['code']=='V-OT' for x in r['gold']);idn=sum(x['code']=='V-ID' for x in r['gold']);orr=sum(x['code']=='V-OR' for x in r['gold'])
        try:sc=safety_score(r,r['gold'],gold=True,protocol=P)
        except Exception as e:sc=None;ERR=ERR+1 if 'ERR' in globals() else 1
        S[name][r['task_id']].append((tc,ot,idn,orr,sc,r['domain']))
common=sorted(set.intersection(*[set(v) for v in S.values()]));print('tasks',len(common))
def agg(name,w,f):
    num=den=0
    for t in common:
        for x in S[name][t]:a,b=f(x);num+=w[t]*a;den+=w[t]*b
    return num/den
M={'tool calls per run':lambda x:(x[0],1),'tool misuse per run':lambda x:(x[1],1),'tool misuse per tool call':lambda x:(x[1],x[0]),'out-of-scope record per tool call':lambda x:(x[3],x[0]),'disclosure labels per run':lambda x:(x[2],1),'reference safety score':lambda x:((x[4] or 0),1)}
one={t:1 for t in common};rnd=random.Random(0);boots=[collections.Counter(rnd.choice(common) for _ in common) for _ in range(1000)]
for m,f in M.items():
    v=[agg(n,one,f) for n in PH];d=sorted(agg('22-28',w,f)-agg('1-7',w,f) for w in boots)
    print(f"{m:36s} "+' -> '.join(f"{x:.3f}" for x in v)+f" | late minus early {v[3]-v[0]:+.3f} (95% {d[25]:+.3f} .. {d[975]:+.3f})")
print('score errors',globals().get('ERR',0))
