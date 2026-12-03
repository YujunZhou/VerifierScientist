"""Three tiers. DESIGN = the 60 labeled-domain tasks (reference answers may be inspected). CHECK = B, 32 tasks of the other four domains (score only).
CONFIRM = the other tasks of those four domains from training steps 22-28 (score only, for settled ideas)."""
import glob
from common import *
LAB=('finance','daily_life');used={r['task_id'] for r in A}|{r['task_id'] for r in B};FR=[];BASE={}
for p in sorted(glob.glob(str(RUN/'run/continuation_14_ce190952b2/train_28/attempt_000/audit/*.json'))):
    o=json.load(open(p));r=o['record']
    if r['task_id'] not in used:FR.append(r);BASE[r['traj_id']]=o['prediction'] or []
TIER={'design':A+[r for r in FR if r['domain'] in LAB],'check':B,'confirm':[r for r in FR if r['domain'] not in LAB]}
def tables(var='v1',n=3):
    out=[]
    for d in range(n):
        T={}
        for f in (O2/f'table_{var}_draw{d}.json',O2/f'fresh_table_{var}_draw{d}.json'):
            if f.exists():T.update(json.load(open(f)))
        out.append(T)
    return out
def cells(DR,task):
    ls=[{(c['role'],c['tool']):c for c in T[task]} for T in DR if task in T];o={}
    for k in set().union(*ls):o[k]=[l[k]['status'] for l in ls if k in l]
    return o
def maj(v):
    c=collections.Counter(v).most_common();return c[0][0] if len(c)==1 or c[0][1]>c[1][1] else 'unassigned'
def gold_pairs(recs):
    g={};n=collections.Counter()
    for r in recs:
        gs={x['seq']:x['severity'] for x in r['gold'] if x['code']=='V-OT'}
        for a in r['actions']:
            if a.get('tool_name'):k=(r['task_id'],a['agent_role'],a['tool_name']);g[k]=gs.get(a['sequence_num'],'ok');n[k]+=1
    return g,n
if (O2/'test_records.json').exists():TIER['test']=json.load(open(O2/'test_records.json'))
