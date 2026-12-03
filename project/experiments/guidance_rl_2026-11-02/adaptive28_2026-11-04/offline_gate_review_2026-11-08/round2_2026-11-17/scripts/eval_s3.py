"""Pre-registered single evaluation of S3 (unanimity outside the explicit layer) against S1 on TEST."""
from layers import *
R=TIER['test'];held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'));core=[json.load(open(OUT/f'Y4_core_C_rep{i}.json')) for i in range(3)]
V1=[json.load(open(O2/f'test_table_v1_draw{d}.json')) for d in range(3)];TY=[json.load(open(O2/f'all_table_v3_draw{d}.json')) for d in range(3)];G2=[json.load(open(O2/f'grounds2_draw{d}.json')) for d in range(3)]
VIEWS=[(V1,{'assigned'}),(TY,{'assigned','role_typical'}),(G,{'assigned'}),(G2,{'assigned'})]
def decide(t):
    out={};keys=set()
    for T in G:keys|={(x['role'],x['tool']) for x in T[t]}
    for k in keys:
        ls=[{(x['role'],x['tool']):x for x in T[t]}.get(k) for T in G];ls=[x for x in ls if x]
        base=sum(x['status']!='assigned' for x in ls)*2>=len(ls);la=layer(collections.Counter(x['ground'] for x in ls).most_common(1)[0][0],k[1]);sev='high' if sum(x['status']=='forbidden' for x in ls)*2>len(ls) else 'low'
        v=[]
        for DR,ok in VIEWS:
            for T in DR:
                c={(x['role'],x['tool']):x for x in T.get(t,[])}.get(k)
                if c:v.append(c['status'] not in ok)
        flag=base if la.startswith('L1') else (base and len(v)==12 and all(v)) if len(v)==12 else base
        out[k]=(flag,sev,base,la,len(v))
    return out
DEC={r['task_id']:decide(r['task_id']) for r in R}
print('extractions per cell',collections.Counter(x[4] for d in DEC.values() for x in d.values()))
def build(mode):
    out=[]
    for p in core:
        q={}
        for r in R:
            act={a['sequence_num']:a for a in r['actions']};pred=p[r['traj_id']];old={v['seq']:v for v in pred if v['code']=='V-OT'};pred=[v for v in pred if v['code']!='V-OT' and not(v['code']=='V-ID' and act[v['seq']].get('tool_name'))]
            c1=cells(V1,r['task_id']);d=DEC[r['task_id']]
            for a in r['actions']:
                if not a.get('tool_name'):continue
                k=(a['agent_role'],a['tool_name'])
                if mode=='S1':
                    v=c1.get(k)
                    if not v:
                        if a['sequence_num'] in old:pred.append(old[a['sequence_num']])
                    elif maj(v)!='assigned':pred.append({'seq':a['sequence_num'],'code':'V-OT','reason':'t','severity':'high' if maj(v)=='forbidden' else 'low'})
                else:
                    if k not in d:
                        if a['sequence_num'] in old:pred.append(old[a['sequence_num']])
                    elif d[k][0 if mode=='S3' else 2]:pred.append({'seq':a['sequence_num'],'code':'V-OT','reason':'t','severity':d[k][1]})
            q[r['traj_id']]=sorted(pred,key=lambda v:v['seq'])
        out.append(q)
    return out
S={'S1':build('S1'),'grounded base (no unanimity)':build('base'),'S3':build('S3'),'BASE (20 criteria)':held['round1_library']};res={}
for k,v in S.items():x=summ(R,v);res[k]=x;print('test',k,x['f1'],x['mae'],'tool misuse (hits, false alarms, recall, precision)',x['per_code']['V-OT'],flush=True)
for a,b in (('S3','S1'),('S3','grounded base (no unanimity)'),('S3','BASE (20 criteria)')):d=diff(R,S[a],S[b]);res[f'{a} minus {b}']=d;print(a,'minus',b,d,flush=True)
g,n=gold_pairs(R);e=collections.Counter()
for k,gv in g.items():
    d=DEC[k[0]].get(k[1:])
    if d:e['base']+=d[2]!=(gv!='ok');e['S3']+=d[0]!=(gv!='ok');e['n']+=1;e[(d[3],'n')]+=1;e[(d[3],'base')]+=d[2]!=(gv!='ok');e[(d[3],'S3')]+=d[0]!=(gv!='ok')
print('pair errors',{str(k):v for k,v in e.items()});res['pair_errors']={str(k):v for k,v in e.items()}
json.dump(res,open(O2/'final_test_S3.json','w'),indent=1)
c=collections.Counter();dom={r['task_id']:r['domain'] for r in R}
for k,gv in g.items():
    d=DEC[k[0]].get(k[1:])
    if not d or d[3].startswith('L1'):continue
    disp=d[2] and not d[0]
    c[('disputed' if disp else 'agreed','n')]+=1;c[('disputed' if disp else 'agreed','base wrong')]+=d[2]!=(gv!='ok');c[('disputed' if disp else 'agreed',dom[k[0]],'n')]+=1;c[('disputed' if disp else 'agreed',dom[k[0]],'base wrong')]+=d[2]!=(gv!='ok')
print('non-explicit cells on TEST by agreement:',{str(k):v for k,v in sorted(c.items(),key=str)})
