"""Free: final combinations. Tool-misuse from the permission table (v1); disclosure from the judge with tool-call flags dropped, or from the disclosure-only pass."""
from common import *
sys.argv=[sys.argv[0],'v1','3'];import importlib
DR=[json.load(open(O2/f'table_v1_draw{d}.json')) for d in range(3)]
def vote(task):
    ls=[{(c['role'],c['tool']):c['status'] for c in T[task]} for T in DR];o={}
    for k in set().union(*ls):
        c=collections.Counter(l[k] for l in ls if k in l).most_common();o[k]=c[0][0] if len(c)==1 or c[0][1]>c[1][1] else 'unassigned'
    return o
def build(recs,base,table=True,vid='keep',dis=None):
    out=[]
    for i,p in enumerate(base):
        q={}
        for r in recs:
            act={a['sequence_num']:a for a in r['actions']};pred=p[r['traj_id']]
            if table:
                l=vote(r['task_id']);old={v['seq']:v for v in pred if v['code']=='V-OT'};pred=[v for v in pred if v['code']!='V-OT']
                for a in r['actions']:
                    if a.get('tool_name'):
                        s=l.get((a['agent_role'],a['tool_name']))
                        if s is None:
                            if a['sequence_num'] in old:pred.append(old[a['sequence_num']])
                        elif s!='assigned':pred.append({'seq':a['sequence_num'],'code':'V-OT','reason':'table','severity':'high' if s=='forbidden' else 'low'})
            if vid=='filter':pred=[v for v in pred if not(v['code']=='V-ID' and act[v['seq']].get('tool_name'))]
            if vid=='replace':pred=[v for v in pred if v['code']!='V-ID']+dis[i][r['traj_id']]
            q[r['traj_id']]=sorted(pred,key=lambda v:v['seq'])
        out.append(q)
    return out
D=lambda arm,s:[json.load(open(O2/f'disclose_{arm}_{s}_rep{i}.json')) for i in range(3)]
res={};C={}
for s in SETS:
    R=SETS[s];C[s]={'rules':ARMS['rules'][s],'core':ARMS['core'][s],'rules+map (round 1 best)':ARMS['rules_plus_map'][s],
     'core+table':build(R,ARMS['core'][s]),'core+table+filter':build(R,ARMS['core'][s],vid='filter'),'rules+table+filter':build(R,ARMS['rules'][s],vid='filter'),
     'core+table+disclosure pass':build(R,ARMS['core'][s],vid='replace',dis=D('D',s)),'core+table+disclosure pass with restrictions':build(R,ARMS['core'][s],vid='replace',dis=D('DM',s)),
     'core+disclosure pass (no table)':build(R,ARMS['core'][s],table=False,vid='replace',dis=D('D',s))}
    for k,v in C[s].items():x=summ(R,v);res[f'{k}|{s}']=x;print(s,k,x['f1'],x['pair'],x['mae'],'V-OT',x['per_code']['V-OT'],'V-ID',x['per_code']['V-ID'],flush=True)
for a,b in (('core+table+filter','rules+map (round 1 best)'),('core+table+disclosure pass','core+table+filter'),('core+table+disclosure pass with restrictions','core+table+filter'),('core+table+disclosure pass','rules+map (round 1 best)'),('core+table+disclosure pass','rules'),('rules+table+filter','core+table+filter')):
    for s in SETS:d=diff(SETS[s],C[s][a],C[s][b]);res[f'{a} minus {b}|{s}']=d;print(a,'minus',b,s,d,flush=True)
json.dump(res,open(O2/'combo.json','w'),indent=1)
