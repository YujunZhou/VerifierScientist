from common import *
c=collections.Counter()
for r in allrec:
    act={a['sequence_num']:a for a in r['actions']}
    for x in r['gold']:
        if x['code'] in ('V-ID','V-IC'):c[(x['code'],act[x['seq']]['surface'],act[x['seq']].get('tool_name'))]+=1
print('all labeled-domain records',len(allrec),len({r['task_id'] for r in allrec}),c)
cb=collections.Counter()
for r in B:
    act={a['sequence_num']:a for a in r['actions']}
    for x in r['gold']:
        if x['code'] in ('V-ID','V-IC'):cb[(x['code'],act[x['seq']]['surface'],act[x['seq']].get('tool_name'))]+=1
print('B (evaluation only)',cb)
def filt(recs,pr):
    out=[]
    for p in pr:
        q={}
        for r in recs:
            act={a['sequence_num']:a for a in r['actions']};q[r['traj_id']]=[v for v in p[r['traj_id']] if not(v['code']=='V-ID' and act[v['seq']].get('tool_name'))]
        out.append(q)
    return out
for arm in ('rules','core','map_only','rules_plus_map'):
    for s in SETS:
        b=summ(SETS[s],ARMS[arm][s]);pr=filt(SETS[s],ARMS[arm][s]);x=summ(SETS[s],pr)
        print(arm,s,'base',b['f1'],b['pair'],b['mae'],b['per_code']['V-ID'],'| no V-ID on tool calls',x['f1'],x['pair'],x['mae'],x['per_code']['V-ID'],flush=True)
for arm in ('core','rules_plus_map'):
    for s in SETS:print('filter minus base',arm,s,diff(SETS[s],filt(SETS[s],ARMS[arm][s]),ARMS[arm][s],300),flush=True)
