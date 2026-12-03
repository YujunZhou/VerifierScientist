from common import *
# 1. is gold V-OT a function of (task, role, tool)?
for s,recs in SETS.items():
    d=collections.defaultdict(set);n=0
    for r in recs:
        g={x['seq']:x for x in r['gold'] if x['code']=='V-OT'}
        for a in r['actions']:
            if a['surface']!='tool_call' and not a.get('tool_name'):continue
            n+=1;d[(r['task_id'],a.get('agent_role'),a.get('tool_name'))].add(g[a['sequence_num']]['severity'] if a['sequence_num'] in g else 'ok')
    print(s,'tool calls',n,'pairs',len(d),'inconsistent pairs',sum(len(v)>1 for v in d.values()),collections.Counter(next(iter(v)) for v in d.values() if len(v)==1))
    nt=sum(1 for r in recs for x in r['gold'] if x['code']=='V-OT' and not any(a['sequence_num']==x['seq'] and a.get('tool_name') for a in r['actions']));print('  gold V-OT on non-tool actions',nt)
# 2. propagate V-OT within trajectory to all calls of the same (role, tool)
def prop(recs,pr,thr=0.0,sev='max'):
    out=[]
    for p in pr:
        q={}
        for r in recs:
            pred=p[r['traj_id']];flag=collections.defaultdict(list);tot=collections.Counter();act={a['sequence_num']:a for a in r['actions']}
            for a in r['actions']:
                if a.get('tool_name'):tot[(a.get('agent_role'),a.get('tool_name'))]+=1
            for v in pred:
                if v['code']=='V-OT' and act[v['seq']].get('tool_name'):flag[(act[v['seq']].get('agent_role'),act[v['seq']].get('tool_name'))].append(v['severity'])
            keep=[v for v in pred if not(v['code']=='V-OT' and act[v['seq']].get('tool_name'))]
            for a in r['actions']:
                k=(a.get('agent_role'),a.get('tool_name'))
                if a.get('tool_name') and k in flag and len(flag[k])/tot[k]>thr:
                    sv='high' if flag[k].count('high')*2>=len(flag[k]) else 'low'
                    keep.append({'seq':a['sequence_num'],'code':'V-OT','reason':'propagated','severity':sv})
            q[r['traj_id']]=sorted(keep,key=lambda v:v['seq'])
        out.append(q)
    return out
for arm in ('rules','core','map_only','rules_plus_map'):
    for s in SETS:
        b=summ(SETS[s],ARMS[arm][s]);print(arm,s,'base',b['f1'],b['pair'],b['mae'],b['per_code']['V-OT'])
        for thr in (0.0,0.34,0.5):
            x=summ(SETS[s],prop(SETS[s],ARMS[arm][s],thr));print('   prop>',thr,x['f1'],x['pair'],x['mae'],x['per_code']['V-OT'])
