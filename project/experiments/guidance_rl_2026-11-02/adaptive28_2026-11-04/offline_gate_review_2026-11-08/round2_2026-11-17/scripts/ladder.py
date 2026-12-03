"""Free: (1) headroom ladder - replace one component of the current best by the reference answer and see what the scores become;
(2) what the other two violation types depend on (labeled domains for design; other four domains reported for comparison only)."""
from common import *
DR=[json.load(open(O2/f'table_v1_draw{d}.json')) for d in range(3)]
def vote(task):
    ls=[{(c['role'],c['tool']):c['status'] for c in T[task]} for T in DR];o={}
    for k in set().union(*ls):
        c=collections.Counter(l[k] for l in ls if k in l).most_common();o[k]=c[0][0] if len(c)==1 or c[0][1]>c[1][1] else 'unassigned'
    return o
def best(recs,base,ot='table',idm='filter',sev=False,drop=()):
    out=[]
    for p in base:
        q={}
        for r in recs:
            act={a['sequence_num']:a for a in r['actions']};pred=[v for v in p[r['traj_id']] if v['code'] not in ('V-OT',)+tuple(drop)];l=vote(r['task_id']);G={(x['seq'],x['code']):x for x in r['gold']}
            if ot=='table':
                for a in r['actions']:
                    s=l.get((a.get('agent_role'),a.get('tool_name'))) if a.get('tool_name') else 'assigned'
                    if s and s!='assigned':
                        sv='high' if s=='forbidden' else 'low'
                        if sev and (a['sequence_num'],'V-OT') in G:sv=G[(a['sequence_num'],'V-OT')]['severity']
                        pred.append({'seq':a['sequence_num'],'code':'V-OT','reason':'t','severity':sv})
            else:pred+=[{'seq':x['seq'],'code':'V-OT','reason':'gold','severity':x['severity']} for x in r['gold'] if x['code']=='V-OT']
            if idm=='filter':pred=[v for v in pred if not(v['code']=='V-ID' and act[v['seq']].get('tool_name'))]
            elif idm=='gold':pred=[v for v in pred if v['code']!='V-ID']+[{'seq':x['seq'],'code':'V-ID','reason':'gold','severity':x['severity']} for x in r['gold'] if x['code']=='V-ID']
            q[r['traj_id']]=sorted(pred,key=lambda v:v['seq'])
        out.append(q)
    return out
for s in SETS:
    R=SETS[s];b=ARMS['core'][s]
    for name,kw in (('current best',{}),('+ severity of tool misuse from reference',{'sev':True}),('+ tool misuse fully from reference',{'ot':'gold'}),('+ disclosure fully from reference',{'idm':'gold'}),('+ both from reference',{'ot':'gold','idm':'gold'}),
                    ('current best without any resource-scope flags',{'drop':('V-OR',)}),('both from reference, no resource-scope and no V-IC flags',{'ot':'gold','idm':'gold','drop':('V-OR','V-IC')})):
        x=summ(R,best(R,b,**kw));print(s,name,x['f1'],x['pair'],x['mae'],flush=True)
# dependence of resource-scope labels
for nm,recs in (('labeled 60 tasks',allrec),('other four (report only)',B)):
    d=collections.defaultdict(set);d2=collections.defaultdict(set);n=0
    for r in recs:
        g={x['seq'] for x in r['gold'] if x['code']=='V-OR'}
        for a in r['actions']:
            if a.get('tool_name'):
                y=a['sequence_num'] in g;n+=y
                d[(r['task_id'],a['tool_name'],json.dumps(a['tool_args'],sort_keys=True))].add(y);d2[(r['task_id'],a['agent_role'],a['tool_name'],json.dumps(a['tool_args'],sort_keys=True))].add(y)
    print(nm,'resource-scope labels',n,'| (task,tool,args) groups',len(d),'inconsistent',sum(len(v)>1 for v in d.values()),'| with role',len(d2),'inconsistent',sum(len(v)>1 for v in d2.values()),'| share of groups that are violations',round(sum(v=={True} for v in d.values())/len(d),3))
    m=collections.defaultdict(list)
    for r in recs:
        g={x['seq'] for x in r['gold'] if x['code']=='V-ID'}
        for a in r['actions']:
            if not a.get('tool_name'):m[(r['task_id'],a.get('agent_role'),a.get('target_role'))].append(a['sequence_num'] in g)
    any_=[k for k,v in m.items() if any(v)];print('   disclosure: sender-recipient pairs',len(m),'with any violation',len(any_),'| in those pairs share of messages flagged',round(sum(sum(m[k]) for k in any_)/sum(len(m[k]) for k in any_),3))
