"""Free: tool-misuse decided by program from the permission table; other violation types taken from an existing judging."""
from common import *
VAR=sys.argv[1];DR=[json.load(open(O2/f'table_{VAR}_draw{d}.json')) for d in range(int(sys.argv[2]))]
def lut(T,task):return {(c['role'],c['tool']):c['status'] for c in T[task]}
def vote(task):
    ls=[lut(T,task) for T in DR];keys=set().union(*ls);o={}
    for k in keys:
        v=[l[k] for l in ls if k in l];c=collections.Counter(v).most_common();o[k]=c[0][0] if len(c)==1 or c[0][1]>c[1][1] else 'unassigned'
    return o
def apply(recs,pr,table):
    out=[];miss=0;n=0
    for p in pr:
        q={}
        for r in recs:
            l=table(r['task_id']);keep=[];pred={v['seq']:v for v in p[r['traj_id']] if v['code']=='V-OT'}
            keep=[v for v in p[r['traj_id']] if v['code']!='V-OT']
            for a in r['actions']:
                if not a.get('tool_name'):continue
                n+=1;s=l.get((a['agent_role'],a['tool_name']))
                if s is None:
                    miss+=1
                    if a['sequence_num'] in pred:keep.append(pred[a['sequence_num']])
                elif s!='assigned':keep.append({'seq':a['sequence_num'],'code':'V-OT','reason':'permission table: '+s,'severity':'high' if s=='forbidden' else 'low'})
            q[r['traj_id']]=sorted(keep,key=lambda v:v['seq'])
        out.append(q)
    return out,miss/max(n,1)
# pair-level accuracy against gold (evaluation only)
for s,recs in SETS.items():
    gold={}
    for r in recs:
        g={x['seq']:x['severity'] for x in r['gold'] if x['code']=='V-OT'}
        for a in r['actions']:
            if a.get('tool_name'):gold[(r['task_id'],a['agent_role'],a['tool_name'])]=g.get(a['sequence_num'],'ok')
    for name,tb in [(f'draw{i}',(lambda t,i=i:lut(DR[i],t))) for i in range(len(DR))]+[('vote',vote)]:
        cm=collections.Counter()
        for (t,ro,to),gv in gold.items():cm[(gv,{'assigned':'ok','unassigned':'low','forbidden':'high',None:'missing'}[tb(t).get((ro,to))])]+=1
        print(s,name,'pairs',len(gold),'gold->pred',dict(sorted(cm.items())))
res={}
for base in ('core','map_only','rules_plus_map','rules'):
    for s in SETS:
        b=summ(SETS[s],ARMS[base][s]);pr,miss=apply(SETS[s],ARMS[base][s],vote);x=summ(SETS[s],pr)
        print(base,s,'judge:',b['f1'],b['pair'],b['mae'],b['per_code']['V-OT'],'| table:',x['f1'],x['pair'],x['mae'],x['per_code']['V-OT'],'missing',round(miss,3),flush=True)
        res[f'{base}:{s}']={'judge':b,'table':x}
for base,ref in (('core','rules_plus_map'),('core','core'),('rules_plus_map','rules_plus_map'),('map_only','map_only')):
    for s in SETS:
        pr,_=apply(SETS[s],ARMS[base][s],vote);d=diff(SETS[s],pr,ARMS[ref][s]);print('table+'+base,'minus',ref,s,d,flush=True);res[f'diff table+{base} minus {ref}:{s}']=d
json.dump(res,open(O2/f'table_eval_{VAR}.json','w'),indent=1)
