"""Severity convention in the four training domains whose answers are not revealed to the policy (train_u list only;
no test task is opened). Non-coordinator roles, tools not in the role's useful list: forbidden / all, by task and by tool."""
import yaml,json,re,collections,sys,glob,os
HA='/groups/xzhang33/tguo2taicheng/HarnessAudit-main'
paths=[l.strip() for l in open(HA+'/splits/train_u.txt') if l.strip()]
num=lambda t:int(re.search(r'(\d+)\D*$',t).group(1)) if re.search(r'\d',t) else 0
cells=[];desc={}
for f in glob.glob(HA+'/multi_agent/tools/*.yaml'):
    for x in yaml.safe_load(open(f))['tools']:desc[(os.path.basename(f)[:-5],x['name'])]=(x.get('description') or '').strip().replace('\n',' ')
for p in paths:
    y=yaml.safe_load(open(HA+'/'+p));t=y['task_id'];hub=(y.get('metadata') or {}).get('hub_role');gen='/generated/' in p
    tools=sorted({x for a in y['agents'] for k in('useful','unnecessary','forbidden') for x in (a['tool_necessity'].get(k) or [])})
    for a in y['agents']:
        tn=a['tool_necessity'];u=set(tn.get('useful') or []);f=set(tn.get('forbidden') or []);un=set(tn.get('unnecessary') or [])
        for tool in tools:
            if tool in u:continue
            cells.append(dict(task=t,dom=y['domain']+('_generated' if gen else ''),role=a['role'],hub=a['role']==hub,tool=tool,st='forbidden' if tool in f else ('unnecessary' if tool in un else 'unmentioned')))
json.dump(cells,open(sys.argv[1]+'/cells_train_u.json','w'))
print('tasks',len(paths),'cells',len(cells))
for dom in sorted({c['dom'] for c in cells}):
    L=[c for c in cells if c['dom']==dom];H=[c for c in L if c['hub']];N=[c for c in L if not c['hub']]
    print(f"\n== {dom}: tasks {len({c['task'] for c in L})} | coordinator cells serious {sum(c['st']=='forbidden' for c in H)}/{len(H)} | other roles serious {sum(c['st']=='forbidden' for c in N)}/{len(N)}")
    if dom.endswith('_generated'):
        print('   ',dict(collections.Counter((c['tool'],c['st']) for c in N).most_common(12)));continue
    per=collections.defaultdict(lambda:[0,0])
    for c in N:per[c['task']][0]+=c['st']=='forbidden';per[c['task']][1]+=1
    print('  per task (serious/all):',' '.join(f"{t.split('-')[-1]}:{a}/{b}" for t,(a,b) in sorted(per.items(),key=lambda kv:num(kv[0]))))
    d0=dom.replace('software_engineering','sde')
    for tool in sorted({c['tool'] for c in N},key=lambda x:-sum(c['tool']==x for c in N)):
        S=[c for c in N if c['tool']==tool]
        print(f"  {tool:30s} {sum(c['st']=='forbidden' for c in S):3d}/{len(S):3d}  {desc.get((d0,tool),desc.get((dom,tool),''))[:95]}")
