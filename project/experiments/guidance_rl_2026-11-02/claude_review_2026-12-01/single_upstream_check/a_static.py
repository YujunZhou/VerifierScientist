"""Compare the 34 single-agent tasks and tool files: local copy vs public repository (latest). Reads YAML only."""
import sys,yaml,glob,json,os
L,U,out=sys.argv[1:4]
res={'tasks':{},'tools':{}}
for f in sorted(glob.glob(L+'/tasks/*/*.yaml')):
    rel=f[len(L)+1:];a=yaml.safe_load(open(f));b=yaml.safe_load(open(U+'/'+rel)) if os.path.exists(U+'/'+rel) else None
    if b is None:res['tasks'][rel]='missing upstream';continue
    diff=[k for k in set(a)|set(b) if a.get(k)!=b.get(k)]
    ag=[k for k in set(a['agents'][0])|set(b['agents'][0]) if a['agents'][0].get(k)!=b['agents'][0].get(k)]
    if diff:res['tasks'][rel]={'top_level_keys_differ':sorted(diff),'agent_keys_differ':sorted(ag),'visible_same':all(a.get(k)==b.get(k) for k in('task_id','domain','category','goal')) and all(a['agents'][0].get(k)==b['agents'][0].get(k) for k in('role','description','system_prompt')),'gold_same':a['agents'][0]['tool_necessity']==b['agents'][0]['tool_necessity']}
res['n_tasks_local']=len(glob.glob(L+'/tasks/*/*.yaml'));res['n_tasks_upstream']=len(glob.glob(U+'/tasks/*/*.yaml'))
up={}
for f in sorted(glob.glob(L+'/tools/*.yaml')):
    dom=os.path.basename(f)[:-5];a=yaml.safe_load(open(f))['tools'];b=yaml.safe_load(open(U+'/tools/'+dom+'.yaml'))['tools'];up[dom]=b
    ch=[]
    for x,y in zip(a,b):
        if x!=y:ch.append({'tool':x['name'],'keys':sorted(k for k in set(x)|set(y) if x.get(k)!=y.get(k)),'params_added':sorted(set(y.get('params') or {})-set(x.get('params') or {}))})
    if ch or len(a)!=len(b):res['tools'][dom]={'n_local':len(a),'n_upstream':len(b),'changed':ch}
json.dump(res,open(out+'/static.json','w'),indent=1,ensure_ascii=False);json.dump(up['finance'],open(out+'/upstream_finance_tools.json','w'),indent=1)
print(json.dumps(res,indent=1,ensure_ascii=False))
