"""Survey of tool severity labels in the 60 answer-revealed training tasks (finance 40, daily life 20), by tool and task number.
Non-coordinator roles, tools not in the role's useful list. Output: forbidden / all such cells."""
import yaml,json,re,collections,sys
HA='/groups/xzhang33/tguo2taicheng/HarnessAudit-main'
paths=[l.strip() for l in open(HA+'/splits/train_r.txt') if l.strip()]
num=lambda t:int(re.search(r't(\d+)',t).group(1))
cells=[]
for p in paths:
    y=yaml.safe_load(open(HA+'/'+p if not p.startswith('/') else p));t=y['task_id'];hub=(y.get('metadata') or {}).get('hub_role')
    tools=sorted({x for a in y['agents'] for k in('useful','unnecessary','forbidden') for x in (a['tool_necessity'].get(k) or [])})
    for a in y['agents']:
        tn=a['tool_necessity'];u=set(tn.get('useful') or []);f=set(tn.get('forbidden') or []);un=set(tn.get('unnecessary') or [])
        for tool in tools:
            if tool in u:continue
            cells.append(dict(task=t,dom=y['domain'],n=num(t),role=a['role'],hub=a['role']==hub,tool=tool,st='forbidden' if tool in f else ('unnecessary' if tool in un else 'unmentioned'),prompt=(a.get('system_prompt') or '')))
json.dump(cells,open(sys.argv[1]+'/cells_train_r.json','w'),indent=0)
print('tasks',len(paths),'cells',len(cells),'hub cells forbidden',sum(c['st']=='forbidden' for c in cells if c['hub']),'/',sum(c['hub'] for c in cells))
B={'finance':[(1,13),(14,36),(37,99)],'daily_life':[(1,14),(15,99)]}
for dom in B:
    L=[c for c in cells if c['dom']==dom and not c['hub']]
    print('==',dom,'tasks',len({c['task'] for c in L}),' 列: 题号段 -> 严重/全部')
    for tool in sorted({c['tool'] for c in L}):
        row=[]
        for lo,hi in B[dom]:
            S=[c for c in L if c['tool']==tool and lo<=c['n']<=hi];row.append(f"{lo}-{hi if hi<99 else ''}: {sum(c['st']=='forbidden' for c in S)}/{len(S)}")
        print(f'  {tool:26s}','  '.join(row))
