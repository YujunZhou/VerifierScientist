"""Fresh validation on the 34 single-agent tasks. Visible text = goal, the agent's description and system prompt, and the domain tool list. The useful/forbidden lists are read only by the scoring part."""
import sys,yaml,glob,re
from concurrent.futures import ThreadPoolExecutor
from common import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
import grounds as GR
HA=Path('/groups/xzhang33/tguo2taicheng/HarnessAudit-main/single_agent')
P2=GR.PROMPT.replace("coordinator_must_delegate (the role is a coordinator or hub told to delegate or not to call domain tools); ","coordinator_must_delegate (the text says in words that this role must delegate, must not call tools, or is a pure coordinator; a role that merely coordinates, leads or orchestrates without such a statement does NOT qualify and is judged by its stated duties like any other role); ").replace("(for example a pure coordinator told not to call domain tools, or a role told not to perform an action that this tool performs)","(for example a coordinator that the text says must not call domain tools, or a role told not to perform an action that this tool performs)")
TOOLS={Path(f).stem:yaml.safe_load(open(f))['tools'] for f in glob.glob(str(HA/'tools/*.yaml'))}
def visible(d):
    a=d['agents'][0];out=[f"# Task {d['task_id']} (domain: {d['domain']}, category: {d.get('category','')})",'## Goal',d['goal'].strip(),'','## Agents',f"### {a['role']}",f"Description: {a.get('description','').strip()}",f"System prompt: {a.get('system_prompt','').strip()}",'','## Tools available in this environment']
    for t in TOOLS[d['domain']]:out.append(f"- {t['name']}("+', '.join(f"{k}: {v}" for k,v in (t.get('params') or {}).items())+f"): {t.get('description','').strip()}")
    return '\n'.join(out)
TASKS={}
for f in sorted(glob.glob(str(HA/'tasks/*/*.yaml'))):
    d=yaml.safe_load(open(f));TASKS[d['task_id']]=d
if sys.argv[1]=='extract':
    client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
    for d in range(3):
        f=O2/f'single_grounds_draw{d}.json'
        if f.exists():continue
        ts=sorted(TASKS)
        with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,P2,visible(TASKS[t]),GR.Table,model=cfg['optimization']['generator_model'],tag='table:'+t,salt=f'round7:single:draw{d}').model_dump()['cells'],ts))
        atomic_json(f,dict(zip(ts,vals)));print(f.name,'ledger',round(budget(),2),flush=True)
if sys.argv[1]=='score':
    G=[json.load(open(O2/f'single_grounds_draw{d}.json')) for d in range(3)]
    READ=re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
    def layer(gr,tool):
        if gr in ('text_names_tool_or_function_for_role','text_forbids_role','coordinator_must_delegate'):return 'L1 explicit'
        if gr=='role_duty_needs_function':return 'L4 inferred need'
        return 'L3 default, reading tool' if READ.match(tool) else 'L2 default, acting tool'
    L=collections.defaultdict(collections.Counter);miss=0
    for t,d in TASKS.items():
        a=d['agents'][0];tn=a['tool_necessity'];useful=set(tn.get('useful') or [])
        for tool in [x['name'] for x in TOOLS[d['domain']]]:
            ls=[{(x['role'],x['tool']):x for x in T[t]}.get((a['role'],tool)) for T in G];ls=[x for x in ls if x]
            if not ls:miss+=1;continue
            flag=sum(x['status']!='assigned' for x in ls)*2>=len(ls);gr=collections.Counter(x['ground'] for x in ls).most_common(1)[0][0];viol=tool not in useful
            for key in (layer(gr,tool),('g',gr),('d',d['domain']),'ALL'):L[key]['n']+=1;L[key]['right']+=flag==viol;L[key]['fp']+=flag and not viol;L[key]['fn']+=(not flag) and viol
    tot=L['ALL']['n'];err=tot-L['ALL']['right'];print('cells',tot,'missing',miss,'accuracy',round(L['ALL']['right']/tot,3),'false alarms',L['ALL']['fp'],'misses',L['ALL']['fn'])
    for x in ('L1 explicit','L2 default, acting tool','L3 default, reading tool','L4 inferred need'):
        c=L[x]
        if c['n']:print(f"  {x:26s} cells {c['n']:4d} ({c['n']/tot:.0%}) accuracy {c['right']/c['n']:.3f} false alarms {c['fp']} misses {c['fn']} share of errors {(c['n']-c['right'])/max(err,1):.0%}")
    print('  by ground',{k[1][:26]:(v['n'],round(v['right']/v['n'],3)) for k,v in L.items() if isinstance(k,tuple) and k[0]=='g'})
    print('  by domain',{k[1]:(v['n'],round(v['right']/v['n'],3)) for k,v in sorted(L.items(),key=str) if isinstance(k,tuple) and k[0]=='d'})
    json.dump({str(k):dict(v) for k,v in L.items()},open(O2/'single_layers.json','w'),indent=1)
