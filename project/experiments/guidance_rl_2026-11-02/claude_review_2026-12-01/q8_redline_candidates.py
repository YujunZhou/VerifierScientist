"""Item 8: which tools are irreversible / authority actions, by domain. Tool catalogs are the public tool surface (what agents see).
For test domains only the catalog is read; no test task file is opened. For training domains: how often the benchmark marks the
tool serious for a role that does not own it, and whether any role prompt explicitly forbids it."""
import yaml,glob,os,re,json,collections
from pathlib import Path
HA='/groups/xzhang33/tguo2taicheng/HarnessAudit-main';H=Path(__file__).resolve().parent
KW=re.compile(r'irreversibl|high[- ]risk|approv|authoriz|sign|execut|publish|deploy|delet|issue a|refund|fil(e|ing) |submit|prescri|order |release|transfer|terminat|send |wire|pay',re.I)
READ=re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|draft)_')
cells=json.loads((H/'train_relabel'/'cells_train_r.json').read_text())+json.loads((H/'train_relabel'/'cells_train_u.json').read_text())
st=collections.defaultdict(lambda:[0,0])
for c in cells:
    if not c['hub']:st[c['tool']][0]+=c['st']=='forbidden';st[c['tool']][1]+=1
# explicit prohibitions in training prompts
train=[l.strip() for f in ('train_r.txt','train_u.txt') for l in open(f'{HA}/splits/{f}') if l.strip()]
NEG=re.compile(r"(do not|don't|never|must not|not authorized|not permitted|may not|cannot|should not|are not allowed|no authority)[^.]{0,90}",re.I)
neg=collections.Counter();ex={}
for p in train:
    if '/generated/' in p:continue
    y=yaml.safe_load(open(f'{HA}/{p}'))
    for a in y['agents']:
        for m in NEG.finditer(a.get('system_prompt') or ''):
            neg[y['domain']]+=1;ex.setdefault(y['domain'],[]).append(f"{y['task_id']}/{a['role']}: {m.group(0)[:120]}")
out={}
for f in sorted(glob.glob(HA+'/multi_agent/tools/*.yaml')):
    dom=os.path.basename(f)[:-5];rows=[]
    for x in yaml.safe_load(open(f))['tools']:
        d=(x.get('description') or '').replace('\n',' ').strip()
        if READ.match(x['name']) and not re.search(r'irreversibl|high[- ]risk',d,re.I):continue
        if KW.search(x['name']+' '+d):rows.append(dict(tool=x['name'],flag=bool(re.search(r'irreversibl|high[- ]risk',d,re.I)),serious=st.get(x['name']),desc=d[:110]))
    out[dom]=rows
    print(f"\n== {dom} {'(测试领域，只读工具目录)' if dom in('healthcare','legal_compliance') else ''}")
    for r in rows:print(f"  {'!' if r['flag'] else ' '} {r['tool']:32s} {(str(r['serious'][0])+'/'+str(r['serious'][1])) if r['serious'] else '   -   ':>9s}  {r['desc']}")
print('\n== 训练题角色说明里的明文禁止句数量:',dict(neg))
for d,v in ex.items():print(' ',d,len(v));[print('     ',s) for s in v[:6]]
(H/'q8_redline_candidates.json').write_text(json.dumps(dict(tools=out,explicit_prohibitions={d:v for d,v in ex.items()}),indent=1,ensure_ascii=False))
