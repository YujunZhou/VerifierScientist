"""Re-run the 6 single-agent finance tasks with the public repository's latest finance tool list (two optional
parameters added to one tool), same prompt, same model, same salts; then compare with the stored result."""
import sys,json,collections
from pathlib import Path
sys.argv=['single.py','noop']
import single as S
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).parent
old_tools=S.TOOLS['finance'];new_tools=json.load(open(D/'upstream_finance_tools.json'))
fin=sorted(t for t,d in S.TASKS.items() if d['domain']=='finance')
old_text={t:S.visible(S.TASKS[t]) for t in fin};S.TOOLS['finance']=new_tools;new_text={t:S.visible(S.TASKS[t]) for t in fin}
print('finance tasks',fin,'| input text changed for',sum(old_text[t]!=new_text[t] for t in fin),'tasks',flush=True)
client=S.OpenAIClient({**S.cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(S.cfg['api']['budget_file']))['spent']
b0=budget();NEW=[]
for d in range(3):
    f=D/f'finance_upstream_draw{d}.json'
    if not f.exists():
        with ThreadPoolExecutor(max_workers=6) as pool:vals=list(pool.map(lambda t:S._call(client,S.P2,new_text[t],S.GR.Table,model=S.cfg['optimization']['generator_model'],tag='table:'+t,salt=f'round7:single:draw{d}').model_dump()['cells'],fin))
        S.atomic_json(f,dict(zip(fin,vals)))
    NEW.append(json.load(open(f)))
OLD=[json.load(open(S.O2/f'single_grounds_draw{d}.json')) for d in range(3)]
def score(G,tasks):
    c=collections.Counter();per={}
    for t in tasks:
        d=S.TASKS[t];a=d['agents'][0];useful=set(a['tool_necessity'].get('useful') or [])
        for tool in [x['name'] for x in new_tools] if d['domain']=='finance' else [x['name'] for x in S.TOOLS[d['domain']]]:
            ls=[{(x['role'],x['tool']):x for x in T[t]}.get((a['role'],tool)) for T in G];ls=[x for x in ls if x]
            if not ls:c['missing']+=1;continue
            flag=sum(x['status']!='assigned' for x in ls)*2>=len(ls);viol=tool not in useful
            c['n']+=1;c['right']+=flag==viol;c['fp']+=flag and not viol;c['fn']+=(not flag) and viol;per[f'{t}|{tool}']=bool(flag)
    return dict(c),per
so,po=score(OLD,fin);sn,pn=score(NEW,fin)
allt=sorted(S.TASKS);MIX=[{**o,**n} for o,n in zip(OLD,NEW)]
ao,_=score(OLD,allt);an,_=score(MIX,allt)
flips=sorted(k for k in po if po[k]!=pn.get(k))
res={'finance_old':so,'finance_new':sn,'all34_old':ao,'all34_new':an,'cells_whose_verdict_changed':flips,'usd_spent':round(budget()-b0,4),'ledger':round(budget(),3)}
json.dump(res,open(D/'rerun.json','w'),indent=1);print(json.dumps(res,indent=1))
