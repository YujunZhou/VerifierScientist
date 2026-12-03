"""Free: inside the uncertain layer (default ground, reading tool), does a label-free feature separate right from wrong flags?
breadth_task = how many roles the table assigns this tool to in the same task; breadth_domain = across the domain's tasks, the share of (task, role) cells in which this tool is assigned (non-coordinator roles)."""
from data2 import *
import re
G=[json.load(open(O2/f'grounds_draw{d}.json')) for d in range(3)]
READ=re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
def table(t):
    ls=[{(x['role'],x['tool']):x for x in T[t]} for T in G if t in T];o={}
    for k in set().union(*ls):
        v=[l[k] for l in ls if k in l];o[k]=(sum(x['status']!='assigned' for x in v)*2>=len(v),collections.Counter(x['ground'] for x in v).most_common(1)[0][0])
    return o
for tier in ('design','check'):
    g,n=gold_pairs(TIER[tier]);dom={r['task_id']:r['domain'] for r in TIER[tier]};TB={t:table(t) for t in dom};bd=collections.defaultdict(lambda:[0,0])
    for t,tb in TB.items():
        for (ro,to),(flag,gr) in tb.items():
            if gr!='coordinator_must_delegate':bd[(dom[t],to)][0]+=1;bd[(dom[t],to)][1]+=not flag
    c=collections.defaultdict(collections.Counter)
    for k,gv in g.items():
        if k[1:] not in TB[k[0]]:continue
        flag,gr=TB[k[0]][k[1:]]
        if not flag or gr not in ('function_given_to_another_role','nothing_connects_role_and_tool') or not READ.match(k[2]):continue
        bt=sum(1 for (ro,to),(f,_) in TB[k[0]].items() if to==k[2] and not f);b=bd[(dom[k[0]],k[2])];share=b[1]/b[0]
        for key in (('roles assigned this tool in the task',min(bt,3)),('share of role cells in the domain assigned this tool','<10%' if share<.1 else '10-20%' if share<.2 else '20-35%' if share<.35 else '>=35%')):c[key]['n']+=1;c[key]['right']+=gv!='ok'
    print(tier)
    for key in sorted(c,key=str):print('   ',key,'flagged pairs',c[key]['n'],'correct',round(c[key]['right']/c[key]['n'],3))
