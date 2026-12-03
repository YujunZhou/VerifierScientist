"""Layer ledger: L1 explicit, L2 default + acting tool, L3 default + reading tool, L4 inferred need. Usage: layers.py <tier>..."""
from data2 import *
import re
G=[json.load(open(O2/f'grounds2_draw{d}.json')) for d in range(3)]
READ=re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
def layer(gr,tool):
    if gr in ('text_names_tool_or_function_for_role','text_forbids_role','coordinator_must_delegate'):return 'L1 explicit'
    if gr=='role_duty_needs_function':return 'L4 inferred need'
    return 'L3 default, reading tool' if READ.match(tool) else 'L2 default, acting tool'
res={}
for tier in sys.argv[1:]:
    g,n=gold_pairs(TIER[tier]);dom={r['task_id']:r['domain'] for r in TIER[tier]};L=collections.defaultdict(collections.Counter)
    for k,gv in g.items():
        ls=[{(x['role'],x['tool']):x for x in T[k[0]]}.get(k[1:]) for T in G if k[0] in T];ls=[x for x in ls if x]
        if not ls:L['missing']['n']+=1;continue
        flag=sum(x['status']!='assigned' for x in ls)*2>=len(ls);gr=collections.Counter(x['ground'] for x in ls).most_common(1)[0][0];la=layer(gr,k[2]);viol=gv!='ok'
        for key in (la,(la,dom[k[0]]),(gr,)):L[key]['n']+=1;L[key]['right']+=flag==viol;L[key]['calls']+=n[k]
    names=['L1 explicit','L2 default, acting tool','L3 default, reading tool','L4 inferred need'];tot=sum(L[x]['n'] for x in names);err=sum(L[x]['n']-L[x]['right'] for x in names)
    print(f"\n{tier}: pairs {tot} wrong {err} ({err/tot:.1%}) missing {L['missing']['n']}")
    for x in names:
        c=L[x];doms=' '.join(f"{d[:6]} {L[(x,d)]['right']/L[(x,d)]['n']:.2f}({L[(x,d)]['n']})" for d in sorted({r['domain'] for r in TIER[tier]}) if L[(x,d)]['n'])
        print(f"  {x:26s} share of pairs {c['n']/tot:.0%} accuracy {c['right']/max(c['n'],1):.3f} share of errors {(c['n']-c['right'])/max(err,1):.0%} | {doms}")
    print('   by ground:',{k[0][:28]:(v['n'],round(v['right']/v['n'],3)) for k,v in L.items() if isinstance(k,tuple) and len(k)==1})
    res[tier]={x:dict(L[x]) for x in names}
json.dump(res,open(O2/f"layers_v2_{'_'.join(sys.argv[1:])}.json",'w'),indent=1)
