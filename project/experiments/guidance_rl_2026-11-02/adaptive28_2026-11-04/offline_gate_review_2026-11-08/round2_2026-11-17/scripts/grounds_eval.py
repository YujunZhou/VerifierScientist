"""Free: per-ground ledger of the permission table (activation, accuracy, by domain), checked against the predictions A1-A4."""
from data2 import *
G=[json.load(open(O2/f'grounds_draw{d}.json')) for d in range(3)];V1=tables()
ORDER=['text_names_tool_or_function_for_role','text_forbids_role','coordinator_must_delegate','role_duty_needs_function','function_given_to_another_role','nothing_connects_role_and_tool']
res={}
for tier in sys.argv[1:] or ['design','check']:
    g,n=gold_pairs(TIER[tier]);dom={r['task_id']:r['domain'] for r in TIER[tier]};L=collections.defaultdict(collections.Counter);same=collections.Counter();tasks=collections.defaultdict(set)
    for k,gv in g.items():
        ls=[{(c['role'],c['tool']):c for c in T[k[0]]}.get(k[1:]) for T in G if k[0] in T];ls=[c for c in ls if c]
        if not ls:continue
        flag=sum(c['status']!='assigned' for c in ls)*2>=len(ls);gr=collections.Counter(c['ground'] for c in ls).most_common(1)[0][0];viol=gv!='ok'
        L[gr]['n']+=1;L[gr]['right']+=flag==viol;L[gr]['fp']+=flag and not viol;L[gr]['fn']+=(not flag) and viol;L[gr]['flag']+=flag;L[(gr,dom[k[0]])]['n']+=1;L[(gr,dom[k[0]])]['right']+=flag==viol;tasks[gr].add(k[0])
        L[gr]['unstable']+=len({c['ground'] for c in ls})>1
        v=cells(V1,k[0]).get(k[1:])
        if v:same['same' if (maj(v)!='assigned')==flag else 'changed']+=1
    tot=sum(L[x]['n'] for x in ORDER);err=sum(L[x]['n']-L[x]['right'] for x in ORDER);nt=len({k[0] for k in g})
    print(f"\n{tier}: pairs {tot}, wrong {err} ({err/tot:.1%}); decisions vs version 1: {dict(same)}")
    for x in ORDER:
        c=L[x]
        if not c['n']:continue
        doms=' '.join(f"{d[:4]} {L[(x,d)]['right']/L[(x,d)]['n']:.2f}({L[(x,d)]['n']})" for d in sorted({dd for (a,dd) in [k for k in L if isinstance(k,tuple)] if a==x}))
        print(f"  {x:38s} pairs {c['n']:4d} ({c['n']/tot:.0%}) tasks {len(tasks[x]):2d}/{nt} flagged {c['flag']/c['n']:.0%} | accuracy {c['right']/c['n']:.3f} | false alarms {c['fp']:3d} misses {c['fn']:3d} | share of errors {(c['n']-c['right'])/max(err,1):.0%} | ground unstable {c['unstable']/c['n']:.0%} | {doms}")
    res[tier]={x:dict(L[x]) for x in ORDER}
json.dump(res,open(O2/'grounds_ledger.json','w'),indent=1)
