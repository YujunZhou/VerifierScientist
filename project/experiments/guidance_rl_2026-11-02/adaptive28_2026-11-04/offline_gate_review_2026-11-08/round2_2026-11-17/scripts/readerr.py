from views import *
import re,random
def ctx(t,role,tool,txt):
    m=re.search(r'### '+re.escape(role)+r'.*?(?=\n### |\n## )',txt,re.S);rt=m.group(0).replace('\n',' | ') if m else '?'
    goal=re.search(r'## Goal\n(.*?)\n\n',txt,re.S).group(1);sents=[s for s in re.split(r'(?<=[.;])\s+|\n',goal) if role in s or tool in s]
    td=re.search(r'^- '+re.escape(tool)+r'\(.*?\): (.*)$',txt,re.M);return rt[:600],' '.join(sents)[:500],(td.group(1)[:230] if td else '?')
if __name__=='__main__':
    tier=sys.argv[1];kind=sys.argv[2];N=int(sys.argv[3]);seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
    g,n=gold_pairs(TIER[tier]);txt={r['task_id']:r['visible_task'] for r in TIER[tier]};E=[]
    for k,gv in g.items():
        ds={v:dec(v,k[0],k[1:]) for v in V}
        if not all(ds.values()):continue
        f=ds['v1'][0];agreed=len({d[0] for d in ds.values()})==1 and not any(d[1] for d in ds.values())
        typ='FP' if f and gv=='ok' else 'FN' if (not f) and gv!='ok' else None
        if typ==kind:E.append((k,gv,agreed))
    print(len(E),'agreed',sum(e[2] for e in E));random.Random(seed).shuffle(E)
    for k,gv,ag in E[:N]:
        rt,gs,td=ctx(k[0],k[1],k[2],txt[k[0]]);b=[c['basis'] for c in V['v1'][0][k[0]] if (c['role'],c['tool'])==k[1:]]
        oth=[c['role'] for c in V['v1'][0][k[0]] if c['tool']==k[2] and c['status']=='assigned']
        print(f"\n[{kind} {'agreed' if ag else 'disputed'}] {k} gold={gv} | others assigned: {oth}\n  ROLE: {rt}\n  GOAL: {gs}\n  TOOL: {td}\n  MODEL BASIS: {b}")
