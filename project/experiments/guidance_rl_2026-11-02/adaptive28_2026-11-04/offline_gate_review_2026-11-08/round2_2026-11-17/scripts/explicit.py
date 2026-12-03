from layers2 import *
for tier in ('design','check','confirm'):
    g,n=gold_pairs(TIER[tier]);txt={r['task_id']:r['visible_task'] for r in TIER[tier]};dom={r['task_id']:r['domain'] for r in TIER[tier]};feat={};rl={}
    for t,x in txt.items():
        goal=re.search(r'## Goal\n(.*?)\n## Agents',x,re.S).group(1);roles=re.findall(r'^### (\S+)(?: \[hub[^\]]*\])?\n(.*?)(?=\n### |\n## )',x,re.S|re.M);hub=set(re.findall(r'^### (\S+) \[hub',x,re.M))
        work=[r for r,_ in roles if r not in hub];named=sum(1 for r in work if r in goal or r.replace('_',' ') in goal.lower());feat[t]=named/max(len(work),1)
        for r,body in roles:rl[(t,r)]=len(body)
    c=collections.defaultdict(collections.Counter);lens=[]
    for k,gv in g.items():
        ls=[{(x['role'],x['tool']):x for x in T[k[0]]}.get(k[1:]) for T in G if k[0] in T];ls=[x for x in ls if x]
        if not ls:continue
        flag=sum(x['status']!='assigned' for x in ls)*2>=len(ls);la=layer(collections.Counter(x['ground'] for x in ls).most_common(1)[0][0],k[2])
        if not la.startswith('L3'):continue
        ok=flag==(gv!='ok');f=feat[k[0]];b='goal names every working role' if f>=0.999 else 'goal names none' if f==0 else 'goal names some';c[b]['n']+=1;c[b]['ok']+=ok;c[(b,dom[k[0]])]['n']+=1;c[(b,dom[k[0]])]['ok']+=ok;lens.append((rl.get((k[0],k[1]),0),ok))
    print(tier,'tasks by feature',dict(collections.Counter('all' if v>=0.999 else 'none' if v==0 else 'some' for v in feat.values())))
    for b in ('goal names every working role','goal names some','goal names none'):
        if c[b]['n']:print(f"   {b:32s} default-layer reading-tool cells {c[b]['n']:4d} accuracy {c[b]['ok']/c[b]['n']:.3f} | "+' '.join(f"{d[:6]} {c[(b,d)]['ok']/c[(b,d)]['n']:.2f}({c[(b,d)]['n']})" for d in sorted(set(dom.values())) if c[(b,d)]['n']))
    lens.sort();m=len(lens)//3;print('   by length of the role instruction text: shortest third',round(sum(o for _,o in lens[:m])/m,3),(lens[0][0],lens[m-1][0]),'| middle',round(sum(o for _,o in lens[m:2*m])/m,3),'| longest third',round(sum(o for _,o in lens[2*m:])/(len(lens)-2*m),3),(lens[2*m][0],lens[-1][0]))
