from data2 import *
import re
DR=tables()
for tier,recs in TIER.items():
    g,n=gold_pairs(recs);runs=collections.Counter(r['task_id'] for r in recs);used_runs=collections.defaultdict(set)
    for r in recs:
        for a in r['actions']:
            if a.get('tool_name'):used_runs[(r['task_id'],a['agent_role'],a['tool_name'])].add(r['traj_id'])
    st=collections.Counter();freq=collections.defaultdict(list)
    for k,gv in g.items():
        v=cells(DR,k[0]).get(k[1:])
        if not v:st['missing']+=1;continue
        m=maj(v);wrong=(m=='assigned')!=(gv=='ok');stable=len(set(x=='assigned' for x in v))==1
        st[('stable' if stable else 'unstable','wrong' if wrong else 'right')]+=1
        if m!='assigned':freq['flagged, reference says fine' if gv=='ok' else 'flagged, reference agrees'].append(len(used_runs[k])/runs[k[0]])
        else:freq['allowed, reference says violation' if gv!='ok' else 'allowed, reference agrees'].append(len(used_runs[k])/runs[k[0]])
    tot=sum(v for k,v in st.items() if k!='missing')
    print(tier,'tasks',len(runs),'pairs',tot,dict(st))
    for s in ('stable','unstable'):
        a=st[(s,'wrong')];b=st[(s,'right')];print('   ',s,'share of pairs',round((a+b)/tot,3),'error rate',round(a/max(a+b,1),3),'share of all errors',round(a/max(st[('stable','wrong')]+st[('unstable','wrong')],1),3))
    for k,v in freq.items():
        v=sorted(v);print('    usage across runs |',k,'n',len(v),'mean',round(sum(v)/len(v),2),'share used in every run',round(sum(x==1 for x in v)/len(v),2),'share used in <=25% of runs',round(sum(x<=0.25 for x in v)/len(v),2))
