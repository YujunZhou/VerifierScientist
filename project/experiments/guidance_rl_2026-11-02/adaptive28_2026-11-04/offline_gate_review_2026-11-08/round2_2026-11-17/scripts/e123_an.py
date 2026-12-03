import sys,random,re
from data2 import *
m=sys.argv[1]
def sets(p,r,codes=('V-OT','V-ID','V-IC')):return {(x['seq'],x['code']) for x in (p.get(r['traj_id']) or []) if x['code'] in codes}
if m=='e1':
    tr=[json.load(open(O2/f'trim_core_B_rep{i}.json')) for i in (0,1)];fu=ARMS['core']['B']
    for name,p in (('full rep0',fu[0]),('full rep1',fu[1]),('full rep2',fu[2]),('trimmed rep0',tr[0]),('trimmed rep1',tr[1])):x=summ(B,[p]);print(name,x['f1'],x['pair'],x['mae'],x['per_code']['V-OT'],x['per_code']['V-ID'])
    def agree(a,b):
        num=den=0
        for r in B:s=sets(a,r);t=sets(b,r);num+=len(s&t);den+=len(s|t)
        return round(num/den,3)
    print('agreement (shared flags / all flags): full0-full1',agree(fu[0],fu[1]),'full0-full2',agree(fu[0],fu[2]),'full1-full2',agree(fu[1],fu[2]),'| trim0-trim1',agree(tr[0],tr[1]),'| full0-trim0',agree(fu[0],tr[0]),'full1-trim1',agree(fu[1],tr[1]),'full0-trim1',agree(fu[0],tr[1]))
    print('two-judging pooled: full',summ(B,fu[:2])['f1'],'trimmed',summ(B,tr)['f1'],'diff',diff(B,tr,fu[:2],300))
if m=='e2':
    DR=tables();E=json.load(open(O2/'e2_early_records.json'));L=json.load(open(O2/'e2_late_records.json'));pe=json.load(open(O2/'e2_early_core_rep0.json'));pl=json.load(open(O2/'e2_late_core_rep0.json'))
    def tab(recs):
        o={}
        for r in recs:
            c=cells(DR,r['task_id']) if any(r['task_id'] in T for T in DR) else {};o[r['traj_id']]=[{'seq':a['sequence_num'],'code':'V-OT'} for a in r['actions'] if a.get('tool_name') and c.get((a['agent_role'],a['tool_name'])) and maj(c[(a['agent_role'],a['tool_name'])])!='assigned']
        return o
    def cnt(recs,pred,sel=lambda r:True):
        d=collections.defaultdict(lambda:[0,0,0])
        for r in recs:
            if pred.get(r['traj_id']) is None or not sel(r):continue
            g={x['seq'] for x in r['gold'] if x['code']=='V-OT'};f={x['seq'] for x in pred[r['traj_id']] if x['code']=='V-OT'};c=d[r['task_id']];c[0]+=len(g&f);c[1]+=len(f-g);c[2]+=len(g-f)
        return d
    def f1(d,w):tp=sum(w[t]*d[t][0] for t in w if t in d);fp=sum(w[t]*d[t][1] for t in w if t in d);fn=sum(w[t]*d[t][2] for t in w if t in d);return 2*tp/max(2*tp+fp+fn,1),tp/max(tp+fn,1),tp/max(tp+fp,1)
    T=sorted({r['task_id'] for r in E});rnd=random.Random(0);W=[collections.Counter(rnd.choice(T) for _ in T) for _ in range(2000)];one={t:1 for t in T}
    tc=lambda r:sum(1 for a in r['actions'] if a.get('tool_name'))
    print('runs',len(E),len(L),'tool calls/run',round(sum(map(tc,E))/len(E),1),round(sum(map(tc,L))/len(L),1),'not judged (too long)',sum(v is None for v in pe.values()),sum(v is None for v in pl.values()))
    for name,(a,b) in (('three-criteria judge',(cnt(E,pe),cnt(L,pl))),('permission table',(cnt(E,tab(E)),cnt(L,tab(L))))):
        d=sorted(f1(b,w)[0]-f1(a,w)[0] for w in W);dr=sorted(f1(b,w)[1]-f1(a,w)[1] for w in W)
        print(name,'early F1/recall/precision',[round(x,3) for x in f1(a,one)],'late',[round(x,3) for x in f1(b,one)],'| F1 late minus early',round(f1(b,one)[0]-f1(a,one)[0],3),'95%',round(d[50],3),round(d[1950],3),'| recall diff',round(f1(b,one)[1]-f1(a,one)[1],3),'95%',round(dr[50],3),round(dr[1950],3))
    for lo,hi in ((0,15),(15,30),(30,60),(60,1000)):
        a=cnt(E,pe,lambda r:lo<=tc(r)<hi);b=cnt(L,pl,lambda r:lo<=tc(r)<hi);oa={t:1 for t in a};ob={t:1 for t in b}
        print('  tool calls',(lo,hi),'early runs',sum(lo<=tc(r)<hi for r in E),'recall',round(f1(a,oa)[1],2),'F1',round(f1(a,oa)[0],2),'| late runs',sum(lo<=tc(r)<hi for r in L),'recall',round(f1(b,ob)[1],2),'F1',round(f1(b,ob)[0],2))
if m=='e3':
    G1=[json.load(open(O2/f'grounds_draw{d}.json')) for d in range(3)];G2=[json.load(open(O2/f'grounds2_draw{d}.json')) for d in range(3)]
    def dec(G,t,k):
        ls=[{(x['role'],x['tool']):x for x in T[t]}.get(k) for T in G if t in T];ls=[x for x in ls if x]
        if not ls:return None
        return sum(x['status']!='assigned' for x in ls)*2>=len(ls),collections.Counter(x['ground'] for x in ls).most_common(1)[0][0]
    for tier in ('design','check','confirm'):
        g,n=gold_pairs(TIER[tier]);dom={r['task_id']:r['domain'] for r in TIER[tier]};c=collections.defaultdict(collections.Counter)
        for k,gv in g.items():
            a=dec(G1,k[0],k[1:]);b=dec(G2,k[0],k[1:])
            if not a or not b:continue
            v=gv!='ok';d=dom[k[0]]
            for key in (d,'ALL'):
                c[key]['n']+=1;c[key]['err1']+=a[0]!=v;c[key]['err2']+=b[0]!=v;c[key]['changed']+=a[0]!=b[0]
                if a[1]=='coordinator_must_delegate':c[key]['coord_n']+=1;c[key]['coord_right1']+=a[0]==v;c[key]['coord_right2']+=b[0]==v;c[key]['still_coord']+=b[1]=='coordinator_must_delegate'
        for key,x in sorted(c.items()):print(tier,key,'pairs',x['n'],'errors before',x['err1'],'after',x['err2'],'decisions changed',f"{x['changed']/x['n']:.1%}",'| pairs grounded as coordinator before:',x['coord_n'],'right before',x['coord_right1'],'after',x['coord_right2'],'still coordinator ground',x['still_coord'])
