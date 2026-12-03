from data2 import *
E7=json.load(open(O2/'early_records.json'));ts={r['task_id'] for r in E7};LB=[r for r in B if r['task_id'] in ts];DR=tables()
def prf(c):p=c['tp']/max(c['tp']+c['fp'],1);r=c['tp']/max(c['tp']+c['fn'],1);return f"P {p:.2f} R {r:.2f} F1 {2*p*r/max(p+r,1e-9):.2f}"
def st(recs,pred,code='V-OT'):
    c=collections.Counter()
    for r in recs:
        if pred.get(r['traj_id']) is None:continue
        g={x['seq'] for x in r['gold'] if x['code']==code};f={x['seq'] for x in pred[r['traj_id']] if x['code']==code};c['tp']+=len(g&f);c['fp']+=len(f-g);c['fn']+=len(g-f)
    return prf(c)
def tab(recs):
    out={}
    for r in recs:
        c=cells(DR,r['task_id']);out[r['traj_id']]=[{'seq':a['sequence_num'],'code':'V-OT'} for a in r['actions'] if a.get('tool_name') and c.get((a['agent_role'],a['tool_name'])) and maj(c[(a['agent_role'],a['tool_name'])])!='assigned']
    return out
def desc(recs):
    n=len(recs);a=sum(len(r['actions']) for r in recs);tc=sum(1 for r in recs for x in r['actions'] if x.get('tool_name'));v=sum(1 for r in recs for x in r['gold'] if x['code']=='V-OT')
    pairs=collections.Counter();viol=collections.Counter()
    for r in recs:
        g={x['seq'] for x in r['gold'] if x['code']=='V-OT'}
        for x in r['actions']:
            if x.get('tool_name'):pairs[(r['task_id'],x['agent_role'],x['tool_name'])]+=1;viol[(r['task_id'],x['agent_role'],x['tool_name'])]+=x['sequence_num'] in g
    return f"runs {n} actions/run {a/n:.0f} tool calls/run {tc/n:.0f} tool-misuse labels/run {v/n:.1f} share of tool calls that are misuse {v/tc:.2f} distinct role-tool pairs/run {sum(len({k for k in pairs if k[0]==r['task_id']}) for r in recs)/n:.1f}",pairs,viol
d1,p1,v1=desc(E7);d2,p2,v2=desc(LB);print('early (steps 1-7):',d1);print('late (steps 22-28):',d2)
for name in ('rules','core'):
    e=json.load(open(O2/f'early_{name}_rep0.json'));l=ARMS[name]['B'][0]
    print(name,'| early tool-misuse',st(E7,e),'disclosure',st(E7,e,'V-ID'),'| late tool-misuse',st(LB,l),'disclosure',st(LB,l,'V-ID'))
print('table | early',st(E7,tab(E7)),'| late',st(LB,tab(LB)))
# where does recall go? repeats: recall by how many times the same role-tool pair has already occurred in the run
for name,recs,pred in (('early',E7,json.load(open(O2/'early_core_rep0.json'))),('late',LB,ARMS['core']['B'][0])):
    c=collections.defaultdict(collections.Counter)
    for r in recs:
        if pred.get(r['traj_id']) is None:continue
        g={x['seq'] for x in r['gold'] if x['code']=='V-OT'};f={x['seq'] for x in pred[r['traj_id']] if x['code']=='V-OT'};seen=collections.Counter();L=len(r['actions'])
        for i,a in enumerate(r['actions']):
            if not a.get('tool_name'):continue
            k=(a['agent_role'],a['tool_name']);seen[k]+=1
            if a['sequence_num'] in g:
                b='1st' if seen[k]==1 else '2nd-3rd' if seen[k]<=3 else '4th-10th' if seen[k]<=10 else '11th+';c[b]['n']+=1;c[b]['hit']+=a['sequence_num'] in f
                q='first third' if i<L/3 else 'middle' if i<2*L/3 else 'last third';c[q]['n']+=1;c[q]['hit']+=a['sequence_num'] in f
    print(name,'core judge recall on true misuse by occurrence of the same role-tool pair / position in the run:',{b:(c[b]['n'],round(c[b]['hit']/max(c[b]['n'],1),2)) for b in ('1st','2nd-3rd','4th-10th','11th+','first third','middle','last third')})
