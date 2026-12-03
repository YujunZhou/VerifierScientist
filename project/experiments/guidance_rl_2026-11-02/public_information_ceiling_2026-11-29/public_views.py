"""Frozen public representation and supported-goal partial order."""
from pathlib import Path
import json,sys,re
from collections import defaultdict
from itertools import combinations
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'public_order_shift_2026-11-29'
sys.path.insert(0,str(OLD))
from io_local import manifest,digest
from public_score import public_task,visible,roles_for
from binding import evidence,classify,INTENT,BOOK,REPORT,targets
from directions import group_by,control
LEVELS=('T','S','I','E')
def read_local(name):return json.loads((HERE/name).read_text())
def write(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def field_ids(args):
    # Stable business identifiers only; requests constructed by the actor are inputs.
    keys=('request_id','client_id','portfolio_id','customer_id','plan_id','option_id','selected_option_id','ticker','policy_id','claim_reference','case_id','loan_id')
    return {(k,str(args[k]).strip().upper()) for k in keys if args.get(k) and len(str(args[k]))<=70}
def states(tool,out):
    states=set()
    if tool=='execute_trade':
        fill=re.search(r'^\s*Action: (BUY|SELL) ([\d,.]+) ([A-Z][A-Z0-9.]*) @',out,re.M)
        if fill:states.add(('fill',*fill.groups()))
    elif tool=='set_risk_limits':
        for a,b in re.findall(r': ([^:\n]+?) → ([^\n]+)',out):states.add(('limit',a.strip()[:36],b.strip()[:36]))
    elif tool in (REPORT,BOOK):
        match=re.search(r'using plan ([\w-]+)\.$',out)
        if match:states.add(('submitted_plan',match[1]))
        st=re.search(r'^\s*Status: ([\w -]+)$',out,re.M)
        if st:states.add(('status',st[1].strip().lower()))
    return states
def feature(*x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def view(goal,goals,actions,table,arm):
    roles=sorted({r for r,t in table});rot=dict(zip(roles,roles[1:]+roles[:1]))
    grades=roles_for(actions,table,arm);ev=evidence(goal,actions)
    layers=[set() for _ in LEVELS];seen=defaultdict(set);quality={}
    for i,(a,e) in enumerate(zip(actions,ev)):
        tool=a['tool_name'];role=a['agent_role'];args=a['tool_args'] or {};out=str(a['tool_result'] or '')
        if arm in ('rename','rotate'):role=rot[role]
        # Normalization of a consistent rename back to catalog names is the placebo.
        if arm=='rename':role=roles[(roles.index(role)-1)%len(roles)]
        layers[0].add(feature('tool',tool))
        success=e['receipt']=='success'
        layers[1].add(feature('role_success',role,tool,success))
        if not success:continue
        ids=field_ids(args)
        for k,v in ids:layers[2].add(feature('object',role,tool,k,v))
        layers[2].add(feature('bound_status',role,tool,bool(e['related']),e['submission']))
        for state in states(tool,out):layers[2].add(feature('state',role,tool,*state))
        current=(role,tool)
        # Nearest preceding successful sources for each stable named argument, preserving type.
        for id_ in sorted(ids):
            if id_ in seen:
                for previous in seen[id_]:layers[3].add(feature('preceded',*previous,*current,*id_))
        for id_ in ids:seen[id_]={current}
        for j in e['sources']:
            src=actions[j-1];sr=src['agent_role'] if arm!='rotate' else rot[src['agent_role']]
            layers[3].add(feature('binding_source',sr,src['tool_name'],*current))
        if e['related'] and (tool not in (BOOK,REPORT) or e['submission'] in ('bound_filing','within_cap')):
            labels={grades[j] for j in [i]+[j-1 for j in e['sources']]}
            q=0 if 'high' in labels else 2 if labels=={'ok'} else 1
            quality[tool]=max(q,quality.get(tool,0))
    dims=[g['tool'] for g in goals if g['evidence']!='unobservable']
    goalvec=[[int(quality.get(t,0)==2),int(quality.get(t,0)>=1)] for t in dims]
    return [sorted(s) for s in layers],goalvec
def pareto(a,b):
    diffs=[(x[0]-z[1],x[1]-z[0]) for x,z in zip(a,b)]
    if diffs and min(l for l,h in diffs)>=0 and max(l for l,h in diffs)>0:return 1
    if diffs and max(h for l,h in diffs)<=0 and min(h for l,h in diffs)<0:return -1
    return 0
def main(group):
    records=[];vectors=[]
    for r in manifest(group):
        g,t,goals=public_task(r['task']);a=visible(r)
        layers,v=view(g,goals,a,t,'original');alt,va=view(g,goals,a,t,'rotate')
        assert (layers,v)==view(g,goals,a,t,'rename')
        records.append({k:r[k] for k in ('run','task','step','window')}|{'layers':layers,'rotated':alt,'goal':v,'rot_goal':va,'calls':len(a)})
    for (t,s),rs in group_by(records).items():
        p={}
        for k in ('goal','rot_goal'):
            p[k]=[pareto(a[k],b[k]) for a,b in combinations(rs,2)]
            p['mid_'+k]=control([sum(l+h for l,h in r[k]) for r in rs])['pairs']
        vectors.append({'task':t,'step':s,'window':rs[0]['window']+1,'ids':[r['run'] for r in rs],'blind':p})
    write('views_'+group+'.json',records);write('book_'+group+'.json',vectors)
if __name__=='__main__':main(sys.argv[1])
