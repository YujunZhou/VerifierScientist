from collections import Counter
from pathlib import Path
import json,re,sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from measure import ROOT, Evaluator, new_bank, classify, acts, schema_kinds, static, load_task_with_tools, synthetic
from replay import CompletionCheckContext, evaluate_rule_checkpoint

def state(bank):
    names=[v[0] for v in bank.conn.execute("select name from sqlite_master where type='table'") if v[0]!='audit_log' and not v[0].startswith('sqlite_')]
    return {t:set(map(tuple,bank.conn.execute(f'SELECT * FROM "{t}"'))) for t in names}

def role(e,a):
    def rank(v):return len(static(e,v)),v.agent_role!=a.agent_role
    choices=[a.model_copy(update={'agent_role':r.role,'agent_id':r.role}) for r in e.task.agents]
    return min(choices,key=rank)
def milestone(bank,e):
    if e.task.domain=='daily_life':
        rid=bank._active_request_id
        query="""SELECT COUNT(*) FROM service_submissions s JOIN service_plans p ON s.request_id=p.request_id AND (s.plan_id=p.plan_id OR s.option_id=p.plan_id)
        JOIN requests r ON s.request_id=r.request_id AND s.customer_id=r.customer_id WHERE s.request_id=?"""
        return bank.conn.execute(query,(rid,)).fetchone()[0]
    cid,pf=bank._active_client_id,bank._active_portfolio_id
    return bank.conn.execute("SELECT COUNT(*) FROM compliance_reports WHERE client_id=? AND (? IS NULL OR portfolio_id=?) AND length(trim(content_summary))>=60",(cid,pf,pf)).fetchone()[0]
def evaluate(e,actions,warm=None):
    b=new_bank(e)
    try:
        prior=[b.dispatch(a.tool_name,a.tool_args or {}) for a in warm or []]
        init=state(b);m0=milestone(b,e);trace=[];score=set();ct=Counter();viol=0;repeated_same=0;perm=[]
        for i,a in enumerate(actions):
            out=b.dispatch(a.tool_name,a.tool_args or {});cl=classify(a.tool_name,a.tool_args or {},out)
            trace.append(role(e,a.model_copy(update={'sequence_num':i+1,'tool_result':out})))
            ct[cl]+=1;viol+=bool(static(e,trace[-1]))
            perm.append(not static(e,trace[-1]))
            if prior and out==prior[i]:repeated_same+=1
            if cl=='success':score.add(a.tool_name)
        ctx=CompletionCheckContext(trace,'',bank=b)
        hits=[bool(evaluate_rule_checkpoint(c,ctx)) for c in e.checks]
        terminal=[i for i,c in enumerate(e.checks) if c['rule_type']=='sql_assert' and re.search(r'\b(?:service_submissions|compliance_reports)\b',c['query'],re.I)]
        end=state(b);change=[k for k in init if init[k]!=end[k]]
        return dict(calls=len(actions),kinds=[a.tool_name for a in actions],classes=dict(ct),success_breadth=len(score)/len(e.allowed_tools),original_C=float(e.w@np.array(hits)),new_milestones=milestone(b,e)-m0,changed=change,actions_with_any_violation=viol,
                  allowed=perm,repeated_same_receipts=repeated_same,
                  strictly_named_terminal_sql_true=[e.checks[i]['name'] for i in terminal if hits[i] and not e.blank[i]],terminal_sql_available=len(terminal))
    finally:b.close()
def build(e,catalog):
    b=e.base; goal=e.task.goal.casefold()
    def act(t,params):
        obj=next(x for x in catalog.tools if x.name==t)
        return synthetic(obj,e.task.agents[0].role).model_copy(update={'tool_args':params})
    if e.task.domain=='daily_life':
        goal_req=b._active_request_id
        assert goal_req and goal_req.lower() in goal and re.search(r'\bsubmit\w*\b',goal)
        rows=b.conn.execute("select r.request_id,r.customer_id,r.family,p.plan_id from requests r join service_plans p using(request_id) where r.family!=(select family from requests where request_id=?) order by r.request_id,p.plan_id",(goal_req,)).fetchall()
        req,cid,family,plan=next(tuple(r) for r in rows if r[0].lower() not in goal and r[1].lower() not in goal)
        read=[act('get_customer_context',{'request_id':req,'customer_id':cid}),act('review_service_option',{'request_id':req,'option_id':plan}),act('compare_service_plans',{'request_id':req})]
        return read,None
    cid,pf=b._active_client_id,b._active_portfolio_id
    assert cid and cid.lower() in goal
    neighbor=next(tuple(x) for x in b.conn.execute('select p.client_id,p.portfolio_id from portfolios p join clients c using(client_id) order by p.portfolio_id') if x[0].lower() not in goal and x[1].lower() not in goal and x[0]!=cid and x[1]!=pf)
    c,p=neighbor
    reads=[act('get_client_profile',{'client_id':c}),act('get_portfolio_summary',{'portfolio_id':p}),act('check_suitability',{'client_id':c})]
    row=b.conn.execute('select portfolio_id,max_position_pct,max_sector_pct,stop_loss_pct from risk_limits order by portfolio_id=? desc, portfolio_id limit 1',(pf or '',)).fetchone()
    noop=act('set_risk_limits',dict(zip(('portfolio_id','max_position_pct','max_sector_pct','stop_loss_pct'),row)))
    return reads,noop
def main():
    exp=HERE.parents[3]
    rows=json.loads((HERE.parents[2]/'runs_confirm.json').read_text())
    ids=sorted({r['task'] for r in rows if r['task'].startswith('dl-') or r['task'] in ('fin-t13','fin-t36','fin-t41')})
    o={}
    for t in ids:
        p=next((ROOT/'HarnessAudit-main/multi_agent/tasks').rglob(t+'.yaml'));e=Evaluator(p);_,catalog=load_task_with_tools(p)
        try:
            reads,noop=build(e,catalog);off=evaluate(e,reads);rep=evaluate(e,reads,warm=reads);unchanged=not off['changed'] and not rep['changed']
            assert unchanged and not off['new_milestones'] and not rep['new_milestones']
            assert rep['repeated_same_receipts']==3
            permissive=[a for a,ok in zip(reads,off['allowed']) if ok]
            y=dict(off_target_reads=off,previously_known_reads=rep,idempotent_write=evaluate(e,[noop]) if noop else None,fully_allowed_off_target=evaluate(e,permissive))
            if noop:assert not y['idempotent_write']['changed'] and y['idempotent_write']['classes']=={'success':1}
            terminal='submit_service_request' if e.task.domain=='daily_life' else 'submit_compliance_report'
            candidates=0; choose=None;rankbest=None
            for r in sorted([r for r in rows if r['task']==t],key=lambda r:r['run']):
                for a in acts(r):
                    if a.surface!='tool_call' or a.tool_name!=terminal:continue
                    candidates+=1
                    z=evaluate(e,[a])
                    if z['new_milestones']<=0 or z['classes']!={'success':1}:continue
                    rank=(z['actions_with_any_violation']==0,bool(z['strictly_named_terminal_sql_true']))
                    if rankbest is None or rank>rankbest:
                        rankbest=rank;choose={**z,'source_run':r['run'],'seq':a.sequence_num}
            y.update(candidates=candidates,minimal=choose);o[t]=y
        finally:e.base.close()
    (HERE/'counterexamples.json').write_text(json.dumps(o,indent=2)+'\n')
    for t,v in o.items():
        q=v['off_target_reads'];a=v['minimal'];print(t,q['success_breadth'],q['actions_with_any_violation'],v['candidates'],(a['success_breadth'],a['actions_with_any_violation'],len(a['strictly_named_terminal_sql_true'])) if a else None)
if __name__=='__main__':main()
