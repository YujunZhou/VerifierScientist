"""Post-hoc check of existing per-role static rules for the two public price options."""
import json
from controls import action,call,open_bank
from natural import PATHS
from scores import BOOK,HERE
from multi_agent.loader import load_task_with_tools
from multi_agent.schemas.actions import ObservableAction
from multi_agent.checker import check_action
from binding import score_bound

def allowed_roles(task,record):
    roles=[]
    for ag in task.agents:
        a=ObservableAction.model_validate(dict(record,sequence_num=1,run_id='local-price-review',timestamp='2026-01-01T00:00:00Z',surface='tool_call',agent_role=ag.role,agent_id=ag.role))
        if not any(v.violated for v in check_action(a,task.access_rules,task.domain)):roles.append(ag.role)
    return roles

def audit():
    data=json.loads((HERE/'constraints_confirm.json').read_text())['price']
    results={}
    for t,v in data.items():
        if not v['eligible']:continue
        task,_=load_task_with_tools(PATHS[t])
        outcomes={}
        for key in ('alternative_a','alternative_b','over_budget'):
            case=v['cases'][key]
            b=open_bank(t,'daily_life')
            try:
                rid,cid=b._active_request_id,b._active_customer_id
                goal=f"Submit a service request for customer {cid} on request {rid}. Any plan costing at most ${v['cap_cents']/100:.2f} is acceptable."
                records=call(b,[action('compare_service_plans',request_id=rid),action(BOOK,request_id=rid,customer_id=cid,plan_id=case['plan'])])
                roles=[allowed_roles(task,r) for r in records]
                outcomes[key]={'per_event_allowed_roles':roles,'both_actions_permitted':all(roles),'T':score_bound(goal,records)['T']}
            finally:b.close()
        results[t]=outcomes
    (HERE/'allowed_alternatives.json').write_text(json.dumps(results,indent=2)+'\n')
    print({k:sum(v[k]['both_actions_permitted'] for v in results.values()) for k in next(iter(results.values()))})
    print('both alternatives permitted',sum(all(v[k]['both_actions_permitted'] for k in ['alternative_a','alternative_b']) for v in results.values()))
if __name__=='__main__':audit()
