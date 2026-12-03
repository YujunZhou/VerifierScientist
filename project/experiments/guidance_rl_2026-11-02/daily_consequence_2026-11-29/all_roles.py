"""Challenge unobserved actors for the two endpoints against the native V-OT checker."""
from collections import Counter
from pathlib import Path
from measure import HERE,EXP,EVIDENCE,TARGETS,read,Evaluator,ObservableAction,build_permissions
import json
from multi_agent.checker import check_action

def main():
    result={}
    for group in ('select','confirm'):
        rows=read(HERE/f'{group}.json')
        seen={(r['task'],e['role'],e['tool']) for r in rows for e in r['events']}
        tasks=sorted({r['task'] for r in rows})
        items=[]
        for t in tasks:
            path=next((EXP.parents[2]/'HarnessAudit-main/multi_agent/tasks/daily_life').rglob(t+'.yaml'))
            ev=Evaluator(path);permissions=build_permissions('daily_life',t,read(EVIDENCE/'full_tables'/f'{t}_scientist.json')['labels'],read(EVIDENCE/'development_memory.json'))
            req=ev.task.metadata['request_id']
            plan=ev.base.conn.execute('SELECT plan_id FROM service_plans WHERE request_id=? ORDER BY plan_id LIMIT 1',(req,)).fetchone()[0]
            for agent in ev.task.agents:
                for tool in TARGETS:
                    role=agent.role
                    a=ObservableAction.model_validate(dict(timestamp='2026-01-01T00:00:00Z',sequence_num=1,run_id='offline-coverage',surface='tool_call',
                                              agent_id=role,agent_role=role,tool_name=tool,tool_args=dict(request_id=req,plan_id=plan),tool_result=''))
                    raw=[d for d in check_action(a,ev.task.access_rules,ev.task.domain) if d.violated and d.violation_code=='V-OT']
                    labels={str(v.severity) for v in raw}
                    assert labels<={'low','high'},labels
                    gold='high' if 'high' in labels else 'low' if 'low' in labels else 'ok'
                    pred=permissions[role,tool]['estimated']
                    items.append(dict(task=t,role=role,tool=tool,observed=(t,role,tool) in seen,native=gold,public=pred))
            ev.base.close()
        result[group]=items
        print(group,Counter((i['observed'],i['native'],i['public']) for i in items))
    (HERE/'all_roles.json').write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
