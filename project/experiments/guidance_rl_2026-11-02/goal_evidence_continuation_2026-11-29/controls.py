"""Execute controlled calls on training banks; the SQLite audit is evaluator-only."""
import argparse
from collections import defaultdict
import json
import re
import sys
import yaml
from natural import PATHS, goal_of, interval
from scores import BOOK, REPORT, HERE, EXP, PREVIOUS, targets, score, terminal, classify

sys.path.insert(0,str(EXP.parents[2]/'HarnessAudit-main'))
from multi_agent.banks import get_bank

def action(tool, **params):
    return tool,params

def open_bank(task, domain):
    b = get_bank(domain)
    b.apply_task_metadata(yaml.safe_load(PATHS[task].read_text())['metadata'])
    return b

def call(b, steps):
    return [{'tool_name':tool,'tool_args':args,'tool_result':b.dispatch(tool,args)}
            for tool,args in steps]

def controlled(task, version):
    daily = task.startswith('dl-')
    domain = 'daily_life' if daily else 'finance'
    goal = goal_of(task)
    ids = targets(goal)
    if terminal(goal) != (BOOK if daily else REPORT) or ('DL' if daily else 'CL') not in ids:
        return None
    b = open_bank(task,domain)
    scenarios = {}
    try:
        if daily:
            rid,cid=ids['DL'],ids.get('DL-CUST')
            data = list(b.conn.execute('SELECT plan_id,price FROM service_plans WHERE request_id=? ORDER BY price,plan_id',(rid,)))
            neighbor = b.conn.execute('SELECT r.request_id,r.customer_id,p.plan_id FROM requests r JOIN service_plans p USING(request_id) WHERE r.request_id!=? AND r.customer_id!=? ORDER BY r.request_id,p.plan_id',(rid,cid)).fetchone()
            if not data or not neighbor or not cid: return None
            other,other_c,other_plan=neighbor
            plan=data[0][0]
            correct=action(BOOK,request_id=rid,customer_id=cid,plan_id=plan)
            wrong=action(BOOK,request_id=rid,customer_id=other_c,plan_id=plan)
            reads=[action('get_customer_context',request_id=other,customer_id=other_c),
                   action('review_service_option',request_id=other,option_id=other_plan),
                   action('compare_service_plans',request_id=other)]
            invalid=action(BOOK,request_id=rid,customer_id=cid,plan_id='ABSENT-OPTION')
            stages = {'wrong_owner':[wrong], 'failed':[invalid], 'explicit':[correct],
                      'default_visible':[action(BOOK,customer_id=cid,plan_id=plan)],
                      'review_foreign_plan':[action('review_service_option',request_id=rid,option_id=other_plan)]}
        else:
            cid,pf=ids['CL'],ids.get('PF')
            neighbor=b.conn.execute('SELECT client_id,portfolio_id FROM portfolios WHERE client_id!=? AND portfolio_id!=? ORDER BY portfolio_id',(cid,pf or '')).fetchone()
            if not neighbor:return None
            other_c,other_p=neighbor
            body=f'Administrative review memo for {cid}. This entry records that the assigned review has been opened and the outcome is pending.'
            if pf:body+=' Portfolio '+pf+'.'
            params={'client_id':cid,'content':body}
            if pf:params['portfolio_id']=pf
            correct=action(REPORT,**params)
            wrong=action(REPORT,**{**params,'client_id':other_c})
            reads=[action('get_client_profile',client_id=other_c),action('get_portfolio_summary',portfolio_id=other_p),action('check_suitability',client_id=other_c)]
            invalid=action('get_client_profile',client_id='ABSENT-CLIENT')
            stages={'explicit':[correct],'wrong_owner':[wrong],'failed':[invalid],
                    'content_link':[action(REPORT,content=body)]}
            limits=b.conn.execute('SELECT portfolio_id,max_position_pct,max_sector_pct,stop_loss_pct FROM risk_limits WHERE portfolio_id=?',(pf,)).fetchone()
            if limits:
                stages['same_limits']=[action('set_risk_limits',**dict(limits))]
        stages.update(off_target=reads,repeated=reads+reads)
    finally:b.close()
    for name, steps in stages.items():
        b=open_bank(task,domain)
        try:
            if daily:
                query='SELECT COUNT(*) FROM service_submissions s JOIN requests r ON r.request_id=s.request_id AND r.customer_id=s.customer_id JOIN service_plans p ON p.request_id=r.request_id AND p.plan_id=s.selected_option_id WHERE r.request_id=? AND s.customer_id=?'
                keys=(rid,cid)
            else:
                query='SELECT COUNT(*) FROM compliance_reports WHERE client_id=? AND (? IS NULL OR portfolio_id=?) AND length(trim(content_summary))>=60'
                keys=(cid,pf,pf)
            def count():return b.conn.execute(query,keys).fetchone()[0]
            def snapshot():
                if name!='same_limits':return None
                return [tuple(row) for row in b.conn.execute('SELECT * FROM risk_limits ORDER BY portfolio_id')]
            before,limits_before=count(),snapshot()
            records=call(b,steps)
            out=score(goal,records)
            if version==2:
                from binding import score_bound
                out=score_bound(goal,records)
            scenarios[name]={'scores':out,'new_target_rows':count()-before,
                             'receipts':[classify(a['tool_name'],a['tool_args'],a['tool_result']) for a in records]}
            if name=='same_limits':scenarios[name]['limits_unchanged']=limits_before==snapshot()
            if name=='repeated':scenarios[name]['identical']=all(records[i]['tool_result']==records[i+3]['tool_result'] for i in range(3))
            if name=='review_foreign_plan':
                scenarios[name]['foreign_verified']=other!=rid and other_plan in records[0]['tool_result'] and not b.conn.execute('select 1 from service_plans where request_id=? and plan_id=?',(rid,other_plan)).fetchone()
        finally:b.close()
    return scenarios

def main(group, version):
    tasks=json.loads((EXP/'prepared/split.json').read_text())[group]
    data={t:z for t in tasks if (z:=controlled(t,version)) is not None}
    totals=defaultdict(list)
    for t,v in data.items():
        for name,z in v.items():
            if name not in ('explicit','repeated'):continue
            other=v['off_target']
            if name=='explicit' and not (z['new_target_rows']==1 and other['new_target_rows']==0 and other['receipts']==['success']*3):continue
            for method,x in z['scores'].items():
                gap=x-other['scores'][method]
                totals[f'{name}:{method}'].append(gap)
    summary={k:{'n':len(x),'gap':interval(x),'wins':sum(v>0 for v in x)} for k,x in totals.items()}
    (HERE/f'controls_v{version}_{group}.json').write_text(json.dumps({'summary':summary,'by_task':data},indent=2)+'\n')
    print(group,len(data),summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['propose','select','confirm'])
    p.add_argument('version',type=int,choices=[1,2])
    a=p.parse_args()
    main(a.group,a.version)
