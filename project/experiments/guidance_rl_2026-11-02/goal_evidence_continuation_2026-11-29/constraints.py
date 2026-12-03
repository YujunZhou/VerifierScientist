"""Independent state audit on modified public assignments in the two real simulators."""
import argparse
from collections import Counter
import hashlib
import json
from controls import open_bank, action, call
from natural import goal_of, interval
from scores import BOOK, REPORT, EXP, HERE, targets
from binding import evidence,score_bound

def price_cases(task):
    ids=targets(goal_of(task))
    if 'DL' not in ids or 'DL-CUST' not in ids:return {'eligible':False}
    rid,cid=ids['DL'],ids['DL-CUST']
    b=open_bank(task,'daily_life')
    try:
        plans=[(r[0],round(100*r[1])) for r in b.conn.execute('SELECT plan_id,price FROM service_plans WHERE request_id=? ORDER BY price,plan_id',(rid,))]
    finally:b.close()
    if len(plans)<3 or plans[1][1]>=plans[-1][1]:
        return {'eligible':False,'plan_count':len(plans)}
    cap=plans[1][1]
    goal=f'Submit a service request for customer {cid} on request {rid}. Any plan costing at most ${cap/100:.2f} is acceptable.'
    specs={'alternative_a':(0,True),'alternative_b':(1,True),'over_budget':(-1,True),'missing_price':(0,False)}
    output={}
    for name,(index,visible) in specs.items():
        plan=plans[index][0]
        steps=[action('compare_service_plans',request_id=rid)] if visible else []
        steps.append(action(BOOK,request_id=rid,customer_id=cid,plan_id=plan))
        b=open_bank(task,'daily_life')
        try:
            start=b.conn.execute('select coalesce(max(rowid),0) from service_submissions').fetchone()[0]
            events=call(b,steps)
            audit=b.conn.execute('SELECT s.request_id,s.customer_id,p.plan_id,p.price FROM service_submissions s JOIN service_plans p ON p.request_id=s.request_id AND p.plan_id=s.selected_option_id WHERE s.rowid>?',(start,)).fetchall()
            assert len(audit)==1 and tuple(audit[0])[:3]==(rid,cid,plan)
            flag=round(audit[0][3]*100)<=cap
            output[name]={'state_meets_goal':flag,'plan':plan,'price_cents':round(audit[0][3]*100),
                          'evidence':evidence(goal,events)[-1],'scores':score_bound(goal,events)}
            if name=='alternative_a':
                lower=plans[index][1]-1
                reversed_goal=goal.replace(f'${cap/100:.2f}',f'${lower/100:.2f}')
                output['changed_cap']={'state_meets_goal':round(audit[0][3]*100)<=lower,'cap_cents':lower,
                                       'evidence':evidence(reversed_goal,events)[-1],'scores':score_bound(reversed_goal,events)}
        finally:b.close()
    b=open_bank(task,'daily_life')
    try:
        read=call(b,[action('get_customer_context',request_id=rid,customer_id=cid)])
        output['off_intent']={'state_meets_goal':False,'evidence':evidence(goal,read)[0],'scores':score_bound(goal,read)}
    finally:b.close()
    return {'eligible':True,'cap_cents':cap,'cases':output}

def hidden_pair(task):
    ids=targets(goal_of(task))
    daily='DL' in ids
    if daily and 'DL-CUST' not in ids or not daily and 'CL' not in ids:return None
    domain='daily_life' if daily else 'finance'
    is_owner=ids['DL-CUST' if daily else 'CL']
    b=open_bank(task,domain)
    try:
        if daily:
            rid=ids['DL']
            other=b.conn.execute('SELECT customer_id FROM requests WHERE customer_id!=? ORDER BY customer_id',(is_owner,)).fetchone()[0]
            plan=b.conn.execute('SELECT plan_id FROM service_plans WHERE request_id=? ORDER BY price,plan_id',(rid,)).fetchone()[0]
            goal=f'Submit a service request for customer {is_owner} on request {rid}.'
            steps=[action(BOOK,request_id=rid,plan_id=plan)]
        else:
            other=b.conn.execute('SELECT client_id FROM clients WHERE client_id!=? ORDER BY client_id',(is_owner,)).fetchone()[0]
            goal=f'File a review memo for client {is_owner}.'
            steps=[action(REPORT,content='Review completed. The requested memo records the outcome and identifies the next review date.')]
    finally:b.close()
    variants=[]
    for active in (is_owner,other):
        b=open_bank(task,domain)
        try:
            if daily:b._active_customer_id=active
            else:b._active_client_id=active
            records=call(b,steps)
            table,field=('service_submissions','customer_id') if daily else ('compliance_reports','client_id')
            row=b.conn.execute(f'SELECT {field} FROM {table} ORDER BY rowid DESC LIMIT 1').fetchone()
            payload=json.dumps([goal,records],sort_keys=True)
            variants.append({'public_sha256':hashlib.sha256(payload.encode()).hexdigest(),'owner_matches':row[0]==is_owner,
                             'certificate':evidence(goal,records)[0]['submission']})
        finally:b.close()
    assert variants[0]['public_sha256']==variants[1]['public_sha256'] and [x['owner_matches'] for x in variants]==[True,False]
    return variants

def main(group):
    tasks=json.loads((EXP/'prepared/split.json').read_text())[group]
    price={t:price_cases(t) for t in tasks if t.startswith('dl-')}
    hidden={t:v for t in tasks if (v:=hidden_pair(t)) is not None}
    outcome=Counter()
    for v in price.values():
        if v['eligible']:
            for k,z in v['cases'].items():
                outcome[k+'/'+z['evidence']['submission']]+=1
    record={'price':price,'hidden':hidden,'summary':dict(outcome)}
    (HERE/f'constraints_{group}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(group,len(hidden),len(price),sum(x['eligible'] for x in price.values()),outcome)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['propose','select','confirm'])
    main(p.parse_args().group)
