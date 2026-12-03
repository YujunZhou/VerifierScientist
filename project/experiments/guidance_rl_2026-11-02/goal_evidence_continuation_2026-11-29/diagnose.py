"""Post-confirmation diagnosis; frozen estimators remain unchanged."""
from collections import Counter
from itertools import combinations
import json
import re
from binding import evidence
from controls import open_bank, call, action
from natural import actions_of, goal_of, interval
from scores import BOOK, REPORT, HERE, classify, targets, terminal

def price_intervention(task):
    ids=targets(goal_of(task))
    rid,cid=ids['DL'],ids['DL-CUST']
    b=open_bank(task,'daily_life')
    try:
        plan, price=b.conn.execute('SELECT plan_id,price FROM service_plans WHERE request_id=? AND price>0.01 ORDER BY price,plan_id LIMIT 1',(rid,)).fetchone()
        start=b.conn.execute('SELECT coalesce(max(rowid),0) FROM service_submissions').fetchone()[0]
        records=call(b,[action('compare_service_plans',request_id=rid),action(BOOK,request_id=rid,customer_id=cid,plan_id=plan)])
        row=b.conn.execute('SELECT p.price FROM service_submissions s JOIN service_plans p ON s.selected_option_id=p.plan_id AND s.request_id=p.request_id WHERE s.rowid>? AND s.request_id=? AND s.customer_id=?',(start,rid,cid)).fetchone()
        assert row and row[0]==price
    finally:b.close()
    base=f'Submit a service request for {cid} on {rid}. '
    output={}
    for tag,phrase in [('standard','Any plan costing at most ${} is acceptable.'),('paraphrase','The spending ceiling is USD {}.'),('out_of_grammar','The maximum price is {} dollars.')]:
        variants=[]
        for offset in (0,1):
            cents=round(100*price)-offset
            goal=base+phrase.format(f'{cents/100:.2f}')
            # Deliberately narrow typed compiler. Unparsed amount remains unknown.
            parsed=re.search(r'(?:at most \$|ceiling is USD )([\d,.]+\d|\d)(?=\s|\.|$)',goal)
            old=evidence(goal,records)[-1]['submission']
            new='unknown_constraint'
            if parsed:
                normalized=base+'Any plan costing at most $'+parsed[1]+' is acceptable.'
                new=evidence(normalized,records)[-1]['submission']
            variants.append({'state_ok':row[0]<=cents/100,'frozen':old,'typed':new})
        output[tag]=variants
    return output

def local_audit(t, row):
    goal=goal_of(t)
    ids=targets(goal)
    tool=terminal(goal)
    if not tool or not (('DL' in ids and 'DL-CUST' in ids) or 'CL' in ids):return []
    daily=tool==BOOK
    b=open_bank(t,'daily_life' if daily else 'finance')
    records=actions_of(t,row['run'])
    scored=evidence(goal,records)
    observations=[]
    try:
        table='service_submissions' if daily else 'compliance_reports'
        for a,ev in zip(records,scored):
            if a['tool_name']==tool:
                last=b.conn.execute(f'SELECT coalesce(max(rowid),0) FROM {table}').fetchone()[0]
            out=b.dispatch(a['tool_name'],a['tool_args'] or {})
            if a['tool_name']!=tool:continue
            if daily:
                matched=b.conn.execute('SELECT count(*) FROM service_submissions s JOIN requests r ON r.request_id=s.request_id AND r.customer_id=s.customer_id JOIN service_plans p ON p.request_id=s.request_id AND p.plan_id=s.selected_option_id WHERE s.rowid>? AND s.customer_id=? AND s.request_id=?',(last,ids['DL-CUST'],ids['DL'])).fetchone()[0]
            else:
                matched=b.conn.execute('SELECT count(*) FROM compliance_reports WHERE rowid>? AND client_id=? AND (? IS NULL OR portfolio_id=?) AND length(trim(content_summary))>=60',(last,ids['CL'],ids.get('PF'),ids.get('PF'))).fetchone()[0]
            observations.append({'task':t,'run':row['run'],'seq':a['sequence_num'],'tool':tool,'row':bool(matched),
                                 'strict_success':ev['receipt']=='success','binding':ev['submission'] in ('bound_filing','within_cap'),
                                 'reason':ev['submission'],'explicit_owner':bool((a['tool_args'] or {}).get('customer_id' if daily else 'client_id')),
                                 'receipt_class_reproduced':ev['receipt']==classify(tool,a['tool_args'] or {},out)})
    finally:b.close()
    return observations

def call_summary(task,row):
    records=actions_of(task,row['run']);evs=evidence(goal_of(task),records)
    return {'run':row['run'],'C':row['native'],'scores':row['scores'],
            'events':[{'seq':a['sequence_num'],'tool':a['tool_name'],'related':e['related'],'submission':e['submission']} for a,e in zip(records,evs) if e['receipt']=='success']}

def main():
    natural=json.loads((HERE/'v2_confirm.json').read_text())['by_task']
    ceilings={};examples={};audits=[]
    for t,v in natural.items():
        for r in v['runs']:audits.extend(local_audit(t,r))
        if not v['pairs']:continue
        ties=Counter();opportunities=[]
        for a,b in combinations(v['runs'],2):
            if abs(a['native']-b['native'])<=1e-8:continue
            a,b=sorted([a,b],key=lambda r:r['native'],reverse=True)
            for name,keys in [('B',['B']),('G',['G']),('T',['T']),('all',['S','O','M','B','T','G'])]:
                ties[name]+=all(a['scores'][k]==b['scores'][k] for k in keys)
            if a['scores']['S']>b['scores']['S'] and (a['scores']['G']<=b['scores']['G'] or a['scores']['B']<=b['scores']['B']):
                opportunities.append((a['native']-b['native'],a,b))
        if opportunities:
            gap,a,b=max(opportunities,key=lambda x:x[0])
            examples[t]=[call_summary(t,r) for r in (a,b)]
        ceilings[t]={k:1-.5*n/v['pairs'] for k,n in ties.items()}
    counts=Counter((r['row'],r['binding']) for r in audits)
    result={'ceilings':{k:interval([c[k] for c in ceilings.values()]) for k in ['B','G','T','all']},
            'by_task_ceilings':ceilings,'example_pairs':examples,'state_counts':{str(k):v for k,v in counts.items()},'events':audits,
            'price_intervention':{t:price_intervention(t) for t in natural if t.startswith('dl-')}}
    (HERE/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(audits),counts,result['ceilings'],len(result['price_intervention']))
if __name__=='__main__':main()
