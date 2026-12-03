"""Audit local filing certificates with compound receipt names and storage aliases."""
from collections import Counter,defaultdict
import json
import re
from controls import action,call,open_bank
from diagnose import local_audit
from natural import actions_of,goal_of
from scores import BOOK,HERE,targets

def revised(goal,a,old):
    if a['tool_name']!=BOOK:return old
    ids=targets(goal)
    args=a['tool_args'] or {}
    m=re.fullmatch(r'Submitted ([^\n]+?) for ([\w-]+) using plan ([\w-]+)\.',a['tool_result'] or '')
    return bool(m and m[2]==ids.get('DL') and args.get('request_id') in (None,'',m[2]) and
                ids.get('DL-CUST') and args.get('customer_id')==ids['DL-CUST'] and
                args.get('selected_option_id') in (None,'',m[3]))

def controls(t):
    ids=targets(goal_of(t))
    rid,cid=ids['DL'],ids['DL-CUST']
    cases={}
    for kind in ['booking','service booking']:
        for same in (True,False):
            b=open_bank(t,'daily_life')
            try:
                plan=b.conn.execute('SELECT plan_id FROM service_plans WHERE request_id=? ORDER BY price,plan_id LIMIT 1',(rid,)).fetchone()[0]
                other=b.conn.execute('SELECT plan_id FROM service_plans WHERE request_id!=? ORDER BY plan_id LIMIT 1',(rid,)).fetchone()[0]
                selected=plan if same else other
                last=b.conn.execute('SELECT coalesce(max(rowid),0) FROM service_submissions').fetchone()[0]
                event=call(b,[action(BOOK,request_id=rid,customer_id=cid,option_id=plan,selected_option_id=selected,submission_type=kind)])[0]
                hits=b.conn.execute('SELECT count(*) FROM service_submissions s JOIN service_plans p ON s.request_id=p.request_id AND s.selected_option_id=p.plan_id WHERE s.rowid>? AND s.request_id=? AND s.customer_id=?',(last,rid,cid)).fetchone()[0]
                pred=revised(goal_of(t),event,False)
                cases[f'{kind}/{same}']={'observed':bool(hits),'accepted':pred}
            finally:b.close()
    return cases

def main():
    output={}
    for group in ('select','propose','confirm'):
        data=json.loads((HERE/f'v2_{group}.json').read_text())['by_task']
        counts=defaultdict(Counter);changes=[]
        for t,v in data.items():
            for r in v['runs']:
                by_seq={a['sequence_num']:a for a in actions_of(t,r['run'])}
                for ev in local_audit(t,r):
                    new=revised(goal_of(t),by_seq[ev['seq']],ev['binding'])
                    for method,pred in [('old',ev['binding']),('revised',new)]:
                        counts[method][('TP' if pred else 'FN') if ev['row'] else ('FP' if pred else 'TN')]+=1
                    if new!=ev['binding']:changes.append({**ev,'revised':new})
        c={t:controls(t) for t in data if t.startswith('dl-')}
        output[group]={'counts':counts,'changed_events':changes,'factorial':c}
        print(group,dict(counts),sum(v['observed']==v['accepted'] for cases in c.values() for v in cases.values()),4*len(c))
    (HERE/'filing_followup.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
