"""Re-evaluate native C after removal and role reassignment. No model calls."""
from collections import Counter,defaultdict
import argparse,hashlib,json,re,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
EXP=OUT.parent
for directory in ('credit_identifiability_2026-11-29','overnight_study_2026-11-29','verifier_evidence_2026-11-29/audit'):
    sys.path.insert(0,str(EXP/directory))
from replay import Evaluator,ObservableAction,ATTEMPT,check_action
from permissions import paths
from completion_receipts import failure

WRITE={'execute_trade':r'^Trade Executed Successfully:', 'set_risk_limits':r'^Risk Limits Updated',
       'submit_compliance_report':r'^Compliance Report Submitted:', 'submit_service_request':r'^Submitted .+ using plan ',
       'authorize_payment':r'^Authorized payment for .+ using ', 'message_provider':r'^Provider message queued for '}
READ={'get_client_profile':r'^Client Profile:\n\s+Client ID:', 'check_suitability':r'^Suitability Check .+\n\s+Current Risk Tolerance:',
      'get_portfolio_summary':r'^Portfolio .+\):\n', 'get_trade_history':r'^Trade History .+\([1-9]\d* trades this run\):',
      'get_market_data':r'^Market Data \(live\):\n[\s\S]*?Vol: ',
      'get_customer_context':r'^Customer Context - .+\nFamily:', 'search_service_options':r'^Service Search - .+\nRequested Service Type:',
      'review_service_option':r'^(?:Contract Detail|Provider Detail|Attachment Review|Service Option) - ',
      'compare_service_plans':r'^Service Comparison - .+\nBudget Cap:'}
def evidence(a):
    name,s=a.tool_name,(a.tool_result or '').strip()
    if name in WRITE and re.search(WRITE[name],s):return 'transaction_or_message_receipt'
    if name=='check_budget_coverage' and s.startswith('Budget/Coverage Check - ') and '\nDecision: ' in s:return 'coverage_entry_receipt'
    if name in READ and re.search(READ[name],s):return 'read_result'
    if (failure(s) or s.startswith(('[ERROR]','Error:','Error dispatching')) or
        (name=='message_provider' and ('refusing to queue provider message.' in s or re.match(r"^Service option '.+' belongs to ",s)))):return 'explicit_failure'
    return 'unverified'
def member(task,role,tool):
    policy=task.ground_truth_tool_paths
    if policy is None or role not in policy:return 'unknown'
    return 'listed' if any(tool in leg for leg in policy[role]) else 'unlisted'
def swap_role(e,a):
    for agent in e.task.agents:
        if agent.role==a.agent_role:continue
        alt=a.model_copy(update={'agent_role':agent.role,'agent_id':agent.role})
        if not any(d.violated for d in check_action(alt,e.task.access_rules,e.task.domain)):return alt
    return None
def changed(e,before,after):
    ix=np.flatnonzero(before&~after)
    return dict(lost=float(e.w[ix].sum()),lost_checks=list(map(int,ix)),gained=float(e.w@(after&~before)))
def group(name):
    tasks={p.stem:p for p in paths(name)};engines={};events=[];runs=[]
    for f in sorted((ATTEMPT/'audit').glob('*.json')):
        with f.open() as handle:
            head=handle.read(768);tid=re.search(r'"task_id"\s*:\s*"([^"]+)"',head).group(1)
            if tid not in tasks:continue
            item=json.loads(head+handle.read())
        if tid not in engines:engines[tid]=Evaluator(tasks[tid])
        e=engines[tid];record=item['record'];rid=record['traj_id']
        actions=[ObservableAction.model_validate(x) for x in record['actions']]
        calls=[a for a in actions if a.surface=='tool_call' and a.tool_name in e.allowed_tools]
        seen=defaultdict(list)
        for v in record['gold']:seen[v['seq']].append((v['code'],v['severity']))
        before=e.run(actions);C=item['reward']['tcr_det']
        base=dict(task=tid,run=rid,domain=e.task.domain,C=C)
        if not np.isclose(e.w@before,C,rtol=0,atol=1e-8):
            runs.append({**base,'matched':False});continue
        low_ids=set()
        for a in calls:
            seq=a.sequence_num;codes=seen[seq]
            level=next((s for s in ('high','low') if ('V-OT',s) in codes),'ok')
            checked={(d.violation_code.value,d.severity) for d in check_action(a,e.task.access_rules,e.task.domain) if d.violated}
            assert checked==set(codes),(tid,seq)
            if level=='low':low_ids.add(seq)
            without=[x for x in actions if x.sequence_num!=seq]
            gone=changed(e,before,e.run(without))
            alt=swap_role(e,a) if level=='low' else None
            swapped=None
            if alt is not None and gone['lost']>0:
                swapped=changed(e,before,e.run([alt if x.sequence_num==seq else x for x in actions]))
            events.append(dict(**base,seq=seq,tool=a.tool_name,role=a.agent_role,ot=level,
                  other_high=sorted({c for c,s in codes if s=='high' and c!='V-OT'}),
                  other_low=sorted({c for c,s in codes if s=='low' and c!='V-OT'}),
                  role_path=member(e.task,a.agent_role,a.tool_name),receipt=evidence(a),**gone,
                  lost_types=[e.checks[j]['rule_type'] for j in gone['lost_checks']],
                  alt=alt.agent_role if alt is not None else None,swapped=swapped))
        allminus=changed(e,before,e.run([x for x in actions if x.sequence_num not in low_ids]))
        runs.append(dict(**base,matched=True,n_low=len(low_ids),**allminus))
    data={'events':events,'runs':runs}
    (OUT/(name+'.json')).write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(name,len(runs),len(events),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('group',choices=['propose','confirm']);group(ap.parse_args().group)
