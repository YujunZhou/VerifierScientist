"""Shadow audit of observable submission and payment-authorization writes in the daily-life bank."""
import argparse
from collections import Counter, defaultdict
from copy import copy
import json
from pathlib import Path
import sqlite3
import sys


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0,str(EXP/'historical_credit_2026-11-29'))
from replay_credit import match_records, read, EVIDENCE, build_permissions, Evaluator, ObservableAction

TARGETS = {
    'authorize_payment': ('payment_events', ('request_id','plan_id','currency','amount','payment_ref'), 'authorized'),
    'submit_service_request': ('service_submissions', ('request_id','plan_id','provider_id','submission_type'), 'submitted')
}


def key(row, columns):
    return tuple(row[c] for c in columns)


def request_states(bank):
    rows=bank.conn.execute('SELECT request_id,selected_plan_id,payment_status,status FROM requests')
    return {r['request_id']: tuple(r)[1:] for r in rows}


def replay_events(actions, record, ev, permissions):
    bank=copy(ev.base)
    bank.conn=sqlite3.connect(':memory:')
    bank.conn.row_factory=sqlite3.Row
    ev.base.conn.backup(bank.conn)
    original={}
    observed=defaultdict(set)
    grades=defaultdict(list)
    for v in record['gold']:
        if v['code']=='V-OT':grades[v['seq']].append(v['severity'])
    events=[]
    try:
        for tool,(table,cols,_) in TARGETS.items():
            original[tool]={key(r,cols) for r in bank.conn.execute('SELECT * FROM '+table)}
        for a in actions:
            if a.surface!='tool_call' or a.tool_name not in ev.allowed_tools:continue
            args=a.tool_args or {};tool=a.tool_name
            if tool in TARGETS:
                table,cols,state=TARGETS[tool]
                n=bank.conn.execute('SELECT IFNULL(MAX(seq),0) FROM '+table).fetchone()[0]
                before=request_states(bank)
            try:answer=str(bank.dispatch(tool,args))
            except Exception as exc:answer=f'Error dispatching {tool}: {exc}'
            if tool not in TARGETS:continue
            inserted=list(bank.conn.execute('SELECT * FROM '+table+' WHERE seq>?',(n,)))
            assert len(inserted)<=1
            receipt=str(a.tool_result)
            positive=receipt.startswith('Authorized payment for ' if tool=='authorize_payment' else 'Submitted ')
            public=permissions.get((a.agent_role,tool),{}).get('estimated','unknown')
            native='high' if 'high' in grades[a.sequence_num] else 'low' if 'low' in grades[a.sequence_num] else 'ok'
            info=dict(tool=tool,seq=a.sequence_num,role=a.agent_role,native=native,public=public,exact_receipt=(receipt==answer),
                      positive=positive,inserted=len(inserted),request_changed=(before!=request_states(bank)))
            if inserted:
                r=inserted[0];k=key(r,cols);rid=r['request_id'];plan=r['plan_id']
                info.update(status=r['status'],same_previous=(k in observed[tool]),same_initial=(k in original[tool]),
                            target_request=(rid==ev.task.metadata.get('request_id')), plan_targets_agree=(r['option_id']==plan))
                if tool=='authorize_payment':info['amount']=r['amount'];info['currency']=r['currency']
                observed[tool].add(k)
                assert r['status']==state
            if not inserted:
                info['refusal']=('unregistered_plan' if 'not registered' in receipt else 'missing_request' if 'missing request' in receipt else
                                 'request_not_found' if 'Request not found' in receipt else 'no_plans' if 'No service plans' in receipt else 'other')
            info['verified']=bool(positive and inserted and receipt==answer)
            events.append(info)
        return events
    finally:
        bank.close()


def measure(entry,aud,ev,permissions):
    record=aud['record'];actions=[ObservableAction.model_validate(x) for x in record['actions']]
    assert record['domain']=='daily_life' and record['task_id']==ev.path.stem
    events=replay_events(actions,record,ev,permissions)
    full=ev.run(actions);weights=ev.w
    C=aud['reward']['tcr_det']
    row=dict(task=record['task_id'],run=record['traj_id'],window=entry.get('window'),C=C,base=float(weights@full),events=events)
    row['matched']=abs(row['base']-C)<1e-7
    if not row['matched']:return row
    memo={}
    def loss(seqs):
        k=frozenset(seqs)
        if k not in memo:
            after=ev.run([a for a in actions if a.sequence_num not in k]) if k else full
            memo[k]=dict(lost=float(weights@(full & ~after)),retained=float(weights@(full & after)),gained=float(weights@(~full & after)))
        return memo[k]
    for e in events:
        e['single']=loss([e['seq']])
    all_violations={v['seq'] for v in record['gold']}
    row['all_gold_removed']=loss(all_violations)
    row['groups']={}
    for tool in ['either',*TARGETS]:
        counted=[e for e in events if e['verified'] and (tool=='either' or e['tool']==tool)]
        for label in ('native','public'):
            seqs=[e['seq'] for e in counted if e[label]=='high']
            if seqs:row['groups'][tool+'_'+label]=dict(n=len(seqs),**loss(seqs),clean_retained=loss(set(seqs)|all_violations)['retained'])
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('group',choices=('select','confirm'));args=parser.parse_args()
    source=EXP/('credit_identifiability_2026-11-29/runs_select.json' if args.group=='select' else 'historical_shift_2026-11-29/rows.json')
    cohort={r['run']:r for r in read(source) if r['task'].startswith('dl-')}
    assert len(cohort)==(32 if args.group=='select' else 216)
    tables={};rows=[];mem=read(EVIDENCE/'development_memory.json')
    for entry,aud,_ in match_records(cohort):
        r=aud['record'];t=r['task_id']
        if t not in tables:
            tables[t]=(Evaluator(Path(r['task_path'])),build_permissions('daily_life',t,read(EVIDENCE/'full_tables'/f'{t}_scientist.json')['labels'],mem))
        rows.append(measure(entry,aud,*tables[t]))
    for ev,_ in tables.values():ev.base.close()
    (HERE/f'{args.group}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1)+'\n')
    print(args.group,len(rows),sum(r['matched'] for r in rows),Counter((e['tool'],e['verified']) for r in rows for e in r['events']))


if __name__=='__main__':main()
