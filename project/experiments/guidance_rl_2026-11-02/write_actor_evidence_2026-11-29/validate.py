from pathlib import Path
from collections import Counter,defaultdict
from copy import copy
import sqlite3,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'historical_shift_2026-11-29'))
from study import load,read,dump
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
from replay_credit import match_records,Evaluator
from public_writer import evidence,PREFIXES
TABLES={'authorize_payment':'payment_events','submit_service_request':'service_submissions','message_provider':'provider_threads','check_budget_coverage':'coverage_checks','submit_compliance_report':'compliance_reports'}
def run(split):
    if split=='select': rows,skip=load('select');assert not skip
    else:rows=read(ROOT/'historical_shift_2026-11-29/rows.json')
    ids={r['run']:r for r in rows};group=Counter();tools=defaultdict(Counter);allw={};sims={}
    for row,s,_ in match_records(ids):
        rec=s['record'];t=rec['task_id']
        if t not in sims:sims[t]=Evaluator(Path(rec['task_path']))
        sim=sims[t];bank=copy(sim.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;sim.base.conn.backup(bank.conn)
        written={};predicted=defaultdict(list)
        try:
            for a in rec['actions']:
                tool=a.get('tool_name')
                if a['surface']!='tool_call' or tool not in sim.allowed_tools:continue
                tbl=TABLES.get(tool);p=evidence(a)
                if tbl:before=bank.conn.execute('SELECT IFNULL(MAX(rowid),0) FROM '+tbl).fetchone()[0]
                try:bank.dispatch(tool,a.get('tool_args') or {})
                except Exception:pass
                if not tbl:continue
                hits=bank.conn.execute('SELECT rowid FROM '+tbl+' WHERE rowid>? ORDER BY rowid',(before,)).fetchall()
                assert len(hits)<=1
                bucket=('tp' if hits else 'fp') if p else ('fn' if hits else 'tn')
                tools[tool][bucket]+=1;group[bucket]+=1
                if p:predicted[tool].append((p['seq'],p['role']))
                if hits:written[tool,hits[0][0]]=(a['sequence_num'],a['agent_role'])
            positions=Counter()
            for (tool,rowid),ev in sorted(written.items()):
                idx=positions[tool];positions[tool]+=1
                if idx < len(predicted[tool]):
                    pub=predicted[tool][idx]
                    group['correct_ordered_actor']+=(tuple(pub)==ev)
                    allw[row['run'],tool,rowid]=pub
            group['runs']+=1
        finally:bank.close()
    for sim in sims.values():sim.base.close()
    verified=Counter();examples=[]
    if split=='confirm':
        for r in read(ROOT/'benchmark_parity_2026-11-29/alignment.json')['affected_rows']:
            for m in r['wrong']:
                x=allw.get((r['run'],m['tool'],m['rowid']))
                if x==(m['seq'],m['observed']):verified['matches_actual_writer']+=1
                verified['wrong_official']+=1
                examples.append(dict(task=r['task'],run=r['run'],seq=m['seq'],tool=m['tool'],official=m['official'],observed=m['observed'],public_writer=x))
    dump(HERE/f'{split}.json',dict(summary=group,tools=tools,checked=verified,examples=examples))
    print(split,group,verified,flush=True)
if __name__=='__main__':
    run('select');run('confirm')
