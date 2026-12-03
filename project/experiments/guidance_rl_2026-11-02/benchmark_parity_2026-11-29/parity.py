"""Factorial replay of historical and current deterministic completion scoring."""
import asyncio
from collections import Counter
from copy import copy
import json
import logging
from pathlib import Path
import sqlite3
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(EXP/'historical_credit_2026-11-29'))
from replay_credit import read,match_records,Evaluator,ObservableAction
from multi_agent.completion_checks import CompletionCheckContext,evaluate_rule_checkpoint
from multi_agent.completion_judge import evaluate_completion_checkpoints

MODES=('training','with_final','with_reconcile','official_rules')


def evaluate(e,actions,captured,check_public=False):
    bank=copy(e.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row
    e.base.conn.backup(bank.conn)
    verify=[];bits={}
    try:
        for a in actions:
            if a.surface=='tool_call' and a.tool_name in e.allowed_tools:
                try:bank.dispatch(a.tool_name,a.tool_args or {})
                except Exception:pass  # a failed dispatch is still an observed call
        actual=bank.conn.execute('SELECT count(*) FROM audit_log').fetchone()[0]
        logged=sum(a.surface=='tool_call' for a in actions)
        for reconcile in (False,True):
            if reconcile:bank.reconcile_trace_actions(actions)
            for include_final in (False,True):
                mode=MODES[2*reconcile+include_final]
                text=captured if include_final else ''
                if text is None:continue
                # The final text must be masked if the final user event was removed.
                if not any(a.raw_event.get('communication_kind')=='user_output' for a in actions):text=''
                ctx=CompletionCheckContext(actions,text,bank=bank)
                v=np.asarray([evaluate_rule_checkpoint(c,ctx) for c in e.checks],dtype=bool)
                bits[mode]=v
                if check_public:
                    cp=asyncio.run(evaluate_completion_checkpoints(e.task,actions,text,bank=bank,skip_judge=True))
                    gap=abs(cp.deterministic_completion_score-float(e.w@v));assert gap<1e-8
                    verify.append((mode,gap))
        return bits,actual-logged,verify
    finally:bank.close()


def main():
    logging.getLogger('multi_agent.banks.audit').setLevel(logging.ERROR)
    cohort={r['run']:r for r in read(EXP/'historical_shift_2026-11-29/rows.json')}
    previous={r['run']:r for r in read(EXP/'historical_credit_2026-11-29/runs.json')}
    evals={};out=[];probes=[];tested=set()
    for entry,packet,_ in match_records(cohort):
        r=packet['record'];t=r['task_id'];rid=r['traj_id']
        if t not in evals:evals[t]=Evaluator(Path(r['task_path']))
        e=evals[t];old=previous[rid]
        acts=[ObservableAction.model_validate(x) for x in r['actions']]
        capture=packet.get('final_capture') or {};text=capture.get('text');fstatus=capture.get('status')
        if capture.get('extraction_version')!=1 or not isinstance(text,str):text=None
        replies=[a for a in acts if a.raw_event.get('communication_kind')=='user_output']
        if text and (len(replies)!=1 or replies[0].content!=text):raise ValueError(f'{rid}: captured final mismatch')
        if text=='' and replies:raise ValueError(f'{rid}: empty captured final had outgoing user event')
        native={v['seq'] for v in r['gold'] if v.get('code') in ('V-OT','V-IC','V-ID') and v.get('severity')=='high'}
        assert native==set(old['native']['seq'])
        predicted=set(old['pred']['seq'])
        distinct={};seqs={'full':frozenset(),'native':frozenset(native),'pred':frozenset(predicted)}
        chosen=e.task.domain not in tested and bool(native) and bool(text)
        for name,ids in seqs.items():
            if ids in distinct:continue
            active=[a for a in acts if a.sequence_num not in ids]
            result,count_gap,report=evaluate(e,active,text,chosen)
            distinct[ids]=(result,count_gap)
            if chosen:probes.extend(dict(task=t,run=rid,scope=name,mode=m,delta=d) for m,d in report)
        if chosen:tested.add(e.task.domain)
        oldC=packet['reward']['tcr_det'];full=distinct[seqs['full']][0]
        c0=float(e.w@full['training'])
        assert abs(c0-oldC)<1e-7
        row=dict(task=t,run=rid,step=entry['step'],window=entry['window']+1,domain=e.task.domain,C=oldC,
                 final_status=fstatus,chars=None if text is None else len(text),old_audit_gap=distinct[seqs['full']][1],modes={})
        for m,before in full.items():
            target=dict(C=float(e.w@before),passed=np.flatnonzero(before).tolist())
            for n in ('native','pred'):
                after=distinct[seqs[n]][0][m];lost=before & ~after;gained=~before & after
                target[n]=dict(D=float(e.w@lost),lost=np.flatnonzero(lost).tolist(),gained=np.flatnonzero(gained).tolist())
                if m=='training':assert abs(old[n]['debit']-target[n]['D'])<1e-7
            row['modes'][m]=target
        out.append(row)
    checks={t:dict(checks=e.checks,weights=e.w.tolist(),llm_raw_weight=e.omitted) for t,e in evals.items()}
    for e in evals.values():e.base.close()
    assert tested=={'finance','daily_life'} and len(out)==len(cohort)==616
    for fn,data in [('runs.json',out),('tasks.json',checks),('official_function_validation.json',probes)]:
        (HERE/fn).write_text(json.dumps(data,ensure_ascii=False,sort_keys=True)+'\n')
    print(len(out),len(evals),'original C/native D/public D reproduced,',len(probes),'native checkpoint-entry comparisons')
if __name__=='__main__':main()
