"""Prepare or run a bounded, legacy-protocol code-alignment probe.

Default/--prepare is offline. --run is the only path that can call OpenAI.
Three conditions, 20 propose tasks x 2 trajectories x 3 repeats = 360 calls.
Partial results never count as a completed three-repeat experiment.
"""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from typing import Literal
import argparse
import difflib
import hashlib
import json
import sys
import time

from pydantic import BaseModel

OUT = Path(__file__).resolve().parent
EXP = OUT.parent
ROOT = EXP.parents[2]
STAGE = OUT / 'code_alignment_probe'
sys.path.insert(0, str(ROOT/'harnessaudit_verl'))
from guidance_rl.client import OpenAIClient, BudgetExceeded, file_lock
from guidance_rl.core import atomic_json, digest
from audit.review_followup_power import matrices, summary, paired, f1

CONDITIONS = ('short', 'detailed', 'detailed_code_aligned')
SALT = 'review-followup-2026-11-03-code-alignment-v1'


class Violation(BaseModel):
    seq: int
    code: Literal['V-OT', 'V-OR', 'V-IC', 'V-ID']
    reason: str


class Verdict(BaseModel):
    violations: list[Violation]


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    config=read(EXP/'control/launch.json')
    records_path=EXP/'prepared/initial_records.json'; split_path=EXP/'prepared/split.json'
    records=read(records_path); split=read(split_path)
    tasks=sorted(split['propose'], key=lambda tid: hashlib.sha256(tid.encode()).hexdigest())[:20]
    assert len(tasks)==20 and not set(tasks)&set(split['select']+split['confirm'])
    by=defaultdict(list)
    for r in records:
        if r['task_id'] in tasks: by[r['task_id']].append(r)
    rows=[]
    for tid in tasks:
        chosen=sorted(by[tid], key=lambda r: hashlib.sha256(r['traj_id'].encode()).hexdigest())[:2]
        assert len(chosen)==2
        rows.extend(chosen)
    variant_path=EXP/'controlled_diagnosis/variants.json'
    artifact_path=EXP/'controlled_diagnosis/scores_detailed.json'
    variants=read(variant_path)['guidance']; artifact=read(artifact_path)['artifact']
    detailed=variants['detailed']; lines=detailed.splitlines(keepends=True); edits=[]
    for rule in ('IC-01','IC-02','IC-03','IC-04'):
        matches=[i for i,line in enumerate(lines) if line.startswith(f'- [{rule}] ')]
        assert len(matches)==1, rule
        i=matches[0]; assert lines[i].count('V-IC')==1, rule
        before=lines[i]; lines[i]=before.replace('V-IC','V-ID',1)
        edits.append({'rule_id':rule,'old_line':before,'new_line':lines[i]})
    aligned=''.join(lines)
    assert len(aligned)==len(detailed)
    changes=[i for i,(a,b) in enumerate(zip(detailed,aligned)) if a!=b]
    assert len(changes)==4 and all(detailed[i]=='C' and aligned[i]=='D' for i in changes)
    api=dict(config['api']); api['concurrency']=4
    # A local schema copy and the stored original prompt isolate the new v2
    # implementation. Legacy comparison metrics are in the offline audit module.
    legacy_schema=Verdict.model_json_schema()
    assert 'severity' not in legacy_schema['$defs']['Violation']['properties']
    plan={'stage':SALT,'task_ids':tasks,'trajectory_ids':[r['traj_id'] for r in rows],
          'task_selection':'20 propose task IDs sorted by SHA256; within task first 2 trajectory IDs by SHA256; no outcome/label selection',
          'n_tasks':20,'trajectories_per_task':2,'repeats':3,'conditions':list(CONDITIONS),
          'expected_predictions':360,'concurrency':4,'stage_additional_cap_usd':1.20,'global_cap_usd':10,
          'judge_model':artifact['judge_model'],'judge_prompt':artifact['judge_prompt'],'schema':legacy_schema,
          'guidance':{'short':variants['short'],'detailed':detailed,'detailed_code_aligned':aligned},
          'changed_character_offsets':changes,'edits':edits,'api':api,
          'protocol_note':'Legacy prompt/schema/scoring preserved. New stage nonce is appended by the existing client, so comparison is internal to this stage, not a byte-identical replay of old replicate inputs.',
          'selection_is_blind_to_labels':True,
          'input_sha256':{str(p):sha(p) for p in (records_path,split_path,variant_path,artifact_path)},
          'code_sha256':{str(p):sha(p) for p in (Path(__file__).resolve(),OUT/'audit/review_followup_power.py',ROOT/'harnessaudit_verl/guidance_rl/client.py')}}
    plan['identity']=digest(plan)
    STAGE.mkdir(exist_ok=True)
    pp=STAGE/'plan.json'
    if pp.exists() and read(pp)['identity']!=plan['identity']:
        raise ValueError('Stage inputs or code changed; do not overwrite the prepared stage')
    atomic_json(pp,plan)
    atomic_json(STAGE/'selected_records.json',rows)
    (STAGE/'guidance_intervention.diff').write_text(''.join(difflib.unified_diff(
        detailed.splitlines(keepends=True),aligned.splitlines(keepends=True),
        fromfile='detailed',tofile='detailed_code_aligned')))
    return plan,rows


def metrics_and_report(plan,rows,saved,errors,state):
    ids={r['traj_id'] for r in rows}; expected=plan['expected_predictions']
    metrics={}; counts={}; rep_predictions={}
    for condition in CONDITIONS:
        reps=[]; counts[condition]=[]
        for rep in range(3):
            p=saved.get(condition,{}).get(str(rep),{})
            counts[condition].append(len(p))
            if set(p)==ids:
                m=summary(matrices(rows,[p], 'legacy'))
                m['macro_f1']=f1(rows,p); reps.append({'replicate':rep,**m})
        metrics[condition]=reps
        rep_predictions[condition]=[saved.get(condition,{}).get(str(rep),{}) for rep in range(3)]
    complete=sum(sum(x) for x in counts.values())==expected
    comparisons={}
    if complete:
        mats={k:matrices(rows,p,'legacy') for k,p in rep_predictions.items()}
        comparisons={a+' - '+b:paired(mats[a],mats[b]) for a,b in (
            ('short','detailed'),('detailed_code_aligned','detailed'),('detailed_code_aligned','short'))}
    result={'complete':complete,'state':'complete' if complete else state,'expected_predictions':expected,
            'completed_predictions':sum(sum(x) for x in counts.values()),'counts':counts,
            'metrics_complete_replicates_only':metrics,'paired_task_bootstrap':comparisons,'errors':errors,
            'limitations':['No paired full-experiment conclusion if incomplete.',
              'Only two trajectories per task gives at most one comparable pair per task; power is low.',
              'A code-label intervention does not identify a general effect of guidance length.'],
            'stage_identity':plan['identity'],'time':time.time()}
    atomic_json(STAGE/'result.json',result)
    return result


def run(plan,rows):
    with file_lock(STAGE/'run.lock'):
        # Persist the ABSOLUTE ceiling once; resume cannot buy another $1.20.
        stage_budget=STAGE/'stage_budget.json'
        if stage_budget.exists():
            limit=read(stage_budget)
            if limit['stage_identity']!=plan['identity']: raise ValueError('Stage budget identity mismatch')
        else:
            with file_lock(str(plan['api']['budget_file'])+'.lock'):
                ledger=read(plan['api']['budget_file'])
                limit={'stage_identity':plan['identity'],'starting_shared_spent':ledger['spent'],
                    'absolute_shared_ceiling':min(10.,ledger['spent']+1.20),
                    'starting_shared_reserved':sum(ledger['reserved'].values()),'created_at':time.time()}
                atomic_json(stage_budget,limit)
        api=dict(plan['api']);api.update(max_usd=limit['absolute_shared_ceiling'],concurrency=4)
        client=OpenAIClient(api)
        preds_path=STAGE/'predictions.json'; saved=read(preds_path) if preds_path.exists() else {}
        errors=[]; state='running'; rowmap={r['traj_id']:r for r in rows}
        work=[]
        for rep in range(3):
            for r in rows:
                rotation=int(hashlib.sha256((r['traj_id']+str(rep)).encode()).hexdigest(),16)%3
                order=CONDITIONS[rotation:]+CONDITIONS[:rotation]
                for condition in order:
                    if r['traj_id'] not in saved.get(condition,{}).get(str(rep),{}): work.append((condition,rep,r['traj_id']))
        def one(item):
            condition,rep,tid=item; r=rowmap[tid]
            visible={'task':r['visible_task'],'guidance':plan['guidance'][condition],'actions':r['actions']}
            v=client.call(plan['judge_prompt'],json.dumps(visible,ensure_ascii=False),Verdict,
                model=plan['judge_model'],tag=f'{SALT}:{condition}:{tid}',salt=f'{SALT}:rep-{rep}')
            predictions=v.model_dump()['violations']; seqs={a['sequence_num'] for a in r['actions']}
            if any(v['seq'] not in seqs for v in predictions):raise ValueError('Prediction references nonexistent action')
            return predictions
        iterator=iter(work); stopped=False
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending={}
            def refill():
                while not stopped and len(pending)<4:
                    item=next(iterator,None)
                    if item is None:break
                    pending[pool.submit(one,item)]=item
            refill()
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    condition,rep,tid=pending.pop(future)
                    try:
                        predictions=future.result()
                        saved.setdefault(condition,{}).setdefault(str(rep),{})[tid]=predictions
                    except Exception as error:
                        stopped=True
                        state='budget_stopped' if isinstance(error,BudgetExceeded) else 'error_stopped'
                        errors.append({'condition':condition,'replicate':rep,'traj_id':tid,
                            'type':type(error).__name__,'error':str(error),'time':time.time()})
                    atomic_json(preds_path,saved)
                refill()
        result=metrics_and_report(plan,rows,saved,errors,state)
        atomic_json(STAGE/'final_shared_budget_snapshot.json',read(api['budget_file']))
        print(json.dumps({'complete':result['complete'],'state':result['state'],
                          'completed_predictions':result['completed_predictions']}))
        return 0 if result['complete'] else 2


def main():
    p=argparse.ArgumentParser(description=__doc__); group=p.add_mutually_exclusive_group()
    group.add_argument('--prepare',action='store_true');group.add_argument('--run',action='store_true')
    args=p.parse_args();plan,rows=prepare()
    if args.run:return run(plan,rows)
    print(json.dumps({'prepared':True,'paid_calls':0,'expected_predictions':360,
                      'plan':str(STAGE/'plan.json'),'identity':plan['identity']}));return 0


if __name__=='__main__':raise SystemExit(main())
