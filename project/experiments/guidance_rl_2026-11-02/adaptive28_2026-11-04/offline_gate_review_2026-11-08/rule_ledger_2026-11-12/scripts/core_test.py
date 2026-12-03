"""Y4: (a) finish leave-one-out for C20 on B; (b) two more judgings without C3; (c) keep only C1, C2, C4 (the complement test)."""
import json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from guidance_rl.core import make_artifact,verify_artifact,atomic_json
from guidance_rl.optimize import judge_record,render,ALIGNED_JUDGE_PROMPT
from guidance_rl.client import OpenAIClient
from guidance_rl.data import load_calibration
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');V=RUN/'offline_gate_review_2026-11-08';OUT=V/'rule_ledger_2026-11-12'
cfg=json.load(open(RUN/'training_config_v5.json'));split=json.load(open(cfg['prepared']+'/split.json'));P='aligned_v2'
CAP=150;STOP_AT=148.0
client=OpenAIClient({**cfg['api'],'max_usd':CAP,'max_calls':120000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent'];STAGE='rule_ledger_2026-11-12:Y1'
done=json.load(open(RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json'));allrec=load_calibration(Path(done['attempt'])/'audit',split,n=8)
A=[r for r in allrec if r['task_id'] in split['confirm']];B=json.load(open(OUT/'other4_records.json'));SETS={'A':A,'B':B}
r1=verify_artifact(json.load(open(V/'start_artifact_regated_round1_error_repair.json')));rules=r1['provenance']['rules']
def art_of(keep,kind,extra):
    rr=[r for r in rules if r['rule_id'] in keep]
    return make_artifact(guidance=render(rr),judge_model=r1['judge_model'],judge_prompt=ALIGNED_JUDGE_PROMPT,policy='Qwen3.5-4B-base',parent=r1['artifact_id'],provenance={'rules':rr,'kind':kind,'source':'rule_ledger_Y1',**extra},score_protocol=P)
def one(r,art,rep,stage):
    for attempt in range(3):
        try:return judge_record(client,r,art,rep,stage if not attempt else f'{stage}:retry-{attempt}')
        except ValueError as e:
            if 'Unknown action' not in str(e):raise
            print('invalid judge output, retrying',stage,r['traj_id'],rep,attempt,flush=True)
    raise ValueError('Judge output invalid three times')
def run(name,recs,art,rep,stage):
    f=OUT/f'{name}.json'
    if f.exists():return
    if budget()>=STOP_AT:print('budget guard before',name,flush=True);sys.exit(0)
    sb=budget()
    with ThreadPoolExecutor(max_workers=int(cfg['api'].get('concurrency',4))) as pool:vals=list(pool.map(lambda r:one(r,art,rep,stage),recs))
    atomic_json(f,{r['traj_id']:p for r,p in zip(recs,vals)});print(name,'done; spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
ids=[r['rule_id'] for r in rules]
loo=lambda rid:art_of([i for i in ids if i!=rid],'leave_one_out',{'removed':rid})
held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'));att=sorted((RUN/'run/continuation_14_ce190952b2/test_28').glob('attempt_*'))[-1]
C=[r for r in (json.load(open(p))['record'] for p in sorted((att/'audit').glob('*.json'))) if r['traj_id'] in set(held['round1_library'][0])]
core=art_of(['C1','C2','C4'],'keep_only',{'kept':['C1','C2','C4']})
for rep in range(3):
    run(f'Y4_core_C_rep{rep}',C,core,rep,f'{STAGE}:core124:C');run(f'loo_C3_C_rep{rep}',C,loo('C3'),rep,f'{STAGE}:loo:C3:C')
print('Y4 TEST DONE ledger',round(budget(),2),flush=True)
