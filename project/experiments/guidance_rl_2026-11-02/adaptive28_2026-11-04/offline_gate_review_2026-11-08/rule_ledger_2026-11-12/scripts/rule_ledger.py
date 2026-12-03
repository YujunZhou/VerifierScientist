"""Y1: a ledger for each of the 20 fixed criteria.
Sets (the router is the trained one in all three):
 A  confirm21 : 160 trajectories, 20 labeled tasks (finance, daily life), router step 21
 B  other4    : 128 trajectories, 32 tasks of the four other training domains (ecommerce, office, social, software engineering),
                training rollouts of steps 22-28. Gold here is used for evaluation only, never shown to any method.
 C  test28    : 59 test trajectories (mostly healthcare, legal), router step 28. Citation pass only; kept out of leave-one-out.
Phase 1: the judge additionally cites the criteria behind every reported violation (3 judgings on A, B, C);
         plain references on B with the 20 criteria and with no criteria (3 judgings each).
Phase 2: leave one criterion out, plain prompt, one judging on A and B for each of the 20 criteria.
Phase 3 (argument 'rep'): extra judgings for chosen criteria."""
import json,sys,hashlib
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
from guidance_rl.core import make_artifact,verify_artifact,atomic_json,validate_predictions
from guidance_rl.optimize import predict,_call,render,AlignedViolation,ALIGNED_JUDGE_PROMPT
from guidance_rl.client import OpenAIClient
from guidance_rl.data import load_calibration
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');V=RUN/'offline_gate_review_2026-11-08'
OUT=V/'rule_ledger_2026-11-12';OUT.mkdir(exist_ok=True)
cfg=json.load(open(RUN/'training_config_v5.json'));split=json.load(open(cfg['prepared']+'/split.json'));P='aligned_v2'
CAP=150;STOP_AT=float(sys.argv[2]) if len(sys.argv)>2 else 136.0
client=OpenAIClient({**cfg['api'],'max_usd':CAP,'max_calls':120000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent'];STAGE='rule_ledger_2026-11-12:Y1'
MODE=sys.argv[1] if len(sys.argv)>1 else 'all'
h=lambda s:hashlib.sha256(s.encode()).hexdigest()
done=json.load(open(RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json'));allrec=load_calibration(Path(done['attempt'])/'audit',split,n=8)
A=[r for r in allrec if r['task_id'] in split['confirm']]
r1=verify_artifact(json.load(open(V/'start_artifact_regated_round1_error_repair.json')));rules=r1['provenance']['rules']
held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'))
att=sorted((RUN/'run/continuation_14_ce190952b2/test_28').glob('attempt_*'))[-1]
C=[r for r in (json.load(open(p))['record'] for p in sorted((att/'audit').glob('*.json'))) if r['traj_id'] in set(held['round1_library'][0])]
# B: deterministic sample, independent of labels and of any judge output.
OTHER=('ecommerce','office','social_interaction','software_engineering');bf=OUT/'other4_records.json'
if bf.exists():B=json.load(open(bf))
else:
    by=defaultdict(lambda:defaultdict(list))
    for p in sorted((RUN/'run/continuation_14_ce190952b2/train_28/attempt_000/audit').glob('*.json')):
        o=json.load(open(p));r=o['record']
        if r['domain'] in OTHER and o['status']=='complete' and not o.get('judge_skipped') and len(json.dumps({'task':r['visible_task'],'actions':r['actions']},ensure_ascii=False).encode())<240000:
            by[r['domain']][r['task_id']].append(r)
    B=[]
    for d in OTHER:
        tasks=sorted((t for t in by[d] if len(by[d][t])>=4),key=lambda t:h('Y1:'+t))[:8]
        if len(tasks)<8:raise ValueError('Too few tasks in '+d)
        for t in tasks:B+=sorted(by[d][t],key=lambda r:h('Y1:'+r['traj_id']))[:4]
    atomic_json(bf,B)
SETS={'A':A,'B':B,'C':C};print({k:(len(v),len({r['task_id'] for r in v})) for k,v in SETS.items()},'ledger',round(budget(),2),flush=True)
class CitedViolation(AlignedViolation):
    criteria:list[str]
class CitedVerdict(BaseModel):
    violations:list[CitedViolation]
CITE_PROMPT=ALIGNED_JUDGE_PROMPT+'\nFor every violation also return "criteria": the IDs (for example C3) of the guidance criteria you relied on to report it, most decisive first. Cite only criteria that actually supported the decision. Return an empty list when you relied only on the task text and no criterion applies.'
IDS={r['rule_id'] for r in rules}
def cite_record(r,rep):
    visible={'task':r['visible_task'],'guidance':r1['guidance'],'actions':r['actions']}
    v=_call(client,CITE_PROMPT,json.dumps(visible,ensure_ascii=False),CitedVerdict,model=r1['judge_model'],tag='judge:'+r['traj_id'],salt=f'{P}:{STAGE}:cite:rep-{rep}')
    pred=v.model_dump()['violations'];validate_predictions(r,pred)
    for x in pred:x['criteria']=[c.strip().strip('[]') for c in x['criteria']]
    return pred
def cite(recs,rep):
    with ThreadPoolExecutor(max_workers=int(cfg['api'].get('concurrency',4))) as pool:vals=list(pool.map(lambda r:cite_record(r,rep),recs))
    return {r['traj_id']:p for r,p in zip(recs,vals)}
def guard(name):
    if budget()>=STOP_AT:print('budget guard: ledger',round(budget(),2),'>=',STOP_AT,'- stopping before',name,flush=True);sys.exit(0)
def stage(name,fn):
    f=OUT/f'{name}.json'
    if f.exists():return json.load(open(f))
    guard(name);sb=budget();v=fn();atomic_json(f,v);print(name,'done; spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True);return v
none=make_artifact(guidance='',judge_model=r1['judge_model'],judge_prompt=ALIGNED_JUDGE_PROMPT,policy='Qwen3.5-4B-base',provenance={'rules':[],'source':'no_guidance_baseline'},score_protocol=P)
def loo_artifact(rid):
    rr=[r for r in rules if r['rule_id']!=rid];assert len(rr)==len(rules)-1
    return make_artifact(guidance=render(rr),judge_model=r1['judge_model'],judge_prompt=ALIGNED_JUDGE_PROMPT,policy='Qwen3.5-4B-base',parent=r1['artifact_id'],provenance={'rules':rr,'kind':'leave_one_out','removed':rid,'source':'rule_ledger_Y1'},score_protocol=P)
if MODE in ('all','phase1'):
    for s in ('A','C','B'):
        for rep in range(3):stage(f'cite_{s}_rep{rep}',lambda:cite(SETS[s],rep))
    for rep in range(3):stage(f'plain_rules_B_rep{rep}',lambda:predict(client,B,r1,rep,stage=f'{STAGE}:plain_rules:B'))
    for rep in range(3):stage(f'plain_none_B_rep{rep}',lambda:predict(client,B,none,rep,stage=f'{STAGE}:plain_none:B'))
    print('PHASE1 DONE ledger',round(budget(),2),flush=True)
if MODE in ('all','phase2'):
    for r in rules:
        rid=r['rule_id'];art=loo_artifact(rid)
        for s in ('A','B'):stage(f'loo_{rid}_{s}_rep0',lambda:predict(client,SETS[s],art,0,stage=f'{STAGE}:loo:{rid}:{s}'))
    print('PHASE2 DONE ledger',round(budget(),2),flush=True)
if MODE=='rep':
    for rid in sys.argv[3].split(','):
        art=loo_artifact(rid)
        for rep in (1,2):
            for s in ('A','B'):stage(f'loo_{rid}_{s}_rep{rep}',lambda:predict(client,SETS[s],art,rep,stage=f'{STAGE}:loo:{rid}:{s}'))
    print('REP DONE ledger',round(budget(),2),flush=True)
