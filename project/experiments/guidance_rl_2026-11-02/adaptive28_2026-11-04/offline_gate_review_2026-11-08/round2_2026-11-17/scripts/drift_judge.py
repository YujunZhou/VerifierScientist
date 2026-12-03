"""Question 6b: same judge, same tasks, different policy steps. Tasks of set B (32 tasks, four other domains); runs from training steps 1-7 (four per task, chosen by hash of the run id, no labels involved).
Judged once with the 20 criteria and once with the three core criteria; compared with the stored judgings of the step 22-28 runs of the same tasks (set B)."""
import glob,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import verify_artifact,atomic_json
from guidance_rl.optimize import judge_record
from guidance_rl.client import OpenAIClient
bt={r['task_id'] for r in B};by=collections.defaultdict(list)
for p in sorted(glob.glob(str(RUN/'run/continuation_3_d24984cf1d/train_07/attempt_000/audit/*.json'))):
    o=json.load(open(p))
    if o.get('status')=='complete' and o['record']['task_id'] in bt:by[o['record']['task_id']].append(o['record'])
E7=[r for t in sorted(by) for r in sorted(by[t],key=lambda r:hashlib.sha256(r['traj_id'].encode()).hexdigest())[:4]]
atomic_json(O2/'early_records.json',E7);print('early runs',len(E7),'tasks',len(by),flush=True)
if len(sys.argv)>1 and sys.argv[1]=='run':
    client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
    ARTS={'rules':verify_artifact(json.load(open(V/'start_artifact_regated_round1_error_repair.json'))),'core':verify_artifact(json.load(open(OUT/'Y4_core_C1_C2_C4_artifact.json')))}
    def one(r,art,stage):
        for att in range(3):
            try:return judge_record(client,r,art,0,stage if not att else f'{stage}:retry-{att}')
            except ValueError as e:
                if 'context guard' in str(e):return None
                if 'Unknown action' not in str(e):raise
        return []
    for name,art in ARTS.items():
        f=O2/f'early_{name}_rep0.json'
        if f.exists():continue
        sb=budget()
        with ThreadPoolExecutor(max_workers=6) as pool:vals=list(pool.map(lambda r:one(r,art,f'round5:early:{name}'),E7))
        atomic_json(f,{r['traj_id']:p for r,p in zip(E7,vals)});print(f.name,'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
