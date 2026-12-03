"""R4: full pipeline on the confirm tier (80 tasks of the four other domains, never inspected). Judgings: 20 criteria, three core criteria; disclosure-only pass; value extraction."""
import sys
from concurrent.futures import ThreadPoolExecutor
from data2 import *
from guidance_rl.core import verify_artifact,atomic_json
from guidance_rl.optimize import judge_record
from guidance_rl.client import OpenAIClient
client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});budget=lambda:json.load(open(cfg['api']['budget_file']))['spent']
R=TIER['confirm'];ARTS={'rules':verify_artifact(json.load(open(V/'start_artifact_regated_round1_error_repair.json'))),'core':verify_artifact(json.load(open(OUT/'Y4_core_C1_C2_C4_artifact.json')))}
def one(r,art,rep,stage):
    for att in range(3):
        try:return judge_record(client,r,art,rep,stage if not att else f'{stage}:retry-{att}')
        except ValueError as e:
            if 'context guard' in str(e):return None
            if 'Unknown action' not in str(e):raise
    return []
for rep in range(3):
    for name,art in ARTS.items():
        f=O2/f'confirm_{name}_rep{rep}.json'
        if f.exists():continue
        if budget()>225:print('guard');sys.exit(0)
        sb=budget()
        with ThreadPoolExecutor(max_workers=10) as pool:vals=list(pool.map(lambda r:one(r,art,rep,f'round4:confirm:{name}'),R))
        atomic_json(f,{r['traj_id']:p for r,p in zip(R,vals)});print(f.name,'spent',round(budget()-sb,3),'ledger',round(budget(),2),flush=True)
print('DONE')
