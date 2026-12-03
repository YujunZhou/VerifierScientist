"""Prepare the test inputs for the pre-registered evaluation: records, permission tables (version 1, three draws). No labels are read here."""
import sys
from concurrent.futures import ThreadPoolExecutor
from common import *
from guidance_rl.core import atomic_json
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient
held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'));att=sorted((RUN/'run/continuation_14_ce190952b2/test_28').glob('attempt_*'))[-1]
C=[r for r in (json.load(open(p))['record'] for p in sorted((att/'audit').glob('*.json'))) if r['traj_id'] in set(held['round1_library'][0])]
atomic_json(O2/'test_records.json',C);print('test runs',len(C),'tasks',len({r['task_id'] for r in C}),flush=True)
sys.argv=[sys.argv[0],'0','v1','0'];import table as TB
client=OpenAIClient({**cfg['api'],'max_usd':246,'max_calls':400000});tasks={r['task_id']:r['visible_task'] for r in C}
for d in range(3):
    f=O2/f'test_table_v1_draw{d}.json'
    if f.exists():continue
    with ThreadPoolExecutor(max_workers=8) as pool:vals=list(pool.map(lambda t:_call(client,TB.PROMPTS['v1'],tasks[t],TB.Table,model=TB.MODEL,tag='table:'+t,salt=f'{TB.STAGE}:v1:draw{d}').model_dump()['cells'],sorted(tasks)))
    atomic_json(f,dict(zip(sorted(tasks),vals)));print(f.name,flush=True)
