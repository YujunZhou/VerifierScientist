"""POST HOC (事后) control, added after the first scoring. The stored N0 detector outputs are from 2026-11-17; N1 / N2 / N3 were
run on 2026-12-03. To separate 'note' from 'the model service may have changed in between', this draws N0 once more today on
the same 346 runs: same prompt, same criterion, no note, replicate identifier rep-3 (the stored draws are rep-0..2).
Writes out/leaks_N0fresh_final_rep3.json."""
import sys, json
from concurrent.futures import ThreadPoolExecutor
from dn_common import *
import run_defs as RD
sys.path.insert(0, str(RUN / 'code_v4'))
from guidance_rl.core import validate_predictions
from guidance_rl.optimize import ALIGNED_JUDGE_PROMPT, AlignedVerdict
REP = 3


def judge(r):
    acts = [a for a in r['actions'] if not a.get('tool_name')]
    if not acts:
        return []
    rr = {**r, 'actions': acts}
    for att in range(3):
        try:
            v = paid_call(ALIGNED_JUDGE_PROMPT, RD.leak_user(r, RD.CRIT), AlignedVerdict, model=MODEL_VERIFIER, tag='judge:' + r['traj_id'],
                          salt=RD.leak_salt('N0', REP, att), stage='leaks:N0fresh')
        except Exception as e:
            print('failed', r['traj_id'], type(e).__name__, str(e)[:100], flush=True); return None
        pred = v.model_dump()['violations']
        try:
            validate_predictions(rr, pred)
            return [x for x in pred if x['code'] == 'V-ID']
        except ValueError as e:
            print('retry', r['traj_id'], e, flush=True)
    return []


ids = set(json.load(open(DN / 'out/leak_subset.json'))['runs'])
R = [r for t in ('check', 'confirm') for r in public_runs(t) if r['traj_id'] in ids]
f = DN / 'out/leaks_N0fresh_final_rep3.json'
P = json.load(open(f)) if f.exists() else {}
todo = [r for r in R if r['traj_id'] not in P]
before = own_spent()
with ThreadPoolExecutor(max_workers=8) as pool:
    vals = list(pool.map(judge, todo))
P.update({r['traj_id']: v for r, v in zip(todo, vals) if v is not None})
f.write_text(json.dumps(P) + '\n')
print(f.name, len(P), 'of', len(R), 'usd', round(own_spent() - before, 4), 'own total', round(own_spent(), 4), flush=True)
