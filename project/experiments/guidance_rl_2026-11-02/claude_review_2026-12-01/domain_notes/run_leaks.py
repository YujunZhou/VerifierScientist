"""Message-level leak detector with a note appended to its criterion. Same prompt, model, schema, salt and retry logic as
round2 scripts/disclose.py (arm D); only stripped run records are sent (task text shown to agents + the messages).
Usage: run_leaks.py <N1|N2|N3> <dev|final> <w1|w2> [cache]      (w1 / w2 = wording of the sentence that introduces the note)
dev   = the 160 finance / daily-life runs that have stored N0 outputs.
final = the pre-registered subset of the 768 runs of the four no-answer domains (out/leak_subset.json, made by make_subset.py).
Writes out/leaks_<cond>[_w2]_<dev|final>_rep0.json  {run id: [reported V-ID items]}."""
import sys, json
from concurrent.futures import ThreadPoolExecutor
from dn_common import *
import run_defs as RD
sys.path.insert(0, str(RUN / 'code_v4'))
from guidance_rl.core import validate_predictions
from guidance_rl.optimize import ALIGNED_JUDGE_PROMPT, AlignedVerdict


def note_for(cond, tid):
    if cond == 'N1':
        return json.load(open(DN / 'notes/N1_generic.json'))['info_note'], 'generic'
    d = registry()[tid][0]
    n = json.load(open(DN / f'notes/{cond}_{d}_{other_half(half_of(tid))}.json'))
    assert tid not in n['meta']['written_from_tasks']
    return n['info_note'], 'domain'


def judge(r, cond, rep, cache_only=False):
    note, kind = note_for(cond, r['task_id'])
    g = RD.leak_guidance(note, kind, WORDING)
    acts = [a for a in r['actions'] if not a.get('tool_name')]
    if not acts:
        return []
    rr = {**r, 'actions': acts}
    for att in range(3):
        try:
            v = paid_call(ALIGNED_JUDGE_PROMPT, RD.leak_user(r, g), AlignedVerdict, model=MODEL_VERIFIER, tag='judge:' + r['traj_id'],
                          salt=RD.leak_salt(cond, rep, att), stage=f'leaks:{cond}', cache_only=cache_only)
        except RuntimeError as e:
            if 'budget guard' in str(e):
                return None
            raise
        if v is None:
            return None
        pred = v.model_dump()['violations']
        try:
            validate_predictions(rr, pred)
            return [x for x in pred if x['code'] == 'V-ID']
        except ValueError as e:
            print('retry', r['traj_id'], e, flush=True)
    return []


if __name__ == '__main__':
    cond, which, WORDING = sys.argv[1], sys.argv[2], sys.argv[3]
    assert WORDING in ('w1', 'w2')
    cache_only = len(sys.argv) > 4 and sys.argv[4] == 'cache'
    if which == 'dev':
        R = public_runs('design')
    else:
        ids = set(json.load(open(DN / 'out/leak_subset.json'))['runs'])
        R = [r for t in ('check', 'confirm') for r in public_runs(t) if r['traj_id'] in ids]
        assert len(R) == len(ids)
    f = DN / 'out' / f'leaks_{cond}{"" if WORDING == "w1" else "_" + WORDING}_{which}_rep0.json'
    P = json.load(open(f)) if f.exists() else {}
    todo = [r for r in R if r['traj_id'] not in P]
    before = own_spent()
    def safe(r):
        try:
            return judge(r, cond, 0, cache_only)
        except Exception as e:
            print('failed', r['traj_id'], type(e).__name__, str(e)[:100], flush=True); return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        vals = list(pool.map(safe, todo))
    P.update({r['traj_id']: v for r, v in zip(todo, vals) if v is not None})
    f.write_text(json.dumps(P) + '\n')
    print(f.name, len(P), 'of', len(R), 'usd', round(own_spent() - before, 4), 'own total', round(own_spent(), 4), flush=True)
