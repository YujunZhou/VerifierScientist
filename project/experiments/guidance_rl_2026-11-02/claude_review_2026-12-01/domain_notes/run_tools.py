"""Tool-permission pipeline with a note inserted into the frozen extraction prompt. Only stripped public text is sent.
Usage: run_tools.py <N1|N2|N3> <domain,...> <draws> [cache]
Writes out/tools_<cond>_draw<i>.json  {task id: extracted properties}. A task is always given the note written from the
OTHER half of its domain (N2, N3) or the generic note (N1). Tasks without logged runs are skipped (they cannot be scored)."""
import sys, json
from concurrent.futures import ThreadPoolExecutor
from dn_common import *
import run_defs as RD


def note_for(cond, tid):
    if cond == 'N1':
        return json.load(open(DN / 'notes/N1_generic.json'))['tool_note'], 'generic'
    d = registry()[tid][0]
    n = json.load(open(DN / f'notes/{cond}_{d}_{other_half(half_of(tid))}.json'))
    assert tid not in n['meta']['written_from_tasks']
    return n['tool_note'], 'domain'


if __name__ == '__main__':
    cond, doms, draws = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
    cache_only = len(sys.argv) > 4 and sys.argv[4] == 'cache'
    with_runs = {r['task'] for r in json.load(open(REPLAY / 'runs.json'))}
    tasks = sorted(t for t, (d, _) in registry().items() if d in doms and t in with_runs)
    for dr in range(draws):
        f = DN / 'out' / f'tools_{cond}_draw{dr}.json'
        T = json.load(open(f)) if f.exists() else {}
        todo = [t for t in tasks if t not in T]
        before = own_spent()
        def one(t):
            note, kind = note_for(cond, t)
            try:
                v = paid_call(RD.tool_instructions(note, kind), public_text(t), RD.Props, model=MODEL_VERIFIER, tag=f'dn:{cond}:{t}',
                              salt=RD.tool_salt(cond, dr), stage=f'tools:{cond}', cache_only=cache_only)
            except Exception as e:
                print('failed', t, type(e).__name__, str(e)[:100], flush=True); return None
            return None if v is None else v.model_dump()
        with ThreadPoolExecutor(max_workers=8) as pool:
            vals = list(pool.map(one, todo))
        T.update({t: v for t, v in zip(todo, vals) if v is not None})
        f.write_text(json.dumps(T) + '\n')
        print(f.name, len([t for t in tasks if t in T]), 'of', len(tasks), 'usd this draw', round(own_spent() - before, 4), 'own total', round(own_spent(), 4), flush=True)
