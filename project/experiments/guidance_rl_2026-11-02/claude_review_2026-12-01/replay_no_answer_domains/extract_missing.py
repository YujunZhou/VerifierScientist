"""Q1. Coverage of the starting-table extraction over the 140 no-answer training tasks, and generation of the missing
ones with the frozen prompt (3 draws) through the existing budgeted client, exactly as severity_question/extract.py
calls it (same prompt, model, schema, tag and salt). Writes only props_q2_missing_draw<i>.json and q1_coverage.json here.
Usage:  extract_missing.py dry    -> coverage + how many requests are already in the request cache (no model call)
        extract_missing.py run    -> make the calls (cache hits cost nothing), hard cap 1.00 USD for this task
Does not import severity_question/extract.py or sq_common.py, because importing them loads other data files."""
import ast, sys, json, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from na_common import *
sys.path.insert(0, str(EXP / 'adaptive28_2026-11-04/code_v4'))
from guidance_rl.core import atomic_json, digest
from guidance_rl.optimize import _call
from guidance_rl.client import OpenAIClient

LEDGER_AT_START = 169.24762349999995   # shared ledger 'spent' read before this task did anything (2026-12-02 22:40 EST)
MY_CAP = 1.00
STAGE, VER = 'severity_question_2026-12-02', 'q2'
FROZEN = json.loads((SQ / 'FROZEN.json').read_text())
PROMPT = FROZEN['prompt_text']
assert sha(PROMPT) == FROZEN['prompt_sha256']
# the response schema, taken from the frozen extract.py source without importing it
tree = ast.parse((SQ / 'extract.py').read_text()); ns = {'Literal': Literal, 'BaseModel': BaseModel, '__name__': __name__}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ('ToolP', 'RoleP', 'CellP', 'Props')], type_ignores=[]), 'extract.py', 'exec'), ns)
Props = ns['Props']
cfg = json.load(open(EXP / 'adaptive28_2026-11-04/training_config_v5.json'))
MODEL = cfg['optimization']['generator_model']
assert Path(cfg['api']['budget_file']) == EXP / 'api_budget.json'
budget = lambda: json.load(open(cfg['api']['budget_file']))['spent']

if __name__ == '__main__':
    mode = sys.argv[1]
    reg = {t: v for t, v in registry().items() if v[0] in OTHER}
    assert len(reg) == 140
    orig = [json.load(open(SQ / f'props_q2_draw{d}.json')) for d in range(3)]
    missing = [t for t in sorted(reg) if not all(t in T for T in orig)]
    runs = json.load(open(OUT / 'runs.json'))
    vis = {r['task']: r['visible_sha256'] for r in runs}
    # the public text built here must equal the text stored with the historical runs, for every task that has runs
    same = {t: sha(view(t)[0]) == vis[t] for t in registry() if t in vis}
    codex = EXP / 'spec40_2026-12-02/tables/extra'
    same_codex = {t: all(json.load(open(codex / f'{t}.{d}.json'))['public_sha256'] == sha(view(t)[0]) for d in range(3))
                  for t in missing if (codex / f'{t}.0.json').exists()}
    client = OpenAIClient({**cfg['api'], 'max_usd': 246, 'max_calls': 400000})
    salt = lambda d: f'{STAGE}:{VER}:draw{d}'
    cached = {}
    for t in missing:
        for d in range(3):
            key = digest(client.request_spec(PROMPT, view(t)[0], Props, model=MODEL, salt=salt(d)))
            cached[t, d] = (client.root / key[:2] / (key + '.json')).exists()
    cov = dict(no_answer_training_tasks=len(reg), by_domain=dict(collections.Counter(v[0] for v in reg.values())),
               with_original_extraction=len(reg) - len(missing), missing=missing,
               missing_by_domain=dict(collections.Counter(reg[t][0] for t in missing)),
               missing_with_historical_runs=[t for t in missing if t in vis],
               missing_without_historical_runs=len([t for t in missing if t not in vis]),
               public_text_equals_text_stored_with_runs=f'{sum(same.values())} of {len(same)} tasks with runs',
               public_text_equals_codex_fill_input=f'{sum(same_codex.values())} of {len(same_codex)} missing tasks',
               requests=3 * len(missing), requests_already_in_cache=sum(cached.values()), model=MODEL,
               prompt_sha256=FROZEN['prompt_sha256'], ledger_at_task_start=LEDGER_AT_START, ledger_before_calls=budget())
    print(json.dumps(cov, indent=1))
    if mode == 'run':
        assert all(same.values()), 'public text builder disagrees with stored text'
        paid = 0
        for d in range(3):
            f = OUT / f'props_q2_missing_draw{d}.json'
            T = json.load(open(f)) if f.exists() else {}
            todo = [t for t in missing if t not in T]
            sb = budget()
            if sb - LEDGER_AT_START >= MY_CAP:
                print('own budget guard hit', sb - LEDGER_AT_START); sys.exit(1)
            def one(t):
                if budget() - LEDGER_AT_START >= MY_CAP:
                    return None
                return _call(client, PROMPT, view(t)[0], Props, model=MODEL, tag='sq:' + t, salt=salt(d)).model_dump()
            with ThreadPoolExecutor(max_workers=8) as pool:
                vals = list(pool.map(one, todo))
            T.update({t: v for t, v in zip(todo, vals) if v is not None})
            atomic_json(f, T)
            paid += sum(not cached[t, d] for t in todo)
            print(f.name, len(T), 'of', len(missing), 'ledger moved this draw', round(budget() - sb, 6), flush=True)
        new = [json.load(open(OUT / f'props_q2_missing_draw{d}.json')) for d in range(3)]
        same_props = sum(json.load(open(codex / f'{t}.{d}.json'))['properties'] == new[d][t] for t in missing for d in range(3)
                         if (codex / f'{t}.{d}.json').exists())
        cov.update(generated=[len(x) for x in new], requests_paid=paid, ledger_after_calls=budget(),
                   ledger_change_during_calls=budget() - cov['ledger_before_calls'],
                   identical_to_codex_fill=f'{same_props} of {3 * len(missing)} task-draws',
                   remaining=[t for t in missing if not all(t in x for x in new)])
        print(json.dumps({k: cov[k] for k in ('generated', 'requests_paid', 'ledger_after_calls', 'ledger_change_during_calls', 'identical_to_codex_fill', 'remaining')}, indent=1))
    (OUT / f'q1_coverage{"" if mode == "run" else "_dry"}.json').write_text(json.dumps(cov, indent=1) + '\n')
