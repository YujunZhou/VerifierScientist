"""Zero-cost checks before anything is frozen (no model call, no answers printed):
1. the stripped public text equals the text the existing pipelines used (na_common.view, and the sha stored with the runs);
2. the N0 requests of both pipelines, rebuilt from stripped material, are found in the request cache (so N0 can be reused
   and the N1/N2 requests will differ from N0 only by the inserted note);
3. sizes and what N0 cost on the planned material (from the cached usage), to size the budget."""
import json, collections, statistics, sys
from dn_common import *
sys.path.insert(0, str(RUN / 'code_v4'))
from guidance_rl.core import digest
from guidance_rl.optimize import ALIGNED_JUDGE_PROMPT, AlignedVerdict
import run_defs as RD

out = {}
reg = registry()
runs = json.load(open(REPLAY / 'runs.json'))
vis = {r['task']: r['visible_sha256'] for r in runs}
out['public_text_equals_na_view'] = f"{sum(public_text(t) == view(t)[0] for t in reg)} of {len(reg)}"
out['public_text_sha_equals_text_stored_with_runs'] = f"{sum(sha(public_text(t)) == vis[t] for t in vis)} of {len(vis)}"
cl = client()
hit = lambda spec: (cl.root / digest(spec)[:2] / (digest(spec) + '.json'))
cost = lambda p: json.load(open(p))['usd_upper'] if p.exists() else None
# tools, N0: frozen prompt, three draws
tool = collections.defaultdict(list)
for t, (d, _) in reg.items():
    for dr in range(3):
        p = hit(cl.request_spec(RD.TOOL_PROMPT, public_text(t), RD.Props, model=MODEL_VERIFIER, salt=RD.tool_salt('N0', dr)))
        tool[d].append(cost(p))
out['tools_N0_requests_in_cache'] = {d: f"{sum(c is not None for c in v)} of {len(v)}" for d, v in tool.items()}
out['tools_N0_usd_per_call'] = {d: round(statistics.mean([c for c in v if c is not None]), 5) for d, v in tool.items()}
# leaks, N0: stored detector criterion, rep 0
leak = {}
for tier in ('design', 'check', 'confirm'):
    R = public_runs(tier); n0 = stored_n0_leak(tier)
    assert {r['traj_id'] for r in R} == set(n0)
    c = []
    for r in R:
        acts = [a for a in r['actions'] if not a.get('tool_name')]
        if not acts:
            continue
        p = hit(cl.request_spec(ALIGNED_JUDGE_PROMPT, RD.leak_user(r, RD.CRIT), AlignedVerdict, model=MODEL_VERIFIER, salt=RD.leak_salt('N0', 0)))
        c.append((r['domain'], cost(p)))
    leak[tier] = dict(runs=len(R), runs_with_messages=len(c), requests_in_cache=sum(x[1] is not None for x in c),
                      usd_per_run_by_domain={d: round(statistics.mean([x[1] for x in c if x[0] == d and x[1] is not None]), 5) for d in sorted({x[0] for x in c})},
                      runs_by_domain=dict(collections.Counter(r['domain'] for r in R)), tasks_by_domain={d: len({r['task_id'] for r in R if r['domain'] == d}) for d in sorted({r['domain'] for r in R})})
out['leaks_N0'] = leak
out['halves'] = {d: {h: len(v) for h, v in halves(d).items()} for d in KNOWN + OTHER}
out['halves_tasks_with_runs'] = {d: {h: sum(t in vis for t in v) for h, v in halves(d).items()} for d in KNOWN + OTHER}
out['note_material_chars'] = {d: {h: len(RD.writer_user(d, v)) for h, v in halves(d).items()} for d in KNOWN + OTHER}
(DN / 'check_inputs.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
