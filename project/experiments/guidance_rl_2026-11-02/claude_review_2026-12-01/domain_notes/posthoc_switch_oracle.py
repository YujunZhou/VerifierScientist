"""POST HOC (事后), run only after eval_final.py. Aggregate numbers only.
Question: if someone who knew the answers set the three convention switches per domain, how much would the tool table gain?
This is an upper bound for what any label-free note could achieve THROUGH THE SWITCHES; it is not a method (it uses answers)."""
import json, itertools
from evallib import *

runs = load_tool_runs(OTHER); N0 = NA.load_draws()
tasks = sorted({r['task'] for r in runs})
KEYS = ('hub_only_coordinates', 'unneeded_profile_read_is_serious', 'unneeded_binding_action_is_serious')
out = {}
best_tab = {}
for d in OTHER:
    R = [r for r in runs if r['domain'] == d]; ts = sorted({r['task'] for r in R})
    res = {}
    for combo in itertools.product((True, False), repeat=3):
        sw = dict(zip(KEYS, combo))
        tab = table(N0, ts, 'P2', lambda t: sw)
        res[combo] = (float(tool_metrics(sum(confusion(R, tab).values()))['acc3']), tab)
    best = max(res, key=lambda c: res[c][0])
    note_sw = [json.load(open(DN / f'notes/N2_{d}_{h}.json'))['switches'] for h in 'ab']
    out[d] = dict(all_on_which_is_N0=round(res[True, True, True][0], 4), best_setting=dict(zip(KEYS, best)), best_acc3=round(res[best][0], 4),
                  every_setting={''.join('1' if x else '0' for x in c): round(v[0], 4) for c, v in res.items()}, note_switches=note_sw)
    best_tab.update(res[best][1])
per = {'N0': confusion(runs, table(N0, tasks, 'P2')), 'oracle_switches': confusion(runs, best_tab)}
out['four_domains'] = compare(per, tool_metrics, base=('N0',))
(DN / 'out/posthoc_switch_oracle.json').write_text(json.dumps(out, indent=1) + '\n')
for d in OTHER:
    print(d, {k: out[d][k] for k in ('all_on_which_is_N0', 'best_setting', 'best_acc3')}, out[d]['every_setting'])
print({c: m['acc3'] for c, m in out['four_domains']['values'].items()}, out['four_domains']['diffs']['oracle_switches-N0']['acc3'])
