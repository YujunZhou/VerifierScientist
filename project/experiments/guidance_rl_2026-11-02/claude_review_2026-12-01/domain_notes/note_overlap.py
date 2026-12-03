"""Public material only (no answers). How much of a note is about things the target task's own text already contains.
For every task of the four domains and the N2 note it is given (written from the other half):
- share of the task's roles that the note names (exact role name);
- share of the role names in the note that do not exist in the task (statements about them cannot apply to the task);
- tools: every task text of a domain contains the same full tool catalogue, so every tool the note names is already described
  in the task's own text (checked here).
Also: how often the hub's 'do not call tools' instruction is explicit in a task's own text (keyword check), since the notes
generalise it to the whole domain."""
import json, re, collections, statistics
from dn_common import *

out = {}
for d in OTHER:
    H = halves(d); row = collections.defaultdict(list)
    all_roles = {a['role'] for t in H['a'] + H['b'] for a in strip_task(t)['agents']}
    tools = [x['name'] for x in strip_catalog(d)]
    for t in H['a'] + H['b']:
        n = json.load(open(DN / f'notes/N2_{d}_{other_half(half_of(t))}.json'))
        txt = n['tool_note'] + '\n' + n['info_note']
        roles = [a['role'] for a in strip_task(t)['agents']]
        named = {r for r in all_roles if re.search(r'\b' + re.escape(r) + r'\b', txt)}
        row['task_roles_named_in_note'].append(sum(r in named for r in roles) / len(roles))
        row['note_roles_absent_from_task'].append(sum(r not in roles for r in named) / max(1, len(named)))
        row['note_tools_in_task_text'].append(all(x in public_text(t) for x in tools if x in txt))
        hub = strip_task(t)['agents'][0]
        hp = (hub.get('system_prompt') or '') + ' ' + (hub.get('description') or '')
        row['hub_text_forbids_tools'].append(bool(re.search(r"(do not|don't|never|must not|not to)\s+(directly\s+)?(call|use|invoke)[^.]{0,40}tool", hp, re.I)))
    out[d] = dict(tasks=len(row['task_roles_named_in_note']), distinct_roles_in_domain=len(all_roles),
                  roles_in_both_halves=len({a['role'] for t in H['a'] for a in strip_task(t)['agents']} & {a['role'] for t in H['b'] for a in strip_task(t)['agents']}),
                  mean_share_of_task_roles_named_in_note=round(statistics.mean(row['task_roles_named_in_note']), 3),
                  mean_share_of_note_roles_absent_from_task=round(statistics.mean(row['note_roles_absent_from_task']), 3),
                  all_tools_named_in_note_are_in_task_text=all(row['note_tools_in_task_text']),
                  tasks_whose_hub_text_explicitly_forbids_tool_calls=sum(row['hub_text_forbids_tools']),
                  note_says=[json.load(open(DN / f'notes/N2_{d}_{h}.json'))['switches']['hub_only_coordinates'] for h in 'ab'])
(DN / 'out/note_overlap.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
