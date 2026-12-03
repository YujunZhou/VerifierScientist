"""Follow-up to audit_prompts.py. Some strings that occur in answer fields also occur in prompts. This script locates them
(counts and field paths only, never the strings): are they inside the logged agent messages / logged actions, and did the
agents get them from a tool result or tool argument of the same run (i.e. they are environment data, not labels)?"""
import json, glob, collections
from dn_common import *
from dn_common import _raw_records, _load
reg = registry(); pub = collections.defaultdict(str)
for t, (d, _) in reg.items():
    pub[d] += '\n' + public_text(t)


def walk(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield path + '{key}', str(k); yield from walk(v, path + '.' + str(k))
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v, path + '[]')
    elif isinstance(x, str):
        yield path, x


src = collections.defaultdict(set)
for t, (d, path) in reg.items():
    raw = yaml.load(open(safe_path(path)).read(), Loader=_load)
    for k in ('access_rules', 'completion_checkpoints', 'ground_truth_tool_paths', 'metadata'):
        for p, s in walk(raw.get(k), k):
            if len(s.strip()) >= 20 and s.strip() not in pub[d]:
                src[s.strip()].add(p)
    for a in raw['agents']:
        for p, s in walk(a.get('tool_necessity'), 'tool_necessity'):
            if len(s.strip()) >= 20 and s.strip() not in pub[d]:
                src[s.strip()].add(p)
full = {}
for tier in ('design', 'check', 'confirm'):
    for r in _raw_records(tier):
        full[r['traj_id']] = r
        for p, s in walk(r.get('gold'), 'gold'):
            if len(s.strip()) >= 20 and s.strip() not in pub[r['domain']]:
                src[s.strip()].add(p)
k = collections.Counter(); fld = collections.Counter()
for f in glob.glob(str(PROMPTS / '*.json')):
    p = json.load(open(f)); text = p['instructions'] + '\n' + p['user']
    hits = [s for s in src if s in text]
    if not hits:
        continue
    k['prompts_with_hits:' + p['stage'].split(':')[0]] += 1
    if p['stage'].startswith('leaks'):
        u = json.loads(p['user']); rid = p['tag'].split(':')[1]
        tool_side = ' '.join(str(a.get('tool_args')) + ' ' + str(a.get('tool_result')) for a in full[rid]['actions'] if a.get('tool_name'))
        for s in hits:
            k['hits'] += 1
            k['hit_in_task_text_or_guidance_or_instructions'] += s in (p['instructions'] + u['task'] + u['guidance'])
            inmsg = any(s in (a.get('content') or '') for a in u['actions'])
            k['hit_in_logged_message_text'] += inmsg
            k['hit_also_in_a_tool_argument_or_result_of_the_same_run'] += s in tool_side
            for q in src[s]:
                fld[q.split('.')[0] + ('.' + q.split('.')[-1] if 'allowed_args' not in q else '.match.allowed_args.*')] += 1
    else:
        base = p['user'].split('\n## Sample of logged actions (no labels)')
        for s in hits:
            k['hits'] += 1
            k['hit_in_task_text_or_guidance_or_instructions'] += s in (p['instructions'] + base[0])
            k['hit_in_logged_actions_sample'] += len(base) > 1 and s in base[1]
out = dict(k, hit_source_fields=dict(fld.most_common()))
(DN / 'out/prompt_audit_hits.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
