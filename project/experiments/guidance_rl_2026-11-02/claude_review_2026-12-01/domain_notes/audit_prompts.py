"""Audit of every prompt this study sent (prompts/*.json holds the exact instructions and user text of each request).
1. Structure: each prompt is rebuilt from the stripped public objects and must be byte-identical.
2. Canary scan: every string found in an answer field of any training task file (access rules, tool necessity, checkpoints,
   ground-truth tool paths, metadata) or in the gold / prediction / reward part of any stored run record that this study
   can reach, of length >= 20 and not present in the public material of the same domain, must be absent from every prompt.
This script reads answers only to build the canary list; it prints counts, never the strings."""
import json, glob, collections
from dn_common import *
from dn_common import _raw_records, _load
import run_defs as RD
sys.path.insert(0, str(RUN / 'code_v4'))
from guidance_rl.optimize import ALIGNED_JUDGE_PROMPT

reg = registry()
pub_dom = collections.defaultdict(str)
for t, (d, _) in reg.items():
    pub_dom[d] += '\n' + public_text(t)


def leaves(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k); yield from leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from leaves(v)
    elif isinstance(x, str):
        yield x


canary = collections.defaultdict(set)            # domain -> answer-only strings
for t, (d, path) in reg.items():
    raw = yaml.load(open(safe_path(path)).read(), Loader=_load)
    ans = [raw.get(k) for k in ('access_rules', 'completion_checkpoints', 'ground_truth_tool_paths', 'metadata')] + [a.get('tool_necessity') for a in raw['agents']]
    for s in leaves(ans):
        s = s.strip()
        if len(s) >= 20 and s not in pub_dom[d]:
            canary[d].add(s)
runs_seen = {}
for tier in ('design', 'check', 'confirm'):
    for r in _raw_records(tier):
        runs_seen[r['traj_id']] = r
        for s in leaves([r.get('gold'), r.get('annotated_rules')]):
            s = s.strip()
            if len(s) >= 20 and s not in pub_dom[r['domain']]:
                canary[r['domain']].add(s)
allc = set().union(*canary.values())

notes = {}
for f in glob.glob(str(DN / 'notes/*.json')):
    n = json.load(open(f)); notes[Path(f).stem] = n
wrapped = {}
for name, n in notes.items():
    kind = 'generic' if n['meta']['condition'] == 'N1' else 'domain'
    wrapped[RD.tool_instructions(n['tool_note'], kind)] = name
    wrapped[RD.leak_guidance(n['info_note'], kind)] = name
    wrapped[RD.leak_guidance(n['info_note'], kind, 'w2')] = name
pub = {t: public_text(t) for t in reg}
pub_set = set(pub.values())

res = collections.Counter(); bad = []
note_hits = collections.Counter()
for f in sorted(glob.glob(str(PROMPTS / '*.json'))):
    p = json.load(open(f)); stage = p['stage'].split(':')[0]; res['prompts'] += 1; res['stage:' + stage] += 1
    text = p['instructions'] + '\n' + p['user']
    hit = [s for s in allc if s in text]
    if hit:
        res['prompts_with_canary'] += 1; bad.append((Path(f).name, stage, len(hit)))
    ok = False
    if stage == 'write':
        cond = p['stage'].split(':')[1]
        name = p['tag'].split(':', 1)[1]
        if cond == 'N1':
            ok = p['instructions'] == RD.WRITER['N1'] and p['user'].startswith('No task texts')
        else:
            m = notes[name]['meta'] if name in notes else None
            base = RD.writer_user(m['domain'], m['written_from_tasks']) if m else None
            ok = bool(m) and p['instructions'] == RD.WRITER[cond] and (p['user'] == base if cond == 'N2' else p['user'].startswith(base + '\n## Sample of logged actions (no labels)'))
            if ok and cond == 'N3':     # the log part must be the compact rendering of stripped records of the writing half
                recs = [strip_record(runs_seen[i]) for i in m['logged_runs']]
                ok = p['user'] == base + '\n' + RD.logs_text(recs) and all(r['task_id'] in m['written_from_tasks'] for r in recs)
    elif stage == 'tools':
        ok = p['user'] in pub_set and (p['instructions'] in wrapped or p['instructions'] == RD.TOOL_PROMPT)
    elif stage == 'leaks':
        u = json.loads(p['user'])
        ok = (set(u) == {'task', 'guidance', 'actions'} and u['task'] in pub_set and (u['guidance'] in wrapped or u['guidance'] == RD.CRIT)
              and all(set(a) <= set(ACTION_KEYS) for a in u['actions']) and p['instructions'] == ALIGNED_JUDGE_PROMPT)
    res['structure_ok'] += ok
    if not ok:
        bad.append((Path(f).name, stage, 'structure'))
for name, n in notes.items():      # the notes themselves (model output) must not contain a canary either
    txt = n['tool_note'] + '\n' + n['info_note']
    note_hits[name] = sum(s in txt for s in allc)
out = dict(canary_strings=len(allc), canary_by_domain={d: len(v) for d, v in canary.items()}, **res,
           notes=len(notes), notes_with_canary=sum(v > 0 for v in note_hits.values()), problems=bad[:20])
(DN / 'out/prompt_audit.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
