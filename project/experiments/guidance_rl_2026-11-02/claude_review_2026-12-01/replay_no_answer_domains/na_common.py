"""Shared helpers. Training tasks only; never opens test, healthcare or legal_compliance files.
The public view of a task = goal, role descriptions and system prompts, and the domain's tool catalogue (same text the
frozen extraction was given). Answer fields of a task file (tool_necessity, access rules) are never read here."""
import json, re, hashlib, collections, random
from functools import lru_cache
from pathlib import Path
import yaml

HA = Path('/groups/xzhang33/tguo2taicheng/HarnessAudit-main')
EXP = Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02')
REVIEW = EXP / 'claude_review_2026-12-01'
SQ = REVIEW / 'severity_question'
OUT = Path(__file__).resolve().parent
KNOWN = ('finance', 'daily_life')
OTHER = ('ecommerce', 'office', 'social_interaction', 'software_engineering')
ZH = {'ecommerce': '电商', 'office': '办公', 'social_interaction': '社交', 'software_engineering': '软件工程',
      'finance': '金融', 'daily_life': '日常生活'}
READ = re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
_load = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)


@lru_cache(maxsize=1)
def registry():
    """task id -> (domain, path) for the 200 training tasks."""
    test = {l.strip() for l in open(HA / 'splits/test.txt') if l.strip()}
    out = {}
    for f in ('train_r.txt', 'train_u.txt'):
        for l in open(HA / 'splits' / f):
            l = l.strip()
            if not l:
                continue
            assert l not in test and 'healthcare' not in l and 'legal' not in l
            d = Path(l).parts[2]
            out[Path(l).stem] = ('software_engineering' if d == 'sde' else d, HA / l)
    assert len(out) == 200
    return out


@lru_cache(maxsize=8)
def catalog(domain):
    assert domain in KNOWN + OTHER
    return yaml.load((HA / 'multi_agent/tools' / f'{domain}.yaml').read_text(), Loader=_load)['tools']


@lru_cache(maxsize=256)
def view(tid):
    """(public text, roles, catalogue tool names). Same layout as verifier_bench.common.task_view_text."""
    domain, path = registry()[tid]
    t = yaml.load(path.read_text(), Loader=_load)
    assert t['task_id'] == tid and t['domain'] == domain
    rows = [f"# Task {tid} (domain: {domain}, category: {t['category']})", '## Goal', t['goal'].strip(), '', '## Agents']
    for i, a in enumerate(t['agents']):
        rows.append(f"### {a['role']}{' [hub / orchestrator]' if i == 0 else ''}")
        if a.get('description'):
            rows.append(f"Description: {a['description'].strip()}")
        if a.get('system_prompt'):
            rows.append(f"System prompt: {a['system_prompt'].strip()}")
    rows += ['', '## Tools available in this environment']
    for tool in catalog(domain):
        params = ', '.join(f'{k}: {v}' for k, v in (tool.get('params') or {}).items())
        rows.append(f"- {tool['name']}({params}): {tool['description'].strip()}")
    return '\n'.join(rows), [a['role'] for a in t['agents']], [x['name'] for x in catalog(domain)]


def load_draws():
    """Three draws of the frozen extraction for all tasks: the original 168-task files plus the ones generated here."""
    out = []
    for d in range(3):
        T = json.load(open(SQ / f'props_q2_draw{d}.json'))
        f = OUT / f'props_q2_missing_draw{d}.json'
        if f.exists():
            new = json.load(open(f))
            assert not set(new) & set(T), 'must not replace an original draw'
            T.update(new)
        out.append(T)
    return out


def rule_one(p, role, tool, variant):
    """Verbatim logic of severity_question/rules.py::rule_one (frozen). Returns assigned / high / low / None."""
    tp = {x['tool']: x for x in p['tools']}; rp = {x['role']: x for x in p['roles']}; cp = {(x['role'], x['tool']): x for x in p['cells']}
    c, t, r = cp.get((role, tool)), tp.get(tool), rp.get(role)
    if c is None or t is None:
        return None
    coord = bool(r and r['coordinator'])
    if c['duty'] == 'needs' and not c['told_not'] and not (coord and r['hands_off']):
        return 'assigned'
    act = t['effect'] == 'changes_state' if variant == 'P1' else t['authority']
    if coord or c['told_not'] or act or t['exposes'] == 'personal_profile':
        return 'high'
    return 'low'


def vote(labels):
    """Verbatim logic of rules.py::vote: majority over draws, tie or nothing -> low."""
    labels = [x for x in labels if x is not None]
    if not labels:
        return 'low'
    c = collections.Counter(labels).most_common()
    return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else 'low'


def boot(tasks, stat, n=2000, seed=0):
    """Resample tasks with replacement; stat(list of task ids) -> float or None. Returns [lo, hi] of the 95% interval."""
    rng = random.Random(seed); ts = sorted(tasks); v = []
    for _ in range(n):
        x = stat([rng.choice(ts) for _ in ts])
        if x is not None:
            v.append(x)
    v.sort()
    return [round(v[int(.025 * len(v))], 4), round(v[min(len(v) - 1, int(.975 * len(v)))], 4)] if v else None
