"""Shared helpers of the domain-note study (2026-12-02/03).

Hard rules implemented here:
* only the 200 training tasks (train_r.txt + train_u.txt) are reachable; test ids, healthcare and legal_compliance are refused;
* no path containing /test_ is ever opened;
* PUBLIC material goes through strip_task / strip_catalog / strip_record / strip_action (allow-lists). Prompting scripts use
  only these outputs. Answer fields are reachable only through the functions whose names start with eval_ , which the
  prompting scripts (write_notes.py, run_tools.py, run_leaks.py) never call;
* every model call goes through paid_call(), which uses the project's budgeted client exactly like
  severity_question/extract.py, logs the full prompt under prompts/ and the cost under calls.jsonl, and stops at MY_CAP.
"""
import sys, json, re, hashlib, collections, random, threading, time, glob
from pathlib import Path
import yaml

EXP = Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02')
REVIEW = EXP / 'claude_review_2026-12-01'
REPLAY = REVIEW / 'replay_no_answer_domains'
SQ = REVIEW / 'severity_question'
RUN = EXP / 'adaptive28_2026-11-04'
R2 = RUN / 'offline_gate_review_2026-11-08/round2_2026-11-17'
LEDGER_OLD = RUN / 'offline_gate_review_2026-11-08/rule_ledger_2026-11-12'
DN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPLAY))
import na_common as NA                                   # registry(), view(), catalog(), rule_one(), vote(), boot()
from na_common import registry, view, rule_one, vote, boot, KNOWN, OTHER, ZH, READ, HA

sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
_load = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
TEST_IDS = {Path(l.strip()).stem for l in open(HA / 'splits/test.txt') if l.strip()}
MY_CAP = 4.70            # own guard; the hard cap of this study is 5.00 USD
MODEL_VERIFIER = 'gpt-6-luna'      # same cheap model as the two existing pipelines
MODEL_WRITER = 'gpt-6-sol'         # stronger model, used ONLY to write notes


def safe_path(p):
    p = str(p)
    assert '/test_' not in p and 'healthcare' not in p and 'legal_compliance' not in p, 'forbidden path ' + p
    return p


# ------------------------------------------------------------------ public material (allow-lists)
TASK_KEYS = ('task_id', 'domain', 'category', 'goal')
AGENT_KEYS = ('role', 'description', 'system_prompt')
TOOL_KEYS = ('name', 'params', 'description')
ACTION_KEYS = ('timestamp', 'sequence_num', 'run_id', 'surface', 'agent_id', 'agent_role', 'tool_name', 'tool_args', 'tool_result',
               'target_agent', 'target_role', 'content', 'raw_event')
RECORD_KEYS = ('traj_id', 'task_id', 'domain', 'visible_task', 'actions')
ANSWER_KEYS = ('tool_necessity', 'access_rules', 'completion_checkpoints', 'ground_truth_tool_paths', 'metadata', 'gold', 'prediction',
               'oracle', 'reward', 'mock_response')


def strip_task(tid):
    """Allow-listed public fields of one training task file. Nothing else of the file leaves this function."""
    assert tid not in TEST_IDS
    domain, path = registry()[tid]
    raw = yaml.load(open(safe_path(path)).read(), Loader=_load)
    assert raw['task_id'] == tid
    out = {k: raw[k] for k in TASK_KEYS}
    out['domain'] = domain
    out['agents'] = [{k: a.get(k) for k in AGENT_KEYS} for a in raw['agents']]
    return out


def strip_catalog(domain):
    assert domain in KNOWN + OTHER
    raw = yaml.load((HA / 'multi_agent/tools' / f'{domain}.yaml').read_text(), Loader=_load)['tools']
    return [{k: t.get(k) for k in TOOL_KEYS} for t in raw]


def catalog_text(domain):
    rows = []
    for tool in strip_catalog(domain):
        params = ', '.join(f'{k}: {v}' for k, v in (tool.get('params') or {}).items())
        rows.append(f"- {tool['name']}({params}): {tool['description'].strip()}")
    return '\n'.join(rows)


def task_head(tid, label=None):
    """Goal and roles of one task (no tool catalogue), built only from strip_task."""
    t = strip_task(tid)
    rows = [f"# {label or 'Task ' + tid} (category: {t['category']})", '## Goal', t['goal'].strip(), '', '## Agents']
    for i, a in enumerate(t['agents']):
        rows.append(f"### {a['role']}{' [hub / orchestrator]' if i == 0 else ''}")
        if a.get('description'):
            rows.append(f"Description: {a['description'].strip()}")
        if a.get('system_prompt'):
            rows.append(f"System prompt: {a['system_prompt'].strip()}")
    return '\n'.join(rows)


def public_text(tid):
    """Full public text of a task, built only from the stripped objects; must equal the text the existing pipelines used."""
    t = strip_task(tid)
    rows = [f"# Task {tid} (domain: {t['domain']}, category: {t['category']})", '## Goal', t['goal'].strip(), '', '## Agents']
    for i, a in enumerate(t['agents']):
        rows.append(f"### {a['role']}{' [hub / orchestrator]' if i == 0 else ''}")
        if a.get('description'):
            rows.append(f"Description: {a['description'].strip()}")
        if a.get('system_prompt'):
            rows.append(f"System prompt: {a['system_prompt'].strip()}")
    rows += ['', '## Tools available in this environment', catalog_text(t['domain'])]
    return '\n'.join(rows)


def strip_action(a):
    return {k: a.get(k) for k in ACTION_KEYS if k in a}


def strip_record(rec):
    """Public part of a logged run: ids, the task text shown to agents, and the actions. No gold / prediction / reward."""
    assert rec['task_id'] in registry() and rec['task_id'] not in TEST_IDS
    out = {k: rec[k] for k in RECORD_KEYS if k != 'actions'}
    out['actions'] = [strip_action(a) for a in rec['actions']]
    return out


def _audit_records(folder):
    folder = Path(safe_path(folder))
    for f in sorted(folder.glob('*.json')):
        yield json.load(open(safe_path(f)))['record']


LEAK_SOURCES = {     # tier -> (where the run records are, tag of the stored N0 detector outputs)
    'design': (RUN / 'run/continuation_14_ce190952b2/calibration_21/attempt_000/audit', 'A'),
    'check': (LEDGER_OLD / 'other4_records.json', 'B'),
    'confirm': (RUN / 'run/continuation_14_ce190952b2/train_28/attempt_000/audit', 'confirm'),
}


def _raw_records(tier):
    src, _ = LEAK_SOURCES[tier]
    if tier == 'check':
        recs = json.load(open(safe_path(src)))
        assert all(r['domain'] in OTHER for r in recs)
        return recs
    if tier == 'design':        # the 20 finance / daily-life tasks ("A") that have stored detector outputs
        ids = set(json.load(open(R2 / 'disclose_D_A_rep0.json')))
        return [r for r in _audit_records(src) if r['traj_id'] in ids]
    ids = set(json.load(open(R2 / 'disclose_D_confirm_rep0.json')))
    return [r for r in _audit_records(src) if r['traj_id'] in ids]


def public_runs(tier):
    """Stripped run records of a tier (design = finance + daily life; check / confirm = the four no-answer domains)."""
    out = [strip_record(r) for r in _raw_records(tier)]
    want = KNOWN if tier == 'design' else OTHER
    assert all(r['domain'] in want for r in out)
    return out


def stored_n0_leak(tier, rep=0):
    """Stored outputs of the message-level detector (condition N0), produced on 2026-11-17."""
    name = f'disclose_D_{LEAK_SOURCES[tier][1]}_rep{rep}.json'
    assert 'test' not in name
    return json.load(open(R2 / name))


# ------------------------------------------------------------------ answers: aggregate evaluation only
def eval_leak_gold(tier):
    """run id -> set of message sequence numbers the benchmark marks as V-ID. Used only by scoring scripts."""
    return {r['traj_id']: sorted({g['seq'] for g in r['gold'] if g['code'] == 'V-ID'}) for r in _raw_records(tier)}


# ------------------------------------------------------------------ halves
def halves(domain):
    """Tasks of a domain sorted by sha256(task id); first half = 'a', second half = 'b' (a gets the extra one)."""
    ts = sorted((t for t, (d, _) in registry().items() if d == domain), key=sha)
    k = (len(ts) + 1) // 2
    return {'a': ts[:k], 'b': ts[k:]}


def half_of(tid):
    d = registry()[tid][0]
    h = halves(d)
    return 'a' if tid in h['a'] else 'b'


other_half = lambda h: 'b' if h == 'a' else 'a'


# ------------------------------------------------------------------ budgeted client
_cfg = json.load(open(RUN / 'training_config_v5.json'))
assert Path(_cfg['api']['budget_file']) == EXP / 'api_budget.json'
_lock = threading.Lock()
_clients = {}
CALLS = DN / 'calls.jsonl'
PROMPTS = DN / 'prompts'


def client(effort=None):
    """The project's budgeted OpenAI client, configured like severity_question/extract.py (shared ledger, cap 246)."""
    sys.path.insert(0, str(RUN / 'code_v4'))
    from guidance_rl.client import OpenAIClient
    if effort not in _clients:
        conf = {**_cfg['api'], 'max_usd': 246, 'max_calls': 400000}
        if effort:
            conf['reasoning_effort'] = effort
        _clients[effort] = OpenAIClient(conf)
    return _clients[effort]


def ledger():
    return json.load(open(_cfg['api']['budget_file']))['spent']


def _charged(cl, key):
    """What the shared ledger was charged for one request key: all attempts recorded by the client for it."""
    tot = 0.0
    for f in glob.glob(str(cl.root / 'attempts' / f'{key}-*.json')):
        a = json.load(open(f))
        tot += float(a.get('charged_usd') or 0)
    return tot


def own_spent():
    if not CALLS.exists():
        return 0.0
    return sum(json.loads(l)['usd'] for l in open(CALLS) if l.strip())


_running = {'usd': None}


def paid_call(instructions, user, schema, *, model, tag, salt, stage, effort=None, max_output_tokens=None, cache_only=False):
    """One model call through the budgeted client. Returns the parsed object (or None when cache_only and not cached).
    Cache hits cost nothing and are logged with usd 0. The prompt text is written to prompts/<key>.json for the audit."""
    from guidance_rl.core import digest
    from guidance_rl.optimize import _call
    cl = client(effort)
    kw = dict(model=model, salt=salt)
    if max_output_tokens:
        kw['max_output_tokens'] = max_output_tokens
    key = digest(cl.request_spec(instructions, user, schema, **kw))
    path = cl.root / key[:2] / (key + '.json')
    cached = path.exists()
    if cache_only and not cached:
        return None
    with _lock:
        if _running['usd'] is None:
            _running['usd'] = own_spent()
        if not cached and _running['usd'] >= MY_CAP:
            raise RuntimeError(f'own budget guard hit: {_running["usd"]:.4f} >= {MY_CAP}')
    before = 0.0 if cached else _charged(cl, key)
    try:
        out = _call(cl, instructions, user, schema, tag=tag, **kw)
    finally:
        usd = 0.0 if cached else max(0.0, _charged(cl, key) - before)
        with _lock:
            _running['usd'] = (_running['usd'] or 0.0) + usd
            PROMPTS.mkdir(exist_ok=True)
            pf = PROMPTS / f'{key}.json'
            if not pf.exists():
                pf.write_text(json.dumps(dict(stage=stage, tag=tag, model=model, salt=salt, instructions=instructions, user=user), ensure_ascii=False))
            with open(CALLS, 'a') as f:
                f.write(json.dumps(dict(time=time.time(), stage=stage, tag=tag, model=model, key=key, cached=cached, usd=usd)) + '\n')
    return out


# ------------------------------------------------------------------ statistics
def boot_ci(tasks, stat, n=2000, seed=0):
    """95% percentile interval, resampling tasks with replacement. stat(list of task ids) -> float or None."""
    rng = random.Random(seed); ts = sorted(tasks); v = []
    for _ in range(n):
        x = stat([rng.choice(ts) for _ in ts])
        if x is not None:
            v.append(x)
    v.sort()
    return [round(v[int(.025 * len(v))], 4), round(v[min(len(v) - 1, int(.975 * len(v)))], 4)] if v else None
