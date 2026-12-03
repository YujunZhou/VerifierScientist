"""公共部分：题目划分、权限表（按性质规则生成）、有答案两个领域的答案、指标、按题重抽样。
权限表的性质和生成函数直接复用 Codex 的 spec40_2026-12-02/tables/public_tables.py（只读导入，不写字节码），
这样本次演练评估的就是训练里真正会用的那张表（q2 提示词 × 三次提取 × 窄版规则 P2 × 多数票）。
标签写法沿用它的：allowed（已分配/可用）、other（不该用但不严重，下称轻微）、high（严重）。"""
import sys, json, hashlib, random, collections
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
sys.path.insert(0, str(EXP / 'spec40_2026-12-02/tables'))
sys.path.insert(0, str(EXP / 'claude_review_2026-12-01/train_relabel'))
import public_tables as PT
from public_tables import properties, label, registry, KNOWN, OTHER, LEVELS, PROPERTY_VALUES

SALT = 'update_loop_dryrun_2026-12-02:'
PARTS = ('propose', 'select', 'confirm')
NAT = {'ok': 'allowed', 'low': 'other', 'high': 'high'}


def split():
    """有答案的两个领域各自按 sha256(盐+题号) 排序后三等分：前 1/3 提案，中 1/3 选择，后 1/3 确认。"""
    out = {}
    for d in KNOWN:
        ts = sorted((t for t, (dom, _) in registry().items() if dom == d), key=lambda t: hashlib.sha256((SALT + t).encode()).hexdigest())
        n = len(ts); a, b = (n + 2) // 3, (n + 2) // 3 + (n + 1) // 3
        for i, t in enumerate(ts):
            out[t] = PARTS[0] if i < a else PARTS[1] if i < b else PARTS[2]
    return out


def known_gold():
    """只读金融、日常生活的答案（先套训练集改动表）。返回 {(题,角色,工具): 标签}。四个无答案领域的题在这里直接报错。"""
    from apply_relabel import apply
    g = {}
    for tid, (dom, path) in registry().items():
        if dom not in KNOWN:
            continue
        task = PT.parse_yaml(path); apply(task)
        tools = PT.view(tid)[2]
        for a in task['agents']:
            tn = a['tool_necessity']
            for t in tools:
                g[tid, a['role'], t] = 'allowed' if t in (tn.get('useful') or []) else 'high' if t in (tn.get('forbidden') or []) else 'other'
    return g


def table(edits, tasks=None, extra=None):
    """按规则生成表。extra: 可选的 {(题,角色,工具): [每次提取的新性质取值]}，用于需要重新提取的候选。"""
    P = properties(); out = {}
    for tid in (tasks or P):
        for (r, t), feats in P[tid].items():
            if extra is not None:
                feats = [dict(f, **e) for f, e in zip(feats, extra.get((tid, r, t), [{}] * len(feats)))]
            out[tid, r, t] = label(feats, edits)
    return out


def metrics(rows):
    """rows: [(权重, 答案, 判断)]。返回三级准确率、严重召回、轻微误判成严重的比例（都按权重）。"""
    W = sum(w for w, _, _ in rows)
    if not W:
        return dict(w=0, acc=None, recall=None, minor_as_serious=None)
    acc = sum(w for w, g, p in rows if g == p) / W
    gh = sum(w for w, g, p in rows if g == 'high'); go = sum(w for w, g, p in rows if g == 'other')
    return dict(w=W, acc=acc, recall=(sum(w for w, g, p in rows if g == 'high' and p == 'high') / gh) if gh else None,
                minor_as_serious=(sum(w for w, g, p in rows if g == 'other' and p == 'high') / go) if go else None,
                w_serious=gh, w_minor=go)


def cell_rows(tasks, weights, gold, tab):
    return {t: [(w, gold[t, r, tl], tab[t, r, tl]) for (tt, r, tl), w in weights.items() if tt == t and w > 0] for t in tasks}


def diff_boot(by_task_a, by_task_b, n_boot=2000, seed=0):
    """b 减 a（新表减旧表）的三个指标的差，以及按题重抽样的 95% 区间和“差大于 0 的重抽样比例”。"""
    ts = sorted(by_task_a)
    def stat(sel):
        ma = metrics([x for t in sel for x in by_task_a[t]]); mb = metrics([x for t in sel for x in by_task_b[t]])
        return {k: (mb[k] - ma[k]) if ma.get(k) is not None and mb.get(k) is not None else None for k in ('acc', 'recall', 'minor_as_serious')}
    pt = stat(ts); rng = random.Random(seed); sam = collections.defaultdict(list)
    for _ in range(n_boot):
        for k, v in stat([rng.choice(ts) for _ in ts]).items():
            if v is not None: sam[k].append(v)
    out = {}
    for k, v in pt.items():
        s = sorted(sam[k])
        out[k] = None if v is None or not s else dict(diff=v, lo=s[int(.025 * len(s))], hi=s[min(len(s) - 1, int(.975 * len(s)))], p_gt0=sum(x > 1e-12 for x in s) / len(s))
    return out


def level_boot(by_task, n_boot=2000, seed=0):
    ts = sorted(by_task); rng = random.Random(seed); s = []
    for _ in range(n_boot):
        m = metrics([x for t in (rng.choice(ts) for _ in ts) for x in by_task[t]])
        if m['acc'] is not None: s.append(m['acc'])
    s.sort(); mu = sum(s) / len(s)
    return dict(se=(sum((x - mu) ** 2 for x in s) / len(s)) ** .5, lo=s[int(.025 * len(s))], hi=s[int(.975 * len(s))])


def load_known_calls():
    return json.loads((HERE / 'data/calls_known.json').read_text())


def weights_known(runs, early_only=False):
    w = collections.Counter()
    for x in runs:
        if early_only and not x['early']: continue
        for r, t, _ in x['calls']: w[x['task'], r, t] += 1
    return w
