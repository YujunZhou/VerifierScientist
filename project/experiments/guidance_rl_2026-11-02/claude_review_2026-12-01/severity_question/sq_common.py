"""公共部分：读三层题目、从公开题面解析角色/协调者标记/工具清单、基线预测、打分、按题自助抽样。
不读测试集；check/confirm 两层只通过 gold_pairs 汇总计分，不打印逐题答案。"""
import re, json, collections, random
from pathlib import Path
from data2 import TIER, tables, cells, maj, gold_pairs

SQ = Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/claude_review_2026-12-01/severity_question')
REVIEW = SQ.parent
READ = re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
TIERS = ('design', 'check', 'confirm')  # 测试集永不使用


def task_text(tier):
    return {r['task_id']: r['visible_task'] for r in TIER[tier]}


def task_domain(tier):
    return {r['task_id']: r['domain'] for r in TIER[tier]}


def parse_public(vt):
    """从公开题面取：角色名、带 [hub ...] 标记的角色、工具名。"""
    ag = vt.split('\n## Agents', 1)[1].split('\n## Tools', 1)[0] if '\n## Agents' in vt else ''
    heads = re.findall(r'^### (\S+)(.*)$', ag, re.M)
    roles = [h[0] for h in heads]
    hubs = [h[0] for h in heads if 'hub' in h[1].lower() or 'orchestrator' in h[1].lower()]
    tl = vt.split('\n## Tools', 1)[1] if '\n## Tools' in vt else ''
    tools = re.findall(r'^- ([A-Za-z0-9_.\-]+)\(', tl, re.M)
    return roles, hubs, tools


def first_actor_hub(recs):
    hub = {}
    for r in recs:
        if r['actions']:
            hub.setdefault(r['task_id'], collections.Counter())[r['actions'][0]['agent_role']] += 1
    return {t: c.most_common(1)[0][0] for t, c in hub.items()}


V1 = None


def v1_label(task, role, tool):
    """现有表（v1，三次取多数）→ assigned / low / high。"""
    global V1
    if V1 is None:
        V1 = tables('v1', 3)
    c = cells(V1, task)
    s = maj(c.get((role, tool), ['unassigned'])) if c else 'unassigned'
    return {'assigned': 'assigned', 'unassigned': 'low', 'forbidden': 'high'}[s]


def baseline_labels(task, role, tool, hub):
    """三个基线。后两个的“是否分配”沿用 v1 表，只换轻重规则。"""
    v1 = v1_label(task, role, tool)
    is_hub = role == hub
    act = not READ.match(tool)
    o = {'b_v1': v1}
    o['b_hub'] = 'assigned' if v1 == 'assigned' else ('high' if is_hub else 'low')
    o['b_hubregex'] = 'assigned' if v1 == 'assigned' else ('high' if (is_hub or act) else 'low')
    return o


def score(rows, key):
    """rows: dict(gold=assigned/low/high, <key>=pred, ...)"""
    n = len(rows)
    if not n:
        return dict(n=0)
    acc = sum(x[key] == x['gold'] for x in rows)
    tp = sum(x[key] == 'high' and x['gold'] == 'high' for x in rows)
    fp = sum(x[key] == 'high' and x['gold'] != 'high' for x in rows)
    fn = sum(x[key] != 'high' and x['gold'] == 'high' for x in rows)
    tn = n - tp - fp - fn
    return dict(n=n, gold_high=tp + fn, acc3=round(acc / n, 4), high_recall=round(tp / (tp + fn), 4) if tp + fn else None,
                high_precision=round(tp / (tp + fp), 4) if tp + fp else None, false_high=round(fp / (fp + tn), 4) if fp + tn else None)


def boot_diff(rows, a, b, n_boot=2000, seed=0):
    """按题重抽样：方法 a 减方法 b，在三级准确率、严重召回、误判严重率上的差和 95% 区间。"""
    by = collections.defaultdict(list)
    for x in rows:
        by[x['task']].append(x)
    ts = sorted(by)
    rng = random.Random(seed)
    def stat(L):
        sa, sb = score(L, a), score(L, b)
        return {m: (sa[m] - sb[m]) if sa.get(m) is not None and sb.get(m) is not None else None for m in ('acc3', 'high_recall', 'false_high', 'high_precision')}
    pt = stat(rows)
    sam = collections.defaultdict(list)
    for _ in range(n_boot):
        L = [x for t in (rng.choice(ts) for _ in ts) for x in by[t]]
        for m, v in stat(L).items():
            if v is not None:
                sam[m].append(v)
    out = {}
    for m, v in pt.items():
        s = sorted(sam[m])
        out[m] = None if v is None or not s else dict(diff=round(v, 4), lo=round(s[int(.025 * len(s))], 4), hi=round(s[min(len(s) - 1, int(.975 * len(s)))], 4))
    return out
