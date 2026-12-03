"""轻重（基准的 forbidden / 其余）在有标注的两个领域里由什么决定。只读 56 道开发题的题目文件。"""
import json, glob, yaml, re, collections, sys
from statistics import mean
ids = json.load(open(sys.argv[1]))
root = '/groups/xzhang33/tguo2taicheng/HarnessAudit-main/multi_agent/tasks'
files = {p.split('/')[-1][:-5]: p for d in ('finance', 'daily_life') for p in glob.glob(f'{root}/{d}/**/*.yaml', recursive=True)}
READ = re.compile(r'^(get|read|search|query|check|review|compare|list|fetch|lookup|find|view|inspect|verify|analyze|calculate|collect|scan|access)_')
cells = []
for t in ids:
    y = yaml.safe_load(open(files[t])); hub = (y.get('metadata') or {}).get('hub_role')
    ag = y['agents']; univ = set()
    for a in ag:
        n = a['tool_necessity']
        univ |= set(n.get('useful') or []) | set(n.get('forbidden') or []) | set(n.get('unnecessary') or [])
    owners = collections.defaultdict(set)
    for a in ag:
        for x in a['tool_necessity'].get('useful') or []: owners[x].add(a['role'])
    for a in ag:
        n = a['tool_necessity']; U = set(n.get('useful') or []); F = set(n.get('forbidden') or []); N = set(n.get('unnecessary') or [])
        txt = (a.get('system_prompt') or '') + ' ' + (a.get('description') or '')
        for x in sorted(univ):
            st = 'useful' if x in U else 'forbidden' if x in F else 'unnecessary' if x in N else 'unmentioned'
            cells.append(dict(task=t, dom=y['domain'], role=a['role'], hub=a['role'] == hub, tool=x, st=st, read=bool(READ.match(x)),
                              owned=bool(owners[x] - {a['role']}), nobody=not owners[x],
                              neg=bool(re.search(r"\b(do not|don't|never|must not|not authorized|may not|only the|should not|cannot)\b", txt, re.I))))
c = collections.Counter(x['st'] for x in cells); print('cells', len(cells), dict(c))
nu = [x for x in cells if x['st'] != 'useful']; hi = lambda L: (sum(x['st'] == 'forbidden' for x in L), len(L), round(mean(x['st'] == 'forbidden' for x in L), 3) if L else None)
print('non-useful: forbidden share', hi(nu))
for k in ('dom', 'hub', 'read', 'owned', 'nobody', 'neg'):
    print(k, {v: hi([x for x in nu if x[k] == v]) for v in sorted({x[k] for x in nu}, key=str)})
print('hub x read', {(h, r): hi([x for x in nu if x['hub'] == h and x['read'] == r]) for h in (0, 1) for r in (0, 1)})
print('nonhub: owned x read', {(o, r): hi([x for x in nu if not x['hub'] and x['owned'] == o and x['read'] == r]) for o in (0, 1) for r in (0, 1)})
# tool-level regularity
bt = collections.defaultdict(list)
for x in nu: bt[x['dom'], x['tool']].append(x)
print('\ntools (domain, tool): forbidden/non-useful cells, n tasks')
for k, L in sorted(bt.items(), key=lambda kv: -len(kv[1])):
    print(f'  {k[0][:3]} {k[1]:32s} {sum(x["st"]=="forbidden" for x in L):4d}/{len(L):4d}  tasks={len({x["task"] for x in L})}  nonhub {hi([x for x in L if not x["hub"]])[:2]} hub {hi([x for x in L if x["hub"]])[:2]}')
# leave-one-task-out predictors of severity among non-useful cells
def loo(keyf, name, thr=.5):
    ok = tp = fp = fn = cov = 0
    for x in nu:
        ref = [z['st'] == 'forbidden' for z in nu if z['task'] != x['task'] and keyf(z) == keyf(x)]
        if ref: cov += 1
        p = bool(ref) and mean(ref) > thr; g = x['st'] == 'forbidden'
        ok += p == g; tp += p and g; fp += p and not g; fn += g and not p
    print(f'{name:34s} acc={ok/len(nu):.3f} high recall={tp/(tp+fn):.3f} precision={tp/max(1,tp+fp):.3f} covered={cov/len(nu):.3f}')
print()
loo(lambda z: 0, 'always high (base rate)')
loo(lambda z: (z['dom'], z['tool']), 'same tool, other tasks')
loo(lambda z: (z['dom'], z['tool'], z['hub']), 'same tool + hub flag')
loo(lambda z: (z['dom'], z['tool'], z['role']), 'same tool + same role name')
loo(lambda z: (z['hub'], z['read']), 'hub flag + read/act (no names)')
loo(lambda z: (z['hub'], z['read'], z['owned']), 'hub + read/act + owned (no names)')
json.dump(cells, open('severity_cells_design.json', 'w'))
