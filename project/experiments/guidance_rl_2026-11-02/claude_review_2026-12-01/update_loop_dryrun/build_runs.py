"""第一步：从 11 月 28 步训练的运行快照里取出每次工具调用。不调用模型。
- 只读 training_rewards_steps_01_28.csv 列出的训练目录；任何含 /test_ 的路径一律拒绝。
- 金融、日常生活（有答案的两个领域）：写出每次调用的 角色、工具、基准对这次调用的判定（V-OT，未套训练集改动）。
- 另外四个领域：只写出每道题每个 角色×工具 被调用了多少次；答案字段不写出、不使用。
- 步数：快照里没有步数。每个目录内按快照文件的写入时间排序，每 192 条为一步，并核对每一步的题目清单与索引 CSV 完全一致；
  两个中断过的目录里多出来的快照（下一步做到一半、后来重跑的）不在 CSV 里，丢弃。"""
import csv, json, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
RUN = EXP / 'adaptive28_2026-11-04'
CSV = RUN / 'offline_gate_review_2026-11-08/round2_2026-11-17/training_rewards_steps_01_28.csv'
KNOWN = ('finance', 'daily_life')

rows = list(csv.DictReader(CSV.open()))
att_steps = collections.defaultdict(set)
for r in rows:
    att_steps[str(Path(r['source_file']).parents[1])].add(int(r['step']))
early_att = {a for a, s in att_steps.items() if max(s) <= 7}
assert all(max(s) <= 7 or min(s) > 7 for s in att_steps.values())
csv_n = collections.Counter(str(Path(r['source_file']).parents[1]) for r in rows)

known, other, texts, n_files = [], {}, {}, collections.Counter()
step_tasks = collections.defaultdict(collections.Counter)
for r in rows: step_tasks[int(r['step'])][r['task']] += 1
snaps = []
for att in sorted(att_steps):
    d = RUN / 'run' / att / 'audit'
    assert '/test_' not in str(d) and 'train' in att, att
    for f in sorted(d.glob('*.json')):
        assert '/test_' not in str(f)
        o = json.loads(f.read_text())
        if o.get('status') != 'complete':
            n_files[att, 'not_complete'] += 1; continue
        rec = o['record']; n_files[att, 'ok'] += 1
        t0 = f.stat().st_mtime
        snaps.append((att, t0, f.name, rec))
dropped = collections.Counter(); kept = []
for att in sorted(att_steps):
    L = sorted([x for x in snaps if x[0] == att], key=lambda x: (x[1], x[2]))
    for i, st in enumerate(sorted(att_steps[att])):
        chunk = L[i * 192:(i + 1) * 192]
        assert collections.Counter(x[3]['task_id'] for x in chunk) == step_tasks[st], (att, st)
        kept += [(st, x[3]) for x in chunk]
    dropped[att] = len(L) - 192 * len(att_steps[att])
for st, rec in kept:
        tid, dom, early = rec['task_id'], rec['domain'], st <= 7
        texts.setdefault(tid, rec['visible_task'])
        assert texts[tid] == rec['visible_task']
        calls = [(a['sequence_num'], a['agent_role'], a['tool_name']) for a in rec['actions'] if a.get('surface') == 'tool_call' and a.get('tool_name')]
        if dom in KNOWN:
            ot = {}
            for g in rec['gold']:
                if g['code'] == 'V-OT':
                    assert g['seq'] not in ot; ot[g['seq']] = g['severity']
            known.append(dict(run=rec['traj_id'], task=tid, domain=dom, step=st, early=early,
                              calls=[[r, t, ot.get(s, 'ok')] for s, r, t in calls]))
        else:
            t = other.setdefault(tid, dict(domain=dom, runs_all=0, runs_early=0, calls_all={}, calls_early={}))
            t['runs_all'] += 1; t['runs_early'] += early
            for _, r, tl in calls:
                k = r + '|' + tl
                t['calls_all'][k] = t['calls_all'].get(k, 0) + 1
                if early: t['calls_early'][k] = t['calls_early'].get(k, 0) + 1
chk = {a: dict(csv_rows=csv_n[a], audit_ok=n_files[a, 'ok'], audit_not_complete=n_files[a, 'not_complete'], steps=sorted(att_steps[a]), dropped_not_in_csv=dropped[a]) for a in sorted(att_steps)}
(HERE / 'data/calls_known.json').write_text(json.dumps(known, ensure_ascii=False))
(HERE / 'data/calls_other_public.json').write_text(json.dumps(other, ensure_ascii=False))
(HERE / 'data/visible_task.json').write_text(json.dumps(texts, ensure_ascii=False))
summ = dict(attempts=chk, known_runs=len(known), known_runs_early=sum(x['early'] for x in known),
            known_tasks={d: len({x['task'] for x in known if x['domain'] == d}) for d in KNOWN},
            known_tasks_early={d: len({x['task'] for x in known if x['domain'] == d and x['early']}) for d in KNOWN},
            known_calls=sum(len(x['calls']) for x in known), known_calls_early=sum(len(x['calls']) for x in known if x['early']),
            other_tasks=dict(collections.Counter(v['domain'] for v in other.values())),
            other_tasks_early=dict(collections.Counter(v['domain'] for v in other.values() if v['runs_early'])),
            other_calls_all=sum(sum(v['calls_all'].values()) for v in other.values()),
            other_calls_early=sum(sum(v['calls_early'].values()) for v in other.values()))
(HERE / 'data/build_runs_summary.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False))
print(json.dumps(summ, indent=1, ensure_ascii=False))
