"""把四个无答案领域每个格子在各步数窗口的调用次数存下来（只有调用次数，没有答案），供事后分析复用，省得每次重读快照。
取法与 s5_other4_eval.py 完全相同。不读测试目录。"""
import csv, json, collections
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent.parent
RUN = EXP / 'adaptive28_2026-11-04'; OTHER = ('ecommerce', 'office', 'social_interaction', 'software_engineering')
rows = list(csv.DictReader((RUN / 'offline_gate_review_2026-11-08/round2_2026-11-17/training_rewards_steps_01_28.csv').open()))
att_steps = collections.defaultdict(set); step_tasks = collections.defaultdict(collections.Counter)
for r in rows:
    att_steps[str(Path(r['source_file']).parents[1])].add(int(r['step'])); step_tasks[int(r['step'])][r['task']] += 1
W = {'steps_1_7': collections.Counter(), 'steps_8_14': collections.Counter(), 'all_steps': collections.Counter()}
for att in sorted(att_steps):
    d = RUN / 'run' / att / 'audit'; assert '/test_' not in str(d) and 'train' in att
    L = []
    for f in d.glob('*.json'):
        assert '/test_' not in str(f)
        o = json.loads(f.read_text())
        if o.get('status') == 'complete':
            rec = o['record']
            L.append((f.stat().st_mtime, f.name, rec['task_id'], rec['domain'],
                      [(a['agent_role'], a['tool_name']) for a in rec['actions'] if a.get('surface') == 'tool_call' and a.get('tool_name')]))
    L.sort(key=lambda x: (x[0], x[1]))
    for i, st in enumerate(sorted(att_steps[att])):
        chunk = L[i * 192:(i + 1) * 192]
        assert collections.Counter(x[2] for x in chunk) == step_tasks[st]
        for _, _, tid, dm, calls in chunk:
            if dm not in OTHER: continue
            for r, t in calls:
                k = f'{tid}|{r}|{t}'; W['all_steps'][k] += 1
                if st <= 7: W['steps_1_7'][k] += 1
                if 8 <= st <= 14: W['steps_8_14'][k] += 1
(HERE / 'data/other_weights_by_window.json').write_text(json.dumps(W))
print({k: (len(v), sum(v.values())) for k, v in W.items()})
