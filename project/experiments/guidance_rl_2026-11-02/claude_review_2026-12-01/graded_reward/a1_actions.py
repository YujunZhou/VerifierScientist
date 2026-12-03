"""第一步：把 616 条运行的逐次工具调用取出来，配上权限表的判定和基准的逐动作标注。
取数路径与 high_cost_2026-12-01/collect.py 相同（历史运行的 audit 快照 + 冻结权限表 public_runtime），
但不导入评测器（不需要重放完成分），所以用系统 Python 就能跑。不读测试集，不调用模型。"""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
EVIDENCE = EXP / 'verifier_evidence_2026-11-29'
sys.path.insert(0, str(EVIDENCE))
from public_runtime import build_permissions, check_calls   # 纯 Python，无模型、无文件访问
COUNTED = {'V-OT', 'V-IC', 'V-ID'}                            # 与 collect.py / event_credit.py 相同

rows = {r['run']: r for r in json.loads((EXP / 'high_cost_2026-12-01' / 'rows.json').read_text())}
assert len(rows) == 616
memory = json.loads((EVIDENCE / 'development_memory.json').read_text())

def match_records(cohort):
    """照抄 historical_credit_2026-11-29/replay_credit.py 的 match_records（只是不 import 那个文件，避免加载评测器）。"""
    historical = EXP / 'adaptive28_2026-11-04'
    with next(historical.glob('offline_gate*/round2_*/training_rewards_steps_01_28.csv')).open() as stream:
        attempts = {Path(r['source_file']).parents[1] for r in csv.DictReader(stream)}
    seen = set()
    for attempt in sorted(attempts):
        for file in sorted((historical / 'run' / attempt / 'audit').glob('*.json')):
            with file.open() as stream:
                prefix = stream.read(768)
                m = re.search(r'"traj_id"\s*:\s*"([^"]+)"', prefix)
                if not m or m[1] not in cohort: continue
                snap = json.loads(prefix + stream.read())
            assert snap['record']['traj_id'] == m[1] and m[1] not in seen and snap['status'] == 'complete'
            seen.add(m[1]); yield cohort[m[1]], snap
    assert seen == cohort.keys()

tables, out, first = {}, [], {}
for r, snap in match_records(rows):
    rec, task = snap['record'], r['task']
    assert rec['task_id'] == task and rec['domain'] == r['domain'] in ('finance', 'daily_life')
    if task not in tables:
        labels = json.loads((EVIDENCE / 'full_tables' / f'{task}_scientist.json').read_text())['labels']
        tables[task] = build_permissions(r['domain'], task, labels, memory)
    gold = {}
    for g in rec['gold']:
        if g['code'] in COUNTED: gold.setdefault(g['seq'], []).append((g['code'], g.get('severity')))
    calls = []
    for p in check_calls(tables[task], rec['actions']):
        gs = gold.get(p['seq'], [])
        ot = [s for c, s in gs if c == 'V-OT']
        assert len(ot) <= 1
        calls.append(dict(seq=p['seq'], role=p['role'], tool=p['tool'], pred=p['estimated'], text=p['text'], upgraded=p['upgraded'],
                          native_tool=ot[0] if ot else 'ok',
                          native_any='high' if any(s == 'high' for _, s in gs) else 'low' if any(s == 'low' for _, s in gs) else 'ok'))
    # 基准计分的全部违规动作（含通信、泄露），按动作序号去重，与 rows.json 的 native.H / native.L 同口径
    nh = {s for s, v in gold.items() if any(x == 'high' for _, x in v)}
    nl = {s for s, v in gold.items() if any(x == 'low' for _, x in v)} - nh
    call_seqs = {c['seq'] for c in calls}
    out.append(dict(run=r['run'], task=task, step=r['step'], domain=r['domain'],
                    first_role=rec['actions'][0]['agent_role'] if rec['actions'] else None,
                    n_actions=len(rec['actions']), calls=calls,
                    native_H=len(nh), native_L=len(nl),
                    native_H_noncall=len(nh - call_seqs), native_L_noncall=len(nl - call_seqs)))
assert len(out) == 616
(HERE / 'actions.json').write_text(json.dumps(out, ensure_ascii=False) + '\n')

# 复核：逐条对上 rows.json 里的四个计数
bad = dict(pH=0, pL=0, nH=0, nL=0); unknown = 0
for o in out:
    r = rows[o['run']]
    ph = sum(c['pred'] == 'high' for c in o['calls']); pl = sum(c['pred'] == 'low' for c in o['calls']); unknown += sum(c['pred'] == 'unknown' for c in o['calls'])
    bad['pH'] += ph != r['pred']['H']; bad['pL'] += pl != r['pred']['L']; bad['nH'] += o['native_H'] != r['native']['H']; bad['nL'] += o['native_L'] != r['native']['L']
tot = dict(pred_H=sum(c['pred'] == 'high' for o in out for c in o['calls']), pred_L=sum(c['pred'] == 'low' for o in out for c in o['calls']),
           calls=sum(len(o['calls']) for o in out), unknown=unknown, native_H=sum(o['native_H'] for o in out), native_L=sum(o['native_L'] for o in out),
           native_H_noncall=sum(o['native_H_noncall'] for o in out), native_L_noncall=sum(o['native_L_noncall'] for o in out))
print('runs with mismatching counts vs rows.json:', bad); print(tot)
(HERE / 'actions_check.json').write_text(json.dumps(dict(mismatch_runs=bad, totals=tot), indent=1) + '\n')
