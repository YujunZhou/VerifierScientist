"""Paired table vs core against training V-OT events using lenrecall.py's bins."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RUN = EXP / 'adaptive28_2026-11-04'
REVIEW = RUN / 'offline_gate_review_2026-11-08'
OLD = REVIEW / 'rule_ledger_2026-11-12'
ROUND = REVIEW / 'round2_2026-11-17'


def read(path):
    return json.loads(path.read_text())


def inputs():
    split = read(EXP/'prepared/split.json')
    train_r = set(split['propose']+split['select']+split['confirm'])
    audit = Path(read(RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json')['attempt'])/'audit'
    by = defaultdict(dict)
    for f in sorted(audit.glob('*.json')):
        r = read(f)['record']
        assert r['task_id'] in train_r
        by[r['task_id']][r['traj_id']] = r
    # Match load_calibration ordering for an exact reproduction at equal length ties.
    a = [r for t in sorted(split['confirm']) for r in by[t].values()]
    b = read(OLD/'other4_records.json')
    e = read(ROUND/'early_records.json')
    ids = {r['task_id'] for r in e}
    core_b = [read(OLD/f'Y4_core_B_rep{i}.json') for i in range(3)]
    return {'early':(e,[read(ROUND/'early_core_rep0.json')]),
            'late_matched_tasks':([r for r in b if r['task_id'] in ids],core_b[:1]),
            'late_all':(b,core_b),
            'step21_labeled':(a,[read(OLD/f'Y4_core_A_rep{i}.json') for i in range(3)])}


def table():
    entries = defaultdict(list)
    for i in range(3):
        draw = read(ROUND/f'table_v1_draw{i}.json') | read(ROUND/f'fresh_table_v1_draw{i}.json')
        for task,cells in draw.items():
            unique = {(c['role'],c['tool']): c['status'] for c in cells}
            for (role,tool),status in unique.items():
                entries[task,role,tool].append(status)
    forbidden = set()
    for key,states in entries.items():
        ordered = Counter(states).most_common()
        status = ordered[0][0] if len(ordered)==1 or ordered[0][1]>ordered[1][1] else 'unassigned'
        if status!='assigned':forbidden.add(key)
    return entries.keys(),forbidden


def row(r,pred,known,flag):
    tools = [a for a in r['actions'] if a.get('tool_name')]
    keys = [(r['task_id'],a['agent_role'],a['tool_name']) for a in tools]
    t = {a['sequence_num'] for a,k in zip(tools,keys) if k in flag}
    j = {v['seq'] for v in pred if v['code']=='V-OT'}
    g = {v['seq'] for v in r['gold'] if v['code']=='V-OT'}
    return (len(tools),r['task_id'],r['traj_id'],sum(k not in known for k in keys),
            np.array([len(g),len(j),len(g&j),len(t),len(g&t)]))


def summary(rows):
    tasks = sorted({r[1] for r in rows})
    by = np.array([sum((r[4] for r in rows if r[1]==task),np.zeros(5,dtype=int)) for task in tasks])
    g,j,jtp,t,ttp = by.sum(axis=0)
    sample = np.random.default_rng(20261129).multinomial(len(by),np.ones(len(by))/len(by),size=2000)@by
    ok = sample[:,0]>0
    gap_ci = np.quantile((sample[ok,4]-sample[ok,2])/sample[ok,0],[.025,.975])
    return dict(trajectory_judgments=len(rows),trajectories=len({r[2] for r in rows}),tasks=len(tasks),
                calls=[rows[0][0],rows[-1][0]],gold=int(g),unmapped_calls=sum(r[3] for r in rows),
                core=[int(jtp),int(j),round(jtp/g,4),round(jtp/j,4)],
                table=[int(ttp),int(t),round(ttp/g,4),round(ttp/t,4)],
                paired_recall_difference=[round((ttp-jtp)/g,4),*gap_ci.round(4).tolist()])


def main():
    known,flag = table()
    output = {}
    for name,(recs,preds) in inputs().items():
        rows = [row(r,p[r['traj_id']],known,flag) for p in preds for r in recs if p.get(r['traj_id']) is not None]
        rows.sort(key=lambda r:r[0])
        n=len(rows)//3
        output[name] = {'short':summary(rows[:n]),'medium':summary(rows[n:2*n]),'long':summary(rows[2*n:])}
    (HERE/'length_results.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
