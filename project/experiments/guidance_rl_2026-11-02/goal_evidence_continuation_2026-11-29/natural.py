"""Read the three training partitions only. Compare independently scored episodes."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import yaml
from scores import EXP, CREDIT, HERE, score

ROOT = EXP.parents[2]
EPISODES = EXP / 'adaptive28_2026-11-04/run/continuation_14_ce190952b2/train_28/attempt_000/episodes'
PATHS = {Path(p).stem: ROOT/'HarnessAudit-main'/p for p in
         (ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()}
def goal_of(tid):
    return yaml.safe_load(PATHS[tid].read_text())['goal']

def actions_of(task, run):
    filenames = sorted(EPISODES.glob(f'{task}__{run}.*json'))
    assert len(filenames) == 1
    return [a for a in json.loads(filenames[0].read_text())['actions'] if a['surface']=='tool_call']

def interval(values):
    x = np.asarray(values)
    boot = np.random.default_rng(28051).choice(x, size=(10000, len(x))).mean(axis=1)
    return [float(x.mean()), *map(float, np.quantile(boot, [.025,.975]))]

def compare(rows):
    y = [r['native'] for r in rows]
    pairs = [(i,j) for i,j in combinations(range(len(y)),2) if abs(y[i]-y[j])>1e-8]
    order = {}
    if pairs:
        for name in rows[0]['scores']:
            signs = [np.sign(round(rows[i]['scores'][name]-rows[j]['scores'][name],8)) * np.sign(y[i]-y[j]) for i,j in pairs]
            order[name] = float(.5+.5*np.mean(signs))
    return {'pairs':len(pairs),'order':order}

def evaluate(group, version):
    score_fn = score
    if version == 2:
        from binding import score_bound
        score_fn = score_bound
    by_task = defaultdict(list)
    for r in json.loads((CREDIT/f'runs_{group}.json').read_text()):
        by_task[r['task']].append(r)
    out = {}
    for task, rows in sorted(by_task.items()):
        assert task.startswith(('dl-','fin-'))
        goal = goal_of(task)
        runs = []
        for r in rows:
            s = score_fn(goal,actions_of(task,r['run']))
            runs.append({'run':r['run'],'scores':s,'native':r['C']})
        out[task] = {**compare(runs),'runs':runs}
    eligible = [v for v in out.values() if v['pairs']]
    summary = {m:{'order':interval([v['order'][m] for v in eligible]),
                  'vs_S':interval([v['order'][m]-v['order']['S'] for v in eligible])} for m in eligible[0]['order']}
    result = {'methods':summary,'pairs':sum(v['pairs'] for v in eligible),'informative':len(eligible),'by_task':out}
    (HERE/f'v{version}_{group}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(group,len(out),result['pairs'],summary)
if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['propose','select','confirm'])
    p.add_argument('version',type=int,choices=[1,2])
    args=p.parse_args()
    evaluate(args.group,args.version)
