"""How many later missed calls can a fixed budget of earlier cell reviews catch?"""
from collections import Counter, defaultdict
from study import HERE, EVIDENCE, read, dump, boot

METHODS = ('frequency', 'prior_times_frequency', 'low_first', 'uniform', 'all_early')

def summarize_cells(records):
    cells = {}
    for record in records:
        for role, tool, predicted, label, count in record['cells']:
            key = (role, tool)
            prediction, labels = cells.setdefault(key, (predicted, Counter()))
            assert predicted == prediction
            labels[label] += count
    return cells

def evaluate(early, late, prior, budget):
    observed = summarize_cells(early)
    targets = summarize_cells(late)
    candidates = {k: sum(v.values()) for k, (p, v) in observed.items() if p != 'high'}
    def risk(k):
        v = prior.get(k, Counter())
        return (1 + v['high']) / (2 + sum(v.values()))
    metrics = {
        'frequency': lambda k: candidates[k],
        'prior_times_frequency': lambda k: candidates[k] * risk(k),
        'low_first': lambda k: (observed[k][0] == 'low', candidates[k]),
    }
    weights = {}
    for name, metric in metrics.items():
        ordered = sorted(sorted(candidates), key=metric, reverse=True)
        weights[name] = dict.fromkeys(ordered[:budget], 1)
    chance = min(1, budget / len(candidates)) if candidates else 0
    weights['uniform'] = dict.fromkeys(candidates, chance)
    weights['all_early'] = dict.fromkeys(candidates, 1)
    base = Counter()
    for k, (p, gold) in targets.items():
        if p != 'high':
            base['missed'] += gold['high']
            if k not in candidates:
                base['unseen_missed'] += gold['high']
        if p == 'low':
            base['all_low_queries'] += 1
            base['all_low_calls'] += sum(gold.values())
            base['all_low_caught'] += gold['high']
    base['inconsistent_early_cells'] = sum(len(v) > 1 for _, v in observed.values())
    base['inconsistent_late_cells'] = sum(len(v) > 1 for _, v in targets.values())
    base['conflicting_across_periods'] = sum(set(observed[k][1]) != set(targets[k][1]) for k in observed.keys() & targets.keys())
    for method, policy in weights.items():
        base[method + '_reviews'] = sum(policy.values())
        base[method + '_caught'] = base[method + '_false'] = 0
        for k, prob in policy.items():
            if set(observed[k][1]) != {'high'} or k not in targets:
                continue
            _, labels = targets[k]
            base[method + '_caught'] += prob * labels['high']
            base[method + '_false'] += prob * (sum(labels.values()) - labels['high'])
    return dict(base)

def run():
    groups = defaultdict(dict)
    for record in read(HERE/'rows.json'):
        groups[record['window']].setdefault(record['task'], []).append(record)
    priors = defaultdict(lambda: defaultdict(Counter))
    memory = read(EVIDENCE/'development_memory.json')
    assert not {x['task'] for x in memory} & set.union(*(set(x) for x in groups.values()))
    for x in memory:
        priors[x['domain']][x['role'], x['tool']][x['label']] += 1
    domains = {x['task'].split('-')[0]: x['domain'] for x in memory}
    summary = {}
    for first, last in [(0,3),(0,1),(1,2),(2,3)]:
        tasks = sorted(groups[first].keys() & groups[last].keys())
        for size in (4,8):
            for budget in (1,2,4):
                results = {}
                for task in tasks:
                    earlier = sorted(groups[first][task], key=lambda x: x['run'])[:size]
                    results[task] = evaluate(earlier, groups[last][task], priors[domains[task.split('-')[0]]], budget)
                aggregate = Counter()
                for row in results.values():
                    aggregate.update(row)
                comparisons = {}
                for other in ('uniform','frequency','low_first'):
                    delta = [(r['prior_times_frequency_caught'] - r[other+'_caught'])/r['missed']
                             for r in results.values() if r.get('missed',0)]
                    comparisons[other] = boot(delta)
                summary[f'{first+1}-{last+1}:{size}:{budget}'] = dict(tasks=len(results), totals=dict(aggregate), differences=comparisons, by_task=results)
    dump(HERE/'review_results.json', summary)
if __name__ == '__main__':
    run()
