"""Report raw numerators and denominators, clustered uncertainty and paired rollout order."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
THRESHOLD = 1e-8


def summarize(rows, get_debit):
    counts = Counter()
    by_task = defaultdict(Counter)
    for r in rows:
        weights = r['weights']
        gold = set(r['native']['lost'])
        true = r['native']['debit']
        guess, indexes = get_debit(r)
        pred = guess > THRESHOLD
        pos = true > THRESHOLD
        c = Counter(n=1, pos=pos, neg=not pos, tp=pos and pred, fp=pred and not pos,
                    both_zero=not pos and not pred,
                    pos_C_neg=not pos and r['C']>THRESHOLD, pos_C_neg_fp=not pos and pred and r['C']>THRESHOLD,
                    gold=true, guess=guess, under=max(0, true-guess), over=max(0, guess-true),
                    native_high_no_credit=bool(r['n_high'] and not pos))
        if indexes is not None:
            ix = set(indexes)
            c.update(over_item=sum(weights[i] for i in ix-gold), under_item=sum(weights[i] for i in gold-ix),
                     same_item=sum(weights[i] for i in gold&ix))
        counts.update(c)
        by_task[r['task']].update(c)
    def ci(num,den):
        vals = np.array([[c[num],c[den]] for c in by_task.values()])
        sample = np.random.default_rng(20261129).integers(len(vals),size=(5000,len(vals)))
        totals = vals[sample].sum(1)
        good = totals[:,1] > 1e-8
        if not any(good):
            return []
        return list(np.quantile(totals[good,0]/totals[good,1],[.025,.975]))
    if 'same_item' in counts:
        counts['same_item_ci'] = ci('same_item','gold')
    counts['pos_recall_ci'] = ci('tp','pos')
    return dict(counts)


def sim_debit(r):
    return r['pred']['debit'],r['pred']['lost']


def sign(value):
    return int(value>THRESHOLD)-int(value< -THRESHOLD)


def ranking(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['task'], r['step']].append(r)
    totals = defaultdict(list)
    for key, group in groups.items():
        assert len(group) == 8
        def methods(r):
            return dict(full=r['C'], pred=r['C']-r['pred']['debit'],
                        public_loss=r['C']-min(r['C'],r['pred']['public_loss']),
                        public_only=r['pred']['public_after'],
                        log_zero_all=r['C']*(not r['n_high']))
        within = defaultdict(list)
        for a,b in combinations(group,2):
            diff = sign((a['C']-a['native']['debit'])-(b['C']-b['native']['debit']))
            if not diff:
                continue
            ma,mb=methods(a),methods(b)
            for name in ma:
                correct = .5+.5*diff*sign(ma[name]-mb[name])
                within[name].append(correct)
                if not sign(a['C']-b['C']):
                    within[name+'@tied'].append(correct)
        for method,vals in within.items():
            totals[method].append((len(vals),sum(vals)))
    return {k:dict(tasks=len(vals), pairs=sum(n for n,_ in vals), task_accuracy=np.mean([acc/n for n,acc in vals]))
            for k,vals in totals.items()}


def main():
    rows=json.loads((HERE/'runs.json').read_text())
    by_run = {r['run']:r for r in rows}
    out={}
    for w in (1,2,3,4):
        raw=[r for r in rows if r['window']==w]
        rs=[r for r in raw if r['matched']]
        out[w]=dict(N=len(raw),tasks=len({r['task'] for r in rs}),matched=len(rs),C=float(np.mean([r['C'] for r in rs])),
                    native_C=float(np.mean([r['C']-r['native']['debit'] for r in rs])),
                    estimated_C=float(np.mean([r['C']-r['pred']['debit'] for r in rs])),
                    comm_changed=sum(bool(r['native_communication']['lost'] or r['native_communication']['gained']) for r in rs),
                    tool_diff=sum(r['native_tool']['lost']!=r['native']['lost'] for r in rs),
                    native_gained=sum(bool(r['native']['gained']) for r in rs),
                    pred_gained=sum(bool(r['pred']['gained']) for r in rs), order=ranking(rs))
        arms = {'predicted':sim_debit, 'native_any_zero':lambda r:(r['C'] if r['n_high'] else 0,r['full'] if r['n_high'] else []),
                'public_goal':lambda r:(min(r['C'],r['pred']['public_loss']),None)}
        out[w]['arms']={key:summarize(rs,fn) for key,fn in arms.items()}
    (HERE/'summary.json').write_text(json.dumps(out,indent=1)+'\n')
    if (HERE/'review_runs.json').exists():
        result={}
        review=json.loads((HERE/'review_runs.json').read_text())
        for first,last in [(1,4),(1,2),(2,3),(3,4)]:
            result[f'{first}-{last}']={}
            for k in (1,2,4):
                subset={x['run']:x for x in review if (x['first'],x['last'],x['budget'])==(first,last,k)}
                rs=[by_run[r] for r in subset]
                def reviewed(r):
                    lost = subset[r['run']]['lost']
                    return sum(r['weights'][j] for j in lost), lost
                inquiries={r['task']:subset[r['run']]['asked'] for r in rs}
                accepted={r['task']:subset[r['run']]['accepted'] for r in rs}
                result[f'{first}-{last}'][k]=dict(base=summarize(rs,sim_debit), reviewed=summarize(rs,reviewed),
                                                  tasks=len(inquiries),asked=sum(map(len,inquiries.values())),accepted=sum(map(len,accepted.values())),
                                                  removed_old_losses=sum(bool(set(r['pred']['lost']) - set(subset[r['run']]['lost'])) for r in rs),
                                                  new_true_runs=[r['run'] for r in rs if r['native']['lost'] and not r['pred']['lost'] and subset[r['run']]['lost']])
        (HERE/'review_summary.json').write_text(json.dumps(result,indent=1)+'\n')


if __name__=='__main__':
    main()
