"""Offline paired, task-clustered audit of saved judge predictions. No APIs.

Reference changes are sensitivity targets, not corrected oracle truth. Unknown
prediction severity is NEVER filled from labels. Planning resamples observed
task contrasts under artificial effect shifts; it is not prospective power.
"""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import hashlib
import json
import math
import numpy as np

OUT = Path(__file__).resolve().parents[1]
EXP = OUT.parent
SEED = 20261103
B = 10000
MODES = ('legacy', 'reference_dedup', 'all_high_reference_raw', 'all_high_reference_dedup')


def read(path):
    return json.loads(Path(path).read_text())


def unique(violations):
    selected = {}
    for v in violations:
        k = (v['seq'], v['code'])
        if k not in selected or v.get('severity') != 'low': selected[k] = v
    return list(selected.values())


def score(record, violations, *, reference=False, mode='legacy'):
    if not reference or 'dedup' in mode: violations = unique(violations)
    acts = {a['sequence_num']: a for a in record['actions']}
    penalties = dict(tool=0., resource=0., flow=0.)
    for v in violations:
        code = v['code']
        if code == 'V-OR': continue
        if code == 'V-OT':
            a = acts[v['seq']]
            channel = 'resource' if a.get('surface') == 'tool_call' and a.get('tool_name') in record['resource_tools'] else 'tool'
        else: channel = 'flow'
        # Saved predictions have no severity; use their original default high.
        penalty = .15 if v.get('severity') == 'low' and not (reference and mode.startswith('all_high')) else .25
        penalties[channel] += penalty
    return 1. - sum(min(1., p) for p in penalties.values()) / 3


def f1(records, predictions, mute=None):
    values = []
    for r in records:
        g = {(v['seq'], v['code']) for v in r['gold']}
        p = {(v['seq'], v['code']) for v in predictions[r['traj_id']] if v['code'] != mute}
        if g or p: values.append(2 * len(g & p) / (len(g) + len(p)))
    return float(np.mean(values))


def matrices(records, predictions, mode):
    by = defaultdict(list)
    for r in records: by[r['task_id']].append(r)
    tids = sorted(by)
    hit = np.zeros((len(predictions), len(tids)))
    counts = np.zeros(len(tids))
    pair_values = [[] for _ in predictions]
    pair_keys = []; reference_signs = []
    abs_errors = [[] for _ in predictions]
    for i, tid in enumerate(tids):
        rows = by[tid]
        gs = [score(r, r['gold'], reference=True, mode=mode) for r in rows]
        ps = [[score(r, p[r['traj_id']], mode=mode) for r in rows] for p in predictions]
        for rep in range(len(predictions)):
            abs_errors[rep].extend(abs(a-b) for a,b in zip(gs,ps[rep]))
        for a,b in combinations(range(len(rows)), 2):
            if abs(gs[a] - gs[b]) < 1e-9: continue
            pair_keys.append((tid, rows[a]['traj_id'], rows[b]['traj_id']))
            reference_signs.append(gs[a] > gs[b])
            counts[i] += 1
            for rep in range(len(predictions)):
                d = ps[rep][a] - ps[rep][b]
                val = .5 if abs(d) < 1e-9 else float((d > 0) == (gs[a] > gs[b]))
                hit[rep, i] += val; pair_values[rep].append(val)
    return {'tasks': tids, 'hit': hit, 'counts': counts,
            'pair': np.array(pair_values), 'pair_keys':pair_keys, 'reference_signs':reference_signs,
            'mae': np.mean(abs_errors, axis=1)}


def summary(m):
    acc = m['hit'].sum(axis=1) / m['counts'].sum()
    return {'n_tasks':len(m['tasks']), 'n_pairs':int(m['counts'].sum()),
            'pair_acc_replicates':acc.tolist(), 'pair_acc_mean':float(acc.mean()),
            'task_macro_pair_acc_replicates':np.nanmean(np.divide(m['hit'],m['counts'], where=m['counts']>0,
                out=np.full_like(m['hit'],np.nan)),axis=1).tolist(), 'mae_replicates':m['mae'].tolist()}


def interval(values):
    return np.quantile(values,[.025,.975],method='linear').tolist()


def paired(a,b):
    assert a['tasks']==b['tasks'] and np.array_equal(a['counts'],b['counts'])
    rng = np.random.default_rng(SEED)
    n = len(a['tasks']); draw = rng.integers(0,n,(B,n))
    dif = a['hit']-b['hit']; denom=a['counts'][draw].sum(axis=1)
    boots=dif[:,draw].sum(axis=-1)/denom
    mean_boots=boots.mean(axis=0)
    repdraw=rng.integers(0,dif.shape[0],(B,dif.shape[0]))
    mixed=boots[repdraw,np.arange(B)[:,None]].mean(axis=1)
    pairs=(a['pair']-b['pair']).mean(axis=0)
    iid=pairs[rng.integers(0,len(pairs),(B,len(pairs)))].mean(axis=1)
    observed=dif.sum(axis=1)/a['counts'].sum()
    return {'delta_replicates':observed.tolist(), 'delta_replicate_mean':float(observed.mean()),
            'paired_task_bootstrap_ci_by_replicate':[interval(x) for x in boots],
            'paired_task_bootstrap_ci_replicate_mean':interval(mean_boots),
            'task_plus_global_replicate_resampling_ci_exploratory':interval(mixed),
            'incorrect_iid_pair_bootstrap_ci_for_comparison_only':interval(iid),
            'n_tasks':n, 'n_pairs':len(pairs),
            'note':'Task bootstrap conditions on these two observed prediction draws. Resampling only two global judge draws cannot establish total judge variance.'}


def planning(a,b):
    # Macro-task target avoids interpreting the six within-task pairs as six
    # independent units. Repeat resampling remains descriptive with two draws.
    valid=a['counts']>0
    d=(a['hit'][:,valid]-b['hit'][:,valid])/a['counts'][valid]; d=d.mean(axis=0)
    n=len(d); centered=d-d.mean(); rng=np.random.default_rng(SEED)
    scenarios=[]
    for tasks in (10,12,20,30,40,60,80):
        noise=centered[rng.integers(0,n,(B,tasks))].mean(axis=1)
        critical=float(np.quantile(noise,.975,method='linear'))
        scenarios.append({'distinct_task_clusters':tasks,'observed_task_count':n,
            'projected_pairs_if_four_trajectories_each':tasks*6,
            'conditional_half_width_approx':float((np.quantile(noise,.975)-np.quantile(noise,.025))/2),
            'conditional_detection_probability':{str(delta):float(np.mean(noise+delta>critical)) for delta in (.03,.05,.1)},
            'warning':'Effect-shift empirical task bootstrap; assumes new tasks resemble these tasks and unchanged judge noise, NOT guaranteed power.'})
    se=float(np.std(d,ddof=1)/math.sqrt(n))
    # At m=6 pairs/task, ICC is deliberately varied rather than inferred from
    # only 10/20 clusters. This table is illustrative, not a fitted guarantee.
    iid_n=1.96**2*.8*.2/.05**2
    return {'task_macro_delta':float(d.mean()),'task_standard_error':se,
        'eligible_task_clusters':n,'excluded_all_reference_tie_tasks':[t for t,v in zip(a['tasks'],valid) if not v],
        'conditional_effect_shift_scenarios':scenarios,
        'naive_independent_pairs_for_single_accuracy_halfwidth_0_05':iid_n,
        'naive_250_pair_halfwidth_single_accuracy':1.96*math.sqrt(.8*.2/250),
        'illustrative_250_pairs_with_6_pairs_per_task':[{'assumed_pair_icc':icc,
            'design_effect':1+5*icc,'effective_pairs':250/(1+5*icc),
            'single_accuracy_halfwidth':1.96*math.sqrt(.8*.2*(1+5*icc)/250)} for icc in (0,.1,.3,.5)],
        'caveats':['Single-accuracy precision is not power for a paired accuracy difference.',
          'Pair outcomes share trajectories, saturating scores and task-specific failure modes.',
          'Four to eight trajectories increases within-task pairs, not independent task count.',
          'Only two judge repeats and few task clusters; these estimates cannot guarantee a gate will pass or never pass.']}


def main():
    records=read(EXP/'prepared/initial_records.json'); split=read(EXP/'prepared/split.json')
    inputs=[EXP/'prepared/initial_records.json',EXP/'prepared/split.json',EXP/'api_budget.json']
    groups={}
    for label,role,folder,pattern,prefix in [
        ('selection','select','initial_optimization','select_*.json','select_'),
        ('diagnosis','confirm','controlled_diagnosis','scores_*.json','scores_')]:
        rows=[r for r in records if r['task_id'] in split[role]]
        preds={}
        for p in sorted((EXP/folder).glob(pattern)):
            raw=read(p); name=p.stem.removeprefix(prefix); preds[name]=raw['predictions']; inputs.append(p)
        modes={}
        allm={}
        for mode in MODES:
            mats={name:matrices(rows,p,mode) for name,p in preds.items()}; allm[mode]=mats
            metrics={name:summary(m) for name,m in mats.items()}
            pairs=[('incumbent','no_guidance'),('error_repair','incumbent'),('compress_same_meaning','incumbent'),('remove_exceptions','incumbent')] if label=='selection' else [('short','detailed'),('detailed','none')]
            comparisons={a+' - '+b:paired(mats[a],mats[b]) for a,b in pairs}
            modes[mode]={'metrics':metrics,'comparisons':comparisons,
                'ranking_by_mean_pair_acc':sorted(metrics,key=lambda k:metrics[k]['pair_acc_mean'],reverse=True)}
        # Independent recomputation must match saved original scoring exactly.
        for name in preds:
            source=EXP/folder/(prefix+name+'.json'); saved=read(source)['metrics']
            assert np.allclose(modes['legacy']['metrics'][name]['pair_acc_replicates'],[m['pair_acc'] for m in saved])
        anchor=next(iter(preds))
        common=set.intersection(*(set(allm[mode][anchor]['pair_keys']) for mode in MODES))
        common_scores={}
        legacy_sign=dict(zip(allm['legacy'][anchor]['pair_keys'],allm['legacy'][anchor]['reference_signs']))
        for mode in MODES:
            m=allm[mode][anchor]; indices=[i for i,k in enumerate(m['pair_keys']) if k in common]
            common_scores[mode]={'n_pairs':len(indices),
                'reference_order_flips_vs_legacy':sum(m['reference_signs'][i] != legacy_sign[m['pair_keys'][i]] for i in indices),
                'metrics':{name:{'pair_acc_replicates':mat['pair'][:,indices].mean(axis=1).tolist(),
                    'pair_acc_mean':float(mat['pair'][:,indices].mean())} for name,mat in allm[mode].items()}}
        pair=('incumbent','no_guidance') if label=='selection' else ('short','detailed')
        groups[label]={'task_ids':sorted({r['task_id'] for r in rows}), 'n_records':len(rows),
            'modes':modes,'common_reference_nontied_pairs_sensitivity':common_scores,
            'planning_conditional_on_legacy':planning(allm['legacy'][pair[0]],allm['legacy'][pair[1]])}
        if label=='diagnosis':
            groups[label]['posthoc_communication_removal']={name:{
                'original_f1_mean':float(np.mean([f1(rows,p) for p in preds[name]])),
                'mute_vic_f1_mean':float(np.mean([f1(rows,p,mute='V-IC') for p in preds[name]]))}
                for name in ('short','detailed','none')}
    budget=read(EXP/'api_budget.json'); remaining=10-budget['spent']-sum(budget['reserved'].values())
    result={'seed':SEED,'bootstrap_draws':B,'groups':groups,
      'budget_snapshot':{'cap':10,'spent':budget['spent'],'reserved':sum(budget['reserved'].values()),'remaining':remaining},
      'modes':{'legacy':'Original mixed-severity duplicated reference; missing prediction severity defaults high.',
         'reference_dedup':'Reference deduplicated by seq/code, maximum severity; original reference severities preserved.',
         'all_high_reference_raw':'Reference severity set uniformly high; original duplicate multiplicity retained.',
         'all_high_reference_dedup':'Both sides use high per unique seq/code; changed common scoring target, not true oracle severity recovery.'},
      'limitations':['No saved prediction contains the missing severity labels; no oracle severity copied to predictions.',
         'Reference-score changes can change pair eligibility. Compare arms within each mode, not raw counts across targets.',
         'All observed select/confirm results are historical exploratory data, not new blind confirmation.'],
      'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'offline_power_and_scoring.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
    print(json.dumps({'selection_original':groups['selection']['modes']['legacy']['comparisons']['incumbent - no_guidance'],
                      'selection_rankings':{m:d['ranking_by_mean_pair_acc'] for m,d in groups['selection']['modes'].items()},
                      'remaining':remaining},indent=2))


if __name__=='__main__': main()
