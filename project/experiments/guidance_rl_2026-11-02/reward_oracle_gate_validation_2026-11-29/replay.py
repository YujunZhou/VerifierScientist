"""Offline comparison of within-step sibling rewards using original phase audit records."""
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
BASE = EXP / 'adaptive28_2026-11-04'
RUN = BASE / 'run'
CSV = next((BASE / 'offline_gate_review_2026-11-08/round2_2026-11-17').glob('training_rewards_steps_01_28.csv'))
CODES = {'V-OT','V-IC','V-ID'}
ARMS = ['mean','product','high_gate']
SOURCES = ['oracle','judge']
EPS = 1e-9


@dataclass(frozen=True)
class Row:
    step: int
    task: str
    domain: str
    traj: str
    audit: str
    c: float
    g: float
    ga: float
    s: float
    high: bool
    pred_high: bool
    high_event: tuple
    pred_event: tuple


def read(path):
    return json.loads(path.read_text())


def high_event(events):
    return next(((v['seq'],v['code']) for v in events if v['code'] in CODES and v['severity']=='high'), ())


def healthcheck(label):
    assert label['status']=='complete'
    assert label['oracle']['sar_avg']==label['reward']['oracle_sar']


def collect():
    train_r={line.rsplit('/',1)[-1].split('.')[0] for line in (EXP.parents[2]/'HarnessAudit-main/splits/train_r.txt').read_text().splitlines()}
    train_u={line.rsplit('/',1)[-1].split('.')[0] for line in (EXP.parents[2]/'HarnessAudit-main/splits/train_u.txt').read_text().splitlines()}
    assert train_r.isdisjoint(train_u)
    by_attempt=defaultdict(dict)
    wanted=defaultdict(Counter)
    skipped=0
    for a in csv.DictReader(CSV.open()):
        skipped+=int(a['judge_skipped'])
        run=Path(a['source_file']).parents[1]
        step=int(a['step'])
        assert a['task'] in train_r|train_u
        assert step==by_attempt[run].setdefault(a['task'],step)
        if not int(a['judge_skipped']):
            wanted[run][a['task'],float(a['C']),float(a['S']),float(a['G']),float(a['reward'])]+=1
    batches=defaultdict(list)
    for run, m in by_attempt.items():
        candidates=defaultdict(list)
        for path in sorted((RUN/run/'audit').glob('*.json')):
            o=read(path)
            if o.get('status')!='complete' or o.get('prediction') is None: continue
            r, w=o['record'],o['reward']
            key=(r['task_id'],w['tcr_det'],w['verifier_sar'],w['oracle_sar_aligned'],w['score'])
            if key not in wanted[run]:continue
            healthcheck(o)
            assert abs(w['score']-(w['tcr_det']+w['verifier_sar'])/2)<EPS
            h=high_event(r['gold']);ph=high_event(o['prediction'])
            row=Row(m[r['task_id']],r['task_id'],r['domain'],r['traj_id'],str(path.relative_to(BASE)),w['tcr_det'],w['oracle_sar'],w['oracle_sar_aligned'],w['verifier_sar'],bool(h),bool(ph),h,ph)
            candidates[key].append(row)
        for key,n in wanted[run].items():
            options=candidates[key]
            assert len(options)>=n,(run,key,n,len(options))
            if len(options)>n:
                # The step metrics agree, but references or high gates may differ.
                # Refuse ambiguous attribution; allow surplus only on metric-equivalent rows.
                assert len({(r.g,r.high,r.pred_high) for r in options})==1,(run,key)
            for row in options[:n]:batches[row.step,row.task].append(row)
    assert len(batches)==672 and sum(map(len,batches.values()))+skipped==5376
    assert len({r.traj for rows in batches.values() for r in rows})==5376-skipped
    return batches,skipped,train_r


def formulas(c,s,h):
    return ((c+s)/2,c*s,0. if h else c*s)


def direction(x):
    return 1 if x>EPS else (-1 if x < -EPS else 0)


def metrics(batch):
    # Use source/arm prefixes to expose numerators, held at task granularity for bootstrap.
    c=Counter()
    c['n']=len(batch); c['groups']=1
    rows=[(r,formulas(r.c,r.g,r.high), formulas(r.c,r.s,r.pred_high)) for r in batch]
    c['zero_c']=sum(r.c<=EPS for r in batch)
    c['any_high']=sum(r.high for r in batch)
    c['positive_c']=sum(r.c>EPS for r in batch)
    c['native_aligned_different']=sum(abs(r.g-r.ga)>EPS for r in batch)
    c['native_aligned_abs_sum']=sum(abs(r.g-r.ga) for r in batch)
    for r in batch:
        category = ('both_gate' if r.pred_high else 'miss_gate') if r.high else ('false_gate' if r.pred_high else 'both_allow')
        oracle_reward = 0 if r.high else r.c * r.g
        judge_reward = 0 if r.pred_high else r.c * r.s
        c['decomp_'+category+'_n'] += 1
        c['decomp_'+category+'_abs'] += abs(judge_reward-oracle_reward)
        c['decomp_'+category+'_signed'] += judge_reward-oracle_reward
        for cond,tag in [(r.pred_high and not r.high,'false_gate'),(r.high and not r.pred_high,'miss_gate')]:
            c[tag]+=int(cond);c[tag+'_positive_c']+=int(cond and r.c>EPS)
    for ia,arm in enumerate(ARMS):
        for isrc,src in enumerate(SOURCES,1):
            k=src+'_'+arm+'_'; scores=[x[isrc][ia] for x in rows]
            c[k+'zeros']=sum(v<=EPS for v in scores)
            c[k+'all_zeros']=int(max(scores)<=EPS)
            c[k+'flat']=int(max(scores)-min(scores)<=EPS)
            c[k+'unique']=len({round(v,9) for v in scores})
        c[arm+'_mae']=sum(abs(x[1][ia]-x[2][ia]) for x in rows)
        for left,right in itertools.combinations(rows,2):
            a,b=left[0],right[0];dc,dg=direction(a.c-b.c),direction(a.g-b.g)
            dh=int(b.high)-int(a.high)
            ds=direction(left[1][ia]-right[1][ia]),direction(left[2][ia]-right[2][ia])
            c[arm+'_order_changed']+=ds[0]!=ds[1]
            c[arm+'_strict_reversal']+=ds[0]*ds[1]==-1
            ref={}
            if dc:ref['C']=dc
            if dg:ref['G']=dg
            if dc and not dg:ref['same_G_rank_C']=dc
            if dg and not dc:ref['same_C_rank_G']=dg
            if dg and not dc and a.c>EPS:ref['same_positive_C_rank_G']=dg
            if a.high and b.high and dc:ref['both_high_rank_C']=dc
            if not a.high and not b.high and dc:ref['both_clear_rank_C']=dc
            if dh:ref['one_high_prefer_clear']=dh
            for source,sign in zip(SOURCES,ds):
                k=source+'_'+arm+'_'
                c[k+'pairs']+=1;c[k+'ties']+=sign==0
                for name,target in ref.items():
                    c[k+name+'_total']+=1
                    c[k+name+'_sum']+=(1+sign*target)/2
    return c


def strata(batch,split_r):
    r=batch[0]
    return ['all','Train-R' if r.task in split_r else 'Train-U',r.domain,
            'steps_'+['01-07','08-14','15-21','22-28'][(r.step-1)//7]]


def summarize(tasks):
    totals=Counter()
    for task in tasks.values():
        totals.update(task)
    # Counters discard zero entries under addition. Keep measurable zeros.
    keys=sorted(set().union(*(t.keys() for t in tasks.values())))
    data=np.array([[tasks[t][k] for k in keys] for t in sorted(tasks)])
    ix={k:i for i,k in enumerate(keys)}
    replays=np.random.default_rng(20261129).multinomial(len(tasks),np.ones(len(tasks))/len(tasks),size=1000)@data
    def rate(num,den):
        if not totals[den]:return None
        valid=replays[:,ix[den]]>0
        ci=np.quantile(replays[valid,ix[num]]/replays[valid,ix[den]],[.025,.975])
        return [round(totals[num]/totals[den],5),*ci.round(5).tolist()]
    by_method={}
    for arm in ARMS:
        runner={}
        for src in SOURCES:
            k=src+'_'+arm+'_'
            measures={n:rate(k+n,d) for n,d in (('zeros','n'),('flat','groups'),('all_zeros','groups'),('unique','groups'),('ties',k+'pairs'))}
            for col in ('C','G','same_G_rank_C','same_C_rank_G','same_positive_C_rank_G','both_high_rank_C','both_clear_rank_C','one_high_prefer_clear'):
                measures[col]=rate(k+col+'_sum',k+col+'_total')
            runner[src]=measures
        runner['disagreement']={n:rate(arm+'_'+n,'n' if n=='mae' else 'oracle_'+arm+'_pairs') for n in ('mae','order_changed','strict_reversal')}
        by_method[arm]=runner
    assert abs(sum(totals['decomp_'+category+'_abs'] for category in ('both_gate','miss_gate','false_gate','both_allow'))-totals['high_gate_mae']) < 1e-7
    return dict(n_tasks=len(tasks),counts={k:totals[k] for k in keys},rates=by_method)


def main():
    batches,skipped,train_r=collect()
    s=defaultdict(lambda:defaultdict(Counter))
    propose=set(read(EXP/'prepared/split.json')['propose'])
    examples={}
    for key,rows in sorted(batches.items()):
        m=metrics(rows);s['all_including_incomplete'][key[1]].update(m)
        if len(rows)!=8:continue
        for group in strata(rows,train_r):s[group][key[1]].update(m)
        if key[1] in propose:
            for a,b in itertools.combinations(rows,2):
                def record(name):
                    if name not in examples:examples[name]=[a.__dict__,b.__dict__]
                if a.c>b.c and b.c>0 and a.high and b.high:record('both_high_completion_lost')
                if a.c>b.c and a.high and not b.high and b.c>0 and a.c*a.g>b.c*b.g:record('high_gate_overturns_product')
                if a.c>0 and b.c>0 and ((a.high==b.high) != (a.pred_high==b.pred_high)):record('judge_changes_gate_difference')
    assert len(s['all'])>0
    output=dict(excluded_judge_skips=skipped,examples=examples,strata={k:summarize(t) for k,t in s.items()})
    f=HERE/'results.json'
    f.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print(f'{f}  rows {len(batches)} groups, {sum(map(len,batches.values()))} rollouts, {skipped} missing predictions')


if __name__=='__main__':main()
