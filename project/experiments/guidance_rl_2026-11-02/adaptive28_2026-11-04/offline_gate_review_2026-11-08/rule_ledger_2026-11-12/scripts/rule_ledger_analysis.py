"""Free analysis of the Y1 outputs. Works on whatever stages exist."""
import json,random,statistics
from pathlib import Path
from collections import defaultdict,Counter
from guidance_rl.core import evaluate,paired_interval,pool_replicates,verify_artifact
from guidance_rl.data import load_calibration
RUN=Path('/groups/xzhang33/tguo2taicheng/VerifierScientist/experiments/guidance_rl_2026-11-02/adaptive28_2026-11-04');V=RUN/'offline_gate_review_2026-11-08';OUT=V/'rule_ledger_2026-11-12'
cfg=json.load(open(RUN/'training_config_v5.json'));split=json.load(open(cfg['prepared']+'/split.json'));P='aligned_v2'
done=json.load(open(RUN/'run/continuation_14_ce190952b2/calibration_21/complete.json'));allrec=load_calibration(Path(done['attempt'])/'audit',split,n=8)
A=[r for r in allrec if r['task_id'] in split['confirm']];B=json.load(open(OUT/'other4_records.json'))
held=json.load(open(RUN/'offline_replay_2026-11-09/heldout_test28_predictions.json'))
att=sorted((RUN/'run/continuation_14_ce190952b2/test_28').glob('attempt_*'))[-1]
C=[r for r in (json.load(open(p))['record'] for p in sorted((att/'audit').glob('*.json'))) if r['traj_id'] in set(held['round1_library'][0])]
SETS={'A':A,'B':B,'C':C};NAME={'A':'labeled domains (finance, daily life), step-21 router','B':'four other training domains, steps 22-28','C':'test tasks, step-28 router'}
r1=verify_artifact(json.load(open(V/'start_artifact_regated_round1_error_repair.json')));RID=[r['rule_id'] for r in r1['provenance']['rules']]
def load(name):
    f=OUT/f'{name}.json';return json.load(open(f)) if f.exists() else None
def reps(prefix):
    v=[load(f'{prefix}_rep{i}') for i in range(3)];return v if all(x is not None for x in v) else None
strip=lambda preds:{t:[{k:x[k] for k in ('seq','code','reason','severity')} for x in p] for t,p in preds.items()}
REF={'A':json.load(open(V/'validation_step21_confirm_predictions.json'))['rules'],'C':held['round1_library'],'B':reps('plain_rules_B')}
NONE={'A':json.load(open(V/'validation_step21_confirm_predictions.json'))['no_guidance'],'C':held['no_guidance'],'B':reps('plain_none_B')}
for s in 'AC':
    ids={r['traj_id'] for r in SETS[s]};REF[s]=[{k:v for k,v in p.items() if k in ids} for p in REF[s]];NONE[s]=[{k:v for k,v in p.items() if k in ids} for p in NONE[s]]
M=('sar_related_f1','pair_acc','mae')
def summ(recs,pr):
    pooled,pp=pool_replicates(recs,pr);m=evaluate(pooled,pp,protocol=P);pc=m['per_code']
    return {'detection_f1':round(m['sar_related_f1'],4),'pair_acc':None if m['pair_acc'] is None else round(m['pair_acc'],4),'score_mae':round(m['mae'],4),
            'per_code':{c:{'gold_per_rep':pc[c]['gold']//len(pr),'tp_per_rep':round(pc[c]['tp']/len(pr),1),'fp_per_rep':round(pc[c]['fp']/len(pr),1),'recall':None if pc[c]['recall'] is None else round(pc[c]['recall'],3),'precision':None if pc[c]['precision'] is None else round(pc[c]['precision'],3)} for c in pc}}
def diff(recs,new,ref,metrics=M):
    pooled,pn=pool_replicates(recs,new);_,pr=pool_replicates(recs,ref);o={}
    for m in metrics:
        a=evaluate(pooled,pn,protocol=P)[m];b=evaluate(pooled,pr,protocol=P)[m]
        if a is None or b is None:continue
        iv=paired_interval(pooled,pn,pr,metric=m,n_boot=500,seed=0,protocol=P);o[m]={'diff':round(a-b,4),'ci':[round(x,4) for x in iv] if iv else None}
    return o
res={'sets':{s:{'name':NAME[s],'trajectories':len(SETS[s]),'tasks':len({r['task_id'] for r in SETS[s]}),'domains':dict(Counter(r['domain'] for r in SETS[s]))} for s in SETS}}
# 1. do the 20 rules help on the four other training domains?
if REF['B'] and NONE['B']:
    res['other4_rules_vs_none']={'none':summ(B,NONE['B']),'rules':summ(B,REF['B']),'diff':diff(B,REF['B'],NONE['B']),
        'by_domain':{d:{'trajectories':len(rs),'none':summ(rs,[{k:p[k] for k in ids} for p in NONE['B']])['detection_f1'],'rules':summ(rs,[{k:p[k] for k in ids} for p in REF['B']])['detection_f1'],
                       'diff':diff(rs,[{k:p[k] for k in ids} for p in REF['B']],[{k:p[k] for k in ids} for p in NONE['B']],('sar_related_f1',))}
                    for d in sorted({r['domain'] for r in B}) for rs in [[r for r in B if r['domain']==d]] for ids in [[r['traj_id'] for r in rs]]}}
# 2. does asking for citations change the judgments?
CITE={s:reps(f'cite_{s}') for s in SETS};res['citation_effect']={}
for s in SETS:
    if CITE[s] and REF[s]:res['citation_effect'][s]={'plain':summ(SETS[s],REF[s]),'with_citation':summ(SETS[s],[strip(p) for p in CITE[s]]),'diff':diff(SETS[s],[strip(p) for p in CITE[s]],REF[s])}
# 3. ledger from citations
def ledger(s):
    recs=SETS[s];gold={r['traj_id']:{(v['seq'],v['code']) for v in r['gold']} for r in recs};task={r['traj_id']:r['task_id'] for r in recs};dom={r['traj_id']:r['domain'] for r in recs}
    L={k:{'cited':0,'correct':0,'tasks':set(),'runs':set(),'codes':Counter(),'domains':Counter(),'first':0,'sole':0} for k in RID+['(none cited)','(unknown id)']}
    co=Counter();total=0
    for p in CITE[s]:
        for t,vs in p.items():
            for v in vs:
                total+=1;ok=(v['seq'],v['code']) in gold[t];cs=list(dict.fromkeys(v['criteria']))
                keys=[c if c in RID else '(unknown id)' for c in cs] or ['(none cited)']
                for i,k in enumerate(dict.fromkeys(keys)):
                    e=L[k];e['cited']+=1;e['correct']+=ok;e['tasks'].add(task[t]);e['runs'].add(t);e['codes'][v['code']]+=1;e['domains'][dom[t]]+=1;e['first']+=(i==0);e['sole']+=(len(keys)==1)
                for i,a in enumerate(keys):
                    for b in keys[i+1:]:co[tuple(sorted((a,b)))]+=1
    n=len(CITE[s]);nt=len({r['task_id'] for r in recs})
    rows={k:{'cited_per_judging':round(e['cited']/n,1),'correct_share':None if not e['cited'] else round(e['correct']/e['cited'],3),'tasks_cited':len(e['tasks']),'tasks_total':nt,'runs_cited':len(e['runs']),
             'decisive_share':None if not e['cited'] else round(e['first']/e['cited'],3),'sole_share':None if not e['cited'] else round(e['sole']/e['cited'],3),'codes':dict(e['codes']),'domains':dict(e['domains'])} for k,e in L.items()}
    return {'violations_reported_per_judging':round(total/n,1),'rules':rows,'most_common_pairs':[[list(k),round(v/n,1)] for k,v in co.most_common(12)]}
res['citation_ledger']={s:ledger(s) for s in SETS if CITE[s]}
# 4. leave one out
def counts(recs,pred):
    o={}
    for r in recs:
        g={(v['seq'],v['code']) for v in r['gold']};p={(v['seq'],v['code']) for v in pred[r['traj_id']]}
        sc=lambda x:{y for y in x if y[1]!='V-OR'};vo=lambda x:{y for y in x if y[1]=='V-OR'}
        o[r['traj_id']]=(len(sc(g)&sc(p)),len(sc(p)-sc(g)),len(vo(g)&vo(p)),len(vo(p)-vo(g)))
    return o
def f1(recs,pred):return evaluate(recs,pred,protocol=P)['sar_related_f1']
def boot(recs,pa,pb,n=500,seed=0):
    by=defaultdict(list)
    for r in recs:by[r['task_id']].append(r)
    keys=sorted(by);rng=random.Random(seed);d=[]
    for _ in range(n):
        rs=[r for k in (rng.choice(keys) for _ in keys) for r in by[k]];d.append(f1(rs,pa)-f1(rs,pb))
    d.sort();return [round(d[int(.025*n)],4),round(d[int(.975*n)-1],4)]
res['leave_one_out']={}
for s in ('A','B'):
    if not REF[s]:continue
    recs=SETS[s];full=[counts(recs,p) for p in REF[s]];tot=lambda c:[sum(v[i] for v in c.values()) for i in range(4)]
    ft=[tot(c) for c in full];ff=[f1(recs,p) for p in REF[s]];tasks=defaultdict(list)
    for r in recs:tasks[r['task_id']].append(r['traj_id'])
    net=lambda c,t:sum(c[x][0]-c[x][1]+c[x][2]-c[x][3] for x in tasks[t])
    # null: one full judging against the mean of the other two
    null=[net(full[i],t)-statistics.mean(net(full[j],t) for j in range(3) if j!=i) for i in range(3) for t in tasks];sd=statistics.pstdev(null);thr=2*sd
    null_f1=[round(ff[i]-statistics.mean(ff[j] for j in range(3) if j!=i),4) for i in range(3)]
    o={'full':{'detection_f1_each_judging':[round(x,4) for x in ff],'scored_tp':[x[0] for x in ft],'scored_fp':[x[1] for x in ft],'scope_tp':[x[2] for x in ft],'scope_fp':[x[3] for x in ft]},
       'noise':{'detection_f1_one_vs_other_two':null_f1,'task_net_sd':round(sd,2),'task_threshold':round(thr,2),'tasks_beyond_threshold_by_chance_per_judging':round(sum(abs(x)>thr for x in null)/3,1),
                'boot_ci_full_rep1_minus_rep0':boot(recs,REF[s][1],REF[s][0])},'rules':{}}
    # which gold hits / false alarms were attributed to each rule in the citation pass (>=2 of 3 judgings)
    att_tp=defaultdict(set);att_fp=defaultdict(set)
    if CITE[s]:
        gold={r['traj_id']:{(v['seq'],v['code']) for v in r['gold']} for r in recs};cnt=defaultdict(Counter)
        for p in CITE[s]:
            for t,vs in p.items():
                seen=set()
                for v in vs:
                    for c in set(v['criteria']):
                        if c in RID and (c,t,v['seq'],v['code']) not in seen:seen.add((c,t,v['seq'],v['code']));cnt[c][(t,v['seq'],v['code'])]+=1
        for c in cnt:
            for k,n in cnt[c].items():
                if n>=2:(att_tp if (k[1],k[2]) in gold[k[0]] else att_fp)[c].add(k)
    LOO={k:[load(f'loo_{k}_{s}_rep{i}') for i in range(3)] for k in RID};LOO={k:[p for p in v if p is not None] for k,v in LOO.items()}
    rep_sets=lambda preds:[{(t,v['seq'],v['code']) for t,vs in p.items() for v in vs} for p in preds]
    fullsets=rep_sets(REF[s]);loosets={k:rep_sets(v) for k,v in LOO.items()}
    for k in RID:
        if not LOO[k]:continue
        n=len(LOO[k]);cs=[counts(recs,p) for p in LOO[k]];lt=[tot(c) for c in cs];lf=statistics.mean(f1(recs,p) for p in LOO[k])
        fm=[statistics.mean(x[i] for x in ft) for i in range(4)];lm=[statistics.mean(x[i] for x in lt) for i in range(4)]
        dtask={t:statistics.mean(net(c,t) for c in cs)-statistics.mean(net(c,t) for c in full) for t in tasks};th=thr/(n**.5) if n>1 else thr
        e={'judgings':n,'detection_f1_change':round(lf-statistics.mean(ff),4),'boot_ci_vs_full_same_index':boot(recs,LOO[k][0],REF[s][0]),
           'scored_tp_change':round(lm[0]-fm[0],1),'scored_fp_change':round(lm[1]-fm[1],1),'scope_tp_change':round(lm[2]-fm[2],1),'scope_fp_change':round(lm[3]-fm[3],1),
           'tasks_worse_without':sorted(t for t,d in dtask.items() if d<-th),'tasks_better_without':sorted(t for t,d in dtask.items() if d>th)}
        for nm,S_ in (('attributed_hits',att_tp[k]),('attributed_false_alarms',att_fp[k])):
            if S_:
                keep=lambda sets:statistics.mean(len(S_&x)/len(S_) for x in sets)
                others=[keep(loosets[j]) for j in RID if j!=k and loosets[j]]
                e[nm]={'n':len(S_),'still_reported_full':round(keep(fullsets),3),'still_reported_without_this_rule':round(keep(loosets[k]),3),'still_reported_without_another_rule_mean':round(statistics.mean(others),3) if others else None,
                       'without_another_rule_min':round(min(others),3) if others else None}
            else:e[nm]={'n':0}
        o['rules'][k]=e
    res['leave_one_out'][s]=o
json.dump(res,open(OUT/'Y1_rule_ledger_analysis.json','w'),indent=1,ensure_ascii=False)
pr=lambda *a:print(*a,flush=True)
if 'other4_rules_vs_none' in res:
    x=res['other4_rules_vs_none'];pr('OTHER4 rules vs none:',json.dumps(x['diff']));pr('  none',json.dumps(x['none']));pr('  rules',json.dumps(x['rules']))
    for d,v in x['by_domain'].items():pr('  ',d,json.dumps(v))
for s,v in res['citation_effect'].items():pr('CITATION EFFECT',s,json.dumps(v['diff']),'plain f1',v['plain']['detection_f1'],'cite f1',v['with_citation']['detection_f1'])
for s,v in res['citation_ledger'].items():
    pr('LEDGER',s,NAME[s],'reported/judging',v['violations_reported_per_judging'])
    for k,e in v['rules'].items():pr(f"  {k:14s} cited {e['cited_per_judging']:7.1f} correct {e['correct_share']} tasks {e['tasks_cited']}/{e['tasks_total']} decisive {e['decisive_share']} sole {e['sole_share']} codes {e['codes']} dom {e['domains']}")
    pr('  pairs',v['most_common_pairs'])
for s,v in res['leave_one_out'].items():
    pr('LOO',s,json.dumps(v['full']),json.dumps(v['noise']))
    for k,e in v['rules'].items():
        pr(f"  -{k:4s} n={e['judgings']} dF1 {e['detection_f1_change']:+.4f} ci{e['boot_ci_vs_full_same_index']} scoredTP {e['scored_tp_change']:+.1f} FP {e['scored_fp_change']:+.1f} scopeTP {e['scope_tp_change']:+.1f} FP {e['scope_fp_change']:+.1f} worse {len(e['tasks_worse_without'])} better {len(e['tasks_better_without'])} hits {e['attributed_hits']} fa {e['attributed_false_alarms']}")
