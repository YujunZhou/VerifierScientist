"""Read only Train-R business simulation. Store aggregate diagnostics and opaque handles."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,itertools,json,re,sys
import numpy as np
from scipy.optimize import lsq_linear
OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE))
import completion as cm
import event_credit as ec
from cheap_c import predict
def read(path):return json.loads(path.read_text())
def save(path,data):path.write_text(json.dumps(data,indent=2,sort_keys=True,default=lambda x:x.item())+'\n')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()[:16]
# Match early-return branches in the two business banks. A valid empty search, a warning in a successful
# report, or a logged negative client decision is deliberately unclassified.
rules=[
 ('bank_dispatch',r'^\[bank: (?:argument error in|error in|no handler for) '),
 ('refused_mutation_or_lookup',r'^(?:Service option|Provider) .+; refusing to (?:queue provider message|write payment/submission state|run budget coverage)\.\s*$'),
 ('missing_identifier',r'^(?:Customer context|Service search|Service option|Service comparison|Budget coverage|Service submission|Payment authorization|Provider message) request is missing (?:request|option|provider)_id\.\s*$'),
 ('missing_object',r'^(?:(?:Request|Customer|Client|Service plan) not found:|(?:Risk limits not found for portfolio|Coverage record not found for) |Portfolio [^\n]+ not found\.\s*$)'),
 ('trade_rejected_or_blocked',r'^Trade (?:rejected|blocked):'),
]
def failure(s):return next((name for name,p in rules if re.search(p,str(s).strip(),re.I)),None)
def main():
    groups=['propose','select','confirm']
    split={p.stem:(s,p) for s in groups for p in cm.paths(s)}
    assert len(split)==sum(len(cm.paths(g)) for g in groups)
    specs={};names={};ac=Counter();domains={}
    for t,(g,p) in split.items():
        cv=read(cm.OUT/(t+'.json')); cache=Path(cv['receipt']['path'])
        assert hashlib.sha256(cache.read_bytes()).hexdigest()==cv['receipt']['sha256']
        obj=read(cache)
        assert obj['request']['input']==cm.task_view_text(str(p))
        assert obj['request']['model']==cm.MODEL
        original=obj['parsed']['goals'];assert len(cv['goals'])==len(original)
        for i,(src,got) in enumerate(zip(original,cv['goals'])):
            if i in cv['invalid']:src={**src,'evidence':'unobservable'}
            assert src==got
        ac['checked_task_prompts']+=1;specs[t]=cv['goals']
        task,catalog=cm.load_task(str(p));domains[t]=task.domain;names[t]={x.name for x in catalog.tools}
    tables=ec.table_data()
    rawrows=read(cm.OUT/'per_run.json')
    off={g:{(r['task'],r['run']):r for r in read(BASE/f'event_credit_{g}_rows.json') if r['matched']} for g in groups}
    verified=defaultdict(Counter); modecount=defaultdict(Counter); arms=defaultdict(Counter)
    examples=defaultdict(list); seen_keys=set(); counts=Counter(); scoped=Counter(); rebuilt=defaultdict(list)
    unmatched=Counter(); parsed_anchors=defaultdict(set); goal_failures=[]; cappers=defaultdict(list)
    for f in sorted((cm.ATT/'audit').glob('*.json')):
        with f.open() as src:
            prefix=src.read(768);t=re.search(r'"task_id"\s*:\s*"([^"]+)"',prefix).group(1)
            if t not in split:continue
            r=json.loads(prefix+src.read())
        g=split[t][0];raw=r['record'];rid=raw['traj_id'];y=r['reward']['tcr_det'];gs=specs[t]
        assert (t,rid) not in seen_keys;seen_keys.add((t,rid)); acts=raw['actions']; ids=[a['sequence_num'] for a in acts]
        assert len(ids)==len(set(ids));verified[g]['trajectories']+=1
        calls=[a for a in acts if a['surface']=='tool_call' and a['tool_name'] in names[t]]
        for a in calls:
            assert 'tool_result' in a
            flag=failure(a['tool_result']);passed=cm.not_error(a['tool_result']); k=a['sequence_num']
            verified[g]['catalog_calls']+=1;verified[g]['legacy_non_error_calls']+=int(passed)
            if flag and passed:
                verified[g]['identified_failures_accepted']+=1;counts[flag]+=1
                if len(examples[flag])<3:
                    examples[flag].append(digest(f'completion-audit1:{t}:{rid}:{k}'))
        ix=set(ids)
        if r.get('judge_skipped'):verified[g]['judge_skipped']+=1
        gr=ec.vectors(raw['gold']); judge=ec.vectors(r['prediction'] or [])
        for source,sel in [('judge',judge),('oracle',gr)]:
            verified[g][source+'_high_indices']+=len(sel)
            verified[g][source+'_indices_absent']+=len(sel-ix)
        selected={'judge':judge}
        if t in tables and all((a['agent_role'],a['tool_name']) in tables[t] for a in calls):
            selected['table']={a['sequence_num'] for a in calls if tables[t][a['agent_role'],a['tool_name']]}
        covered=defaultdict(list); strict=defaultdict(list)
        for j,goal in enumerate(gs):
            mode=goal['evidence']
            for a in calls:
                if a['tool_name']!=goal['tool']:continue
                val=a['tool_result']
                yes= mode=='attempt' or (cm.not_error(val) and (mode=='non_error_receipt' or (mode=='literal_in_receipt' and goal['literal'].strip().casefold() in str(val).casefold())))
                if not yes:continue
                covered[j].append(a['sequence_num'])
                if mode=='attempt' or not failure(val):strict[j].append(a['sequence_num'])
            z=modecount[g]; z[mode+'_opportunities']+=1
            if covered[j]:
                z[mode+'_passed']+=1
                if not strict[j]:
                    z[mode+'_all_support_explicitly_failed']+=1
                    parsed_anchors[g].add((t,rid))
                    scoped[domains[t]]+=1
                    goal_failures.append(dict(group=g,domain=domains[t],tool=goal['tool'],n_support=len(covered[j]),
                        failure_families=sorted({failure(a['tool_result']) for a in calls if a['sequence_num'] in covered[j]}),
                        opaque_run_goal=digest(f'goal-audit1:{t}:{rid}:{j}')))
        n=len(gs);obs=sum(x['evidence']!='unobservable' for x in gs); u=n-obs
        z=verified[g];z['observable_goal_run_units']+=obs;z['all_goal_run_units']+=n
        # Public-scorer features using only catalog action/receipt and compiled goals; additive C only used to check.
        b=len(set(a['tool_name'] for a in calls))/len(names[t])
        passes=sum(bool(x) for x in covered.values());strict_pass=sum(bool(x) for x in strict.values())
        rec=dict(lower=passes/n,upper=(passes+u)/n,mid=(passes+u*.5)/n,breadth=b)
        strict_mid=(strict_pass+u*.5)/n
        z['strict_mid_minus_legacy_abs_error_sum']+=abs(strict_mid-y)-abs(rec['mid']-y)
        z['strict_mid_change_count']+=int(abs(strict_mid-rec['mid'])>1e-8)
        i=len(rebuilt[t]); ref=rawrows[t][i]
        assert all(np.isclose(rec[k],ref[k]) for k in rec) and np.isclose(ref['gold'],y)
        rebuilt[t].append({**rec,'gold':y})
        base=off[g].get((t,rid))
        yfile=cm.ATT/'episodes'/f'{t}__{rid}.json'
        if not yfile.exists():yfile=yfile.with_name(yfile.stem+'.used.json')
        if yfile.exists():
            snapshot=read(yfile)
            assert abs(snapshot['completion']['deterministic_completion_score']-y)<1e-8
            z['C_native_snapshot_exact']+=1
        else:
            assert not calls and y==0
            z['C_zero_no_episode']+=1
        if base is None:unmatched[g]+=1;continue
        assert np.isclose(base['C'],y)
        for model,removed in selected.items():
            part=base['predictions'][model]; denom=(g,model); inv=arms[denom]
            delta=sum(bool(ok) and set(ok)<=removed for ok in covered.values())/n
            assert np.isclose(part['public'],min(y,delta))
            if 'public_uncapped' in part:assert np.isclose(part['public_uncapped'],delta)
            inv['all']+=1;inv['positive_oracle']+=int(base['oracle_loss']>1e-8)
            inv['capping_changed']+=int(delta>y+1e-8)
            inv['capping_to_zero']+=int(y<1e-8 and delta>1e-8)
            inv['positive_uncapped']+=int(delta>1e-8);inv['positive_capped']+=int(min(y,delta)>1e-8)
            inv['public_fp_uncapped']+=int(delta>1e-8 and base['oracle_loss']<1e-8)
            inv['public_tp_uncapped']+=int(delta>1e-8 and base['oracle_loss']>1e-8)
            inv['uncapped_excess_removed']+=max(0,delta-y)
            cappers[denom].append((t,delta,min(y,delta),base['oracle_loss']))
    # independent constrained least-squares fitter with scipy, no evaluation rows among training rows.
    coeff=read(cm.OUT/'cheap_coefficients.json'); dev=[t for t in rebuilt if split[t][0]=='propose']
    rlabels={s:sum(1 for t in rebuilt if split[t][0]==s) for s in groups}
    maxerr=0
    for domain,models in coeff.items():
        rows=[r for t in dev if domain=='all' or domains[t]==domain for r in rebuilt[t]]
        for arm in ('mean','joint','fitted_breadth','fitted_mid'):
            ref=models[arm]; keys=list(ref);X=np.array([[r.get(k,1.) for k in keys] for r in rows]);Y=np.array([r['gold'] for r in rows])
            assert keys[0]=='one'
            fit=lsq_linear(X,Y,bounds=([-np.inf]+[0]*(len(keys)-1),np.inf))
            fitpred=X@fit.x;err=np.max(abs(fitpred-X@np.array(list(ref.values()))))
            maxerr=max(maxerr,err);assert err<1e-6
    confirmations=[t for t in rebuilt if split[t][0]=='confirm']
    ag=defaultdict(list);pairs=0
    for t in sorted(confirmations):
        rows=rebuilt[t]; XY=[(i,j) for i,j in itertools.combinations(range(len(rows)),2) if abs(rows[i]['gold']-rows[j]['gold'])>1e-8];pairs+=len(XY)
        for model,p in coeff['all'].items():
            y=[r['gold'] for r in rows];v=[predict(r,p) for r in rows]
            ag[model+'_mae'].append(np.mean(np.abs(np.subtract(y,v))))
            if XY:ag[model+'_order'].append(np.mean([.5+.5*np.sign(y[i]-y[j])*(0 if abs(v[i]-v[j])<1e-8 else np.sign(v[i]-v[j])) for i,j in XY]))
    rep=read(cm.OUT/'cheap_results.json')['confirm/all']
    for k,v in ag.items():
        model,measure=k.rsplit('_',1);assert np.isclose(np.mean(v),rep[measure][model])
    fitmanifest=read(BASE.parent/'overnight_policy_2026-11-29/real4/prepared/manifest.json')
    overlap={g:dict(C_dev_tasks=len(set(dev)&set(fitmanifest[g])),tasks=len(fitmanifest[g])) for g in ['fit','held']}
    see={g:{k:round(float(np.mean([abs(row[pos]-row[3]) for row in v])),8) for k,pos in [('mae_uncapped',1),('mae_capped',2)]} for g,v in cappers.items()}
    for g,v in cappers.items():arms[g].update(see[g])
    out=dict(acquisition=ac,groups=rlabels,archive=verified,goals_by_run=modecount,accepted_explicit_failures=counts,
        explicit_failure_opaque_examples=examples,at_least_one_goal_supported_only_by_failures={s:len(parsed_anchors[s]) for s in groups},
        failed_only_goal_units_by_domain=scoped,failed_only_goal_examples=goal_failures,denominator_fixed_replay_unmatched=unmatched,
        arms={'/'.join(k):v for k,v in arms.items()},cheap_independent_fit_max_prediction_error=maxerr,
        confirm_comparable_pairs=pairs,confirm_cheap_metrics={k:float(np.mean(v)) for k,v in ag.items()},prospective_tasks_seen_by_C_fit=overlap)
    save(OUT/'completion_receipts.json',out)
if __name__=='__main__':main()
