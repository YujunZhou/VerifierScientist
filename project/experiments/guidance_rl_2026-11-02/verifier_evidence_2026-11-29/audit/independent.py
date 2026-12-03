"""Cross-check observed predictions, public features and counterfactuals; never request a model."""
from collections import Counter,defaultdict
from hashlib import sha256
import itertools,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import acquisition as ac
import credit,transfer
from permissions import sample, paths, prompt, BASE, UPDATE, MODEL


def read(p):return json.loads(p.read_text())
def save(name,obj):(HERE/name).write_text(json.dumps(obj,indent=2,sort_keys=True,default=lambda x:x.item())+'\n')


def cached(path):
    obj=read(path);rec=obj['receipt'];p=Path(rec['path'])
    assert sha256(p.read_bytes()).hexdigest()==rec['sha256']
    body=read(p);return obj,body['request'],body['parsed']


def repeats(out):
    root=ROOT.parent/'overnight_study_2026-11-29/predictions'
    counts=Counter();dist=defaultdict(Counter)
    for arm,instruction in [('base',BASE),('updated',UPDATE)]:
        for p in paths('confirm'):
            natural=[];base_text=None;receipt_files=[]
            for variant in ('original','rep1','rep2','grant','deny'):
                saved,req,parsed=cached(root/f'{p.stem}_{arm}_{variant}.json')
                visible,pairs=prompt(p,variant)
                assert req['instructions']==instruction and req['input']==visible+'\n## Pairs\n'+pairs
                assert req['model']==MODEL
                assert req['salt']==(variant if variant.startswith('rep') else '')
                assert sorted(parsed['rows'],key=lambda v:v['row'])==sorted(saved['rows'],key=lambda v:v['row'])
                if variant in ('original','rep1','rep2'):
                    if base_text is None:base_text=req['input']
                    assert req['input']==base_text
                    natural.append([r['label'] for r in sorted(parsed['rows'],key=lambda v:v['row'])])
                    receipt_files.append(saved['receipt']['path'])
                counts['receipts']+=1
            assert len(set(receipt_files))==3
            c=dist[arm];c['tasks']+=1
            for y in zip(*natural):
                c['cells']+=1;c['same_3']+=len(set(y))==1;c['three_way_tie']+=len(set(y))==3
    out['repeated']={'counts':counts,'by_arm':dist}


def acq(out):
    ds=np.load(ROOT/'catalog.npz');g,p,grp,dm,di=[ds[k] for k in ('gold','pred','group','domain','dis')]
    targets=np.where(grp!='propose')[0];domains=sorted(set(dm))
    present=[(p[(grp=='propose')&(dm==z)]>=0).any(0) for z in domains]
    raw=read(ROOT/'acquisition_results.json')
    negative=np.array(raw['per_target']['coverage4'])-np.array(raw['per_target']['coverage_shuffled4'])
    boots=negative[np.random.default_rng(505).integers(len(negative),size=(4000,len(negative)))].sum(1)
    save('acquisition_matched_negative.json',{key:[negative[:,j].sum(),*np.quantile(boots[:,j],[.025,.975])]
         for j,key in enumerate(raw['columns']) if key in ('corrected','wrong_up','delta_correct')})
    detail={}
    for method in ('coverage','random','disagree'):
        samples=[]
        for seed in range(100):
            rng=np.random.default_rng(seed);stats=np.zeros((len(targets),3))
            for dom in domains:
                eligible=np.where((grp=='propose')&(dm==dom))[0]
                choose=ac.choose(eligible,method,4,rng,p>=0,di)
                history=g[choose]; eligible_col=((history==2).sum(0)>=2)&~((history==0)|(history==1)).any(0)
                ii=np.where(dm[targets]==dom)[0]; these=targets[ii]; mask=(p[these]==1)&eligible_col
                for j,s in enumerate((2,1,0)):stats[ii,j]=((g[these]==s)&mask).sum(1)
            samples.append(stats)
        mat=np.mean(samples,0)
        saved=np.array(raw['per_target'][method+'4'])
        assert np.allclose(mat[:,0],saved[:,1]) and np.allclose(mat[:,1]+mat[:,2],saved[:,2])
        assert np.allclose(mat[:,0]-mat[:,1],saved[:,-1])
        totals=mat.sum(0);detail[method]=dict(zip(('fixed_high','wrong_low','wrong_allowed'),totals))
    out['acquisition']={'unique_cross_domain_pairs_shared':int((present[0]&present[1]).sum()),'target_tasks':len(targets),
        'target_cells':int((g[targets]>=0).sum()),'original_missed_high':int(((g[targets]==2)&(p[targets]!=2)).sum()),'k4':detail}


def xfer(out):
    inputs=transfer.get_inputs();hist,types,ref=transfer.fit(inputs)
    all_tasks={s:{p.stem for p in transfer.permitted_paths(s)} for s in ('propose','select','confirm','train_u')}
    assert sum(map(len,all_tasks.values()))==len(set.union(*all_tasks.values()))
    totals={}
    for group in all_tasks:
        doms=defaultdict(Counter)
        for p,dom,rows in transfer.tasks(group,inputs):
            c=doms[dom];c['tasks']+=1
            preds=transfer.predictions(rows,hist,types,ref)
            for (key,v),q in zip(rows,preds):
                c['cells']+=1;c['exact_key_seen']+=key in hist;c['type_seen']+=v in types
                for arm in ('memory','structural','conf65','conf80'):c[arm+'_changed']+=q[arm]!=q['base']
        totals[group]={'eligible':len(all_tasks[group]),'domains':doms}
    out['transfer_support']=totals


def credit_checks(out):
    base=credit.base
    tasks=base.contexts()
    raw_n=len(tasks)
    for t in tasks:t['split']='fit'
    ok=base.attach_prediction_tables(tasks);ts=sorted((t for t in tasks if t['tid'] in ok),key=lambda t:base.digest('soft-fold:'+t['tid']))
    base.setup(ts);folds=[ts[i::3] for i in range(3)]
    counts=Counter();projections=defaultdict(list)
    for cal,fit,held in itertools.permutations(range(3)):
        lookup,_=base.make_tables(folds[held],folds[cal])
        # Perturb only reference severities on held tasks; normal soft/hard inputs must be invariant.
        saved=[t['severity'].copy() for t in folds[held]]
        for t in folds[held]:t['severity']=(t['severity']+1)%3
        altered,_=base.make_tables(folds[held],folds[cal])
        for t,truth in zip(folds[held],saved):
            for k in ('gradual','soft','shuffled'):assert np.array_equal(lookup[t['tid']][k],altered[t['tid']][k])
            assert not np.array_equal(lookup[t['tid']]['oracle'],altered[t['tid']]['oracle'])
            t['severity']=truth
            for j,item in enumerate(t['items']):
                n=len(item['options']);prior=lookup[t['tid']]['soft'][j,:n]
                yy=truth[j,:n];h=(yy==2).astype(float)
                for include_skip in (False,True):
                    observed=[]
                    for low in (0,.15):
                        u=1.-low*prior[:,1]-prior[:,2]
                        risk=h
                        if include_skip:u=np.r_[u,0.];risk=np.r_[h,0.]
                        n_actions=len(u)
                        direct=((u-u.mean())@(risk-risk.mean()))/n_actions**2
                        eps=1e-4;g=(u-u.mean())/n_actions
                        after=np.exp(eps*g);before=np.exp(-eps*g)
                        numerical=(after@risk/after.sum()-before@risk/before.sum())/(2*eps)
                        assert np.isclose(direct,numerical,atol=1e-10)
                        observed.append(direct)
                    projections[t['tid'],str(include_skip)].append(observed[0]-observed[1])
    for t in ts:
        for item in t['items']:counts['roles_for_items']+=len(item['options'])
        counts['single_item_tasks']+=len(t['items'])==1
        counts['max_item_rotations']+=len(t['items'])*2
    out['credit']={'eligible_after_bank_checkpoint_selection':raw_n,'available_tasks':len(ts),'folds':[[t['tid'] for t in f] for f in folds],
       'item_counts':dict(Counter(len(t['items']) for t in ts)),'counts':counts,'held_label_perturbation_invariant':True,
       'uniform_exact_low_gradient_delta_soft':{'conditioned_active':float(np.mean([np.mean(v) for (_,b),v in projections.items() if b=='False'])),
           'including_skip':float(np.mean([np.mean(v) for (_,b),v in projections.items() if b=='True']))}}


if __name__=='__main__':
    out={}; repeats(out);acq(out);xfer(out);credit_checks(out);save('independent_checks.json',out)
