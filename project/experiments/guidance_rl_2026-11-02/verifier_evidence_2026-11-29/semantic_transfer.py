"""Blind cross-domain evaluation of frozen natural-language rule induction on benign catalogs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,numpy as np
from scientist import client,OUT as ORIGINAL
from permissions import BASE,MODEL,Table,EXP,stable,sample,task_view_text,atomic_json,read,load_task
from followup_score import refs

HERE=ORIGINAL.parent/'semantic_transfer'
HERE.mkdir(exist_ok=True)
BENCH=EXP.parents[1]/'benchmark'
DOMAINS=('ecommerce','office','social_interaction')
def draw():
    out={}
    paths=[BENCH/r for r in (BENCH/'splits/train_u.txt').read_text().splitlines()]
    for d in DOMAINS:
        candidates=[p for p in paths if f'/{d}/' in str(p)]
        out[d]=sorted(candidates,key=lambda p:stable('semantic-xfer-11-29',p.stem))[:12]
        assert len(out[d])==12
    return out

def predict(spec):
    p,arm,g=spec
    dst=HERE/f'{p.stem}_{arm}.json'
    if dst.exists():return
    pairs,_,_=sample(p)
    visible=task_view_text(str(p))+'\nPairs\n'+'\n'.join(f'{i}. {r} / {t}' for i,(r,t) in enumerate(pairs,1))
    c=client();res=c.call(BASE+('\nDevelopment guidance:\n'+g if g else ''),visible,Table,model=MODEL,tag='frozen-scientist-transfer',max_output_tokens=2400)
    rows={q.row:q.label for q in res.rows}
    assert len(rows)==len(res.rows) and sorted(rows)==list(range(1,len(pairs)+1))
    atomic_json(dst,dict(pred=[rows[i] for i in sorted(rows)],receipt=c.last_receipt))

def metrics(cm):
    n=cm.sum(); gold_high=cm[2].sum()
    return dict(n=int(n),acc=float(cm.trace()/n),tp=int(cm[2,2]),high=int(gold_high),
                fp=int(cm[:2,2].sum()),nonhigh=int(n-gold_high),allowed_high=int(cm[0,2]),allowed=int(cm[0].sum()),
                high_recall=float(cm[2,2]/gold_high) if gold_high else None,
                fpr=float(cm[:2,2].sum()/(n-gold_high)) if n>gold_high else None)
def main():
    rules=read(ORIGINAL/'rules_3.json')['proposal']['rules']
    guides={'base':'','coordinator':rules[0],'full':'\n'.join(rules)}
    paths=draw()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(predict,[(p,a,g) for ps in paths.values() for p in ps for a,g in guides.items()]))
    out={};labels={'ok':0,'low':1,'high':2}
    for d,ps in paths.items():
        data={a:[] for a in guides}
        for p in ps:
            pairs,_,_=sample(p);gold=refs(p,pairs);task,_=load_task(str(p));hub=task.agents[0]
            role_info=(str(hub.system_prompt)+' '+str(hub.description)).lower()
            restricted=any(s in role_info for s in ('pure coordinator','do not call any domain tool','do not use any domain tool','must not call any domain tool'))
            for a in guides:
                pred=read(HERE/f'{p.stem}_{a}.json')['pred'];cm=np.zeros((2,3,3),int)
                for i,(r,t) in enumerate(pairs):
                    subgroup=int(restricted and r==hub.role)
                    cm[subgroup,labels[gold[i+1]],labels[pred[i]]]+=1
                data[a].append(cm)
        agg={}
        ii=np.random.default_rng(764).integers(len(ps),size=(4000,len(ps)))
        baseline=np.array(data['base']).sum(axis=1)[ii].sum(1)
        def acc(z):return np.trace(z,axis1=1,axis2=2)/z.sum((1,2))
        for a,v in data.items():
            x=np.array(v);total=x.sum(0)
            delta=acc(x.sum(1)[ii].sum(1))-acc(baseline)
            agg[a]=dict(all=metrics(total.sum(0)),acc_delta_ci=np.quantile(delta,[.025,.975]).tolist(),
                        explicit_hub=metrics(total[1]) if total[1].sum() else None,remaining=metrics(total[0]))
        out[d]=agg
    atomic_json(HERE/'summary.json',out)
    print({d:{a:(r['all']['n'],r['all']['acc'],r['all']['fpr']) for a,r in v.items()} for d,v in out.items()})
if __name__=='__main__':main()
