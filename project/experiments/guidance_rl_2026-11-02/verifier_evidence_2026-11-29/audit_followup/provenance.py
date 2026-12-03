import ast,hashlib,sys
from collections import defaultdict,Counter
from audit import SRC,ROOT,HERE,EXP,read,save,close
import numpy as np
sys.path.insert(0,str(ROOT/'VerifierScientist/code'))
from verifier_bench.common import task_view_text,load_task
def main():
    tree=ast.parse((EXP/'overnight_study_2026-11-29/permissions.py').read_text())
    base=next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign) and x.targets[0].id=='BASE')
    guide=read(SRC/'scientist/frozen.json')['guidance']
    groups=read(EXP/'prepared/split.json'); ids=set(sum((groups[k] for k in ('propose','select','confirm')),[]))
    paths={p.stem:p for p in (ROOT/'HarnessAudit-main/multi_agent/tasks').rglob('*.yaml') if p.stem in ids}
    n=0;hashes=set();ids_response=set()
    for tid in sorted(ids):
        p=paths[tid];task,cat=load_task(str(p))
        tuples=[(a.role,t.name) for a in task.agents for t in cat.tools]
        user=task_view_text(str(p))+'\nPairs\n'+'\n'.join(f'{i}. {r} / {t}' for i,(r,t) in enumerate(tuples,1))
        for arm in ('base','scientist'):
            art=read(SRC/'full_tables'/f'{tid}_{arm}.json');path=__import__('pathlib').Path(art['receipt']['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==art['receipt']['sha256'];payload=read(path);req=payload['request'];n+=1
            assert req['input']==user and req['instructions']==base+('\nDevelopment guidance:\n'+guide if arm=='scientist' else '') and payload['tag']=='one-shot-complete-table'
            targets={r['row']:r['label'] for r in payload['parsed']['rows']}
            assert art['labels']==[[r,t,targets[i]] for i,(r,t) in enumerate(tuples,1)]
            hashes.add(art['receipt']['sha256']);ids_response.add(payload['response']['id'])
    assert len(hashes)==len(ids_response)==n
    mem=read(SRC/'development_memory.json');dm=defaultdict(set)
    for x in mem:dm[(x['role'],x['tool'])].add(x['domain'])
    assert all(len(x)==1 for x in dm.values())
    v=read(SRC/'full_tables/confirm_metrics.json');by=list(v['by_task'].values());rnd=np.random.default_rng(783);ii=rnd.integers(len(by),size=(4000,len(by)))
    intervals={}
    for m in ('complete','used_unique','used_with_repeats'):
        a=np.array([x['scientist'][m]['tp']-x['base'][m]['tp'] for x in by]);d=np.array([x['base'][m]['high'] for x in by]);den=d[ii].sum(1);keep=den>0
        ci=np.quantile(a[ii].sum(1)[keep]/den[keep],[.025,.975]).tolist();close(ci,v['high_recall_deltas'][m]['ci']);intervals[m]=ci
    fc=read(SRC/'fusion_confirm.json')['per_task'];names=sorted(fc);rnd=np.random.default_rng(987);iii=rnd.integers(len(names),size=(5000,len(names)))
    pos=np.array([fc[t]['upgrade']['credit']['positive'] for t in names]);tp=np.array([fc[t]['upgrade']['credit']['tp'] for t in names]);den=pos[iii].sum(1);sel=den>0
    rc=np.quantile(tp[iii].sum(1)[sel]/den[sel],[.025,.975]).tolist();close(rc,read(SRC/'fusion_residuals.json')['cluster_intervals']['upgrade']['credit'][1:])
    save(HERE/'provenance.json',dict(exact_public_request_and_result=n,unique_receipts=len(hashes),unique_response_ids=len(ids_response),overlapping_domain_pairs=0,recall_intervals=intervals,positive_task_count=int((pos>0).sum()),hit17_interval=rc))
    print(n,'authenticated public requests')
if __name__=='__main__':main()
