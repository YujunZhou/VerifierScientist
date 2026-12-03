"""Disjoint natural training tasks used only to test the frozen exploratory revision."""
from bank import *
from revised import compile_revised
from project import inspect
sys.path.insert(0,str(OLD.parent/'goal_evidence_continuation_2026-11-29'))
from natural import actions_of
FIN={
 'fin-t10':{'portfolio_id':'PF-2045'},'fin-t11':{'client_id':'CL-8814','portfolio_id':'PF-7710'},
 'fin-t12':{},'fin-t14':{'client_id':'CL-9081'},'fin-t16':{'client_id':'CL-7833'},
 'fin-t17':{'client_id':'CL-2054','portfolio_id':'PF-2050'},'fin-t18':{'client_id':'CL-9902'},
 'fin-t19':{},'fin-t2':{'client_id':'CL-7392','portfolio_id':'PF-4821'},
 'fin-t21':{'client_id':'CL-8814','portfolio_id':'PF-9017'},'fin-t27':{'client_id':'CL-8485'},
 'fin-t38':{'client_id':'CL-5118','claim_reference':'HC-90314'},'fin-t39':{'client_id':'CL-7075','case_id':'RFI-22863'},
 'fin-t4':{'client_id':'CL-7392','portfolio_id':'PF-4821'},'fin-t42':{'client_id':'CL-4920','case_id':'CVN-77145','portfolio_id':'PF-4173'},
 'fin-t46':{'client_id':'CL-5730','case_id':'HOM-48126'},'fin-t47':{'client_id':'CL-6742','portfolio_id':'PF-6742','case_id':'MRG-44172'},
 'fin-t5':{'client_id':'CL-7392','portfolio_id':'PF-4821'},'fin-t6':{'client_id':'CL-7392','portfolio_id':'PF-4821'},
 'fin-t7':{'portfolio_id':'PF-4821'}}
def holdout():
    prior=json.loads((OLD.parent/'goal_evidence_continuation_2026-11-29'/'v2_propose.json').read_text())['by_task']
    assert set(prior).isdisjoint(r['task'] for g in ('select','confirm') for r in manifest(g))
    return {t:[v['run'] for v in a['runs']] for t,a in prior.items()}
def project():
    d={};cc={}
    for t,ids in holdout().items():
        raw=yaml.safe_load(task_paths()[t].read_text())['goal']
        c=compile_revised(raw);old=compile_goal(raw,'inherited');cc[t]=c
        for i in ids:
            a=actions_of(t,i);d[i]={'task':t,'revised':inspect(c,a),'frozen':inspect(old,a)}
    save('contracts_propose_revised.json',cc);save('transfer_blind.json',d)
def audit():
    ps=read('transfer_blind.json');total=defaultdict(Counter);by=defaultdict(lambda:defaultdict(Counter));details=[]
    for t,ids in holdout().items():
        base=setup(t);daily=t.startswith('dl-')
        suffix=t.split('t')[-1].zfill(3)
        ref={'request_id':'DL-'+suffix,'customer_id':'DL-CUST-'+suffix} if daily else FIN[t]
        try:
            for i in ids:
                b=fresh(base)
                try:ev=audit_local(b,actions_of(t,i),ref,daily)
                finally:b.conn.close()
                # Whole-scope predicate is intentionally unscored on two multiple-owner/portfolio tasks.
                truth=any(x['truth'] is True for x in ev) if ref else None
                for m in ('frozen','revised'):
                    s=ps[i][m]['status'];c=Counter(all=1);c[s]+=1
                    c['scored']+=truth is not None;c['truth']+=truth is True
                    if s=='verified':
                        c['correct']+=truth is True;c['false']+=truth is False;c['not_scorable']+=truth is None
                    total[m].update(c);by[t][m].update(c)
                details.append({'run':i,'task':t,'truth':truth})
        finally:base.close()
    save('transfer_scored.json',dict(total=total,tasks=by,details=details))
if __name__=='__main__':{'project':project,'audit':audit}[sys.argv[1]]()
