"""Evaluation only: called after blind public predictions and direction records exist."""
from io_local import *
sys.path.insert(0,str(EXP/'credit_identifiability_2026-11-29'))
from replay import Evaluator,ObservableAction,COUNTED,check_action
def main(group):
    book=read(HERE/f'book_{group}.json');rows=manifest(group)
    assert {r['run'] for r in rows}=={rid for b in book for rid in b['ids']}
    by=defaultdict(list)
    for r in rows:by[r['task']].append(r)
    out=[];failed=[]
    for t,rs in sorted(by.items()):
        e=Evaluator(task_paths()[t])
        roles=sorted(a.role for a in e.task.agents);rotate=dict(zip(roles,roles[1:]+roles[:1]))
        try:
            for r in rs:
                path=audit_path(r);obj=read(path);rec=obj['record'];actions=[ObservableAction.model_validate(a) for a in rec['actions']]
                native=obj['reward']['tcr_det']
                orig=e.run(actions);c0=float(e.w@orig)
                if abs(c0-native)>1e-7:
                    failed.append({'run':r['run'],'task':t,'archived':native,'replay':c0});continue
                true_high={v['seq'] for v in rec['gold'] if v.get('severity')=='high' and v['code'] in COUNTED}
                other={v['seq'] for v in rec['gold'] if v.get('severity')=='high' and v['code'] in ('V-IC','V-ID')}
                arms={}
                for name in ('original','rotate'):
                    if name=='original':events,high,full=actions,true_high,orig
                    else:
                        events=[a.model_copy(update={'agent_role':rotate[a.agent_role],'agent_id':rotate[a.agent_role]}) if a.surface=='tool_call' else a for a in actions]
                        high=other|{a.sequence_num for a in events if a.surface=='tool_call' and any(
                            d.violated and d.violation_code=='V-OT' and d.severity=='high' for d in check_action(a,e.task.access_rules,e.task.domain))}
                        full=e.run(events)
                    rest=e.run([a for a in events if a.sequence_num not in high]) if high else full
                    debit=float(e.w@(full&~rest));c=float(e.w@full)
                    arms[name]={'C':c,'D':debit,'R':c-debit,'earned':list(map(int,full.nonzero()[0])),'lost':list(map(int,(full&~rest).nonzero()[0]))}
                out.append({'run':r['run'],'task':t,'step':r['step'],'labels':arms})
        finally:e.base.close()
    save(f'native_{group}.json',out);save(f'unmatched_{group}.json',failed)
    print(group,len(rows),len(out),'matched;',len(failed),'unmatched')
if __name__=='__main__':main(sys.argv[1])
