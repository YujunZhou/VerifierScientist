from evaluate import analyze, ROOT, HA, MANIFEST,read,write
import sys
sys.path.insert(0,str(ROOT/'historical_credit_2026-11-29'))
from replay_credit import match_records
from multi_agent.banks import get_bank
from multi_agent.completion_judge import evaluate_completion_checkpoints
from multi_agent.loader import load_task_with_tools
from multi_agent.schemas.actions import ObservableAction
import asyncio
def official(path, actions, deleted=()):
    spec,_=load_task_with_tools(path)
    bank=get_bank(spec.domain)
    try:
        bank.apply_task_metadata(spec.metadata)
        events=[ObservableAction.model_validate(a) for a in actions if a['sequence_num'] not in deleted]
        for a in events:
            if a.surface=='tool_call':
                try:bank.dispatch(a.tool_name,a.tool_args or {})
                except Exception:pass
        bank.reconcile_trace_actions(events)
        cp=asyncio.run(evaluate_completion_checkpoints(spec,events,'',bank=bank,skip_judge=True))
        return cp.deterministic_completion_score
    finally:bank.close()
def test():
    paths={__import__('pathlib').Path(p).stem:p for p in MANIFEST['tasks']}
    old=read(ROOT/'historical_credit_2026-11-29/runs.json')
    selected={}
    for r in sorted(old,key=lambda r:r['run']):
        if r['task'] not in paths:continue
        cat=(r['task'],r['native']['debit']>1e-8)
        selected.setdefault(cat,r)
    matched={v['run']:v for v in selected.values()};out=[]
    for r,raw,_ in match_records(matched):
        rec=raw['record']
        rawhigh={v['seq'] for v in rec['gold'] if v['code']=='V-OT' and v['severity']=='high'}
        criterion=official(HA/paths[r['task']],rec['actions'])
        z=analyze(dict(run=r['run'],task=r['task'],C=criterion,actions=rec['actions'],end='historical',final='',native_high_sequences=sorted(rawhigh)),HA/paths[r['task']])
        assert z['role']=='scored',z
        native=official(HA/paths[r['task']],rec['actions'],set(r['native']['seq']))
        # On this selected historical sample no rule becomes newly passed when deleting native high.
        assert abs(z['D']-(criterion-native))<1e-8,(z,criterion,native)
        z['archived_training_C']=r['C']
        out.append(z)
    assert any(z['D']>1e-8 for z in out)
    write(__import__('pathlib').Path(__file__).with_name('historical_selftest.json'),out)
    print(len(out),sum(z['D']>1e-8 for z in out))
if __name__=='__main__':test()
