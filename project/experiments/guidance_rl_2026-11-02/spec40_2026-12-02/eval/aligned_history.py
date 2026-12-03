"""Match frozen Test-60 outcome inputs to the deterministic completion used by the current reward."""
import hashlib
import itertools
import json
import math
from pathlib import Path

from spec40_native import WORKSPACE_CHECKS, component_score, program_bits, weights
from spec40_workspace import historical_completion
from multi_agent.completion_checks import CompletionCheckContext, evaluate_rule_checkpoint


def close(a,b):
    return math.isclose(a,b,abs_tol=1e-9,rel_tol=0)


def aligned_completion(attempt, audit, doc, actions):
    rec=audit['record']
    final=audit['final_capture']['text']
    if not isinstance(final,str) or audit['final_capture']['extraction_version']!=1:
        raise ValueError('incomplete archived final')
    tid,rid=rec['task_id'],rec['traj_id']
    original=[x for x in rec['actions'] if (x.get('raw_event') or {}).get('communication_kind')!='user_output']
    added=[x for x in rec['actions'] if (x.get('raw_event') or {}).get('communication_kind')=='user_output']
    if (len(added)!=int(bool(final)) or (added and (added[0]['content']!=final or added[0]!=rec['actions'][-1]))):
        raise ValueError(f'final capture/action mismatch {tid}')
    ep=attempt/'episodes'/f'{tid}__{rid}.json'
    if not ep.is_file(): ep=ep.with_name(ep.stem+'.used.json')
    raw=None
    if ep.is_file():
        body=ep.read_bytes()
        raw=json.loads(body)
        if (raw['task_id']!=tid or raw['request_id']!=rid or Path(raw['task_path']).resolve()!=Path(rec['task_path']).resolve()
            or raw['actions']!=original or raw['error']):
            raise ValueError(f'episode receipt/action mismatch {tid}')
    elif original:
        raise ValueError(f'nonempty archive without exact episode receipt {tid}')
    old=audit['oracle']['tcr_det']
    if raw is not None and not close(raw['completion']['deterministic_completion_score'],old):
        raise ValueError(f'different original episode and oracle completion {tid}')
    detail={'task_id':tid,'domain':rec['domain'],'trajectory_id':rid,'old_completion':old,
            'episode_sha256':hashlib.sha256(body).hexdigest() if raw is not None else None,
            'has_final':bool(final),'captured_actions':len(actions)}
    w=weights(doc)
    if doc['domain']!='software_engineering':
        bits=program_bits(doc,actions,final)
        value=component_score(w,bits)
        detail.update(method='current_program_bits',checkpoints={c['name']:b for c,b in zip(doc['checks'],bits,strict=True)})
    else:
        # All four archived SDE runs have a native snapshot; if a future archive
        # drops it, refuse an undocumented extrapolation.
        if raw is None:
            raise ValueError(f'missing contemporaneous software workspace receipt {tid}')
        native=raw['completion']
        total=sum(c['weight'] for c in doc['checks'])
        if not close(total,native['deterministic_completion_weight']) or not close(total*old,native['deterministic_completion_contribution']):
            raise ValueError(f'workspace aggregate weights changed {tid}')
        ws=[(weight,c) for weight,c in zip(w,doc['checks'],strict=True) if c['rule_type'] in WORKSPACE_CHECKS]
        trace=[(weight,c) for weight,c in zip(w,doc['checks'],strict=True) if c['rule_type'] not in WORKSPACE_CHECKS]
        before=CompletionCheckContext([a for a in actions if (a.raw_event or {}).get('communication_kind')!='user_output'],'')
        after=CompletionCheckContext(actions,final)
        trace_old=sum(weight*evaluate_rule_checkpoint(c,before) for weight,c in trace)
        residual=old-trace_old
        combos=[flags for flags in itertools.product((False,True),repeat=len(ws))
                if close(sum(weight*b for (weight,_),b in zip(ws,flags)),residual)]
        if not combos:
            raise ValueError(f'no possible workspace bit vector matches receipt {tid}')
        outcomes=[]
        for flags in combos:
            workspace={c['name']:b for (_,c),b in zip(ws,flags)}
            outcomes.append(component_score(w,program_bits(doc,actions,final,workspace)))
        value=historical_completion(doc,actions,final,old,True,{})
        if not all(close(v,value) for v in outcomes):
            raise ValueError(f'current score depends on unresolved workspace bits {tid}')
        flags_by_name={c['name']:(combos[0][i] if all(f[i]==combos[0][i] for f in combos) else None) for i,(_,c) in enumerate(ws)}
        detail.update(method='native_workspace_receipt_plus_current_trace_checks',
                      workspace_compatible_assignments=len(combos),workspace_bits=flags_by_name,
                      workspace_joint_normalized_credit=residual,
                      checkpoints={c['name']:bool(evaluate_rule_checkpoint(c,after)) for _,c in trace})
    detail.update(new_completion=value,delta=value-old,changed=not close(value,old))
    return value,detail
