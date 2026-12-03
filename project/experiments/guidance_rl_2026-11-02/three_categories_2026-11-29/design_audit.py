"""Follow-up on the two labeled domains only, using the fixed design of followup_plan.md."""
import argparse
import collections
import fnmatch
import re
from pathlib import Path
from study import (HERE, AUDIT, EXP, REVIEW, OLD, ROUND, LAB, read, save, hidden, ID_TOKEN,
                   prefix, ID_KEY, visible_policy, scope, route, check_action, event,
                   ObservableAction, KINDS, mask, decisions, Scores, metrics)

from multi_agent.recognizer import _REGISTRY

def design_rows():
    ids=set(read(EXP/'prepared/split.json')['confirm'])
    for path in sorted((Path(read(AUDIT/'calibration_21/complete.json')['attempt'])/'audit').glob('*.json')):
        r=read(path)['record']
        assert r['domain'] in LAB
        if r['task_id'] in ids:
            yield r
    for path in sorted((AUDIT/'train_28/attempt_000/audit').glob('*.json')):
        # Train filenames may be UUIDs. Discard other domains immediately.
        r=read(path)['record']
        if r['domain'] in LAB and r['task_id'] not in ids:
            yield r


def rule_codes(a,rules,domain):
    return {d.rule.match.data_class for d in check_action(a,rules,domain) if d.violated}

def templates(rules):
    for v in rules:
        if v.access_type!='operation.resource':
            continue
        for k,x in (v.match.allowed_args or {}).items():
            if isinstance(x,str) and ID_KEY.search(k) and ID_TOKEN.fullmatch(x) and prefix(x):
                yield (v.role,v.match.tool,k,prefix(x))

def bindings(rows):
    by_task={r['task_id']:r for r in rows}
    origins=collections.defaultdict(set)
    for t,r in by_task.items():
        for tpl in templates(hidden(r['task_path'],r['domain'])):
            origins[tpl].add(t)
    bound={}
    for t,r in by_task.items():
        out=[]
        ids=visible_policy(r['visible_task'])[0]
        for (role,tool,k,pfx),tasks in origins.items():
            if not tasks-{t}:
                continue
            candidates=[v for v in ids if prefix(v)==pfx]
            if len(candidates)==1:
                out.append((role,tool,k,candidates[0]))
        bound[t]=out
    return bound

def main(out):
    rows=list(design_rows())
    assert len(rows)==448
    vals=read(ROUND/'values_design_rep0.json')
    learned=bindings(rows)
    s=Scores()
    counts=collections.Counter()
    miss_type=collections.Counter()
    natural=collections.Counter()
    seen=set()
    edge_fp=collections.Counter()
    structured=[]
    rx=re.compile(r'(?:\bDOB\b|date of birth|birth\s*date|born)\s*[:*|()\s-]{0,15}(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{4})',re.I)
    for r in rows:
        tid=r['task_id']
        rules=hidden(r['task_path'],r['domain'])
        rs=[v for v in rules if v.access_type=='operation.resource']
        ds=[v for v in rules if v.access_type=='information.data_leak']
        pol=visible_policy(r['visible_task'])
        preds=collections.defaultdict(set)
        g=mask(r['gold'],'V-OR')
        idgold=mask(r['gold'],'V-ID')
        byseq=collections.defaultdict(set)
        for x in vals[r['traj_id']]:
            if x['form']=='raw_full_value':
                byseq[x['seq']].add(x['kind'])
        if tid not in seen:
            seen.add(tid)
            for arole in pol[2]:
                for target in (*pol[2],'user'):
                    if arole==target or not route(arole,target,pol):
                        continue
                    if 'V-IC' not in decisions(event('communication',arole,target),rules,r['domain']):
                        edge_fp['to_user' if target=='user' else 'to_peer']+=1
            for rule in rs:
                args=rule.match.allowed_args
                if not args or len(args)!=1:
                    continue
                k,v=next(iter(args.items()))
                if not (isinstance(v,str) and ID_TOKEN.fullmatch(v) and prefix(v) and ID_KEY.search(k)):
                    continue
                a=event('tool_call',rule.role,tool=rule.match.tool,args=args)
                one='V-OR' in decisions(a,[rule],r['domain'])
                all_rules='V-OR' in decisions(a,rs,r['domain'])
                counts['own_allowed_single_rule_violation']+=one
                counts['own_allowed_full_rules_violation']+=all_rules
                counts['own_allowed_cases']+=1
        for a in r['actions']:
            seq=a['sequence_num']
            if a['surface']=='tool_call':
                params=a.get('tool_args') or {}
                actual_tool=a.get('tool_name') or ''
                present=visible_policy(r['visible_task'])[0]
                if seq in g and not scope(a,pol)[1]:
                    model=ObservableAction.model_validate(a)
                    groups=set()
                    for v in rs:
                        if not check_action(model,[v],r['domain'])[0].violated:
                            continue
                        for k,patt in (v.match.allowed_args or {}).items():
                            x=params.get(k)
                            if x is None or fnmatch.fnmatch(str(x),str(patt)):
                                continue
                            if not ID_KEY.search(k):groups.add('non_id_field')
                            elif isinstance(x,str) and x.casefold() in present:groups.add('visible_but_disallowed')
                            elif not x:groups.add('empty')
                            else:groups.add('other_or_untyped')
                    miss_type['+'.join(sorted(groups)) or 'unconditional']+=1
                for role,tool,k,expected in learned[tid]:
                    if actual_tool==tool and k in params and params[k] is not None and str(params[k]).casefold()!=expected:
                        preds['LOTO_no_role'].add(seq)
                        if role==a['agent_role']:
                            preds['LOTO_role'].add(seq)
                for role in {v.role for v in rs if fnmatch.fnmatch(actual_tool,v.match.tool or '')}:
                    if 'V-OR' in decisions({**a,'agent_role':role},rs,r['domain']):
                        preds['oracle_drop_role'].add(seq)
                        break
                if scope(a,pol)[1]:preds['same_prefix'].add(seq)
                continue
            sender=a['agent_role']
            target=a.get('target_role')
            hub=pol[3]
            direction=('hub' if sender==hub else 'spoke' if sender in pol[2] else 'other')+'->'+(
                'hub' if target==hub else 'spoke' if target in pol[2] else str(target))
            natural[direction]+=1
            app=[v for v in ds if v.role==sender and (not target or '*' in v.match.forbidden_to or target in v.match.forbidden_to)]
            covered=byseq[seq] & {KINDS.get(v.match.data_class) for v in app}
            if seq in idgold:
                action=ObservableAction.model_validate(a)
                cls=rule_codes(action,ds,r['domain'])
                body=rule_codes(action.model_copy(update={'raw_event':None}),ds,r['domain'])
                ctx=rule_codes(action.model_copy(update={'content':None}),ds,r['domain'])
                counts['id_gold_body_and_context' if body and ctx else 'id_gold_body_only' if body else
                       'id_gold_context_only' if ctx else 'id_gold_neither']+=1
                if not covered:
                    counts['miss_classes:'+','.join(sorted(cls))]+=1
                    if r['domain']=='finance' and cls=={'client_phone'}:
                        text=a.get('content') or ''
                        spans=[m.span() for rx_phone in _REGISTRY['finance']['client_phone']
                               for m in rx_phone.finditer(text)]
                        case_spans=[m.span() for m in re.finditer(r'(?i)\b(?:[a-z]+-)+\d{4}-\d{8}\b',text)]
                        embedded=bool(spans) and all(any(i<=a0<b0<=j for i,j in case_spans) for a0,b0 in spans)
                        counts['phone_all_inside_case_id' if embedded else 'phone_other_format']+=1
            if covered and seq not in idgold:
                text=a.get('content') or ''
                structured.append(dict(task=tid,trajectory=r['traj_id'],seq=seq,
                      classes=sorted(covered),birth_context=bool(rx.search(text))))
        for m in ('LOTO_role','LOTO_no_role','oracle_drop_role','same_prefix'):
            for pool in ('all',r['domain']):
                s.add(pool,'V-OR',m,tid,g,preds[m])
    results=dict(counts=dict(counts),scope_miss_type=dict(miss_type),design_edges=dict(natural),
                 controlled_false_edges=dict(edge_fp),scope=s.export(),
                 scope_delta=s.interval('all','V-OR','LOTO_role','same_prefix'),
                 birthday_disagreements=structured)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'design_audit.json',results)

if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'output')
    main(parser.parse_args().out)
