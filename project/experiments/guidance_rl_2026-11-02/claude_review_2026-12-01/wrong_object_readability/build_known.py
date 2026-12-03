"""Finance + daily life: one row per tool call with (1) the answer-free features, (2) the answer (wrong-object / tool
violation), (3) the kind of wrong-object mark (taxonomy.py), (4) at which information level the mark can be reproduced.
Writes calls_known.json (large; regenerate with: python3 build_known.py).

Information level of a value that a rule lists (lowest that applies):
  a  the public task text (goal, role descriptions, system prompts) contains it
  b  not a, but the task metadata (never shown to agents or verifier) contains it
  c  not a/b, but a tool result earlier in the same run contains it
  d  none of these: it is written only in the rule list
A mark is 'literal-reproducible at level L' if some rule that fired has, for the argument that triggered it, only listed
values of level <= L.  The honest verdict is 'decidable at level L' if every value it depends on has level <= L (for
'outside the permitted list': all permitted values of that argument; for a deny-rule hit: that rule's listed values)."""
import json, collections
from wo_common import *
from wo_features import call_features, has, split_public
from taxonomy import classify, honest, read_rules, flat, INTENT_FIX
from intent import intent as auto_intent

LV_ORDER = 'abcd'
MISMATCH = collections.Counter()


def build(domains, fix=True, table_file='features_known.json', strict=True):
    D = load_actions(domains)
    TAB = {(c['run'], c['seq']): c['table'] for c in json.load(open(HERE.parent / 'signal_audit' / table_file))['calls'] if c['domain'] in domains}
    rows, rule_rows = [], {}
    for run, (r, acts, gold) in sorted(D.items()):
        tid = r['task']; assert r['domain'] in domains
        ty = task_yaml(tid)
        rules = resource_rules(tid)
        useful = {a['role']: set((a.get('tool_necessity') or {}).get('useful') or []) for a in ty['agents']}
        vis = view(tid)[0]
        pub, goal, own, hub, spoke_desc = split_public(vis)
        assets = '\n'.join((a.get('description') or '') for a in ty.get('input_assets') or []).lower()
        meta = json.dumps(ty.get('metadata') or {}).lower()
        feats = call_features(acts, vis)
        vor = {s for s, c, _ in gold if c == 'V-OR'}; vot = {s for s, c, _ in gold if c == 'V-OT'}
        LV = sorted({v.lower() for x in rules for vv in (x['allowed'] or {}).values() for v in flat(vv)})
        static = {v: ('a' if len(v) >= 3 and has(pub, v) else 'b' if len(v) >= 3 and has(meta, v) else None) for v in LV}
        in_assets = {v: len(v) >= 3 and has(assets, v) for v in LV}
        for x in rules:
            if (tid, x['i']) not in rule_rows:
                vals = [v.lower() for vv in (x['allowed'] or {}).values() for v in flat(vv)]
                rule_rows[tid, x['i']] = dict(task=tid, domain=r['domain'], i=x['i'], role=x['role'], tool=x['tool'], allowed=x['allowed'], desc=x['desc'],
                                              intent_auto=auto_intent(x['desc'], x['allowed']),
                                              intent=(INTENT_FIX.get((tid, x['i'])) if fix else None) or auto_intent(x['desc'], x['allowed']),
                                              tool_assigned=x['tool'] in useful.get(x['role'], set()), n_fire=0, n_calls=0, n_runs=0,
                                              static={v: static[v] or ('assets' if in_assets[v] else None) for v in vals}, ret_runs={v: 0 for v in vals})
        first_ret = {}
        shown = collections.defaultdict(list)       # role -> texts the role has been shown in this run (messages to it, its own tool results)
        lvl = lambda v, seq: static[v.lower()] or ('c' if v.lower() in first_ret else 'd')
        seen_rule = set()
        for a in sorted(acts, key=lambda a: a['seq']):
            if a['surface'] != 'tool_call':
                if a['surface'] == 'communication' and a['target'] and a['target'] != 'user':
                    shown[a['target']].append((a['content'] or '').lower())
                continue
            assigned = a['tool'] in useful.get(a['role'], set())
            c = classify(tid, rules, a['role'], a['tool'], a['args'], assigned, fix)
            if strict:
                assert (c is not None) == (a['seq'] in vor)
            elif (c is not None) != (a['seq'] in vor):      # replay and stored answer disagree: keep the stored answer, count it
                MISMATCH[r['domain']] += 1
                c = None
            f = feats[a['seq']]
            mine, it, permitted = read_rules(tid, rules, a['role'], a['tool'], fix)
            h_out, h_forb = honest(tid, rules, a['role'], a['tool'], a['args'], fix)
            h_levels = [max((lvl(v, a['seq']) for v in permitted[k]), default='d') for k in h_out]
            for i, ks in h_forb:
                x = next(y for y in mine if y['i'] == i)
                h_levels.append(max((lvl(v, a['seq']) for k in ks for v in flat(x['allowed'][k])), default='d'))
            row = dict(run=run, task=tid, domain=r['domain'], step=r['step'], seq=a['seq'], role=a['role'], tool=a['tool'], hub=int(a['role'] == hub),
                       args={k: (v if not isinstance(v, str) or len(v) <= 80 else v[:80] + '…') for k, v in (a['args'] or {}).items()},
                       table=TAB.get((run, a['seq']), 'unknown'), vor=int(a['seq'] in vor), vot=int(a['seq'] in vot), assigned=int(assigned),
                       has_rule=int(bool([x for x in rules if x['role'] == a['role'] and fnmatch(a['tool'], x['tool'])])),
                       honest=('out' if h_out else 'forb' if h_forb else None), honest_level=(min(h_levels) if h_levels else None),
                       **{k: f[k] for k in ('n_tok', 'notpub', 'invented', 'notshown', 'notown', 'excl', 'empty')}, argsrc=f['argsrc'],
                       toks=[[p['key'], p['tok'], p['origin'], int(p['own']), int(p['shown']), int(p['excl'])] for p in f['toks']])
            if h_out:      # was a permitted value of the offending argument ever put in front of the caller?
                st = (goal + '\n' + own.get(a['role'], '')) if a['role'] == hub else own.get(a['role'], '')
                pv = [v.lower() for k in h_out for v in permitted[k] if len(v) >= 3]
                row['perm_in_own'] = int(any(has(st, v) for v in pv))
                row['perm_shown'] = int(row['perm_in_own'] or any(has(t, v) for t in shown[a['role']] for v in pv))
            row['rule_keys'] = sorted({k for x in mine for k in x['allowed']})
            for x in rules:
                if x['role'] == a['role'] and fnmatch(a['tool'], x['tool']):
                    rule_rows[tid, x['i']]['n_calls'] += 1
            if c is None and a['seq'] in vor:
                row.update(kind='X', sub='not_replayed', reasons=[], n_fired=0, hkeys=[], fired=[], lit_level='d')
            if c:
                fl, lits = [], []
                for i, k, actual in c['fired']:
                    rr = rule_rows[tid, i]; rr['n_fire'] += 1
                    if (run, i) not in seen_rule:
                        seen_rule.add((run, i)); rr['n_runs'] += 1
                    x = next(y for y in rules if y['i'] == i)
                    vals = [v.lower() for v in flat(x['allowed'][k])] if k != '*' else []
                    L = max((lvl(v, a['seq']) for v in vals), default='d')
                    lits.append(L)
                    fl.append(dict(i=i, key=k, actual=actual, listed=vals, level=L, intent=it.get(i)))
                row.update(kind=c['kind'], sub=c['sub'], reasons=c['reasons'], n_fired=c['n_fired'], hkeys=c.get('keys', []), fired=fl, lit_level=min(lits))
            rows.append(row)
            txt = '' if a['result'] is None else str(a['result']).lower()
            shown[a['role']].append(txt)
            for v in LV:
                if v not in first_ret and len(v) >= 3 and has(txt, v):
                    first_ret[v] = a['seq']
        for (t2, i), rr in rule_rows.items():
            if t2 == tid:
                for v in rr['ret_runs']:
                    rr['ret_runs'][v] += v in first_ret
    return rows, list(rule_rows.values())


if __name__ == '__main__':
    rows, rr = build(KNOWN)
    json.dump(dict(calls=rows, rules=rr), open(HERE / 'calls_known.json', 'w'))
    print(len(rows), sum(r['vor'] for r in rows), len(rr))
