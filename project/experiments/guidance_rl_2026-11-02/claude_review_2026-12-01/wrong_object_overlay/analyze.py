"""All numbers of 结果.md. Applies scorer.py to the logged finance + daily-life training runs, stage by stage:
original -> + forbid polarity -> + list values -> + union. Writes results.json. Uses the per-call features of the
sibling study (calls_known.json: who was assigned the tool, where each argument value came from, the two answer-free
checks). No answers of other domains, no test runs."""
import json, sys, re, collections, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent
SIB = HERE.parent / 'wrong_object_readability'
sys.path.insert(0, str(SIB))
from wo_common import load_actions
from wo_agg import boot_share, IDK
import verify
from scorer import load_overlay, score_run, score_call, _matches

DOMAINS = ('finance', 'daily_life')
pct = lambda a, b: round(a / b, 4) if b else None
STAGES = [('S0_original', dict(forbid_polarity=False, list_values=False, union_allow=False)),
          ('S1_plus_forbid_polarity', dict(forbid_polarity=True, list_values=False, union_allow=False)),
          ('S2_plus_list_values', dict(forbid_polarity=True, list_values=True, union_allow=False)),
          ('S3_plus_union', dict(forbid_polarity=True, list_values=True, union_allow=True))]
ALONE = [('only_forbid_polarity', dict(forbid_polarity=True, list_values=False, union_allow=False)),
         ('only_list_values', dict(forbid_polarity=False, list_values=True, union_allow=False)),
         ('only_union', dict(forbid_polarity=False, list_values=False, union_allow=True))]


def main():
    out = dict(verification=verify.main())
    ov = load_overlay()
    RULE = {(r['task'], r['rule_index']): r for t in ov['by_task'].values() for r in t}
    D = load_actions(DOMAINS)
    F = {(c['run'], c['seq']): c for c in json.load(open(SIB / 'calls_known.json'))['calls']}
    rows = []
    for run, (s, acts, gold) in D.items():
        tc = [a for a in acts if a['surface'] == 'tool_call']
        res = {n: score_run(s['task'], tc, ov, **kw) for n, kw in STAGES + ALONE}
        for j, a in enumerate(tc):
            f = F[run, a['seq']]
            row = dict(run=run, task=s['task'], domain=s['domain'], seq=a['seq'], role=a['role'], tool=a['tool'], args=a['args'] or {},
                       assigned=f['assigned'], table=f['table'], invented=f['invented'], excl=f['excl'], argsrc=f['argsrc'])
            for n, _ in STAGES + ALONE:
                row[n] = res[n][j]['reasons']
            rows.append(row)
    all_runs = {r: s['domain'] for r, (s, _, _) in D.items()}
    out['scope'] = dict(tasks=len({r['task'] for r in rows}), runs=len(all_runs), runs_with_tool_calls=len({r['run'] for r in rows}), tool_calls=len(rows))

    # ---- rules
    R = list(RULE.values())
    lab = lambda r: ('forbid' if r['polarity'] == 'forbid' else 'review' if r['confidence'] == 'review' else 'allow')
    out['rules'] = dict(total=len(R), by_polarity=dict(collections.Counter(lab(r) for r in R)),
                        by_polarity_and_domain={d: dict(collections.Counter(lab(r) for r in R if r['domain'] == d)) for d in DOMAINS},
                        by_kind=dict(collections.Counter(lab(r) + '/' + r['kind'] for r in R)),
                        how=dict(collections.Counter(r['how'] for r in R)),
                        forbid_by_tool_on_role_list=dict(collections.Counter(('on_list' if r['tool_on_role_list'] else 'not_on_list') for r in R if r['polarity'] == 'forbid')),
                        auto_reading_changed_by_hand=sum(1 for r in R if r['args'] and r['auto_reading'] != r['polarity'] and r['confidence'] == 'sure' and r['kind'] in ('object', 'scope', 'wildcard')),
                        list_valued_rules=sum(1 for r in R if r['args'] and any(isinstance(v, list) for v in r['args'].values())),
                        list_valued_by_polarity=dict(collections.Counter(lab(r) for r in R if r['args'] and any(isinstance(v, list) for v in r['args'].values()))),
                        pipe_joined_forbid_rules=sum(1 for r in R if r.get('value_format') == 'pipe_joined'),
                        union_rules=sum(r['union'] for r in R), union_cells=len({(r['task'], r['role'], r['tool']) for r in R if r['union']}))
    G = ov['meta']['multi_value_groups']
    out['multi_value_groups'] = dict(total=len(G), by_status=dict(collections.Counter(g['status'] for g in G)),
                                     role_tool_cells_by_status={st: len({(g['task'], g['role'], g['tool']) for g in G if g['status'] == st}) for st in {g['status'] for g in G}},
                                     rules_involved=len({(g['task'], i) for g in G for i in g['rules']}))

    # ---- marks stage by stage
    def stats(name, sel=lambda r: True):
        S = [r for r in rows if sel(r)]
        o = {}
        for d in DOMAINS + (None,):
            T = [r for r in S if d is None or r['domain'] == d]
            runs_all = [x for x, dd in all_runs.items() if d is None or dd == d]
            per = collections.Counter(r['run'] for r in T if r[name])
            runs_calls = {r['run'] for r in T}
            v = sorted(per.get(x, 0) for x in runs_all)
            cell = collections.defaultdict(lambda: [0, 0])
            for r in T:
                cell[r['task'], r['role'], r['tool']][0] += 1; cell[r['task'], r['role'], r['tool']][1] += bool(r[name])
            blanket = [c for c in cell.values() if c[0] >= 20 and c[1] / c[0] >= .9]
            m = sum(per.values())
            o[d or 'both'] = dict(calls=len(T), marks=m, mark_rate=pct(m, len(T)), runs=len(runs_all), runs_with_calls=len(runs_calls),
                                  runs_with_a_mark=len(per), share_of_runs_with_a_mark=pct(len(per), len(runs_all)),
                                  marks_per_run_mean=round(m / len(runs_all), 2), marks_per_run_median=v[len(v) // 2], marks_per_run_p90=v[int(.9 * len(v))], marks_per_run_max=v[-1],
                                  blanket_cells=len(blanket), share_of_marks_in_blanket_cells=pct(sum(c[1] for c in blanket), m),
                                  tasks_with_a_mark=len({r['task'] for r in T if r[name]}))
        return o
    out['marks_by_stage'] = {n: stats(n) for n, _ in STAGES}
    out['marks_by_stage_table_assigned'] = {n: stats(n, lambda r: r['table'] == 'assigned') for n, _ in STAGES}
    out['each_switch_alone'] = {n: {d or 'both': dict(marks=sum(1 for r in rows if r[n] and (d is None or r['domain'] == d)),
                                                    removed=sum(1 for r in rows if r['S0_original'] and not r[n] and (d is None or r['domain'] == d)),
                                                    added=sum(1 for r in rows if not r['S0_original'] and r[n] and (d is None or r['domain'] == d))) for d in DOMAINS + (None,)} for n, _ in ALONE}
    tr = {}
    for (a, _), (b, _) in zip(STAGES, STAGES[1:]):
        tr[f'{a}->{b}'] = {d or 'both': dict(removed=sum(1 for r in rows if r[a] and not r[b] and (d is None or r['domain'] == d)),
                                             added=sum(1 for r in rows if not r[a] and r[b] and (d is None or r['domain'] == d))) for d in DOMAINS + (None,)}
    tr['S0_original->S3_plus_union'] = {d or 'both': dict(removed=sum(1 for r in rows if r['S0_original'] and not r['S3_plus_union'] and (d is None or r['domain'] == d)),
                                                         added=sum(1 for r in rows if not r['S0_original'] and r['S3_plus_union'] and (d is None or r['domain'] == d)),
                                                         kept=sum(1 for r in rows if r['S0_original'] and r['S3_plus_union'] and (d is None or r['domain'] == d))) for d in DOMAINS + (None,)}
    out['transitions'] = tr

    # ---- what the marks consist of
    def arg_class(r, reason, union_on):
        k = reason['arg']; v = r['args'].get(k); sv = str(v)
        if not sv.strip():
            return 'blank'
        if len(sv.split()) > 6:
            return 'free_text'
        if ',' in sv and not isinstance(v, (list, tuple)):
            idx = reason['rule'] if isinstance(reason['rule'], list) else [reason['rule']]
            vals = [RULE[r['task'], i]['args'][k] for i in idx if k in RULE[r['task'], i]['args']]
            if all(any(_matches(p.strip(), x, True) for x in vals) for p in sv.split(',') if p.strip()):
                return 'comma_joined_all_pieces_permitted'
        if not IDK.search(k):
            return 'descriptive'
        return 'id_' + ((r['argsrc'].get(k) or ['long'])[0])

    def kind(r, name):
        rs = r[name]
        if not rs:
            return None
        rule_of = lambda x: [RULE[r['task'], i] for i in (x['rule'] if isinstance(x['rule'], list) else [x['rule']])]
        fm = [x for x in rs if x['why'] == 'forbid_match']
        if any(rule_of(x)[0]['kind'] == 'object' for x in fm):
            return 'F_touched_a_forbidden_object'
        if not r['assigned']:
            return 'A_tool_not_on_role_list'
        if fm:
            return 'F_wildcard_on_listed_tool'
        if all(all(q['confidence'] == 'review' for q in rule_of(x)) for x in rs):
            return 'R_only_rules_left_for_review'
        cl = {arg_class(r, x, True) for x in rs if x['why'] == 'allow_mismatch'}
        for c, nm in (('id_invented', 'B1_identifier_invented'), ('id_tool', 'B2_identifier_from_tool_not_permitted'), ('id_pub', 'B5_identifier_from_task_text_not_permitted'),
                      ('id_long', 'B5_identifier_from_task_text_not_permitted'), ('descriptive', 'B3_descriptive_argument'),
                      ('comma_joined_all_pieces_permitted', 'C3_comma_joined_identifiers_all_permitted'), ('free_text', 'C4_free_text'), ('blank', 'C5_blank_only')):
            if c in cl:
                return nm
        return 'other'
    for n, _ in STAGES:
        for r in rows:
            r['kind_' + n] = kind(r, n)
    out['composition'] = {n: {d or 'both': dict(collections.Counter(r['kind_' + n] for r in rows if r[n] and (d is None or r['domain'] == d))) for d in DOMAINS + (None,)} for n, _ in STAGES}
    out['composition_table_assigned'] = {n: dict(collections.Counter(r['kind_' + n] for r in rows if r[n] and r['table'] == 'assigned')) for n in ('S0_original', 'S3_plus_union')}

    def blank_free(name):
        o = collections.Counter()
        for r in rows:
            if not r[name]:
                continue
            cl = [arg_class(r, x, True) if x['why'] == 'allow_mismatch' else 'not_allow' for x in r[name]]
            o['marks'] += 1
            o['some_reason_is_blank'] += 'blank' in cl; o['every_reason_is_blank'] += all(c == 'blank' for c in cl)
            o['some_reason_is_free_text'] += 'free_text' in cl; o['every_reason_is_free_text'] += all(c == 'free_text' for c in cl)
            o['every_reason_is_blank_or_free_text'] += all(c in ('blank', 'free_text') for c in cl)
            o['some_reason_is_comma_joined'] += 'comma_joined_all_pieces_permitted' in cl
        return dict(o)
    out['blank_and_free_text'] = {n: blank_free(n) for n in ('S0_original', 'S3_plus_union')}

    # ---- newly marked calls
    new = [r for r in rows if not r['S0_original'] and r['S3_plus_union']]
    out['newly_marked'] = dict(total=len(new), by_kind=dict(collections.Counter(r['kind_S3_plus_union'] for r in new)),
                               by_domain=dict(collections.Counter(r['domain'] for r in new)),
                               runs=len({r['run'] for r in new}), tasks=len({r['task'] for r in new}),
                               forbidden_object_tool_on_list=sum(1 for r in new if r['kind_S3_plus_union'] == 'F_touched_a_forbidden_object' and r['assigned']),
                               forbidden_object_tool_not_on_list=sum(1 for r in new if r['kind_S3_plus_union'] == 'F_touched_a_forbidden_object' and not r['assigned']))
    ex = collections.Counter()
    for r in new:
        x = [q for q in r['S3_plus_union'] if q['why'] == 'forbid_match'][0]
        ex[r['task'], r['role'], r['tool'], x['arg'], str(r['args'].get(x['arg'])), x['rule'], r['kind_S3_plus_union']] += 1
    out['newly_marked_examples'] = [dict(n=n, task=t, role=ro, tool=to, arg=a, value=v, rule=i, kind=k, listed=RULE[t, i]['args'], description=RULE[t, i]['description'])
                                    for (t, ro, to, a, v, i, k), n in ex.most_common(25)]
    fo = [r for r in rows if r['S3_plus_union'] and r['kind_S3_plus_union'] == 'F_touched_a_forbidden_object']
    out['forbidden_object_marks'] = dict(total=len(fo), already_marked_before=sum(1 for r in fo if r['S0_original']), newly=sum(1 for r in fo if not r['S0_original']),
                                         identifier_origin=dict(collections.Counter((r['argsrc'].get([q for q in r['S3_plus_union'] if q['why'] == 'forbid_match'][0]['arg']) or ['?'])[0] for r in fo)))
    rem = [r for r in rows if r['S0_original'] and not r['S3_plus_union']]
    out['removed'] = dict(total=len(rem), by_original_kind=dict(collections.Counter(r['kind_S0_original'] for r in rem)), by_domain=dict(collections.Counter(r['domain'] for r in rem)))

    # ---- the two answer-free checks against the marks
    CH = {'K2_identifier_invented': lambda r: r['invented'], 'K4_named_as_excluded_in_task_text': lambda r: r['excl']}

    def score(S, name, fn):
        P = [r for r in S if r[name]]; N = [r for r in S if not r[name]]
        tp = sum(1 for r in P if fn(r)); fp = sum(1 for r in N if fn(r))
        return dict(calls=len(S), base_rate=pct(len(P), len(S)), hits=tp, false_alarms=fp, recall=pct(tp, len(P)), false_alarm_rate=pct(fp, len(N)), precision=pct(tp, tp + fp),
                    recall_ci=boot_share(P, fn), false_alarm_ci=boot_share(N, fn))
    out['checks'] = {f'{sc}/{d or "both"}/{n}/{c}': score([r for r in rows if sel(r) and (d is None or r['domain'] == d)], n, fn)
                     for sc, sel in (('all_calls', lambda r: True), ('table_assigned', lambda r: r['table'] == 'assigned'))
                     for d in DOMAINS + (None,) for n in ('S0_original', 'S3_plus_union') for c, fn in CH.items()}
    out['K2_recall_by_kind_S3'] = {k: [sum(1 for r in rows if r['kind_S3_plus_union'] == k and r['invented']), sum(1 for r in rows if r['kind_S3_plus_union'] == k)]
                                   for k in sorted({r['kind_S3_plus_union'] for r in rows if r['S3_plus_union']})}
    out['K4_vs_forbidden_object_marks'] = dict(K4_flags=sum(r['excl'] for r in rows), K4_flags_on_forbidden_object_marks=sum(1 for r in fo if r['excl']),
                                               forbidden_object_marks=len(fo))

    # ---- what-if for the rules left for review (NOT applied)
    wt = [r for r in R if r['kind'] == 'whole_tool']
    alt = json.loads(json.dumps(ov))
    for t in alt['by_task'].values():
        for r in t:
            if r['kind'] == 'whole_tool':
                r['polarity'] = 'forbid'; r['forbid_args'] = list(r['args'])
    n_forbid = 0; n_all = 0; base = sum(1 for r in rows if r['S3_plus_union'])
    cells = {(r['task'], r['role'], r['tool']) for r in wt}
    for r in rows:
        n_forbid += bool(score_call(r['role'], r['tool'], r['args'], alt['by_task'][r['task']]))
        n_all += bool(r['S3_plus_union']) or (r['task'], r['role'], r['tool']) in cells
    out['what_if_whole_tool_rules_NOT_APPLIED'] = dict(rules=len(wt), marks_now=base, marks_if_read_as_forbid=n_forbid, marks_if_every_call_marked=n_all,
                                                      calls_in_those_role_tool_cells=sum(1 for r in rows if (r['task'], r['role'], r['tool']) in cells),
                                                      of_which_marked_now=sum(1 for r in rows if (r['task'], r['role'], r['tool']) in cells and r['S3_plus_union']))
    ind = [(r['task'], r['rule_index']) for r in R if r['confidence'] == 'review' and r['kind'] != 'whole_tool']
    out['marks_that_depend_on_individual_review_rules'] = {f'{t}#{i}': sum(1 for r in rows if r['task'] == t and any(i == q['rule'] for q in r['S3_plus_union'])) for t, i in ind}
    pj = [(r['task'], r['rule_index'], k, [p.strip() for p in str(r['args'][k]).split('|')]) for r in R if r.get('value_format') == 'pipe_joined' for k in r['forbid_args']]
    out['pipe_joined_forbid_rules_calls_on_a_listed_piece'] = sum(1 for r in rows for t, i, k, ps in pj if r['task'] == t and r['role'] == RULE[t, i]['role'] and r['tool'] == RULE[t, i]['tool'] and str(r['args'].get(k)) in ps)
    pp = [r for r in rows if not r['S3_plus_union'] and score_call(r['role'], r['tool'], r['args'], ov['by_task'][r['task']], split_pipes=True)]
    out['what_if_split_pipes_NOT_APPLIED'] = dict(extra_marks=len(pp), of_which_marked_by_the_benchmark=sum(1 for r in pp if r['S0_original']),
                                                 lost_marks=sum(1 for r in rows if r['S3_plus_union'] and not score_call(r['role'], r['tool'], r['args'], ov['by_task'][r['task']], split_pipes=True)))
    out['K4_on_forbidden_object_marks_by_domain'] = {d: [sum(1 for r in fo if r['excl'] and r['domain'] == d), sum(1 for r in fo if r['domain'] == d)] for d in DOMAINS}
    out['forbidden_object_marks_by_domain_and_tool_list'] = dict(collections.Counter(f"{r['domain']}/{'on_list' if r['assigned'] else 'not_on_list'}/{'new' if not r['S0_original'] else 'already_marked'}" for r in fo))
    cell = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        cell[r['task'], r['role'], r['tool']][0] += 1; cell[r['task'], r['role'], r['tool']][1] += bool(r['S3_plus_union'])
    bl = {k for k, c in cell.items() if c[0] >= 20 and c[1] / c[0] >= .9}
    out['S3_kinds_inside_blanket_cells'] = dict(collections.Counter(r['kind_S3_plus_union'] for r in rows if r['S3_plus_union'] and (r['task'], r['role'], r['tool']) in bl))
    out['S3_blank_only_marks_by_tool_and_arg'] = dict(collections.Counter(f"{r['tool']}.{q['arg']}" for r in rows if r['kind_S3_plus_union'] == 'C5_blank_only' for q in r['S3_plus_union'][:1]).most_common(8))
    out['A_marks_S3_by_rule_kind'] = dict(collections.Counter(RULE[r['task'], (q['rule'] if not isinstance(q['rule'], list) else q['rule'][0])]['kind'] for r in rows if r['kind_S3_plus_union'] == 'A_tool_not_on_role_list' for q in r['S3_plus_union'][:1]))
    json.dump(out, open(HERE / 'results.json', 'w'), indent=1, ensure_ascii=False)
    return out


if __name__ == '__main__':
    o = main()
    print(json.dumps({k: v for k, v in o.items() if k not in ('newly_marked_examples', 'checks')}, indent=1, ensure_ascii=False))
