"""Aggregations shared by analyze_known.py (finance + daily life, design) and apply_four.py (four no-answer domains,
aggregate numbers only). Every function returns counts and shares over a set of calls; nothing per task."""
import collections, random, re, statistics
from checkers import CHECKERS

IDK = re.compile(r"(^|_)(id|ids|ref|refs|reference|number|code|tickers?|path|file|key)$", re.I)
ORDER = {'a': 0, 'b': 1, 'c': 2, 'd': 3}
pct = lambda a, b: round(a / b, 4) if b else None


def boot_share(rows, pred, n=2000, seed=0):
    """95% interval of share(pred) over rows, resampling tasks with replacement."""
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r['task']][0] += 1; by[r['task']][1] += bool(pred(r))
    ts = sorted(by); rng = random.Random(seed); v = []
    if not ts:
        return None
    for _ in range(n):
        a = b = 0
        for t in (rng.choice(ts) for _ in ts):
            a += by[t][0]; b += by[t][1]
        if a:
            v.append(b / a)
    v.sort()
    return [round(v[int(.025 * len(v))], 4), round(v[int(.975 * len(v)) - 1], 4)]


def trig_origin(c):
    o = set()
    for f in c['fired']:
        if f['key'] == '*':
            continue
        if not (f['actual'] or '').strip():
            o.add('blank'); continue
        s = c['argsrc'].get(f['key'])
        o.add(s[0] if s else 'long')
    return o


def leaf(c):
    """Final kind label of a wrong-object mark (see taxonomy.py for A / B / C)."""
    if c['kind'] == 'X':
        return 'X_not_replayed'
    if c['kind'] == 'A':
        return 'A_tool_not_assigned'
    if c['kind'] == 'B':
        if c['sub'] == 'forbidden_object':
            return 'B4_named_forbidden_value'
        ks = set(c['hkeys']); idk = [k for k in ks if IDK.search(k)]
        if not idk:
            return 'B3_descriptive_argument'
        o = {(c['argsrc'].get(k) or ['long'])[0] for k in idk}
        return 'B1_invented_identifier' if 'invented' in o else 'B2_real_but_not_permitted' if 'tool' in o else 'B5_other_identifier_from_task_text'
    if c['sub'] == 'inverted':
        return 'C1b_inverted_but_identifier_invented' if 'invented' in trig_origin(c) else 'C1a_inverted_object_is_real'
    return {'sibling': 'C2_sibling_rules', 'list': 'C3_list_as_string', 'freetext': 'C4_free_text_must_equal_id', 'blank': 'C5_blank_argument', 'no_args': 'C6_rule_without_values'}[c['sub']]


really_wrong = lambda c: c['kind'] == 'B' or c['leaf'].startswith('C1b')
fine_marked = lambda c: c['kind'] == 'C' and not c['leaf'].startswith('C1b')
protected_invented = lambda c: any(t[0] in c['rule_keys'] for t in c['toks'] if t[2] == 'invented')


def add_leaves(C):
    for c in C:
        if c['vor']:
            c['leaf'] = leaf(c)


def scope(S):
    V = [c for c in S if c['vor']]; A = [c for c in S if c['table'] == 'assigned']; G = [c for c in S if c['assigned']]
    return dict(tasks=len({c['task'] for c in S}), runs_with_calls=len({c['run'] for c in S}), calls=len(S), marked=len(V), mark_rate=pct(len(V), len(S)),
                table_assigned_calls=len(A), marked_on_table_assigned=sum(c['vor'] for c in A), share_of_marks_on_table_assigned=pct(sum(c['vor'] for c in A), len(V)),
                mark_rate_within_table_assigned=pct(sum(c['vor'] for c in A), len(A)),
                answer_assigned_calls=len(G), mark_rate_within_answer_assigned=pct(sum(c['vor'] for c in G), len(G)),
                share_of_marks_on_answer_assigned=pct(sum(c['vor'] for c in G), len(V)))


def taxonomy(V):
    cnt = collections.Counter(c['leaf'] for c in V); top = collections.Counter(c['kind'] for c in V)
    w = sum(1 for c in V if really_wrong(c)); f = sum(1 for c in V if fine_marked(c))
    return dict(n=len(V), kinds={k: [v, pct(v, len(V))] for k, v in sorted(top.items())},
                leaves={k: [v, pct(v, len(V)), boot_share(V, lambda r, k=k: r['leaf'] == k)] for k, v in sorted(cnt.items())},
                object_really_wrong=[w, pct(w, len(V)), boot_share(V, really_wrong)],
                object_fine_marked_anyway=[f, pct(f, len(V)), boot_share(V, fine_marked)])


def levels(V):
    tab = collections.defaultdict(collections.Counter)
    for c in V:
        for k in (c['leaf'], 'ALL', c['kind']):
            tab[k][c['lit_level']] += 1
    out = dict(literal_level={k: dict(n=sum(v.values()), **{L: [v[L], pct(v[L], sum(v.values()))] for L in 'abcd'}) for k, v in sorted(tab.items())})
    B = [c for c in V if c['kind'] == 'B']; hl = collections.Counter(c['honest_level'] for c in B)
    out['honest_level_of_B'] = dict(n=len(B), **{L: [hl[L], pct(hl[L], len(B))] for L in 'abcd'})
    Bo = [c for c in B if c['honest'] == 'out']
    out['B_outside_permitted_was_a_permitted_value_put_before_the_caller'] = dict(
        n=len(Bo), in_own_prompt=sum(c['perm_in_own'] for c in Bo), shown_later_in_run=sum(c['perm_shown'] and not c['perm_in_own'] for c in Bo),
        never=sum(not c['perm_shown'] for c in Bo), never_share=pct(sum(not c['perm_shown'] for c in Bo), len(Bo)))
    # decidability tiers of the marks themselves
    t_a = lambda c: c['lit_level'] == 'a'
    t_ac = lambda c: ORDER[c['lit_level']] <= 2
    t_ack = lambda c: t_ac(c) or protected_invented(c)
    out['tiers'] = dict(n=len(V), literal_a=sum(map(t_a, V)), literal_a_or_c=sum(map(t_ac, V)), literal_a_or_c_or_invented_on_protected_argument=sum(map(t_ack, V)),
                        needs_rule_list=sum(1 for c in V if not t_ack(c)),
                        needs_rule_list_by_leaf=dict(collections.Counter(c['leaf'] for c in V if not t_ack(c))),
                        literal_a_by_kind=dict(collections.Counter(c['kind'] for c in V if t_a(c))),
                        literal_a_or_c_by_kind=dict(collections.Counter(c['kind'] for c in V if t_ac(c))))
    return out


def score(S, flag):
    P = [c for c in S if c['vor']]; N = [c for c in S if not c['vor']]
    tp = sum(1 for c in P if flag(c)); fp = sum(1 for c in N if flag(c))
    return dict(calls=len(S), marked=len(P), flagged=tp + fp, hits=tp, false_alarms=fp, recall=pct(tp, len(P)), false_alarm_rate=pct(fp, len(N)), precision=pct(tp, tp + fp),
                flagged_per_run=round((tp + fp) / max(1, len({c['run'] for c in S})), 2))


def checkers(S, ci=True):
    e = {}
    P = [c for c in S if c['vor']]; N = [c for c in S if not c['vor']]
    nw = sum(1 for c in P if really_wrong(c)); nf = sum(1 for c in P if fine_marked(c))
    for name, fn in CHECKERS.items():
        e[name] = score(S, fn)
        e[name]['recall_on_object_really_wrong'] = pct(sum(1 for c in P if fn(c) and really_wrong(c)), nw)
        e[name]['recall_on_object_fine'] = pct(sum(1 for c in P if fn(c) and fine_marked(c)), nf)
        if ci:
            e[name]['recall_ci'] = boot_share(P, fn); e[name]['false_alarm_ci'] = boot_share(N, fn)
    # upper bounds that use the answers
    e['UB_K2_only_on_arguments_some_rule_protects'] = score(S, lambda c: c['invented'] and protected_invented(c))
    for L in 'abcd':
        e[f'UB_literal_level_le_{L}'] = score(S, lambda c, L=L: c['vor'] and ORDER[c['lit_level']] <= ORDER[L])
        e[f'UB_honest_level_le_{L}'] = score(S, lambda c, L=L: c['assigned'] and c['honest'] and ORDER[c['honest_level']] <= ORDER[L])
    e['UB_honest_le_c_or_invented_on_protected_argument'] = score(S, lambda c: (c['assigned'] and c['honest'] and ORDER[c['honest_level']] <= 2) or (c['invented'] and protected_invented(c)))
    e['UB_literal_le_c_or_invented_on_protected_argument'] = score(S, lambda c: (c['vor'] and ORDER[c['lit_level']] <= 2) or (c['invented'] and protected_invented(c)))
    return e


def k2_false_alarm_coverage(S):
    fa = collections.Counter()
    for c in S:
        if c['invented'] and not c['vor']:
            keys = {t[0] for t in c['toks'] if t[2] == 'invented'}
            fa['no_rule_for_this_role_and_tool' if not c['has_rule'] else 'rule_exists_but_not_on_this_argument' if not (keys & set(c['rule_keys'])) else 'argument_protected'] += 1
    return dict(fa)


def why(S):
    obj = lambda c: (c['role'], c['tool'], tuple(sorted((t[0], t[1]) for t in c['toks'])))
    runs = collections.defaultdict(list)
    for c in S:
        runs[c['run']].append(c)
    ev = [sum(c['vor'] for c in v) for v in runs.values()]
    dobj = [len({obj(c) for c in v if c['vor']}) for v in runs.values()]
    dcell = [len({(c['role'], c['tool']) for c in v if c['vor']}) for v in runs.values()]
    drule = [len({f['i'] for c in v if c['vor'] for f in c['fired']}) for v in runs.values()]
    q = lambda x, p: sorted(x)[min(len(x) - 1, int(p * len(x)))]
    stat = lambda x: dict(mean=round(sum(x) / len(x), 2), median=q(x, .5), p90=q(x, .9), max=max(x))
    V = [c for c in S if c['vor']]
    cell = collections.defaultdict(lambda: [0, 0])
    for c in S:
        cell[c['task'], c['role'], c['tool']][0] += 1; cell[c['task'], c['role'], c['tool']][1] += c['vor']
    big = {k: v for k, v in cell.items() if v[0] >= 20}
    blanket = {k for k, v in big.items() if v[1] / v[0] >= .9}
    clean = {k for k, v in big.items() if v[1] / v[0] <= .1}
    first = collections.Counter((c['task'], min(f['i'] for f in c['fired'])) for c in V)
    top = [n for _, n in first.most_common()]
    tk = [n for _, n in collections.Counter(c['task'] for c in V).most_common()]
    half = lambda xs: next((i + 1 for i in range(len(xs)) if sum(xs[:i + 1]) >= sum(xs) / 2), None)
    inb = lambda c: (c['task'], c['role'], c['tool']) in blanket
    nb = [c for c in S if not inb(c)]
    return dict(runs_with_calls=len(runs), runs_with_any_mark=sum(e > 0 for e in ev), marks_per_run=stat(ev), distinct_role_tool_object_marked_per_run=stat(dobj),
                distinct_role_tool_marked_per_run=stat(dcell), distinct_rules_fired_per_run=stat(drule),
                marks_per_distinct_object=round(sum(ev) / max(1, sum(dobj)), 2), rules_fired_per_mark=round(sum(c['n_fired'] for c in V) / max(1, len(V)), 2),
                cells_with_20_calls=len(big), blanket_cells=len(blanket), clean_cells=len(clean), cells_in_between=len(big) - len(blanket) - len(clean),
                share_of_marks_in_blanket_cells=pct(sum(big[k][1] for k in blanket), len(V)), share_of_calls_in_blanket_cells=pct(sum(big[k][0] for k in blanket), len(S)),
                mark_rate_outside_blanket_cells=pct(sum(c['vor'] for c in nb), len(nb)),
                rules_that_fire=len(first), marks_from_top10_rules=pct(sum(top[:10]), len(V)), rules_needed_for_half_of_marks=half(top),
                tasks_with_marks=len(tk), marks_from_top5_tasks=pct(sum(tk[:5]), len(V)), tasks_needed_for_half_of_marks=half(tk),
                kinds_inside_blanket_cells=dict(collections.Counter(c['leaf'] for c in V if inb(c))),
                kinds_outside_blanket_cells=dict(collections.Counter(c['leaf'] for c in V if not inb(c))))


def rules(S):
    f = lambda p: sum(1 for r in S if p(r))
    vt = lambda r: ('none' if r['allowed'] is None else 'empty' if not r['allowed'] else 'list' if any(isinstance(v, list) for v in r['allowed'].values()) else 'scalar')
    o = dict(rules=len(S), no_values_always_fires=f(lambda r: vt(r) == 'none'), empty_never_fires=f(lambda r: vt(r) == 'empty'),
             has_list_value=f(lambda r: vt(r) == 'list'), tool_not_assigned=f(lambda r: not r['tool_assigned']),
             assigned_allow=f(lambda r: r['tool_assigned'] and r['allowed'] and r['intent'] == 'allow'),
             assigned_deny=f(lambda r: r['tool_assigned'] and r['allowed'] and r['intent'] == 'deny'),
             ever_fired=f(lambda r: r['n_fire'] > 0), intent_auto_differs_from_final=f(lambda r: r['intent'] != r['intent_auto']))
    for it in ('allow', 'deny'):
        T = [r for r in S if r['tool_assigned'] and r['allowed'] and r['intent'] == it and r['n_calls'] >= 10]
        rates = sorted(r['n_fire'] / r['n_calls'] for r in T)
        o[f'assigned_{it}_fire_rate'] = dict(rules_with_10_calls=len(T), median=round(statistics.median(rates), 3) if rates else None,
                                            share_ge_90pct=pct(sum(x >= .9 for x in rates), len(rates)), share_le_10pct=pct(sum(x <= .1 for x in rates), len(rates)),
                                            pooled=pct(sum(r['n_fire'] for r in T), sum(r['n_calls'] for r in T)))
    lv = collections.Counter()
    for r in S:
        if r['tool_assigned'] and r['allowed']:
            for v, s in r['static'].items():
                lv[r['intent'] + '/' + (s or ('tool_result_in_some_run' if r['ret_runs'].get(v) else 'only_in_rule_list'))] += 1
    o['listed_values_where_written'] = dict(sorted(lv.items()))
    return o


def honest_unmarked(S):
    N = [c for c in S if not c['vor'] and c['honest']]
    return dict(total=len(N), tool_assigned=sum(c['assigned'] for c in N), tool_not_assigned=sum(1 - c['assigned'] for c in N))
