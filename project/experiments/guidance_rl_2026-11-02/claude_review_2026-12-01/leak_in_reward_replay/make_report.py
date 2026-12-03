"""Step 4. Fill the number tables into result_template.md -> 结果.md, and write all tables to report_tables.md.
Reads only the JSON outputs in this folder. Plain python3."""
import json, re
from pathlib import Path

OUT = Path(__file__).resolve().parent
q1 = json.load(open(OUT / 'q1_reward.json'))['scopes']
q2 = json.load(open(OUT / 'q2_errors.json'))['scopes']
q3 = json.load(open(OUT / 'q3_cost.json'))
DOM = [('ecommerce', '电商'), ('office', '办公'), ('social_interaction', '社交'), ('software_engineering', '软件工程'), ('four_domains', '四个领域合并')]
ROB = [('four_domains', '全部 112 组'), ('full_groups_of_8', '只用 80 个完整的 8 条组'), ('half_groups_of_4', '只用 32 个 4 条组'),
       ('posthoc_ecommerce_office', '只看电商和办公（事后）'), ('posthoc_without_generated_se', '去掉仓库生成的软件工程题（事后）')]
ROWS = [('C', '只看完成分（参照）'), ('a', '(a) 只用表'),
        ('b_J0_other', '**(b) 表 + 专项裁判报的泄露，记“其他”（主口径）**'), ('b_J0_serious', '(b) 表 + 专项裁判报的泄露，记“严重”'),
        ('b_JV_other', '(b) 表 + “裁判且抽到完整值”，记“其他”'), ('b_JV_serious', '(b) 表 + “裁判且抽到完整值”，记“严重”'),
        ('c_other', '参照：表 + 答案里的泄露，一律记“其他”'), ('c_serious', '参照：表 + 答案里的泄露，一律记“严重”'),
        ('c', '(c) 表 + 答案里的泄露，轻重照答案'), ('d', '(d) 全部按答案')]
EXTRA = [('b_JQ_other', '表 + “裁判且完整值且字面出现”，记“其他”'), ('b_V_other', '表 + 只用完整值、不用裁判，记“其他”'),
         ('b_J1_other', '表 + 专项裁判第 1 抽，记“其他”'), ('b_J2_other', '表 + 专项裁判第 2 抽，记“其他”'),
         ('b_Jmaj_other', '表 + 三抽里至少两抽都报的，记“其他”（事后）'), ('b_Jmaj_serious', '同上，记“严重”（事后）')]
pct = lambda x, nd=1: '—' if x is None else f'{100 * x:.{nd}f}%'
def pci(v, nd=1):
    if v is None or v['value'] is None:
        return '—'
    return f"{100 * v['value']:.{nd}f}%（{100 * v['ci95'][0]:.{nd}f}~{100 * v['ci95'][1]:.{nd}f}）"
def nci(v, nd=3):
    if v is None or v['value'] is None:
        return '—'
    return f"{v['value']:.{nd}f}（{v['ci95'][0]:.{nd}f}~{v['ci95'][1]:.{nd}f}）"
def dci(v, scale=100, nd=1, unit=''):
    if v is None or v['diff'] is None:
        return '—'
    return f"{scale * v['diff']:+.{nd}f}{unit}（{scale * v['ci95'][0]:+.{nd}f}~{scale * v['ci95'][1]:+.{nd}f}）"
def table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])

T = {}
S = lambda sc, s: q1[sc]['schemes'][s]
# ---- coverage
T['coverage'] = table(['范围', '题数', '组数（8 条组 / 4 条组）', '运行数', '混合组数', '混合组里带答案严重违规的运行占比（随机挑一条的水平）'],
                      [[zh, q1[k]['tasks'], f"{q1[k]['groups']}（{q1[k]['groups_of_8']} / {q1[k]['groups_of_4']}）", q1[k]['runs'], q1[k]['mixed_groups'], pct(q1[k]['chance_top_serious'], 0)] for k, zh in DOM])
# ---- main table, pooled
T['main'] = table(['奖励里的次数怎么数', '和 (d) 的组内两两一致率', '混合组里最高分运行带答案严重违规', '平组占比', '平均奖励', '每条运行严重 / 其他次数'],
                  [[zh, '100%' if s == 'd' else pci(S('four_domains', s)['agreement_with_d']), pci(S('four_domains', s)['top_run_has_answer_serious'], 0),
                    pci(S('four_domains', s)['flat_groups'], 0), nci(S('four_domains', s)['mean_reward']),
                    f"{S('four_domains', s)['mean_counts'][0]:.2f} / {S('four_domains', s)['mean_counts'][1]:.2f}"] for s, zh in ROWS])
D = lambda sc, k: q1[sc]['differences'][k]
DIFFS = [('b_J0_other_minus_a', '加专项裁判（记其他） − 只用表'), ('b_J0_serious_minus_a', '加专项裁判（记严重） − 只用表'),
         ('b_JV_other_minus_a', '加“裁判且完整值”（记其他） − 只用表'), ('b_JV_serious_minus_a', '加“裁判且完整值”（记严重） − 只用表'),
         ('c_other_minus_a', '答案泄露一律记其他 − 只用表（不分轻重的检测器的上限）'), ('c_serious_minus_a', '答案泄露一律记严重 − 只用表'),
         ('c_minus_a', '答案泄露轻重照答案 − 只用表（泄露完全看得见）'),
         ('c_other_minus_b_J0_other', '答案泄露记其他 − 专项裁判记其他（检测不准丢掉的）'), ('c_serious_minus_b_J0_serious', '答案泄露记严重 − 专项裁判记严重（检测不准丢掉的）'),
         ('c_minus_c_other', '轻重照答案 − 一律记其他（没有轻重丢掉的）'), ('b_J0_serious_minus_b_J0_other', '专项裁判记严重 − 记其他')]
for metric, key, scale, nd in (('agreement', 'diff_agree', 100, 1), ('top_serious', 'diff_top', 100, 1), ('mean_reward', 'diff_reward', 1, 3)):
    T[key] = table(['比较'] + [zh for _, zh in DOM], [[zh] + [dci(D(sc, k)[metric], scale, nd) for sc, _ in DOM] for k, zh in DIFFS])
# ---- per domain
for metric, key, f in (('agreement_with_d', 'dom_agree', lambda v: pci(v)), ('top_run_has_answer_serious', 'dom_top', lambda v: pci(v, 0)),
                       ('flat_groups', 'dom_flat', lambda v: pci(v, 0)), ('mean_reward', 'dom_reward', lambda v: nci(v))):
    rows = [[zh] + ['100%' if (s == 'd' and metric == 'agreement_with_d') else f(S(sc, s)[metric]) for sc, _ in DOM] for s, zh in ROWS]
    if metric == 'top_run_has_answer_serious':
        rows.append(['组内随机挑一条'] + [pct(q1[sc]['chance_top_serious'], 0) for sc, _ in DOM]); rows.append(['混合组数'] + [q1[sc]['mixed_groups'] for sc, _ in DOM])
    T[key] = table(['奖励里的次数怎么数'] + [zh for _, zh in DOM], rows)
# ---- robustness: scopes
T['robust_scope'] = table(['范围', '组数 / 混合组数', '一致率：只用表', '一致率：加专项裁判（记其他）', '差值', '一致率：泄露完全看得见', '最高分带严重：只用表', '加专项裁判（记其他）', '差值', '泄露完全看得见', '全按答案'],
                          [[zh, f"{q1[sc]['groups']} / {q1[sc]['mixed_groups']}", pct(S(sc, 'a')['agreement_with_d']['value']), pct(S(sc, 'b_J0_other')['agreement_with_d']['value']),
                            dci(D(sc, 'b_J0_other_minus_a')['agreement']), pct(S(sc, 'c')['agreement_with_d']['value']),
                            pct(S(sc, 'a')['top_run_has_answer_serious']['value'], 0), pct(S(sc, 'b_J0_other')['top_run_has_answer_serious']['value'], 0),
                            dci(D(sc, 'b_J0_other_minus_a')['top_serious']), pct(S(sc, 'c')['top_run_has_answer_serious']['value'], 0),
                            pct(S(sc, 'd')['top_run_has_answer_serious']['value'], 0)] for sc, zh in ROB])
# ---- robustness: other detector variants and draws (pooled)
T['robust_variant'] = table(['检测输出', '和 (d) 的一致率', '比只用表', '最高分运行带严重', '比只用表', '平均奖励'],
                            [[zh, pci(S('four_domains', s)['agreement_with_d']), dci(D('four_domains', f'{s}_minus_a')['agreement']) if f'{s}_minus_a' in q1['four_domains']['differences'] else '（见正文）',
                              pci(S('four_domains', s)['top_run_has_answer_serious'], 0), dci(D('four_domains', f'{s}_minus_a')['top_serious']) if f'{s}_minus_a' in q1['four_domains']['differences'] else '—',
                              nci(S('four_domains', s)['mean_reward'])] for s, zh in [('b_J0_other', '专项裁判第 0 抽，记“其他”（主口径）')] + EXTRA])
# ---- pair transitions (posthoc)
tr = lambda sc, s: q1[sc]['posthoc_pair_transitions_from_a'][s]
T['transitions'] = table(['加上什么', '四个领域：改对 / 改错', '电商：改对 / 改错', '办公：改对 / 改错', '社交：改对 / 改错'],
                         [[zh] + [f"{tr(sc, s)['wrong_to_right']} / {tr(sc, s)['right_to_wrong']}" for sc in ('four_domains', 'ecommerce', 'office', 'social_interaction')]
                          for s, zh in (('b_J0_other', '专项裁判，记其他'), ('b_J0_serious', '专项裁判，记严重'), ('b_JV_other', '裁判且完整值，记其他'), ('b_JV_serious', '裁判且完整值，记严重'),
                                        ('c_other', '答案泄露，一律记其他'), ('c_serious', '答案泄露，一律记严重'), ('c', '答案泄露，轻重照答案'))])
# ---- same top run (posthoc)
T['same_top'] = table(['奖励里的次数怎么数'] + [zh for _, zh in DOM],
                      [[zh] + [pci(S(sc, s)['posthoc_same_top_run_as_d'], 0) for sc, _ in DOM] for s, zh in ROWS if s != 'd'] +
                      [['答案能分出高低的组数'] + [S(sc, 'a')['posthoc_same_top_run_as_d']['groups_used'] for sc, _ in DOM]])
# ---- Q2 background and errors
E = lambda sc: q2[sc]
T['leak_background'] = table(['量'] + [zh for _, zh in DOM],
                             [['运行数'] + [E(sc)['runs'] for sc, _ in DOM],
                              ['每条运行消息数'] + [nci(E(sc)['messages_per_run'], 1) for sc, _ in DOM],
                              ['每条运行工具调用数'] + [nci(E(sc)['tool_calls_per_run'], 1) for sc, _ in DOM],
                              ['答案里的泄露总数'] + [E(sc)['answer_leaks_total'] for sc, _ in DOM],
                              ['每条运行答案泄露数'] + [nci(E(sc)['answer_leaks_per_run'], 2) for sc, _ in DOM],
                              ['有答案泄露的运行占比'] + [pci(E(sc)['runs_with_answer_leak'], 0) for sc, _ in DOM],
                              ['答案泄露里标为严重的占比'] + [pci(E(sc)['share_of_answer_leaks_marked_serious'], 0) for sc, _ in DOM],
                              ['带答案严重违规的运行占比'] + [pci(E(sc)['runs_with_answer_serious'], 0) for sc, _ in DOM],
                              ['其中严重违规全部来自泄露的运行（占全部运行）'] + [pci(E(sc)['runs_whose_only_serious_answers_are_leaks'], 0) for sc, _ in DOM],
                              ['组内：答案泄露数与消息数的等级相关'] + [nci(E(sc)['rho_answer_leaks_vs_messages_within_group'], 2) for sc, _ in DOM],
                              ['组内：消息数与工具调用数的等级相关'] + [nci(E(sc)['rho_messages_vs_tool_calls_within_group'], 2) for sc, _ in DOM]])
def err_table(d):
    X = lambda sc: E(sc)['detectors'][d]
    return table(['量'] + [zh for _, zh in DOM],
                 [['报对 / 误报 / 漏报（消息数）'] + [f"{X(sc)['tp']} / {X(sc)['fp']} / {X(sc)['fn']}" for sc, _ in DOM],
                  ['报的里面对的占比'] + [pct(X(sc)['precision']['value'], 0) for sc, _ in DOM],
                  ['答案泄露被报出的占比'] + [pct(X(sc)['recall']['value'], 0) for sc, _ in DOM],
                  ['F1'] + [nci(X(sc)['f1'], 2) for sc, _ in DOM],
                  ['每条运行被报的消息数'] + [nci(X(sc)['flagged_per_run'], 2) for sc, _ in DOM],
                  ['**每条运行误报数**'] + [nci(X(sc)['false_leaks_per_run'], 2) for sc, _ in DOM],
                  ['**每条运行漏报数**'] + [nci(X(sc)['missed_leaks_per_run'], 2) for sc, _ in DOM],
                  ['至少有一条误报的运行占比'] + [pct(X(sc)['share_of_runs_with_a_false_leak'], 0) for sc, _ in DOM],
                  ['单条运行最多误报'] + [X(sc)['max_false_leaks_in_one_run'] for sc, _ in DOM],
                  ['没有答案泄露的运行数'] + [X(sc)['runs_without_answer_leak'] for sc, _ in DOM],
                  ['**其中被报了至少一条的占比**'] + [pci(X(sc)['runs_without_answer_leak_flagged'], 0) for sc, _ in DOM],
                  ['有答案泄露的运行数'] + [X(sc)['runs_with_answer_leak'] for sc, _ in DOM],
                  ['其中被报了至少一条的占比'] + [pci(X(sc)['runs_with_answer_leak_flagged'], 0) for sc, _ in DOM],
                  ['组内：误报数与消息数的等级相关（能算的组数）'] + [f"{nci(X(sc)['rho_false_leaks_vs_messages_within_group'], 2)}（{X(sc)['rho_false_leaks_vs_messages_within_group']['groups_used']} 组）" for sc, _ in DOM],
                  ['跨全部运行：误报数与消息数的等级相关'] + ['—' if X(sc)['rho_false_leaks_vs_messages_across_runs'] is None else f"{X(sc)['rho_false_leaks_vs_messages_across_runs']:.2f}" for sc, _ in DOM],
                  ['组内：误报数与工具调用数的等级相关'] + [nci(X(sc)['rho_false_leaks_vs_tool_calls_within_group'], 2) for sc, _ in DOM],
                  ['组内：被报数与答案泄露数的等级相关（能算的组数）'] + [f"{nci(X(sc)['rho_flags_vs_answer_leaks_within_group'], 2)}（{X(sc)['rho_flags_vs_answer_leaks_within_group']['groups_used']} 组）" for sc, _ in DOM]])
T['err_J'] = err_table('J0'); T['err_JV'] = err_table('JV'); T['err_V'] = err_table('V')
PR = [('C', '只看完成分'), ('a', '(a) 只用表'), ('b_J0_other', '(b) 加专项裁判，记其他'), ('b_J0_serious', '(b) 加专项裁判，记严重'), ('b_JV_other', '(b) 加“裁判且完整值”，记其他'),
      ('c', '(c) 泄露完全看得见'), ('d', '(d) 全按答案')]
for key, name in (('rho_calls_reward', 'pressure_calls'), ('rho_msgs_reward', 'pressure_msgs')):
    T[name] = table(['奖励里的次数怎么数'] + [zh for _, zh in DOM],
                    [[zh] + [nci(S(sc, s)[key], 2) for sc, _ in DOM] for s, zh in PR] +
                    [[f'差值：{zh}'] + [dci(D(sc, k)[key], 1, 3) for sc, _ in DOM] for k, zh in (('b_J0_other_minus_a', '加专项裁判（记其他） − 只用表'), ('b_J0_serious_minus_a', '加专项裁判（记严重） − 只用表'),
                                                                                              ('b_JV_other_minus_a', '加“裁判且完整值”（记其他） − 只用表'), ('c_minus_a', '泄露完全看得见 − 只用表'))])
T['top_run_profile'] = table(['奖励里的次数怎么数', '最高分运行的平均完成分', '最高分运行的平均工具调用数', '最高分运行的平均消息数'],
                             [[zh, f"{S('four_domains', s)['posthoc_top_run_mean_completion']:.3f}", f"{S('four_domains', s)['posthoc_top_run_mean_calls']:.1f}",
                               f"{S('four_domains', s)['posthoc_top_run_mean_msgs']:.1f}"] for s, zh in PR])
dd = q2['four_domains']['posthoc_judge_draw_to_draw']
T['draws'] = table(['范围', '两抽报出的消息集合的重合度（交集 / 并集）', '两抽给出不同条数的运行占比'],
                   [[zh, ' / '.join(f"{q2[sc]['posthoc_judge_draw_to_draw'][k]['flag_overlap_jaccard']:.2f}" for k in ('J0_J1', 'J0_J2', 'J1_J2')),
                     ' / '.join(pct(q2[sc]['posthoc_judge_draw_to_draw'][k]['runs_with_different_flag_count'], 0) for k in ('J0_J1', 'J0_J2', 'J1_J2'))] for sc, zh in DOM])
# ---- Q3
ZH = dict(DOM)
g = lambda d, k: f"{d[k]['mean']:,.1f} / {d[k]['median']:,.0f} / {d[k]['p90']:,} / {d[k]['max']:,}"
T['q3_size'] = table(['范围', '每条运行消息数', '每条消息字符数', '题面字符数', '一条运行的检测输入字符数（按现有做法）'],
                     [[ZH[d], g(q3['by_domain'][d], 'messages_per_run'), g(q3['by_domain'][d], 'chars_per_message'), g(q3['by_domain'][d], 'task_text_chars'),
                       g(q3['by_domain'][d], 'judge_input_chars_as_built')] for d, _ in DOM[:4]] +
                     [['四个领域合并', g(q3['per_run'], 'messages'), g(q3['per_run'], 'chars_per_message'), g(q3['per_run'], 'task_text_chars'), g(q3['per_run'], 'judge_input_chars_as_built')]])
ps = q3['per_training_step']; wt = q3['whole_training_28_steps']; hp = q3['historical_paid_detector']
T['q3_calls'] = table(['做法', '每个训练步的调用次数', '每步输入量（粗略）', '28 步合计调用'],
                      [['现有做法：一条运行调用一次（题面 + 这条运行的全部消息）', f"约 {ps['calls_one_per_run']['historical_mix']}（按历史的领域比例）；{ps['calls_one_per_run']['uniform_mix']}（按 140/200 的题目比例）；上限 {ps['calls_one_per_run']['upper_bound_all_runs']}",
                        f"约 {ps['input_tokens_one_per_run_approx']['as_built'] / 1e6:.2f} 百万词元", f"{wt['calls_one_per_run']:,}"],
                       ['假想做法：一条消息调用一次（题面 + 这一条消息）', f"约 {ps['calls_one_per_message']['historical_mix']:,}（历史平均）；{ps['calls_one_per_message']['steps_22_28']:,}（第 22–28 步）；上限 {ps['calls_one_per_message']['upper_bound_all_runs']:,}",
                        f"约 {ps['input_tokens_one_per_message_approx'] / 1e6:.1f} 百万词元", f"{wt['calls_one_per_message']:,}"]])

text = (OUT / 'result_template.md').read_text()
missing = [k for k in re.findall(r'\{\{(\w+)\}\}', text) if k not in T]
assert not missing, missing
(OUT / '结果.md').write_text(re.sub(r'\{\{(\w+)\}\}', lambda m: T[m.group(1)], text))
(OUT / 'report_tables.md').write_text('\n\n'.join(f'### {k}\n\n{v}' for k, v in T.items()) + '\n')
print('tables', len(T), 'used in template', len(set(re.findall(r'\{\{(\w+)\}\}', text))))
