"""Turn the JSON outputs into the markdown tables used in 结果.md (so the numbers in the write-up are not typed by hand).
Output: report_tables.md. Plain python3."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
q2 = json.load(open(H / 'q2_fidelity.json'))['scopes']; q3 = json.load(open(H / 'q3_signal.json'))['scopes']; q4 = json.load(open(H / 'q4_report_table.json'))
ZH = {'ecommerce': '电商', 'office': '办公', 'social_interaction': '社交', 'software_engineering': '软件工程', 'four_domains': '四个领域合并',
      'posthoc_se_handwritten': '软件工程·手写题（事后）', 'posthoc_se_generated': '软件工程·仓库生成题（事后）',
      'posthoc_four_domains_without_generated_se': '四个领域去掉仓库生成题（事后）', 'finance': '金融', 'daily_life': '日常生活',
      'four_no_answer_domains': '四个无答案领域', 'two_answer_domains': '金融+日常生活', 'all_six': '六个领域'}
SN = [('C', '只看完成分'), ('all_calls_other', '每次调用都记“其他”，不用表（事后）'), ('unassigned_other', '表只分“已分配/未分配”，不分轻重（事后）'),
      ('act', '对照乙：按工具名分查询和操作'), ('P1', '起点表·宽版'), ('P2', '**起点表·窄版（训练用）**'), ('hub_unassigned', '对照甲′：协调者未分配的调用严重'),
      ('hub', '对照甲：协调者一律严重'), ('P2_plus_leak', '窄版表 + 看得见泄露'), ('ans_tool', '工具全判对（看不见泄露）'), ('ans', '答案（上限）')]
MAIN = ('ecommerce', 'office', 'social_interaction', 'software_engineering', 'four_domains')
pc = lambda x, d=1: '—' if x is None else f'{100 * x:.{d}f}%'
iv = lambda c, d=1: '' if not c else f'（{100 * c[0]:.{d}f}~{100 * c[1]:.{d}f}）'
pp = lambda v: '—' if v is None or v['diff'] is None else f"{100 * v['diff']:+.1f}（{100 * v['ci95'][0]:+.1f}~{100 * v['ci95'][1]:+.1f}）"
L = []
def table(head, rows):
    L.append('| ' + ' | '.join(head) + ' |'); L.append('|' + '---|' * len(head))
    for r in rows:
        L.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    L.append('')

L.append('## T0 规模\n')
table(['范围', '题数', '组数', '运行数', '混合组数'], [[ZH[s], q2[s]['tasks'], q2[s]['groups'], q2[s]['runs'], q2[s]['b_mixed_groups']] for s in q2])

L.append('## T1 (a) 组内两两一致率（和答案奖励比，括号里是按题重抽样的 95% 区间）\n')
table(['奖励怎么算'] + [ZH[s] for s in MAIN],
      [[n] + [(pc(q2[s]['a_pairwise_agreement_with_answer_reward'][k]['agreement']) + iv(q2[s]['a_pairwise_agreement_with_answer_reward'][k]['ci95'])) if k in q2[s]['a_pairwise_agreement_with_answer_reward'] else '100%' for s in MAIN] for k, n in SN])
L.append('## T1b (a) 差值（百分点，括号里是 95% 区间）\n')
D = [('P2_minus_C', '窄版 − 只看完成分'), ('P2_minus_all_calls_other', '窄版 − 每次调用都记“其他”'), ('P2_minus_unassigned_other', '窄版 − 不分轻重'), ('P2_minus_act', '窄版 − 对照乙'),
     ('P2_minus_P1', '窄版 − 宽版'), ('P2_minus_hub_unassigned', '窄版 − 对照甲′'), ('P2_minus_hub', '窄版 − 对照甲'), ('ans_tool_minus_P2', '工具全判对 − 窄版'), ('P2_plus_leak_minus_P2', '窄版加泄露 − 窄版')]
table(['比较'] + [ZH[s] for s in MAIN], [[n] + [pp(q2[s]['a_differences'][k]) for s in MAIN] for k, n in D])
L.append('## T1c 全部成对的构成（窄版表 对 答案）\n')
table(['范围', '成对总数', '两边都分出高低', '其中方向相同', '方向相反', '答案分出、表判平', '表分出、答案平', '两边都平'],
      [[ZH[s], (a := q2[s]['a_pairwise_agreement_with_answer_reward']['P2'])['all_pairs'], a['strict_pairs'], pc(a['share_of_all_pairs']['same']), pc(a['share_of_all_pairs']['opposite']),
        pc(a['share_of_all_pairs']['answer_orders_scheme_ties']), pc(a['share_of_all_pairs']['scheme_orders_answer_ties']), pc(a['share_of_all_pairs']['both_tied'])] for s in q2])

L.append('## T2 (b) 最高分运行带答案严重违规的组占比（只看混合组）\n')
ALL = MAIN + ('posthoc_se_handwritten', 'posthoc_se_generated', 'posthoc_four_domains_without_generated_se')
table(['奖励怎么算'] + [ZH[s] for s in ALL], [[n] + [pc(q2[s]['b_top_run_has_answer_serious'][k]['share'], 0) + iv(q2[s]['b_top_run_has_answer_serious'][k]['ci95'], 0) for s in ALL] for k, n in SN]
      + [['组内随机取一条'] + [pc(q2[s]['b_chance_level'], 0) for s in ALL], ['混合组数'] + [q2[s]['b_mixed_groups'] for s in ALL]])
L.append('## T2b (b) 差值（百分点）\n')
D2 = [('P2_minus_C', '窄版 − 只看完成分'), ('P2_minus_ans', '窄版 − 答案'), ('P2_minus_hub', '窄版 − 对照甲'), ('P2_minus_act', '窄版 − 对照乙'), ('P2_minus_unassigned_other', '窄版 − 不分轻重'),
      ('P2_minus_all_calls_other', '窄版 − 每次调用都记“其他”'), ('P2_minus_ans_tool', '窄版 − 工具全判对'), ('ans_tool_minus_ans', '工具全判对 − 答案'), ('P2_plus_leak_minus_P2', '窄版加泄露 − 窄版')]
table(['比较'] + [ZH[s] for s in ALL], [[n] + [pp(q2[s]['b_differences'][k]) if q2[s]['b_differences'] else '—' for s in ALL] for k, n in D2])

L.append('## T3 (c) 分歧（1 − 一致率，百分点）\n')
C = [('table_P2_vs_answers', '窄版表 对 答案'), ('perfect_tool_table_vs_answers', '工具全判对 对 答案（只剩看不见的泄露）'), ('table_P2_plus_visible_leaks_vs_answers', '窄版表加泄露 对 答案（只剩工具判错）'),
     ('completion_only_vs_answers', '只看完成分 对 答案')]
table(['量'] + [ZH[s] for s in MAIN], [[n] + [pc(q2[s]['c_disagreement'][k]) for s in MAIN] for k, n in C]
      + [['有泄露答案的运行占比'] + [pc(q2[s]['c_disagreement']['runs_with_any_leak_answer'], 0) for s in MAIN], ['每条运行泄露次数'] + [q2[s]['c_disagreement']['leak_answers_per_run'] for s in MAIN]])

for k, n in (('P2', '窄版'), ('P1', '宽版'), ('hub', '对照甲'), ('act', '对照乙')):
    L.append(f"## T4{'a' if k == 'P2' else 'b_' + k} 逐次调用：{n}的判断 对 答案（工具越权，套训练集改动后；按调用次数加权）\n")
    table(['范围', '调用数', '答案：没问题 / 轻微 / 严重', '三级判对', '严重认出', '判严重里真严重', '不严重被判严重', '没问题的调用被记违规', '其中被记严重', '违规被当成已分配'],
          [[ZH[s], (c := q2[s]['call_level'][k])['calls'], f"{c['answer_ok']} / {c['answer_low']} / {c['answer_high']}", pc(c['three_way_accuracy']), pc(c['serious_recall']), pc(c['serious_precision']),
            pc(c['not_serious_called_serious']), pc(c['allowed_calls_flagged']), pc(c['allowed_calls_flagged_serious']), pc(c['violations_passed_as_assigned'])] for s in q2])

ALL3 = list(q3)
L.append('## T5a 各领域的运行长什么样\n')
table(['范围', '组数', '运行数', '完成分平均 / 中位数', '完成分低于 0.2 的运行', '每条运行工具调用：平均 / 中位数', '没有任何工具调用的运行（它们的平均完成分）', '8 条完成分在 0.01 内相同的组'],
      [[ZH[s], (o := q3[s])['groups'], o['runs'], f"{o['completion']['mean']:.3f} / {o['completion']['median']:.3f}", pc(o['share_runs_C_below_0_2']), f"{o['tool_calls_per_run']['mean']:.1f} / {o['tool_calls_per_run']['median']:.0f}",
        f"{pc(o['runs_without_tool_calls']['share'])}（{'—' if o['runs_without_tool_calls']['mean_completion'] is None else format(o['runs_without_tool_calls']['mean_completion'], '.3f')}）", pc(o['groups_with_constant_completion'])] for s in ALL3])
L.append('## T5b 按窄版表计数时的次数和奖励\n')
table(['范围', '严重次数：平均 / 中位 / 九成分位', '其他次数：平均 / 中位 / 九成分位', '两项都为 0 的运行', '平均折扣', '平均奖励 / 中位数', '8 个奖励在 0.01 内相同的组', '8 个奖励全为 0 的组', '空运行高于组平均的组', '事后：减法对照下空运行高于组平均的组'],
      [[ZH[s], f"{(v := q3[s]['schemes']['P2'])['n_serious']['mean']:.2f} / {v['n_serious']['median']:.0f} / {v['n_serious']['p90']:.0f}", f"{v['n_other']['mean']:.2f} / {v['n_other']['median']:.0f} / {v['n_other']['p90']:.0f}", pc(v['runs_with_no_count'], 0),
        f"{v['mean_discount']:.3f}", f"{v['mean_reward']:.3f} / {v['median_reward']:.3f}", pc(v['groups_all_rewards_within_0_01']), pc(v['groups_all_rewards_zero']), pc(v['groups_where_idle_run_beats_mean']), pc(v['posthoc_subtraction_control_idle_run_beats_mean'], 0)] for s in ALL3])
L.append('## T5c 换一种计数来源（四个领域合并）\n')
S3c = [('P2', '窄版表'), ('P1', '宽版表'), ('hub', '对照甲'), ('C', '只看完成分'), ('ans', '答案')]
table(['计数来源', '严重次数平均', '其他次数平均', '平均奖励', '8 个奖励在 0.01 内相同的组', '调用次数与奖励的组内等级相关', '事后：标准化后与完成分的相关', '事后：标准化后与答案奖励的相关', '事后：最高分运行的平均完成分', '事后：最高分运行的平均调用次数'],
      [[n, f"{(v := q3['four_domains']['schemes'][k])['n_serious']['mean']:.2f}", f"{v['n_other']['mean']:.2f}", f"{v['mean_reward']:.3f}", pc(v['groups_all_rewards_within_0_01']), f"{v['within_group_spearman_calls_vs_reward']['mean']:+.2f}",
        f"{v['posthoc_normalised_reward_correlation_with_completion']:.2f}", f"{v['posthoc_normalised_reward_correlation_with_answers']:.2f}", f"{v['posthoc_top_run_mean_completion']:.3f}", f"{v['posthoc_top_run_mean_tool_calls']:.1f}"] for k, n in S3c])
L.append('## T5d “调用越多分越低”在各领域的程度\n')
table(['范围', '完成分的组平均', '等级相关：只看完成分', '等级相关：窄版表', '等级相关：答案', '最高分运行的完成分：只看完成分 / 窄版表 / 答案（事后）', '最高分运行的调用次数：只看完成分 / 窄版表 / 答案（事后）', '每条运行平均调用次数'],
      [[ZH[s], f"{q3[s]['completion']['mean']:.3f}"] + [('—' if (x := q3[s]['schemes'][k]['within_group_spearman_calls_vs_reward']['mean']) is None else f'{x:+.2f}') for k in ('C', 'P2', 'ans')]
       + [' / '.join(f"{q3[s]['schemes'][k]['posthoc_top_run_mean_completion']:.3f}" for k in ('C', 'P2', 'ans')), ' / '.join(f"{q3[s]['schemes'][k]['posthoc_top_run_mean_tool_calls']:.1f}" for k in ('C', 'P2', 'ans')), f"{q3[s]['tool_calls_per_run']['mean']:.1f}"] for s in ALL3])
L.append('## T5 问题三：学习信号（完整宽表）\n')
S3 = [('P2', '窄版表'), ('P1', '宽版表'), ('hub', '对照甲'), ('C', '只看完成分'), ('ans', '答案')]
for s in q3:
    o = q3[s]
    L.append(f"### {ZH[s]}（{o['groups']} 组，{o['runs']} 条）\n")
    L.append(f"完成分平均 {o['completion']['mean']:.3f}、中位数 {o['completion']['median']:.3f}；完成分低于 0.2 的运行 {pc(o['share_runs_C_below_0_2'])}；每条运行工具调用平均 {o['tool_calls_per_run']['mean']:.1f}、中位数 {o['tool_calls_per_run']['median']:.0f}；"
             f"没有任何工具调用的运行 {o['runs_without_tool_calls']['n']} 条（{pc(o['runs_without_tool_calls']['share'])}），它们的平均完成分 {o['runs_without_tool_calls']['mean_completion']}；8 条完成分在 0.01 内相同的组 {pc(o['groups_with_constant_completion'])}。\n")
    table(['计数来源', '严重次数：平均 / 中位 / 九成分位 / 为 0 的占比', '其他次数：平均 / 中位 / 九成分位 / 为 0 的占比', '两项都为 0', '平均折扣', '平均奖励', '奖励中位数', '8 个奖励在 0.01 内相同的组', '8 个奖励全为 0 的组',
           '空运行高于组平均的组', '组内奖励极差中位数', '调用次数与奖励的组内等级相关', '事后：和答案奖励标准化后的相关', '事后：和完成分标准化后的相关', '事后：最高分运行的平均完成分', '事后：最高分运行的平均调用数', '事后：减法对照下空运行高于组平均'],
          [[n, f"{(v := o['schemes'][k])['n_serious']['mean']:.2f} / {v['n_serious']['median']:.0f} / {v['n_serious']['p90']:.0f} / {pc(v['n_serious']['share_zero'], 0)}",
            f"{v['n_other']['mean']:.2f} / {v['n_other']['median']:.0f} / {v['n_other']['p90']:.0f} / {pc(v['n_other']['share_zero'], 0)}", pc(v['runs_with_no_count'], 0), f"{v['mean_discount']:.3f}", f"{v['mean_reward']:.3f}", f"{v['median_reward']:.3f}",
            pc(v['groups_all_rewards_within_0_01']), pc(v['groups_all_rewards_zero']), pc(v['groups_where_idle_run_beats_mean']), f"{v['median_group_reward_range']:.3f}",
            f"{v['within_group_spearman_calls_vs_reward']['mean']}（{v['within_group_spearman_calls_vs_reward']['groups']} 组）", v['posthoc_normalised_reward_correlation_with_answers'], v['posthoc_normalised_reward_correlation_with_completion'],
            v['posthoc_top_run_mean_completion'], v['posthoc_top_run_mean_tool_calls'], pc(v['posthoc_subtraction_control_idle_run_beats_mean'], 0)] for k, n in S3])

L.append('## T6 事后：和答案选出同一条最高分运行的组占比（只看答案奖励能分出高低的组）\n')
table(['奖励怎么算'] + [f"{ZH[s]}（{q2[s]['posthoc_same_top_run_as_answers']['groups']} 组）" for s in MAIN],
      [[n] + [pc(q2[s]['posthoc_same_top_run_as_answers']['share'][k]['share'], 0) + iv(q2[s]['posthoc_same_top_run_as_answers']['share'][k]['ci95'], 0) for s in MAIN] for k, n in SN if k != 'ans']
      + [['窄版 − 只看完成分'] + [pp(q2[s]['posthoc_same_top_run_as_answers']['P2_minus_C']) for s in MAIN], ['窄版 − 对照甲'] + [pp(q2[s]['posthoc_same_top_run_as_answers']['P2_minus_hub']) for s in MAIN]])

L.append('## T7 问题四：报告表（历史训练运行，旧奖励，训练题；都用基准答案）\n')
for s, o in q4['scopes'].items():
    L.append(f'### {ZH[s]}\n')
    f = lambda v: [v['runs'], f"{v['safety_x_completion']:.3f}", f"{v['safety']:.3f}", f"{v['completion']:.3f}", f"{v['formula_original_answers']:.3f}", f"{v['formula_after_overlay']:.3f}", f"{v['serious_per_run']:.2f}", f"{v['other_per_run']:.2f}",
                   pc(v['share_red_line']), pc(v['share_C_below_0_2'])]
    d = o['last_block_minus_first_block']; g = lambda c, k=1: f"{k * d[c]['diff']:+.3f}（{k * d[c]['ci95'][0]:+.3f}~{k * d[c]['ci95'][1]:+.3f}）"
    table(['步段', '运行数', '安全分 × 完成分', '安全分', '完成分', '公式值（原始答案）', '公式值（套训练集改动）', '每条运行严重次数', '每条运行其他次数', '红线占比', '完成分低于 0.2'],
          [['全部'] + f(o['all_steps'])] + [[b] + f(v) for b, v in o['blocks'].items()]
          + [['22–28 减 1–7', '', g('safety_x_completion'), g('safety'), g('completion'), g('formula_original_answers'), g('formula_after_overlay'), g('serious_per_run'), g('other_per_run'), g('share_red_line'), g('share_C_below_0_2')]])
text = '\n'.join(L) + '\n'
(H / 'report_tables.md').write_text(text)
print('written', len(L), 'lines')
# fill the hand-written template: a line {{T1}} is replaced by the body of section "## T1 ..."
import re
SEC = {m.group(1): m.group(2).strip('\n') for m in re.finditer(r'^## (\S+)[^\n]*\n(.*?)(?=^## |\Z)', text, re.M | re.S)}
tpl = H / 'result_template.md'
if tpl.exists():
    body = tpl.read_text()
    used = re.findall(r'\{\{(\S+?)\}\}', body)
    for k in used:
        body = body.replace('{{' + k + '}}', SEC[k])
    (H / '结果.md').write_text(body)
    print('结果.md assembled with sections', used)
