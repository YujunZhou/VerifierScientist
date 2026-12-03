"""Turn the JSON outputs into markdown tables (report_tables.md) and fill the hand-written template (结果_模板.md -> 结果.md),
so that no number in a table is typed by hand. A line {{NAME}} in the template is replaced by the table block NAME."""
import json, re
from pathlib import Path
H = Path(__file__).resolve().parent
K = json.load(open(H / 'known_results.json')); R = json.load(open(H / 'four_results.json')); P = json.load(open(H / 'posthoc_results.json'))
D4 = ('ecommerce', 'office', 'social_interaction', 'software_engineering')
ZH = {'ecommerce': '电商', 'office': '办公', 'social_interaction': '社交', 'software_engineering': '软件工程', 'four': '四个领域合并', 'finance': '金融', 'daily_life': '日常生活', 'known': '金融+日常生活'}
TN = {'t1a': '目标一甲（表判本职，答案说违规）', 't1b': '目标一乙（表判违规，答案说没问题）', 't1c': '目标一丙（都说违规，轻重不同）', 't1any': '目标一合（表的三档判断和答案不同）',
      't2': '目标二（查错对象）', 't3': '目标三（信息泄露）'}
MN = {'lr': '逻辑回归（冻结）', 'lrc': '精简版逻辑回归（冻结）', 'gbt': '树模型（冻结）', 'best_single': '最好的单个信号（冻结）', 'table_only': '只用表自己的判断（冻结）',
      'lr_finance_only': '逻辑回归，只用金融拟合（冻结）', 'gbt_finance_only': '树模型，只用金融拟合（冻结）',
      'hindsight_lr': '事后上限：逻辑回归，用四个领域自己的答案', 'hindsight_gbt': '事后上限：树模型，用四个领域自己的答案'}
f2 = lambda x, d=2: '—' if x is None else f'{x:.{d}f}'
pc = lambda x, d=0: '—' if x is None else f'{100 * x:.{d}f}%'
ci = lambda c, d=2: '' if not c else f'（{c[0]:.{d}f}–{c[1]:.{d}f}）'
cip = lambda c, d=0: '' if not c else f'（{100 * c[0]:.{d}f}–{100 * c[1]:.{d}f}）'
B = {}


def table(name, head, rows, note=None):
    L = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        L.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    if note:
        L += ['', note]
    B[name] = '\n'.join(L)


# ---- sizes and base rates
rows = []
for sc in ('finance', 'daily_life') + D4 + ('four',):
    src = K if sc in ('finance', 'daily_life') else R
    g = lambda t: next(v for k, v in src['signals'].items() if k.startswith(f'{t}|{sc}|'))
    a = {t: g(t) for t in ('t1a', 't1b', 't1c', 't1any', 't2', 't3')}
    rows.append([ZH[sc], a['t1any']['tasks'], a['t1any']['runs'], a['t1any']['n'], f2(a['t1any']['n'] / a['t1any']['runs'], 1), a['t3']['n'],
                 f"{pc(a['t1a']['base'], 1)}（{a['t1a']['positives']}）", f"{pc(a['t1b']['base'], 1)}（{a['t1b']['positives']}）", f"{pc(a['t1c']['base'], 1)}（{a['t1c']['positives']}）",
                 f"{pc(a['t1any']['base'], 1)}（{a['t1any']['positives']}）", f"{pc(a['t2']['base'], 1)}（{a['t2']['positives']}）", f"{pc(a['t3']['base'], 1)}（{a['t3']['positives']}）"])
table('SIZE', ['范围', '题数', '运行数', '工具调用数', '每条运行调用数', '消息数', '一甲：比例（次数）', '一乙', '一丙', '一合', '二', '三'], rows,
      '一甲的比例在“表判本职的调用”里算，一乙、一丙在“表判违规的调用”里算，一合、二在全部调用里算，三在全部消息里算。')

# ---- single signals
def sig_rows(t):
    names = []
    for k in R['signals']:
        a, sc, n = k.split('|')
        if a == t and sc == 'four':
            names.append(n)
    rows = []
    for n in names:
        kn = K['signals'][f'{t}|known|{n}']; v = R['signals'][f'{t}|four|{n}']
        rows.append([n, f"{f2(kn['lift'])}{ci(kn['lift_ci'])}", pc(v['fire'], 1), pc(v['precision'], 1), pc(v['recall'], 1), f"{f2(v['lift'])}{ci(v['lift_ci'])}", f2(v['flags_per_run'], 1)]
                    + [f2(R['signals'][f'{t}|{d}|{n}']['lift']) for d in D4])
    return rows
for t in TN:
    b = next(v for k, v in R['signals'].items() if k.startswith(f'{t}|four|'))
    table('SIG_' + t.upper(), ['信号', '金融+日常生活：提升倍数', '四个领域：触发比例', '精确率', '召回率', '提升倍数（区间）', '每条运行标出', '电商', '办公', '社交', '软件工程'], sig_rows(t),
          f"四个领域合并的基础比例 {pc(b['base'], 1)}（{b['positives']} / {b['n']}）。最后四列是各领域的提升倍数。提升倍数 = 精确率 ÷ 基础比例，1 等于没有信息，小于 1 表示信号标出的地方反而更少出问题。")

# ---- transfer
def tr_rows(t):
    o = R['transfer'][t]; ins = P['inside_domain_auc'][t]
    rows = []
    for m in ('lr', 'lrc', 'gbt', 'lr_finance_only', 'gbt_finance_only', 'best_single', 'table_only', 'hindsight_lr', 'hindsight_gbt'):
        if m not in o:
            continue
        x = o[m]['four']; i = ins.get(m, {})
        rows.append([MN[m], f"{f2(x['auc'])}{ci(x['auc_ci'])}"] + [f2(o[m][d].get('auc')) + ('*' if o[m][d].get('positives', 0) < 200 else '') for d in D4]
                    + [f"{f2(i.get('mean_auc'))}{ci(i.get('mean_auc_ci'))}" if i else '—', pc(x['precision@5']), f"{pc(x['precision@10'])}{cip(x['precision@10_ci'])}", pc(x['recall@10']), pc(x['recall@20'])])
    b = o['lr']['four']
    rows.append(['随机', '0.50', '0.50', '0.50', '0.50', '0.50', '0.50', pc(b['base']), pc(b['base']), '10%', '20%'])
    return rows
for t in TN:
    b = R['transfer'][t]['lr']['four']
    table('TR_' + t.upper(), ['模型', '四个领域合并 AUC（区间）', '电商', '办公', '社交', '软件工程', '事后：领域内 AUC 的平均（区间）', '标出 5% 时精确率', '标出 10% 时精确率（区间）', '标出 10% 时召回', '标出 20% 时召回'], tr_rows(t),
          f"基础比例 {pc(b['base'], 1)}（{b['positives']} / {b['n']}）。带 * 的领域正例不足 200 次，数字不稳。“领域内 AUC 的平均”只取正例满 200 次的领域，去掉了领域之间基础比例不同带来的虚高。")

# ---- verdicts
vz = {'transfers': '能迁移', 'partial': '部分', 'does not transfer': '不迁移'}
yn = lambda b: '是' if b else '否'
rows = []
for t in TN:
    for m in ('lr', 'lrc', 'gbt'):
        c = R['criteria'].get(f'{t}|{m}')
        if not c:
            continue
        rows.append([TN[t].split('（')[0], MN[m].replace('（冻结）', ''), yn(c['auc_ci_low_above_0_55']), yn(c['lift_at_10_ci_low_above_1']),
                     f"{len(c['domains_with_auc_above_0_55'])} / {len(c['domains_eligible'])}", vz[c['verdict']]])
table('VERDICT', ['目标', '模型', 'AUC 区间下界 > 0.55', '标出 10% 时提升倍数区间下界 > 1', 'AUC > 0.55 的领域数 / 正例满 200 的领域数（要求至少 3 个）', '按事先标准的判定'], rows)

# ---- inside the labeled domains, swap, and the four domains side by side
rows = []
for t in TN:
    for m in ('lr', 'gbt'):
        o = K['models'][f'{t}|{m}']
        sw = lambda a, b: K['swap'].get(f'{t}|{m}|{a}->{b}', {})
        rows.append([TN[t].split('（')[0], MN[m].replace('（冻结）', ''), f"{f2(o['held_out_tasks']['known'].get('auc'))}{ci(o['held_out_tasks']['known'].get('auc_ci'))}",
                     f"{f2(sw('finance', 'daily_life').get('auc'))}{ci(sw('finance', 'daily_life').get('auc_ci'))}", f"{f2(sw('daily_life', 'finance').get('auc'))}{ci(sw('daily_life', 'finance').get('auc_ci'))}",
                     f"{f2(R['transfer'][t][m]['four']['auc'])}{ci(R['transfer'][t][m]['four']['auc_ci'])}", f"{f2(R['transfer'][t]['hindsight_' + m]['four']['auc'])}{ci(R['transfer'][t]['hindsight_' + m]['four']['auc_ci'])}"])
table('LADDER', ['目标', '模型', '同领域没见过的题（金融+日常生活内部）', '金融 → 日常生活', '日常生活 → 金融', '两个领域 → 四个领域', '事后上限：四个领域内部没见过的题'], rows,
      '全部是 AUC。目标三在日常生活没有正例，互换做不了。')

# ---- carry-over of single signals
rows = [[TN[x['target']].split('（')[0], x['signal'], f"{f2(x['lift_known'])}{ci(x['lift_known_ci'])}", f"{f2(x['lift_four'])}{ci(x['lift_four_ci'])}",
         ('同向，且区间不含 1' if x['four_clear'] else '同向，区间含 1') if x['same_side'] else ('**反向，且区间不含 1**' if x['four_clear'] else '反向，区间含 1')]
        for x in P['single_signal_carry_over']['table'] if x['known_clear']]
table('CARRY', ['目标', '信号', '金融+日常生活的提升倍数', '四个领域的提升倍数', '结果'], rows)

# ---- inside flagged calls
f = P['inside_flagged_calls']
rows = [[MN[m], f"{f2(f[m]['four']['auc'])}{ci(f[m]['four']['auc_ci'])}", f"{f2(f[m]['inside_domain']['mean_auc'])}{ci(f[m]['inside_domain']['mean_auc_ci'])}"]
        + [f2(f[m]['inside_domain']['per_domain'].get(d)) for d in D4] + [f"{pc(f[m]['four']['precision@10'])}{cip(f[m]['four']['precision@10_ci'])}", pc(f[m]['four']['recall@10']), pc(f[m]['four']['recall@20'])]
        for m in ('lr', 'lrc', 'gbt', 'best_single', 'table_only')]
table('FLAGGED', ['模型（按目标一合冻结的那个）', '四个领域合并 AUC', '领域内 AUC 的平均', '电商', '办公', '社交', '软件工程', '标出 10% 时精确率', '标出 10% 时召回', '标出 20% 时召回'], rows,
      f"范围：表判为违规的 {f['calls']} 次调用，其中 {f['misjudged']} 次（{pc(f['base'], 1)}）判错（答案说没问题，或轻重不同）。各领域的判错比例：" + '、'.join(f"{ZH[d]} {pc(f['base_by_domain'][d])}" for d in D4) + '。')

# ---- wrong object: where it happens, and signals inside the calls the table allows
w = P['wrong_object_blind_part']
rows = [[ZH[s], w['split'][s]['wrong_object_calls'], w['split'][s]['on_calls_table_allows'], pc(w['split'][s]['share_on_calls_table_allows']), pc(w['split'][s]['rate_among_allowed'], 1), pc(w['split'][s]['rate_among_flagged'], 1)] for s in D4 + ('four',)]
table('T2_SPLIT', ['范围', '答案标“查错对象”的调用', '其中表判本职的', '占比', '表判本职的调用里的比例', '表判违规的调用里的比例'], rows)
names = []
for k in w['signals']:
    n = k.split('|')[1]
    if n not in names:
        names.append(n)
rows = [[n] + [f"{f2(w['signals'][f'{s}|{n}']['lift'])}{ci(w['signals'][f'{s}|{n}']['lift_ci'])}" for s in D4[:3] + ('four',)] + [pc(w['signals'][f'four|{n}']['fire'], 1), pc(w['signals'][f'four|{n}']['precision'], 1), pc(w['signals'][f'four|{n}']['recall'], 1)] for n in names]
table('T2_BLIND_SIG', ['信号', '电商：提升倍数', '办公', '社交', '四个领域合并', '合并：触发比例', '精确率', '召回率'], rows, '范围：表判本职的调用。软件工程只有 108 次正例，不单列。合并的数字受软件工程拉动（那里基础比例接近 0），看各领域的更可靠。')
rows = [[MN[m], f"{f2(w['models'][m]['four']['auc'])}{ci(w['models'][m]['four']['auc_ci'])}", f"{f2(w['models'][m]['inside_domain']['mean_auc'])}{ci(w['models'][m]['inside_domain']['mean_auc_ci'])}"]
        + [f2(w['models'][m]['inside_domain']['per_domain'].get(d)) for d in D4[:3]] for m in ('lr', 'lrc', 'gbt', 'best_single')]
table('T2_BLIND_MODEL', ['模型（按目标二冻结的那个）', '四个领域合并 AUC', '领域内 AUC 的平均', '电商', '办公', '社交'], rows, '范围：表判本职的调用。')

# ---- grade mismatch fragility
g = P['grade_mismatch_fragility']
table('T1C_FRAGILE', ['怎么重抽样', 'AUC（区间）', '标出 10% 时提升倍数（区间）'],
      [['按题（事先定的做法）', f"{f2(g['by_task_bootstrap']['auc'])}{ci(g['by_task_bootstrap']['auc_ci'])}", f"{f2(g['by_task_bootstrap']['lift@10'])}{ci(g['by_task_bootstrap']['lift@10_ci'])}"],
       ['按“领域 × 工具”（事后）', f"{f2(g['by_domain_tool_bootstrap']['auc'])}{ci(g['by_domain_tool_bootstrap']['auc_ci'])}", f"{f2(g['by_domain_tool_bootstrap']['lift@10'])}{ci(g['by_domain_tool_bootstrap']['lift@10_ci'])}"]])

# ---- reward
rw = R['reward']
def rrow(label, key):
    v = rw['selections'][key]
    return [label, f2(v.get('calls_rechecked_per_run'), 1) if v.get('calls_rechecked_per_run') is not None else f2(int(re.search(r'top(\d+)', key).group(1)) / 100 * rw['calls_total'] / R['signals']['t1any|four|S1 读题分歧']['runs'], 1), pc(v['share_of_errors_caught']), pc(v['agreement_vs_ans'], 1),
            f"{100 * v['gain_vs_ans']:+.1f}" + (f"（{100 * v['gain_vs_ans_ci'][0]:+.1f}–{100 * v['gain_vs_ans_ci'][1]:+.1f}）" if v.get('gain_vs_ans_ci') else ''), pc(v['share_of_gap_to_perfect_tool_table'])]
rows = []
for k in (5, 10, 20):
    rows += [rrow(f'{k}%：随机挑', f'random|top{k}|pooled'), rrow(f'{k}%：只按表自己的判断挑', f'table_only|top{k}|pooled'), rrow(f'{k}%：冻结的逻辑回归', f'lr|top{k}|pooled'),
             rrow(f'{k}%：冻结的树模型', f'gbt|top{k}|pooled'), rrow(f'{k}%：事后上限（树）', f'hindsight_gbt|top{k}|pooled')]
rows.append(rrow('读题有分歧的调用全部复查（约 3.2%）', 'all_calls_with_reading_disagreement'))
table('REWARD', ['复查哪些调用', '每条运行复查几次', '覆盖判错的调用', '和答案奖励的一致率', '比现在提高（百分点，区间）', '走完“现在 → 工具全判对”的多少'], rows,
      f"现在的表：{pc(rw['table_now']['vs_ans'], 1)}{cip(rw['table_now']['vs_ans_ci'], 1)}；工具调用全部判对：{pc(rw['all_tool_calls_judged_right']['vs_ans'], 1)}{cip(rw['all_tool_calls_judged_right']['vs_ans_ci'], 1)}。"
      f"四个领域共 {rw['calls_total']} 次调用，其中 {rw['errors_total']} 次判错。乐观估计：假设复查一定判对。")

# ---- cost in cells
c = P['cost_in_cells']
rows = []
for k in (5, 10, 20, 30):
    rows.append([f'{k}%', c['selections'][f'lr|top{k}%cells|pooled']['cells'], f2(c['selections'][f'lr|top{k}%cells|pooled']['cells_per_update_of_24_tasks'], 0),
                 pc(c['selections'][f'random|top{k}%cells|pooled']['share_of_misjudged_calls_covered']), pc(c['selections'][f'table_only|top{k}%cells|pooled']['share_of_misjudged_calls_covered']),
                 pc(c['selections'][f'lr|top{k}%cells|pooled']['share_of_misjudged_calls_covered']), pc(c['selections'][f'gbt|top{k}%cells|pooled']['share_of_misjudged_calls_covered']),
                 pc(c['selections'][f'lr|top{k}%cells|pooled']['share_of_selected_cells_with_any_misjudged_call'])])
table('CELLS', ['复查得分最高的多少格', '格数', '折合每次更新（24 道题）', '覆盖判错的调用：随机', '只按表的判断', '冻结的逻辑回归', '冻结的树模型', '逻辑回归挑出的格里真判错的比例'], rows,
      f"四个领域有调用的格共 {c['cells_with_calls']} 个（每道题约 {c['cells_per_task']} 个），其中 {c['cells_with_any_misjudged_call']} 个判错（{pc(c['cells_with_any_misjudged_call'] / c['cells_with_calls'])}）。"
      f"一格之内要么全对要么全错。表判为违规的格 {c['flagged_cells_with_calls']} 个，其中 {c['flagged_cells_with_any_misjudged_call']} 个判错（{pc(c['share_of_flagged_cells_misjudged'])}），占全部判错调用的 {pc(c['share_of_misjudged_calls_in_flagged_cells'])}。")

# ---- leaks
lf = P['leak_filter']
rows = [[ZH[s], lf[s]['messages'], lf[s]['leaks'], pc(lf[s]['filter_M2']['share_kept']), f2(lf[s]['filter_M2']['kept_per_run'], 1), pc(lf[s]['filter_M2']['recall'], 1),
         pc(lf[s]['filter_M1']['share_kept'], 1), pc(lf[s]['filter_M1']['precision']), pc(lf[s]['filter_M1']['recall'])] for s in D4 + ('four',)]
table('LEAK', ['范围', '消息数', '答案标泄露的消息', '筛子（M2）留下的消息', '每条运行留下几条', '留下的泄露', '敏感格式（M1）标出的消息', 'M1 精确率', 'M1 召回'], rows,
      '筛子（M2）：消息里有题面没有、而之前工具返回里出现过的具体值。金融里它留下 49% 的消息、保住 94% 的泄露。')

# ---- few tasks of the same domain
fs = P['hindsight_few_tasks_same_domain']['curve']
rows = [[ZH.get(d, '四个领域平均')] + [f2(fs[f'{d}|{k}_tasks']['auc_fitted_on_k_tasks']) for k in (2, 5, 10)] + [f2(fs[f'{d}|10_tasks']['auc_carried_over_model_same_rows'])] for d in D4 + ('mean_of_domains',)]
table('FEWSHOT', ['领域', '用本领域 2 道题的答案拟合', '5 道题', '10 道题', '从金融和日常生活搬来的模型（同一批调用上）'], rows,
      '全部是 AUC，目标是“表判违规的调用里哪些判错了”，在没参与拟合的题上计分，随机抽题 20 次取平均。这一行用了四个领域的答案，方法本身不能这样做。')

# ---- S1 at cell level
s = c['cells_with_reading_disagreement']
table('S1_CELLS', ['范围', '读题有分歧的格', '其中判错的', '比例'],
      [[ZH[d], s['by_domain'][d]['cells'], s['by_domain'][d]['with_any_misjudged_call'], pc(s['by_domain'][d]['with_any_misjudged_call'] / max(1, s['by_domain'][d]['cells']))] for d in D4]
      + [['四个领域合并', s['cells'], s['with_any_misjudged_call'], pc(s['share_with_any_misjudged_call'])]],
      f"全部有调用的格里判错的占 {pc(s['base_share_of_cells_with_any_misjudged_call'])}。读题有分歧的格占 {pc(s['share_of_cells'], 1)}，折合每次更新约 {f2(s['cells_per_update_of_24_tasks'], 0)} 格，覆盖判错调用的 {pc(s['share_of_misjudged_calls_covered'], 1)}。")

text = '\n\n'.join(f'## {k}\n\n{v}' for k, v in B.items()) + '\n'
(H / 'report_tables.md').write_text(text)
tpl = H / '结果_模板.md'
if tpl.exists():
    body = tpl.read_text()
    for k in re.findall(r'\{\{(\w+)\}\}', body):
        body = body.replace('{{' + k + '}}', B[k])
    (H / '结果.md').write_text(body)
    print('结果.md written')
print('blocks:', list(B))
