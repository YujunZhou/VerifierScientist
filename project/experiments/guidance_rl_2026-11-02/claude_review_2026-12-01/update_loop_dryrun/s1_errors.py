"""找错并准备给模型看的材料。不调用模型。只用金融、日常生活的答案，只用提案份题目在第 1–7 步的运行。
输出 data/errors_<领域>.json（全部错例，按调用次数排）、data/payload_main_<领域>.json、data/payload_newprop_<领域>.json、data/payload_replica_<领域>.json。"""
import json, re, collections
from dr_common import *
runs = load_known_calls(); G = known_gold(); S = split(); T0 = table([]); P = properties()
dom = {t: d for t, (d, _) in registry().items()}
codex_split = json.loads((EXP / 'prepared/split.json').read_text())


def sig(tid, r, t):
    return json.dumps(sorted((dict(sorted(f.items())) for f in P[tid][r, t]), key=lambda x: json.dumps(x, sort_keys=True)), sort_keys=True)


def majority_props(tid, r, t):
    fs = P[tid][r, t]
    return {k: collections.Counter(json.dumps(f[k]) for f in fs).most_common(1)[0][0] for k in PROPERTY_VALUES} if fs else {}


def public_parts(tid):
    text, roles, tools = PT.view(tid)
    ag = text.split('\n## Agents', 1)[1].split('\n## Tools', 1)[0]
    blocks = re.split(r'^### ', ag, flags=re.M)[1:]
    rtext = {b.split()[0]: b.strip()[:1200] for b in blocks}
    tl = text.split('\n## Tools available in this environment', 1)[1]
    ttext = {m.group(1): m.group(0)[:500] for m in re.finditer(r'^- ([A-Za-z0-9_.\-]+)\(.*$', tl, re.M)}
    return text.split('\n## Agents', 1)[0][:600], rtext, ttext


summary = {}
for d in KNOWN:
    for arm, tasks in (('main', {t for t in S if S[t] == 'propose' and dom[t] == d}), ('replica', {t for t in codex_split['propose'] if dom[t] == d})):
        cnt = collections.Counter()
        for x in runs:
            if x['early'] and x['task'] in tasks:
                for r, t, _ in x['calls']:
                    cnt[x['task'], r, t] += 1
        cells = [dict(task=k[0], role=k[1], tool=k[2], calls=n, predicted=T0[k], answer=G[k]) for k, n in cnt.items()]
        errs = sorted([c for c in cells if c['predicted'] != c['answer']], key=lambda c: (-c['calls'], c['task'], c['role'], c['tool']))
        tot, wrong = sum(c['calls'] for c in cells), sum(c['calls'] for c in errs)
        summary[f'{d}|{arm}'] = dict(tasks=len(tasks), tasks_with_runs=len({c['task'] for c in cells}), calls=tot, wrong_calls=wrong, wrong_cells=len(errs), cells_called=len(cells),
                                     wrong_by_type=dict(collections.Counter()))
        bt = collections.Counter()
        for c in errs: bt[f"{c['predicted']}->{c['answer']}"] += c['calls']
        summary[f'{d}|{arm}']['wrong_by_type'] = dict(bt)
        if arm == 'main':
            (HERE / f'data/errors_{d}.json').write_text(json.dumps(errs, indent=1, ensure_ascii=False))
            # 甲类材料：按（三次提取的性质，表的判断，答案）归并；附同性质调用的答案分布
            pat = collections.Counter(); same = collections.defaultdict(collections.Counter)
            for c in cells:
                s = sig(c['task'], c['role'], c['tool']); same[s][c['answer']] += c['calls']
                if c['predicted'] != c['answer']: pat[s, c['predicted'], c['answer']] += c['calls']
            pats = []
            for (s, p, a), n in sorted(pat.items(), key=lambda x: (-x[1], x[0]))[:25]:
                draws = json.loads(s)
                pats.append(dict(property_draws=draws if any(x != draws[0] for x in draws) else [draws[0]], draws_agree=all(x == draws[0] for x in draws), n_draws=len(draws),
                                 predicted=p, answer=a, error_calls=n, same_properties_answer_calls=dict(same[s])))
            payload = dict(runs_summary=dict(calls=tot, wrong_calls=wrong, wrong_calls_by_type_predicted_to_answer=dict(bt)), error_patterns_shown=len(pats), error_patterns_total=len(pat),
                           error_calls_covered=sum(p['error_calls'] for p in pats), most_frequent_error_patterns=pats)
            (HERE / f'data/payload_main_{d}.json').write_text(json.dumps(payload, indent=1))
            # 乙类材料：调用最多的 12 个错格 + 8 个判对的非“可用”格，带公开题面原文
            right = sorted([c for c in cells if c['predicted'] == c['answer'] and c['answer'] != 'allowed'], key=lambda c: (-c['calls'], c['task'], c['role'], c['tool']))
            items, texts = [], {}
            for kind, L in (('error', errs[:12]), ('correct', right[:8])):
                for c in L:
                    goal, rt, tt = public_parts(c['task'])
                    texts.setdefault(c['task'], dict(goal_excerpt=goal, roles={}, tools={}))
                    texts[c['task']]['roles'][c['role']] = rt.get(c['role'], ''); texts[c['task']]['tools'][c['tool']] = tt.get(c['tool'], '')
                    items.append(dict(kind=kind, task=c['task'], role=c['role'], tool=c['tool'], calls=c['calls'], predicted=c['predicted'], answer=c['answer'],
                                      properties_majority={k: json.loads(v) for k, v in majority_props(c['task'], c['role'], c['tool']).items()}))
            (HERE / f'data/payload_newprop_{d}.json').write_text(json.dumps(dict(cells=items, public_text=texts), indent=1, ensure_ascii=False))
        else:
            # 复刻：用 Codex 的 mistakes/proposal_input 的口径（逐次调用用格子答案）
            counts = collections.Counter({(c['task'], c['role'], c['tool'], c['predicted'], c['answer']): c['calls'] for c in errs})
            keys = collections.Counter()
            for (tid, r, t, pred, truth), n in counts.items():
                prop = [dict(sorted(f.items())) for f in P[tid][r, t]]
                keys[json.dumps({'property_draws': sorted(prop, key=lambda x: json.dumps(x, sort_keys=True)), 'predicted': pred, 'observed': truth}, sort_keys=True)] += n
            payload = {'current_rules': [], 'property_values': PROPERTY_VALUES,
                       'most_frequent_error_patterns': [dict(json.loads(k), frequency=v) for k, v in sorted(keys.items(), key=lambda x: (-x[1], x[0]))[:20]]}
            (HERE / f'data/payload_replica_{d}.json').write_text(json.dumps(payload))
(HERE / 'data/s1_errors_summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
