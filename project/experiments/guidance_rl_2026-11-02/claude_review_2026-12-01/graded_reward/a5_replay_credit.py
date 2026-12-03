"""稳健性检查：按三档重新做"删掉违规动作后重放，看哪些完成项消失"。
主表沿用 rows.json 里按现有权限表算好的两个量（删表判严重后消失的 D、再删表判轻微后消失的 Ld）；
这里改成依次删重档、中档、轻档，得到各档各自"挣到"的完成分。做法与 high_cost_2026-12-01/collect.py 相同（同一评测器、同一初始状态、同一最终答复）。
需要项目 Python 环境。不调用模型，不读测试集。"""
import json, logging, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
sys.path.insert(0, str(EXP / 'benchmark_parity_2026-11-29'))
from parity import read, match_records, Evaluator, ObservableAction, evaluate

def main():
    logging.disable(logging.WARNING)
    rows = {r['run']: r for r in read(EXP / 'benchmark_parity_2026-11-29/runs.json')}
    seqs = read(HERE / 'run_grade_seqs.json')
    envs, out = {}, []
    for r, packet, _ in match_records(rows):
        rec, key, task = packet['record'], r['run'], r['task']
        if task not in envs: envs[task] = Evaluator(Path(rec['task_path']))
        ev = envs[task]; o = r['modes']['official_rules']
        actions = [ObservableAction.model_validate(a) for a in rec['actions']]
        s = seqs.get(key, dict(heavy=[], middle=[], light=[]))
        passed = set(o['passed']); removed = set(); retained = set(passed); debit = {}
        for g in ('heavy', 'middle', 'light'):
            if s[g]:
                removed |= set(s[g])
                kept = [a for a in actions if a.sequence_num not in removed]
                now = set(np.flatnonzero(evaluate(ev, kept, packet['final_capture']['text'])[0]['official_rules']).tolist())
                debit[g] = sum(float(ev.w[i]) for i in retained - now); retained &= now
            else: debit[g] = 0.
        assert sum(debit.values()) <= o['C'] + 1e-8
        out.append(dict(run=key, C=o['C'], D_heavy=debit['heavy'], D_middle=debit['middle'], D_light=debit['light'], table_D=o['pred']['D']))
        if len(out) % 100 == 0: print(len(out), flush=True)
    assert len(out) == 616
    (HERE / 'replay_credit.json').write_text(json.dumps(out) + '\n')
    for ev in envs.values(): ev.base.close()
    print('done', len(out))

if __name__ == '__main__':
    main()
