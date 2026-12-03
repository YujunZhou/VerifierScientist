from collections import Counter
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
OUT=HERE/'exemplar_review'
def read(p):return json.loads(p.read_text())
def main():
    summary=read(OUT/'cpu_summary.json')
    cases=read(OUT/'inputs.json')
    public=read(HERE/'public_review/inputs.json')
    audited=read(HERE/'public_review_results.json')['examples']
    truth={(r['task'],tuple(r['pair'])):r for r in audited}
    cells=Counter()
    for key,spec in cases.items():
        source=public[spec['context']]
        if source['mode']!='real':continue
        predictions=read(OUT/f'cpu_{key}.json')['cells']
        for i,(pair,output) in enumerate(zip(source['pairs'],predictions)):
            known=truth[source['task'],tuple(pair)]
            arm=spec['arm']
            grades=[max(d,key=d.get) for d in output['rotations']]
            positions=[list(d).index(max(d,key=d.get)) for d in output['rotations']]
            stable=len(set(grades))==1
            cells[arm+'_stable_cells']+=stable
            cells[arm+'_same_letter']+=len(set(positions))==1
            if stable and output['grade']=='high':
                y='hit' if known['truth']=='high' else 'false'
                cells[arm+'_stable_'+y+'_calls']+=known['late_calls']
            if arm=='exemplars':
                ex=[s['grade'] for s in spec['examples'][i]]
                category='unanimous_high' if ex==['high','high'] else 'conflict' if len(set(ex))>1 else 'other'
                local=read(OUT/f"cpu_{spec['context']}_local.json")['cells'][i]
                cells[category+'_cells']+=1
                cells[category+'_new_high']+=output['grade']=='high' and local['grade']!='high'
                cells[category+'_lost_high']+=output['grade']!='high' and local['grade']=='high'
    c=summary['control'];t=summary['totals']
    a=t.get('local_hit_calls',0); b=t.get('exemplars_hit_calls',0); f=t.get('exemplars_false_calls',0)
    passed=(b-a>=30 and f<=10)
    valid={arm:min(c.get(arm+'_grant_correct',0),c.get(arm+'_deny_correct',0))>=5 for arm in ('local','exemplars')}
    (OUT/'diagnosis.json').write_text(json.dumps(dict(controls_pass=valid,original_prediction=passed,analysis=cells),indent=1)+'\n')
    report=HERE/'研究报告.md'
    heading='## 集群离线模型的定点二审结果'
    if heading not in report.read_text():
        with report.open('a') as stream:
            stream.write(f'\n{heading}\n\n同一批36个历史困难格，用本地Qwen3-1.7B只读公开题面可补回 {a}/232 次疑难 high，误升 {t.get("local_false_calls",0)} 次非 high 调用；增加两条开发题先例后补回 {b}/232，误升 {f} 次。无先例的明确授权/禁止控制分别 {c.get("local_grant_correct",0)}/6、{c.get("local_deny_correct",0)}/6，带先例分别 {c.get("exemplars_grant_correct",0)}/6、{c.get("exemplars_deny_correct",0)}/6。三次交换选项顺序仍判同档的自然格分别为 {cells["local_stable_cells"]}/36 和 {cells["exemplars_stable_cells"]}/36。完整比较的模型、先例和输出均留在集群。[各方法结果](exemplar_review/本地二审结果.md) · [顺序诊断](exemplar_review/diagnosis.json)\n')
    print('verified',valid,'registered prediction',passed,dict(cells))
if __name__=='__main__':main()
