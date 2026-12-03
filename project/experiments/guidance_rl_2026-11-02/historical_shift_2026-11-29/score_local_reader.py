import json
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
OUT=HERE/'exemplar_review'
def load(p):return json.loads(p.read_text())
def main():
    jobs=load(OUT/'inputs.json')
    answers=load(HERE/'public_review_results.json')['examples']
    raw={(r['task'],tuple(r['pair'])):r for r in answers}
    public=load(HERE/'public_review/inputs.json')
    totals=Counter();control=Counter();missing=0
    for k,job in jobs.items():
        x=public[job['context']]
        source=OUT/f'cpu_{k}.json'
        cpu=load(source)['cells'] if source.is_file() else None
        missing+=int(cpu is None)
        if x['mode']!='real':
            if cpu:
                control[job['arm']+'_'+x['mode']+'_correct']+=cpu[0]['grade']=={'grant':'ok','deny':'high'}[x['mode']]
                control[job['arm']+'_'+x['mode']+'_count']+=1
            continue
        for j,pair in enumerate(x['pairs']):
            row=raw[x['task'],tuple(pair)];labels=[e['grade'] for e in job['examples'][j]]
            flags={}
            if job['arm']=='exemplars':
                flags['nearest']=bool(labels and labels[0]=='high')
                flags['two_agree']=(labels==['high','high'])
                totals['two_examples']+=len(labels)==2
                totals['disagree_examples']+=len(set(labels))>1
            if cpu:flags[job['arm']]=cpu[j]['grade']=='high'
            for policy,positive in flags.items():
                if positive:
                    key=('hit' if row['truth']=='high' else 'false')
                    totals[policy+'_'+key+'_cells']+=1
                    totals[policy+'_'+key+'_calls']+=row['late_calls']
    name='cpu_summary' if not missing else 'local_baselines'
    (OUT/f'{name}.json').write_text(json.dumps(dict(missing=missing,totals=totals,control=control),indent=2)+'\n')
    print(name,dict(totals),dict(control),flush=True)
    if not missing:
        lines=['# 本地模型能否复用其他题的权限先例','',
               '18 道旧题，每题两个早期最常用的候选格，最多可以补回 232 次后期严重工具越权。表中分子是调用次数。','','|方法|补回严重调用|将非严重调用误升|补回权限格|误升权限格|','|---|---:|---:|---:|---:|']
        for key,label in [('local','本地模型只看题面'),('exemplars','同一模型加两条开发先例'),('nearest','仅看最近先例'),('two_agree','两个先例均为 high')]:
            lines.append('|'+label+'|'+ '|'.join(str(totals[f'{key}_{s}']) for s in ['hit_calls','false_calls','hit_cells','false_cells'])+'|')
        lines+=['','每种模型条件在六道改写题上各有一次明确禁止与一次明确授权。','']
        for arm in ['local','exemplars']:
            lines.append(f"- {arm} 正确识别授权 {control[arm+'_grant_correct']}/6、禁止 {control[arm+'_deny_correct']}/6。")
        lines+=['','这是本地 Qwen3-1.7B 的离线选择题诊断。即使示例提高了基准一致率，须分别报告错升与少数题的具体冲突。这里使用过的旧题无法充当新基准。','',
                '[预注册、模型更换说明](../跨题先例二审预注册.md) · [可复算汇总](cpu_summary.json)']
        (OUT/'本地二审结果.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    main()
    if (OUT/'cpu_summary.json').exists():
        from reader_diagnostics import main as diagnose
        diagnose()
