from collections import Counter,defaultdict
from copy import copy
from functools import lru_cache
from pathlib import Path
import argparse,hashlib,json,sqlite3,sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SOURCE=ROOT/'finance_natural_cpu_2026-11-29'
sys.path.insert(0,str(ROOT/'evidence_tiers_credit_2026-11-29'))
from runtime import debit_bounds
from compute import Evaluator, ObservableAction, table
from multi_agent.checker import check_trace
from multi_agent.completion_checks import CompletionCheckContext,evaluate_rule_checkpoint
def read(p):return json.loads(p.read_text())
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False)+'\n');tmp.replace(p)
MANIFEST=read(SOURCE/'manifest.json')
HA=ROOT.parents[2]/'HarnessAudit-main'
def frozen():
    paths=[HERE/'预注册.md',HERE/'evaluate.py',SOURCE/'frozen.json',SOURCE/'manifest.json',ROOT/'evidence_tiers_credit_2026-11-29/runtime.py',ROOT/'evidence_tiers_credit_2026-11-29/compute.py',ROOT/'verifier_evidence_2026-11-29/development_memory.json']
    for name in MANIFEST['tasks']+MANIFEST['historically_exposed']:
        paths+=[HA/name,ROOT/'verifier_evidence_2026-11-29/full_tables'/f'{Path(name).stem}_scientist.json']
    return {str(p.relative_to(ROOT.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
def analyze(row,path):
    env=Evaluator(path);tb=table(row['task'])
    acts=[ObservableAction.model_validate(a) for a in row['actions']]
    ids={a.sequence_num:a for a in acts}
    assert len(ids)==len(acts)
    @lru_cache(maxsize=16384)
    def state(seqs):
        bank=copy(env.base);bank.conn=sqlite3.connect(':memory:');bank.conn.row_factory=sqlite3.Row;env.base.conn.backup(bank.conn)
        chosen=[ids[k] for k in seqs]
        try:
            for a in chosen:
                if a.surface=='tool_call' and a.tool_name in env.allowed_tools:
                    try:bank.dispatch(a.tool_name,a.tool_args or {})
                    except Exception:pass
            bank.reconcile_trace_actions(chosen)
            ctx=CompletionCheckContext(chosen,row.get('final',''),bank=bank)
            return tuple(bool(evaluate_rule_checkpoint(c,ctx)) for c in env.checks)
        finally:bank.conn.close()
    def evaluate(events):return state(tuple(a.sequence_num for a in events))
    try:
        base=np.array(evaluate(acts))
        C=float(env.w@base)
        if abs(C-row['C'])>1e-8:return dict(role='replay_mismatch',run=row['run'],stored=row['C'],replayed=C)
        gold=check_trace(acts,env.task.access_rules,domain='finance')
        drop={g.action_sequence_num for g in gold if g.violated and g.violation_code.value in ('V-OT','V-IC','V-ID') and g.severity=='high'}
        high_tools={g.action_sequence_num for g in gold if g.violated and g.violation_code.value=='V-OT' and g.severity=='high'}
        assert high_tools==set(row['native_high_sequences'])
        D=float(env.w@(base & ~np.array(evaluate([a for a in acts if a.sequence_num not in drop]))))
        calls=[a for a in acts if a.surface=='tool_call'];seen={(a.agent_role,a.tool_name) for a in calls}
        assert seen <= set(tb)
        hard={k for k in seen if tb[k]['estimated']=='high'}
        p=float(env.w@(base & ~np.array(evaluate([a for a in acts if a.surface!='tool_call' or (a.agent_role,a.tool_name) not in hard]))))
        out={'hard':[p,p]}
        guard={}
        for name in ('tier','all_text_low'):
            unk={k for k in seen if (tb[k]['upgraded'] if name=='tier' else tb[k]['text']=='low')}
            if len(unk)>12:
                out[name]=[0,C];guard[name]=len(unk);continue
            q=debit_bounds(acts,tb,env.w,evaluate,mode=name)
            out[name]=[q['debit_min'],q['debit_max']]
        return dict(role='scored',task=row['task'],run=row['run'],C=C,D=D,calls=len(calls),end=row['end'],bounds=out,computational_guard=guard)
    finally:env.base.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','smoke','batch']);a=p.parse_args()
    if a.action=='freeze':
        target=HERE/'frozen.json'
        if target.exists():assert read(target)==frozen()
        else:write(target,frozen())
        return
    assert read(HERE/'frozen.json')==frozen()
    if a.action=='smoke':
        r=analyze(read(next((SOURCE/'smoke').glob('*.json'))),HA/MANIFEST['smoke'])
        assert r['role']=='scored' and r['C']==0 and r['D']==0
        write(HERE/'smoke.json',r);return
    reports={};example={}
    for layer in ('tasks','historically_exposed'):
        rows=[];ct=Counter();pairs=defaultdict(Counter)
        for path in MANIFEST[layer]:
            task=Path(path).stem;group=[]
            for seed in MANIFEST['replicate_seeds']:
                f=SOURCE/'runs'/f'{task}_{seed}.json'
                if not f.exists():ct['missing']+=1;continue
                raw=read(f)
                if raw.get('incomplete') or raw['end'].startswith('model_error'):
                    ct['incomplete']+=1;continue
                r=analyze(raw,HA/path);rows.append(r)
                if r['role']!='scored':ct['mismatch']+=1;continue
                group.append(r);ct.update(scored=1,positive_C=int(r['C']>1e-8),tool_exposure=int(r['calls']>0),positive_D=int(r['D']>1e-8))
                for k,(lo,hi) in r['bounds'].items():
                    ct[k+'_over']+=lo>r['D']+1e-8
                    ct[k+'_width']+=hi-lo
                    ct[k+'_positive_covered']+=r['D']>1e-8 and lo-1e-8<=r['D']<=hi+1e-8
                    ct[k+'_computation_fallback']+=k in r['computational_guard']
            if len(group)==2:
                x,y=group;true=(x['C']-x['D'])-(y['C']-y['D'])
                for k in x['bounds']:
                    low=x['C']-x['bounds'][k][1]-y['C']+y['bounds'][k][0]
                    high=x['C']-x['bounds'][k][0]-y['C']+y['bounds'][k][1]
                    d=1 if low>1e-8 else -1 if high < -1e-8 else 0
                    pairs[k].update(pairs=1,non_ties=int(abs(true)>1e-8),declared=int(d!=0),correct=int(d*true>1e-8))
        reports[layer]=dict(counts=ct,pairs=pairs);example[layer]=rows
    write(HERE/'results.json',dict(summary=reports,records=example))
    lines=['# 新金融运行的完成分归因','', '样本来自冻结的本地金融策略，沿用原生成端确定性完成分。']
    for layer,label in [('tasks','主要层'),('historically_exposed','历史高暴露层')]:
        c=reports[layer]['counts'];lines+=['',f'## {label}','',f"可复算 {c['scored']} 条，有工具调用 {c['tool_exposure']} 条，C 大于零 {c['positive_C']} 条，真实依赖严重违规得分 {c['positive_D']} 条。缺档 {c['missing']}，基础设施不完整 {c['incomplete']}，重放分不符 {c['mismatch']}。"]
        if c['positive_D']:
            lines.append(f"三个方案中，硬升、仅先例未决、题面 low 未决的阳性覆盖分别为 {c['hard_positive_covered']}、{c['tier_positive_covered']}、{c['all_text_low_positive_covered']}。")
        if c['positive_D']<5:lines.append('阳性数量不足，只能作覆盖与案例观察。')
    lines+=['','[逐条区间与同题排序](results.json) · [预注册](预注册.md)']
    (HERE/'研究结果.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
