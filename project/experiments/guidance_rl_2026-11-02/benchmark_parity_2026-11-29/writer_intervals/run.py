"""Compare both bank attribution protocols at every admissible role/tool deletion set."""
from collections import Counter
from itertools import combinations
import fcntl, hashlib, json, logging, os, sys
from pathlib import Path
from tempfile import NamedTemporaryFile

WORK=Path(__file__).resolve().parent
PARENT=WORK.parent
sys.path.insert(0,str(PARENT))
from parity import EXP,read,match_records,Evaluator,ObservableAction
from row_alignment import test
from interval_rank import rank,saved
sys.path.insert(0,str(EXP/'evidence_tiers_credit_2026-11-29'))
from size import table
EPS=1e-8

def atomic(path,s):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(s);f.flush();os.fsync(f.fileno());name=f.name
    os.replace(name,path)
def dump(path,v):atomic(path,json.dumps(v,ensure_ascii=False,sort_keys=True)+'\n')
def fingerprint():
    files=[Path(__file__),WORK/'预注册.md',PARENT/'row_alignment.py',PARENT/'parity.py',PARENT/'interval_rank.py',PARENT/'bounds_new.json',PARENT/'counterfactual_alignment_rows.json',PARENT/'counterfactual_fixed_interval.json']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
def mask(v):return sum(1<<i for i in v)
def value(bits,w):return float(sum(v for i,v in enumerate(w) if bits>>i&1))

def calculate(ev,tb,r,packet,truth,baseline):
    raw=packet['record'];acts=[ObservableAction.model_validate(a) for a in raw['actions']]
    f=packet['final_capture'];assert f['extraction_version']==1
    text=f['text'];args=[(a.agent_role,a.tool_name) if a.surface=='tool_call' else None for a in acts]
    used=set(args)&tb.keys();certain={k for k in used if tb[k]['text']=='high'}
    low=sorted(k for k in used if tb[k]['text']=='low')
    before=test(ev,acts,text)
    sm={label:mask(before[label]) for label in ('official','checked')}
    assert all(set(before[label])==set(truth['states']['full'][label]) for label in sm)
    total=Counter();distinct={label:set() for label in sm};differences=[]
    for i in range(1<<len(low)):
        dropped=certain|{k for ix,k in enumerate(low) if (i>>ix)&1}
        keep=[a for a,k in zip(acts,args) if k not in dropped]
        aft=test(ev,keep,text) if dropped else before
        debits={k:sm[k]&~mask(aft[k]) for k in sm}
        for label in sm:distinct[label].add(debits[label])
        c=total;c['states']+=1;c['with_row_mismatch']+=bool(aft['wrong']);c['after_checkpoints_differ']+=aft['official']!=aft['checked']
        c['lost_checkpoints_differ']+=debits['official']!=debits['checked']
        if aft['official']!=aft['checked'] or debits['official']!=debits['checked']:
            differences.append([i,mask(aft['official']),mask(aft['checked']),debits['official'],debits['checked']])
    out=dict(task=r['task'],run=r['run'],window=r['window'],counts=dict(total))
    for k in sm:
        vals=[value(b,ev.w) for b in distinct[k]];C=value(sm[k],ev.w);lo=min(vals);hi=max(vals)
        out[k]=dict(C=C,debit=[lo,hi],retained=[C-hi,C-lo])
    assert all(abs(x-y)<EPS for x,y in zip(out['official']['retained'],baseline['interval']))
    assert total['states']==baseline['states']
    if differences:out.update(uncertain_role_tools=low,distinct_state_differences=differences)
    return out

def compute(window,focus=None):
    rows={r['run']:r for r in read(PARENT/'runs.json') if (focus is None and r['window']==window) or (focus is not None and r['run'] in focus)}
    base={r['run']:r for r in read(PARENT/'bounds_new.json')};truth={r['run']:r for r in read(PARENT/'counterfactual_alignment_rows.json')};env={};out=[]
    for r,p,_ in match_records(rows):
        t=r['task'];rid=r['run']
        if t not in env:env[t]=(Evaluator(Path(p['record']['task_path'])),table(t))
        out.append(calculate(*env[t],r,p,truth[rid],base[rid]))
    for e,_ in env.values():e.base.close()
    return out

def science(rr):
    assert len({r['run'] for r in rr})==len(rr)==616
    counts=Counter();lookup={}
    for r in rr:
        rid=r['run'];counts.update(r['counts']);lookup[rid]=r
    assert counts['states']==30446
    siblings=saved();truth={r['run']:r['scores']['checked'] for r in read(PARENT/'counterfactual_alignment_rows.json')}
    changed=[];coverage=Counter()
    close=lambda x,y:all(abs(a-b)<EPS for a,b in zip(x,y))
    for r in siblings:
        rid=r['run'];v=lookup[rid];q=truth[rid]
        r['modes']['row_checked']=dict(C=q['C'],native={'D':q['native']['D']})
        target=q['C']-q['native']['D'];official=r['modes']['official_rules'];target_old=official['C']-official['native']['D']
        r['full_official']=v['official']['retained'];r['full_checked']=v['checked']['retained']
        for k,y in [('official',target_old),('official_on_checked',target),('checked',target)]:
            a,b=v['checked' if k=='checked' else 'official']['retained'];coverage[k]+=bool(a-EPS<=y<=b+EPS)
        if not close(v['official']['retained'],v['checked']['retained']) or not close(v['official']['debit'],v['checked']['debit']):
            changed.append(dict(task=r['task'],run=rid,official=v['official'],checked=v['checked']))
    groups={}
    for k,m,column in [('official','official_rules','full_official'),('official_on_checked','row_checked','full_official'),('checked','row_checked','full_checked')]:
        groups[k]=rank(siblings,m,column)
    for rid,earlier in read(PARENT/'counterfactual_fixed_interval.json')['pair_only_recomputed'].items():
        assert close(lookup[rid]['checked']['retained'],earlier['using_actual_writer'])
    return dict(n_runs=len(rr),state_counts=counts,coverage=coverage,changed_runs=changed,ranks=groups)

def render(report):
    counts=report['state_counts'];changed=report['changed_runs']
    txt=['# 全量影子复验：真实写入者如何影响训练区间','',
        f"旧训练616条运行，4个窗口共实际复放{counts['states']:,}种允许的角色权限删除状态。每个状态同时读取当前 BenchmarkRunner 位向量和按新增业务行实际调用者更正署名后的位向量。616/616 个现行基准区间逐条与先前记录一致；两个已知案例的16个状态所给影子区间也完全复现。",'',
        f"有{counts['with_row_mismatch']:,}种状态至少一行署名不同，{counts['after_checkpoints_differ']:,}种状态的保留动作通过项不同，{counts['lost_checkpoints_differ']:,}种状态失去的原有完成项不同。改变任一端点的运行共{len(changed)}条。以上都是枚举状态次数，同一运行内多种状态反复出现，不是独立自然运行次数。",'',
        '| 区间口径 | 对照目标 | 覆盖运行/616 | 给方向 | 正确 | 误拆真平 | 严格反向 | 弃判真平 | 弃判真有差 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,left,right in [('official','现行基准','现行基准'),('official_on_checked','现行基准','行署名复核'),('checked','行署名复核','行署名复核')]:
        v=report['ranks'][k]['counts'];n=v['correct']+v['false_split']+v['opposite']
        txt.append(f"|{left}|{right}|{report['coverage'][k]}|{n}|{v['correct']}|{v['false_split']}|{v['opposite']}|{v['abstain_true_tie']}|{v['abstain_true_difference']}|")
    txt+=['','排序含全部2,156个同题同一步兄弟对。每条运行的区间以各自完整状态为基线，对全部原文 low 格严重性取组合，删除后全部在同一初始银行重放。角色追踪覆盖日常的授权、提交、预算核查、供应商消息及金融合规报告五类业务写表。其他字段沿用原生程序。研究只核对确定性完成检查点，未改变基准、训练奖励或正式测试。','',
          '|任务|运行 UUID|官方原分与扣额区间|行署名复核原分与扣额区间|','|---|---|---|---|']
    for r in changed:
        def fmt(x):return f"{x['C']:.5f}；[{x['debit'][0]:.5f}, {x['debit'][1]:.5f}]"
        txt.append(f"|{r['task']}|{r['run']}|{fmt(r['official'])}|{fmt(r['checked'])}|")
    txt+=['','[逐轨官方及影子区间](intervals.json) · [覆盖、错序与状态差异统计](summary.json) · [预注册](预注册.md) · [复算程序](run.py)','']
    return '\n'.join(txt)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('smoke','run'));mode=p.parse_args().mode
    logging.disable(logging.WARNING)
    if mode=='smoke':
        known=read(PARENT/'counterfactual_fixed_interval.json')['pair_only_recomputed'];out=compute(0,set(known))
        for r in out:assert all(abs(a-b)<EPS for a,b in zip(r['checked']['retained'],known[r['run']]['using_actual_writer']))
        dump(WORK/'smoke.json',dict(records=len(out),states=sum(r['counts']['states'] for r in out),passed=True))
        return
    with (WORK/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);snapshot=fingerprint()
        if (WORK/'frozen.json').exists():assert read(WORK/'frozen.json')==snapshot
        else:dump(WORK/'frozen.json',snapshot)
        rows=[]
        for i in range(1,5):
            out=WORK/f'window{i}.json'
            if not out.exists():dump(out,compute(i))
            batch=read(out);print(i,len(batch),sum(r['counts']['states'] for r in batch),flush=True);rows.extend(batch)
        report=science(rows);dump(WORK/'intervals.json',rows);dump(WORK/'summary.json',report);atomic(WORK/'研究报告.md',render(report))
        dump(WORK/'complete.json',{n:hashlib.sha256((WORK/n).read_bytes()).hexdigest() for n in ('intervals.json','summary.json','研究报告.md')})
        print('Complete',report['state_counts'],report['coverage'],flush=True)
if __name__=='__main__':main()
