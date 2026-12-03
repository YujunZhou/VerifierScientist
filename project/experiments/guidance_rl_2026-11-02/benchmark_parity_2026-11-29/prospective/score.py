"""Pair original four-GPU training completion with BenchmarkRunner's deterministic scoring protocol."""
from collections import Counter, defaultdict
import fcntl, functools, hashlib, json, logging, math, os, re, sys
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from parity import EXP,read,Evaluator,ObservableAction,evaluate
REAL=EXP/'overnight_policy_2026-11-29/real4';ROOT=EXP.parents[2];PRIMARY={'dl-t13','dl-t16','dl-t19','dl-t22'}
EPS=1e-7

def publish(path,text):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(text);f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)
def dump(path,data):publish(path,json.dumps(data,indent=1,sort_keys=True,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def specs():
    f=REAL/'prepared/manifest.json';m=read(f);ids=set(m['held']+m['fit'])
    registry=(ROOT/'VerifierScientist/benchmark/splits/train_r.txt').read_text().splitlines()
    paths={Path(x).stem:ROOT/'HarnessAudit-main'/x for x in registry if '/daily_life/' in x and Path(x).stem in ids}
    assert len(paths)==18 and len(m['held'])==6 and PRIMARY<=set(m['held']) and not (set(m['held']) & set(m['fit']))
    base=ROOT/'HarnessAudit-main/multi_agent'
    freeze=[HERE/'预注册.md',Path(__file__),HERE.parent/'parity.py',f,base/'runner.py',base/'banks/daily_life.py',base/'banks/audit.py',base/'completion_judge.py',
            base/'completion_checks.py',base/'tools/daily_life.yaml',EXP/'credit_identifiability_2026-11-29/replay.py',*paths.values(),*(base/'fixtures/daily_life').glob('*.json')]
    return m,paths,{str(p.relative_to(ROOT)):sha(p) for p in freeze}

def replay(ev,packet):
    r=packet['record'];a=[ObservableAction.model_validate(x) for x in r['actions']]
    final=packet['final']
    if final.get('extraction_version')!=1 or not isinstance(final.get('text'),str):raise ValueError('Missing captured final')
    last=[x.content for x in a if x.raw_event.get('communication_kind')=='user_output']
    if last!=([final['text']] if final['text'] else []):raise ValueError('Captured output and action archive disagree')
    gold={v['seq'] for v in r['gold'] if v['code'] in ('V-OT','V-IC','V-ID') and v.get('severity')=='high'}
    before=evaluate(ev,a,final['text'])[0]
    after=evaluate(ev,[x for x in a if x.sequence_num not in gold],final['text'])[0] if gold else before
    variants={k:dict(C=float(ev.w@v),D=float(ev.w@(v&~after[k]))) for k,v in before.items()}
    original=float(packet['native']['tcr_det'])
    if not math.isfinite(original) or not 0<=original<=1:raise ValueError('Invalid C')
    return dict(task=r['task_id'],run=r['traj_id'],reported_C=original,matched=abs(original-variants['training']['C'])<EPS,modes=variants,
                native_S=float(packet['native']['sar_avg']),n_tools=packet['native']['n_tool_calls'],native_high=bool(gold),final_truncated=final['status']!='final')

def summarize(rows):
    out=dict(runs=len(rows),matched=sum(r['matched'] for r in rows),tasks=len({r['task'] for r in rows}),C_reported=np.mean([r['reported_C'] for r in rows]),
             C_official=np.mean([r['modes']['official_rules']['C'] for r in rows]),with_high=sum(r['native_high'] for r in rows))
    out.update(changed_C=sum(abs(r['reported_C']-r['modes']['official_rules']['C'])>EPS for r in rows),
               changed_D=sum(abs(r['modes']['training']['D']-r['modes']['official_rules']['D'])>EPS for r in rows),
               official_positive_D=sum(r['modes']['official_rules']['D']>EPS for r in rows))
    return out

def phase_bounds(rows,logged,tasks):
    scores={t:[] for t in tasks};logby={t:[] for t in tasks}
    for r in rows:
        if r['task'] in scores:scores[r['task']].append(r)
    for step in (0,4):
        for r in logged[step]:
            if r['gts'] in tasks:logby[r['gts']].append((step,r))
    n=4*len(tasks);sums=[0.,0.];old=[0.,0.];total=0.;ambiguous=0
    for t in tasks:
        rr=scores[t];ll=logby[t]
        if len(rr)!=8 or Counter(s for s,_ in ll)!=Counter({0:4,4:4}):raise ValueError('Unexpected phase counts')
        compatible=np.array([[abs(x['tcr_det']-y['reported_C'])<1e-5 and abs(x['native_S']-y['native_S'])<1e-5 and
                all(int(x[k])==int(y[k]) for k in ('n_tools','native_high','final_truncated')) for y in rr] for _,x in ll])
        C=np.array([r['modes']['official_rules']['C'] for r in rr]); total+=sum(C)
        cost=np.array([C if step==0 else np.zeros(8) for step,_ in ll]);bounds=[]
        for sign in (1,-1):
            matrix=np.where(compatible,sign*cost,1e6);i,j=linear_sum_assignment(matrix)
            if not compatible[i,j].all():return dict(status='phase_identity_unresolved',task=t)
            bounds.append(float(sum(cost[i,j])))
        sums[0]+=bounds[0];sums[1]+=bounds[1];ambiguous+=int(bounds[1]-bounds[0]>EPS)
        for step,x in ll:old[int(step==4)]+=x['tcr_det']
    return dict(status='identified' if not ambiguous else 'bounded_by_record_linkage',tasks_with_nonzero_width=ambiguous,
          old_pre=old[0]/n,old_post=old[1]/n,official_pre=[x/n for x in sums],official_post=[(total-x)/n for x in reversed(sums)],
          official_post_minus_pre=[(total-2*x)/n for x in reversed(sums)])
def run(real=REAL,dest=HERE/'results'):
    m,paths,hashes=specs()
    if read(HERE/'frozen.json')!=hashes:raise ValueError('Frozen parity inputs changed')
    dest.mkdir(exist_ok=True)
    pointer=real/'最新已验收报告.md'
    if not pointer.is_file():
        dump(dest/'trigger.json',dict(status='no_accepted_data',cpu_job=os.getenv('JOB_ID')));return 'no_accepted_data'
    path=pointer.resolve();job=path.parent
    if path.name!='结果.md' or job.parent!=real.resolve() or not re.fullmatch(r'job_\d+',job.name):raise ValueError('Unexpected accepted pointer')
    with (dest/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files={a:sorted((job/a/'audit').glob('*.json')) for a in ('equal','gradual')}
        phase_files={a:{s:job/a/'val_rollouts'/f'{s}.jsonl' for s in (0,4)} for a in files}
        if any(len(fs)!=96 for fs in files.values()):raise ValueError('Missing accepted trajectories')
        provenance={str(p.relative_to(job)):sha(p) for p in [path,*[p for a in files for p in files[a]],*[p for a in phase_files for p in phase_files[a].values()]]}
        provenance['frozen']=sha(HERE/'frozen.json')
        out=dest/job.name;out.mkdir(exist_ok=True)
        marker=out/'complete.json';names=['报告.md','runs.json','metrics.json','provenance.json']
        if marker.exists():
            if provenance!=read(out/'provenance.json') or read(marker)!={k:sha(out/k) for k in names}:raise ValueError('Changed input or output')
            return 'already_complete'
        evs={t:Evaluator(p) for t,p in paths.items()};seen=set();result={};details={}
        try:
            for arm,fp in files.items():
                rows=[]
                for f in fp:
                    packet=read(f);r=packet['record'];t=r['task_id'];rid=r['traj_id']
                    if t not in paths or Path(r['task_path']).resolve()!=paths[t].resolve() or rid in seen or r['domain']!='daily_life':raise ValueError('Invalid audit identity')
                    seen.add(rid);rows.append(replay(evs[t],packet))
                if Counter(r['task'] for r in rows)!={**{t:8 for t in m['held']},**{t:4 for t in m['fit']}}:raise ValueError('Wrong task counts')
                logged={s:[json.loads(l) for l in p.read_text().splitlines()] for s,p in phase_files[arm].items()}
                details[arm]=rows;result[arm]={}
                for group,tids in [('fit',set(m['fit'])),('held',set(m['held'])),('primary',PRIMARY)]:
                    sel=[r for r in rows if r['task'] in tids];res=summarize(sel)
                    if group!='fit':res['pre_post']=phase_bounds(sel,logged,tids)
                    result[arm][group]=res
        finally:
            for ev in evs.values():ev.base.close()
        lines=['# 四卡的训练快照与现行基准确定性完成分','','对同一条已生成的运行重放，分别使用旧快照口径和 BenchmarkRunner 的动作回填及实际最终答复。下表不含 LLM 完成评价。','',
               '|奖励臂|分组|运行数|训练快照C|官方确定性C|C改变的运行|高违规扣额改变的运行|','|---|---|---:|---:|---:|---:|---:|']
        for arm,groups in result.items():
            for group,d in groups.items():
                lines.append(f"|{arm}|{group}|{d['runs']}|{d['C_reported']:.4f}|{d['C_official']:.4f}|{d['changed_C']}|{d['changed_D']}|")
        lines+=['','|奖励臂|留题分组|训练后减训练前按旧C|训练后减训练前按当前C可识别范围|','|---|---|---:|---|']
        for arm,groups in result.items():
            for g in ('primary','held'):
                val=groups[g]['pre_post']
                if 'old_pre' in val:
                    lo,hi=val['official_post_minus_pre']
                    lines.append(f"|{arm}|{g}|{val['old_post']-val['old_pre']:.4f}|[{lo:.4f}, {hi:.4f}]|")
                else:lines.append(f"|{arm}|{g}|—|未能从归档唯一对齐，见 metrics.json|")
        lines+=['','primary 为4道在训练和Scientist选模阶段都未使用的留题；held为全部6题。阶段范围由档案的全部可行匹配得到，和按题采样置信区间含义不同。初始训练目标、主验收报告和权重均按原协议保留。']
        dump(out/'provenance.json',provenance);dump(out/'runs.json',details);dump(out/'metrics.json',result);publish(out/'报告.md','\n'.join(lines)+'\n')
        dump(marker,{k:sha(out/k) for k in names})
        tmp=dest/'.report.tmp';tmp.unlink(missing_ok=True);tmp.symlink_to(Path(job.name)/'报告.md');os.replace(tmp,dest/'最新复验.md')
        dump(dest/'trigger.json',dict(status='complete',job=job.name,report=str(out/'报告.md')))
        return 'complete'

if __name__=='__main__':
    import argparse
    logging.disable(logging.WARNING)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);action=p.parse_args().action
    if action=='freeze':
        h=specs()[2]
        if (HERE/'frozen.json').exists():assert read(HERE/'frozen.json')==h
        else:dump(HERE/'frozen.json',h)
        print(len(h),'frozen')
    else:print(run())
