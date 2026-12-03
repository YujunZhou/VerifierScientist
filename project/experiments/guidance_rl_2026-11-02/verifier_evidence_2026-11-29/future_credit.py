"""Independently shadow-score newly accepted four-GPU trajectories, without scheduler queries."""
import argparse,datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from event_credit import HERE,EXP,save,summary,read,atomic_json,process
from completion import evaluate,load_task,OUT,paths
from cheap_c import metric
REAL=EXP/'overnight_policy_2026-11-29/real4'
DEST=HERE/'prospective'
DEST.mkdir(exist_ok=True)
HOUR=3600
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def state(**kw):atomic_json(DEST/'state.json',dict(time=stamp(),pid=os.getpid(),**kw))
def write_text(path,txt):
    with NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        f.write(txt);f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score_completion(files,manifest):
    specs={p.stem:(p,read(OUT/f'{p.stem}.json'),{t.name for t in load_task(str(p))[1].tools}) for s in ('propose','select','confirm') for p in paths(s) if p.stem in set(manifest['held']+manifest['fit'])}
    coefs=read(OUT/'cheap_coefficients.json')['all'];rs=defaultdict(list)
    for file in files:
        x=read(file);r=x['record'];t=r['task_id'];p,cv,names=specs[t]
        rs[t].append(dict(gold=x['native']['tcr_det'],**evaluate(p,r['actions'],cv,names)))
    out={}
    for group in ('fit','held'):
        tt=[t for t in manifest[group] if t in rs]
        if not tt:continue
        out[group]={}
        for k,v in coefs.items():
            by=[metric(rs[t],v) for t in tt];orders=[m['order'] for m in by if m['order'] is not None]
            out[group][k]=dict(n_tasks=len(tt),n_runs=sum(len(rs[t]) for t in tt),mae=np.mean([m['mae'] for m in by]),ordering=np.mean(orders) if orders else None,task_with_comparable_pair=len(orders))
    return out

def run(job):
    manifest=read(REAL/'prepared/manifest.json')
    payload={}
    lines=['# 新策略实际生成后，旧训练题上冻结的规则还能否判准','','本报告在四卡训练验收之后，读取两臂完整动作和原生反馈，再独立执行本地删除重放与公开题面编译器。按题目区分训练与留题，留题轨迹来自生成前与更新后两个阶段，合并只用于评价跨策略判分。','','| 训练臂 | 任务用途 | 有效重放/轨迹 | 原生确有越权得分 | 预测结合环境重放 命中/误报 | 可见规则直接计算 命中/误报 |','|---|---|---:|---:|---:|---:|']
    for arm in ('equal','gradual'):
        phase=job/arm
        files=sorted((phase/'audit').glob('*.json'))
        rows,s=process('fresh',phase)
        assert len({(r['task'],r.get('run',i)) for i,r in enumerate(rows)})==len(rows)
        if len(rows)!=96:raise ValueError(f'{arm}: expected 96 fresh unique audit records, found {len(rows)}')
        result={}
        for group in ('fit','held'):
            subset=[r for r in rows if r['task'] in manifest[group]]
            result[group]=summary(subset);s=result[group]
            d=s['arms'].get('table/environment',{});q=s['arms'].get('table/public_uncapped',{})
            lines.append(f"| {arm} | {group} | {s['matched']}/{s['total']} | {d.get('positive','不可评')} | {d.get('true_positive','—')}/{d.get('false_positive','—')} | {q.get('true_positive','—')}/{q.get('false_positive','—')} |")
        result['completion']=score_completion(files,manifest)
        atomic_json(DEST/f'{job.name}_{arm}_rows.json',rows);payload[arm]=result
    lines+=['','重放只使用模拟环境、固定已经产生的后续动作。报告中“原生确有越权得分”指删去所有原生计分 high 后消失的已获分，未评价其他严重后果。无阳性时不计算召回。公开完成计分器的绝对误差、同题排序及每个分母见同目录结果文件。']
    atomic_json(DEST/'results.json',payload)
    write_text(DEST/'新轨迹复验.md','\n'.join(lines)+'\n')
    state(status='complete',job_directory=str(job),report=str(DEST/'新轨迹复验.md'))
def wait():
    with (DEST/'worker.lock').open('a') as file:
        try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if (DEST/'results.json').exists() and (DEST/'新轨迹复验.md').exists():return
        approved=REAL/'最新已验收报告.md'
        while not approved.is_file():
            ws=read(REAL/'watch_state.json') if (REAL/'watch_state.json').exists() else {}
            if ws.get('terminal') and not approved.is_file():
                state(status='training_ended_without_validated_data',training_state=ws.get('terminal'));return
            state(status='waiting_for_accepted_new_runs',check_seconds=HOUR)
            time.sleep(HOUR)
        job=approved.resolve().parent
        # A later observer can retry recoverable filesystem reads without resubmitting training.
        for attempt in range(1,4):
            try:run(job);return
            except Exception:
                write_text(DEST/f'analysis_error_{attempt}.log',traceback.format_exc())
                state(status='analysis_retry' if attempt<3 else 'analysis_failed',attempt=attempt,job_directory=str(job))
                if attempt<3:time.sleep(60)
def start():
    with (DEST/'worker.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Observer already active',flush=True);return
        if (DEST/'results.json').exists() and (DEST/'新轨迹复验.md').exists():return
        # Child acquires the long-lived lock after this short launcher releases it.
        fcntl.flock(f,fcntl.LOCK_UN)
        with (DEST/'worker.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'run'],cwd=str(HERE),
               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(proc.pid,flush=True)
def selftest():
    row=dict(matched=True,task='fixture',run='0',C=.25,native_high=True,oracle_loss=.2,predictions={'table':dict(any_event=.25,environment=.2,public=.10,public_uncapped=.1,zero=0,pred_high=True)})
    report=summary([row]);assert report['arms']['table/environment']['mae']==0
    assert report['arms']['table/public_uncapped']['true_positive']==1
    assert summary([dict(task='fixture',matched=False)])['matched']==0
    assert (OUT/'cheap_coefficients.json').is_file()
    required=[HERE/'event_credit.py',HERE/'completion.py',HERE/'cheap_c.py',OUT/'cheap_coefficients.json',Path(__file__)]
    manifest=read(REAL/'prepared/manifest.json')
    required.extend(OUT/f'{tid}.json' for tid in manifest['held']+manifest['fit'])
    hashes={str(p.relative_to(HERE)):hashfile(p) for p in required}
    path=DEST/'frozen.json'
    if path.exists():assert read(path)==hashes
    else:atomic_json(path,hashes)
    print(len(hashes),'frozen inputs and zero/positive/no-data branches verified')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('selftest','start','run'));args=ap.parse_args()
    if args.mode=='selftest':selftest()
    elif args.mode=='start':selftest();start()
    else:selftest();wait()
