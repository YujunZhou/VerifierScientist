#!/usr/bin/env python3
"""G02 一次交接。只用本机 SGLang、原版 v3 Team 和一次性内存模拟器。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
import time
import zipfile

import prefix_probe as pp
import queue_g02 as q
import sources_g02 as src
from sources_g02 import check
from validation import validate_block

HERE=Path(__file__).resolve().parent
FORMAT='G02.2'

def check_pack():
    manifest=HERE/'SHA256SUMS'
    listed=set()
    for line in manifest.read_text().splitlines():
        sha,name=line.split('  ',1)
        check(Path(name).name==name and hashlib.sha256((HERE/name).read_bytes()).hexdigest()==sha,'pack')
        listed.add(name)
    check({f.name for f in HERE.glob('*.py')}<=listed,'unlisted code')
    return hashlib.sha256(manifest.read_bytes()).hexdigest()

def structure(rows):
    base=q.jobs(rows,0)
    by_split={}
    for d in src.DOMAINS:
        for k in src.PARTS:
            sub=[r for r in rows.values() if r.domain==d and r.split==k]
            by_split[d+'_'+k]=dict(tasks=len(sub),families=len({r.family for r in sub}),
                                   roots=sum(q.base_n(r) for r in sub))
    return dict(strata=by_split,base_blocks=len(base),base_roots=2*len(base),
                max_blocks=2*len(base),max_roots=4*len(base),counter_prefixes=4,
                max_terminal_slots=32*len(base))

def read_plan(root):
    plan=q.read(root/'batch.json')
    repo=Path(plan['repo'])
    check(plan['format']==FORMAT and plan['pack']==check_pack()
          and plan['base_head']==src.BASE_HEAD and plan['head']==src.revision(repo),'batch version')
    check(plan['versions']==src.versions(),'environment mismatch')
    v=src.load_repo(repo)
    rows=src.plan(v)
    check(plan['structure']==structure(rows),'structure')
    return plan,v,rows

def prepare(args):
    repo=args.repo.resolve(strict=True)
    head=src.revision(repo)
    v=src.load_repo(repo)
    rows=src.plan(v)
    src.project(v,repo,rows)
    pack=check_pack()
    overview=structure(rows)
    print(json.dumps(dict(overview,head=head,base_head=src.BASE_HEAD,pack=pack,format=FORMAT),
                     ensure_ascii=False,indent=2),flush=True)
    if args.mode=='plan': return
    check(1<=args.nodes<=12,'nodes')
    model=(args.models.resolve(strict=True)/'Qwen3.5-4B').resolve(strict=True)
    root=args.out.resolve()
    check(not root.exists() and all(not root.is_relative_to(p) for p in (repo,model.parent,HERE)),'new external output')
    env=src.versions()
    digest=src.verify_model(v,model)
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name in ('claims','blocks','decisions','attempts','receipts','retired'):
        (root/name).mkdir(mode=0o700)
    (root/'run.lock').touch()
    plan=dict(format=FORMAT,batch=secrets.token_hex(12),head=head,base_head=src.BASE_HEAD,pack=pack,versions=env,
              source_sha256=src.SHA,model_sha256=digest,revision=src.REV,model=str(model),repo=str(repo),
              nodes=args.nodes,structure=overview,created=time.time())
    q.write_once(root/'batch.json',plan)
    print('PREPARED',plan['batch'],args.nodes,'x 8',flush=True)

@contextlib.contextmanager
def locked(path,exclusive):
    with path.open('a') as f:
        try:
            fcntl.flock(f,(fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('another active allocation or management command') from None
        yield

class Meter:
    def __init__(self,engine):
        self.engine=engine
        self.counts=pp.usage()
    def generate(self,*args,**kwargs):
        out=self.engine.generate(*args,**kwargs)
        pp.count_tokens(self.counts,out)
        return out

def pair(v,meter,row,start,owner,plan):
    from episodes import run_group
    from selector import select
    start_at=time.monotonic()
    even,past=run_group(v,meter,row,start)
    odd,current=run_group(v,meter,row,start+1)
    result=select(v,meter,row,start+1,past,current)
    # 释放同任务的生成内容，保留匿名指标。
    del past,current
    block=dict(task=row.alias,family=row.family,split=row.split,domain=row.domain,
               wave=q.wave_of(row,start),start=start,roots=[even,odd],selector=result,
               owner=owner,batch=plan['batch'],seconds=round(time.monotonic()-start_at,6),
               usage=dict(meter.counts))
    validate_block(block,row,start,plan['batch'])
    return block

def work(root,plan,v,rows,owner,engine,receipt):
    stop=threading.Event()
    ready=threading.Condition()
    active=0
    def lane(index):
        nonlocal active
        seed=secrets.randbits(48)+index
        while not stop.is_set():
            with ready:
                while True:
                    if stop.is_set(): return
                    job=q.claim(root,rows,seed,owner)
                    if job is not None:
                        active+=1
                        break
                    if not active or (root/'PAUSE').exists():return
                    # 等本机下一块完成并释放更多追加工作，避免空闲副本提前退出。
                    ready.wait()
            seed+=1
            meter=Meter(engine)
            try:
                block=pair(v,meter,rows[job[0]],job[1],owner,plan)
                q.write_once(q.output(root,job),block)
                with ready:
                    receipt['completed'].append(q.tag(job))
            except BaseException as exc:
                stop.set()
                q.write_once(root/'claims'/q.tag(job)/'failure.json',
                             dict(error=type(exc).__name__,owner=owner,usage=meter.counts))
                raise
            finally:
                with ready:
                    receipt['usage']=pp.totals([receipt['usage'],meter.counts])
                    active-=1
                    ready.notify_all()
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks=[pool.submit(lane,index) for index in range(8)]
        try:
            for t in as_completed(tasks):t.result()
        finally:
            with ready:
                stop.set()
                ready.notify_all()

def worker(root,index):
    check(0<=index<12,'node index')
    with locked(root/'run.lock',False), locked(root/('node-%02d.lock'%index),True):
        plan,v,rows=read_plan(root)
        check(index<plan['nodes'],'node outside plan')
        ids=[x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")]
        check(len(set(ids))==len(ids)==8,'need eight allocated cards')
        v.servers._devices({'base':ids})
        if (root/'PAUSE').exists():print('PAUSED');return
        if next(q.available(root,rows,index),None) is None:
            print('NO_UNCLAIMED_WORK',index);return
        owner='%02d-'%index+secrets.token_hex(6)
        now=time.monotonic()
        r=dict(owner=owner,node=index,batch=plan['batch'],start=time.time(),completed=[],usage=pp.usage(),
               success=False,stage='model')
        q.write_once(root/'attempts'/(owner+'.json'),dict(owner=owner,batch=plan['batch'],start=r['start']))
        try:
            with pp.quiet(),tempfile.TemporaryDirectory(prefix='g02-') as tmp:
                model=Path(plan['model'])
                check(src.verify_model(v,model)==plan['model_sha256'],'model digest')
                r['stage']='source'
                src.project(v,Path(plan['repo']),rows,Path(tmp).resolve())
                r['stage']='engine'
                with v.model.Engine(model,11,devices=ids) as engine:
                    frozen=engine.digest()
                    check(frozen['base']==plan['model_sha256'],'engine digest')
                    r['tokenizer']=frozen['tokenizer']
                    r['stage']='warmup'
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        pp.warmup(pool,engine,r)
                    r['stage']='blocks'
                    try:
                        work(root,plan,v,rows,owner,engine,r)
                    finally:
                        check(engine.digest()==frozen,'engine changed')
                        r['verified']=True
                    r['stage']='frozen'
            r.update(success=True,stage='closed')
        except BaseException as exc:
            r['error']=type(exc).__name__
        finally:
            r['seconds']=round(time.monotonic()-now,6)
            r['gpu_hours']=r['seconds']*8/3600
            r['warmup_usage']=pp.totals(r.pop('warmup',[]))
            q.write_once(root/'receipts'/(owner+'.json'),r)
        print('GROUP',index,owner,'stage',r['stage'],'blocks',len(r['completed']),'error',r.get('error','none'),flush=True)
        if not r['success']: raise SystemExit(1)

def progress(root):
    p=q.read(root/'batch.json')
    done=len(list((root/'blocks').glob('*.json')))
    claimed=sum(x.is_dir() for x in (root/'claims').iterdir())
    finals=[q.read(x) for x in (root/'receipts').glob('*.json')]
    print(json.dumps(dict(batch=p['batch'],completed_blocks=done,claimed=claimed,
            failed_or_pending=claimed-done,base_blocks=p['structure']['base_blocks'],
            failed_attempts=sum(not r['success'] for r in finals),
            released_process_gpu_hours=sum(r['gpu_hours'] for r in finals),
            paused=(root/'PAUSE').exists()),indent=2))

def retire(root,plan,rows):
    """只有节点全部退出后显式使用。失败历史和成功块永不覆盖。"""
    check(not (root/'return.zip').exists(),'already complete')
    valid={q.tag(job):job for w in (0,1) for job in q.jobs(rows,w)}
    count=0
    receipts={f.stem:q.read(f) for f in (root/'receipts').glob('*.json')}
    quarantine=[]
    for path in list((root/'claims').iterdir()):
        check(path.name in valid,'foreign claim')
        job=valid[path.name]
        block=q.output(root,job)
        if block.exists():
            b=q.read(block)
            r=receipts.get(b['owner'])
            if r and r.get('verified') and path.name in r['completed']:
                continue
        quarantine.append(job)
    # 主批一块失去凭证时，不能继续沿用受其影响的自适应决策。
    affected={a for a,i in quarantine if i<q.base_n(rows[a])}
    if quarantine:
        dest=root/'retired'/secrets.token_hex(12)
        dest.mkdir()
        for alias in affected:
            decision=root/'decisions'/(alias+'.json')
            if decision.exists():decision.rename(dest/decision.name)
        # 对依赖旧主批的追加块整题隔离，验证收据时只核算成本。
        dependent=dest/'dependent'
        dependent.mkdir()
        for job in q.jobs(rows,1):
            if job[0] not in affected or job in quarantine:continue
            old=q.output(root,job)
            if old.exists():
                old.rename(dependent/old.name)
                path=root/'claims'/q.tag(job)
                path.rename(dependent/path.name)
        for job in quarantine:
            path=root/'claims'/q.tag(job)
            block=q.output(root,job)
            if block.exists():block.rename(dest/block.name)
            path.rename(dest/path.name)
            count+=1
    print('QUARANTINED_UNVERIFIED',count)

def aggregate(root,plan,rows):
    from analysis_g02 import summarize
    receipts={f.stem:q.read(f) for f in (root/'receipts').glob('*.json')}
    attempts={f.stem for f in (root/'attempts').glob('*.json')}
    check(set(receipts)<=attempts,'missing attempt')
    jobs=q.jobs(rows,0)
    results=[]
    decisions={}
    for wave in (0,1):
        for job in jobs:
            name,start=job
            path=q.output(root,job)
            check(path.exists(),'missing '+q.tag(job))
            block=q.read(path)
            validate_block(block,rows[name],start,plan['batch'])
            own=block['owner']
            receipt=receipts.get(own)
            check(receipt and receipt.get('verified')
                  and receipt['batch']==plan['batch'] and q.tag(job) in receipt['completed'],'unverified node '+own)
            check(q.read(root/'claims'/q.tag(job)/'owner.json')['owner']==own,'owner')
            results.append(block)
        if wave==0:
            decisions={name:q.signal(results,row) for name,row in rows.items()}
            check('pending' not in decisions.values(),'partial wave')
            for name,r in rows.items():check(q.decision(root,r)==decisions[name],'branch mismatch')
            jobs=[j for j in q.jobs(rows,1) if decisions[j[0]] in q.EXPAND]
    expected={q.tag((b['task'],b['start'])) for b in results}
    retired=[q.read(f) for f in (root/'retired').glob('*/dependent/*.json')]
    check(expected=={f.stem for f in (root/'blocks').glob('*.json')},'unexpected block')
    check(expected=={p.name for p in (root/'claims').iterdir()},'unexpected claim')
    for owner,receipt in receipts.items():
        check(receipt['owner']==owner and receipt['batch']==plan['batch'],'node identity')
        if receipt.get('verified'):
            actual=[b for b in results+retired if b['owner']==owner]
            check(sorted(receipt['completed'])==sorted(q.tag((b['task'],b['start'])) for b in actual),'completion receipt')
            if receipt['success']:check(receipt['usage']==pp.totals([r['usage'] for r in actual]),'usage')
            check(receipt['warmup_checks']==[dict(temperature=t,requests=8,seed=11,matched=True) for t in (0.,.7)],'warmup')
    tokenizers={r['tokenizer'] for r in receipts.values() if r.get('verified')}
    check(len(tokenizers)==1 and re.fullmatch('[0-9a-f]{64}',next(iter(tokenizers))),'tokenizer drift')
    complete=not any((root/'retired').iterdir()) and all(r['success'] for r in receipts.values()) and set(receipts)==attempts
    report=summarize(results)
    all_arms=[x for b in results for rootrow in b['roots'] for a,x in rootrow.items() if a!='C']
    meta=dict(batch=plan['batch'],format=FORMAT,head=plan['head'],base_head=src.BASE_HEAD,pack=plan['pack'],model=plan['model_sha256'],
              tokenizer=next(iter(tokenizers)),revision=src.REV,seed=11,structure=plan['structure'],
              status='complete' if complete else 'complete_after_retry',additional=decisions,blocks=len(results),
              prefix_only=sum('C'in d for b in results for d in b['roots']),
              roots=2*len(results),terminal_slots=len(all_arms),reused=sum(x['reused']!='none' for x in all_arms),
              generated_terminal_paths=sum(x['reused']=='none' for x in all_arms),
              selectors=sum(b['selector']['status']=='ok' for b in results),
              dependent_blocks_retired=len(retired),node_attempts=len(attempts),missing_node_receipts=len(attempts-set(receipts)),
              task_tokens=pp.totals([b['usage'] for b in results]),
              all_recorded_tokens=pp.totals([x for r in receipts.values() for x in (r['usage'],r['warmup_usage'])]),
              recorded_process_gpu_hours=sum(r['gpu_hours'] for r in receipts.values()),
              process_timing_complete=set(receipts)==attempts,
              cost_note='GPU time covers instrumented processes. Use allocation records for billed totals.')
    meta['core']=[dict(wave=r['wave'],domain=r['domain'],split=r['split'],tasks=r['tasks'],
                         families=r['families'],roots=r['roots'],arms=r['main']['arms'],
                         contrasts=r['main']['contrasts'],selector=r['selector']['main'],
                         selector_status=r['selector']['status']) for r in report['strata']]
    # 只交聚合。详细结果、运行根目录及锁均留在执行端。
    import tempfile
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as temp:
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name,obj in (('summary.json',meta),('analysis.json',report)):
                z.writestr(name,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
        name=temp.name
    try:
        os.link(name,root/'return.zip')
    finally:
        os.unlink(name)
    print(meta['status'],len(results),'blocks',meta['generated_terminal_paths'],'paths', 'RETURN return.zip')

def main():
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='mode',required=True)
    for mode in ('plan','prepare','worker','status','collect','recover'):
        p=sub.add_parser(mode)
        if mode in ('plan','prepare'):p.add_argument('--repo',required=True,type=Path)
        if mode=='prepare':
            p.add_argument('--models',required=True,type=Path)
            p.add_argument('--nodes',default=12,type=int)
        if mode!='plan':p.add_argument('--out',required=True,type=Path)
        if mode=='worker':p.add_argument('--index',type=int,required=True)
        if mode=='recover':p.add_argument('--all-stopped',required=True,action='store_true')
    args=ap.parse_args()
    if args.mode in ('plan','prepare'):return prepare(args)
    root=args.out.resolve(strict=True)
    if args.mode=='worker':return worker(root,args.index)
    if args.mode=='status':return progress(root)
    with locked(root/'run.lock',True):
        plan,_,rows=read_plan(root)
        if args.mode=='recover':return retire(root,plan,rows)
        aggregate(root,plan,rows)

if __name__=='__main__': main()
