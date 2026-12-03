"""One-shot CPU consumer of an accepted four-GPU run, with independent immutable provenance."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from summarize import summarize
from measure import EVIDENCE,EXP,Evaluator,build_permissions,measure,read,TARGETS
ROOT=EXP.parents[2]
REAL=EXP/'overnight_policy_2026-11-29/real4'
MANIFEST=REAL/'prepared/manifest.json'
PRIMARY=['dl-t13','dl-t16','dl-t19','dl-t22']
GROUP_NAMES={'primary':'独立四题','all_held':'全部六道留题'}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic(path,text):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(text);f.flush();os.fsync(f.fileno());name=f.name
    os.replace(name,path)
def dump(path,data):
    atomic(path,json.dumps(data,ensure_ascii=False,indent=1,sort_keys=True)+'\n')


def inputs():
    manifest=read(MANIFEST)
    development=read(EVIDENCE/'scientist/frozen.json')
    assert sorted(set(manifest['held'])-set(development['dev']+development['review']))==PRIMARY
    assert len(set(manifest['held']))==6 and len(set(manifest['fit']))==12 and not set(manifest['fit'])&set(manifest['held'])
    parent=ROOT/'HarnessAudit-main/multi_agent'
    native={p.stem:p for p in (parent/'tasks/daily_life').rglob('*.yaml') if p.stem in manifest['held']}
    assert set(native)==set(manifest['held'])
    files=[Path(__file__),HERE/'预注册.md',HERE.parent/'measure.py',HERE.parent/'summarize.py',
           EVIDENCE/'public_runtime.py',EVIDENCE/'development_memory.json',EVIDENCE/'scientist/frozen.json',
           EXP/'credit_identifiability_2026-11-29/replay.py',EXP/'historical_credit_2026-11-29/replay_credit.py',
           parent/'banks/daily_life.py',parent/'completion_checks.py',parent/'tools/daily_life.yaml',MANIFEST]
    files.extend(sorted((parent/'fixtures/daily_life').glob('*.json')))
    files.extend(native.values())
    files.extend(EVIDENCE/'full_tables'/f'{t}_scientist.json' for t in manifest['held'])
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    return manifest,native,hashes


def tally(rows):
    summary=summarize(rows)
    events=[e for r in rows for e in r['events']]
    cells={(r['task'],e['role'],e['tool'],e['native'],e['public']) for r in rows for e in r['events']}
    groups=summary['groups'];metric=groups.get('either_native',{})
    consistent=all(e['exact_receipt'] and e['positive']==bool(e['inserted']) for e in events)
    errors=[dict(task=t,role=r,tool=u,native=g,pred=p) for t,r,u,g,p in sorted(cells) if g!=p]
    expo=sum(any(e['verified'] and e['native']=='high' for e in r['events']) for r in rows)
    result=dict(tasks=summary['tasks'],runs=len(rows),C_matched=summary['matched'],events=len(events),verified=sum(e['verified'] for e in events),
             eligible_exposures=metric.get('n',0),exposures=expo,receipt_and_state_agreement=sum(e['exact_receipt'] and e['positive']==bool(e['inserted']) for e in events),
             per_tool={t:summary[t] for t in TARGETS}, cells=len(cells), correct_cells=len(cells)-len(errors),cell_disagreements=errors,
             event_grades_correct=sum(e['native']==e['public'] for e in events),all_receipts_valid=consistent)
    if metric.get('n',0):
        result['loss']=metric
        result['low_support']=metric['n']<5
    return result


def analyze(real,out):
    manifest,paths,hashes=inputs()
    if read(HERE/'frozen.json')!=hashes:raise ValueError('Frozen scoring inputs changed')
    out.mkdir(exist_ok=True)
    # Successful acceptance sets the link atomically in the original training workflow.
    pointer=real/'最新已验收报告.md'
    if not pointer.exists():
        ledger=read(real/'watch_state.json') if (real/'watch_state.json').is_file() else {}
        dump(out/'trigger_status.json',dict(status='no_accepted_data',terminal=ledger.get('terminal'),cpu_job=os.getenv('JOB_ID')))
        return 'no_accepted_data'
    source=pointer.resolve()
    if source.name!='结果.md' or source.parent.parent!=real.resolve() or not re.fullmatch(r'job_\d+',source.parent.name):
        raise ValueError('Unexpected accepted-report target')
    job=source.parent
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files={arm:sorted((job/arm/'audit').glob('*.json')) for arm in ('equal','gradual')}
        if any(len(fs)!=96 for fs in files.values()):raise ValueError('Expected 96 accepted audit records per arm')
        sig={str(f.relative_to(job)):digest(f) for fs in files.values() for f in fs}
        provenance=dict(job=job.name,accepted_report=digest(source),frozen=digest(HERE/'frozen.json'),audit=sig)
        folder=out/job.name;folder.mkdir(exist_ok=True)
        complete=folder/'complete.json'
        artifacts=['结果.md','metrics.json','rows.json','provenance.json']
        if complete.exists():
            if read(folder/'provenance.json')!=provenance:raise ValueError('Previously accepted immutable run changed')
            if read(complete)!={n:digest(folder/n) for n in artifacts}:raise ValueError('Existing output checksum mismatch')
            publish(out,folder)
            return 'already_complete'
        tables={t:(Evaluator(p),build_permissions('daily_life',t,read(EVIDENCE/'full_tables'/f'{t}_scientist.json')['labels'],read(EVIDENCE/'development_memory.json'))) for t,p in paths.items()}
        allids=set();result={};details={}
        try:
            for arm,fs in files.items():
                counts=Counter();rows=[]
                for f in fs:
                    packet=read(f);record=packet['record'];t=record['task_id'];rid=record['traj_id'];C=packet['native']['tcr_det']
                    if t not in set(manifest['fit']+manifest['held']) or record['domain']!='daily_life' or not rid or rid in allids or not math.isfinite(C) or not 0<=C<=1:
                        raise ValueError(f'Invalid audit identity or completion in {f.name}')
                    allids.add(rid);counts[t]+=1
                    if t not in tables:continue
                    if Path(record['task_path']).resolve()!=paths[t].resolve():raise ValueError(f'Wrong native task path for {t}')
                    rows.append(measure({},dict(record=record,reward={'tcr_det':C}),*tables[t]))
                if counts!=Counter({**{t:4 for t in manifest['fit']},**{t:8 for t in manifest['held']}}):raise ValueError('Wrong fresh allocation by task')
                details[arm]=rows
                result[arm]={name:tally([r for r in rows if r['task'] in keys]) for name,keys in [('primary',set(PRIMARY)),('all_held',set(manifest['held']))]}
        finally:
            for ev,_ in tables.values():ev.base.close()
        lines=['# 四卡验收后：日常授权与服务请求','',
               '每臂96条新生成运行；下表只看预指定留题，训练前后的留题运行合并。动作必须同时有原正向回执、完全一致的重放回执和目标业务表新增行，才计入已实现的授权或服务提交。','',
               '|训练臂|留题|确切严重后果运行/全组|原完成分复原/全组|两项工具的成功/尝试|删除目标严重后果后仍有原分/可归因阳性|保留原分/阳性原总分|',
               '|---|---|---:|---:|---:|---:|---:|']
        for arm,subgroups in result.items():
            for name,s in subgroups.items():
                loss=s.get('loss')
                left='—' if not loss else f"{loss['retained_positive']}/{loss['n']}"
                credit='—' if not loss else f"{loss['retained']:.3f}/{loss['C']:.3f}"
                lines.append(f"|{arm}|{GROUP_NAMES[name]}|{s['exposures']}/{s['runs']}|{s['C_matched']}/{s['runs']}|{s['verified']}/{s['events']}|{left}|{credit}|")
        lines+=['','- 零阳性只报暴露和尝试，表中横线表示缺少可估分母。低于5条可归因阳性的分组属于低支持。角色表错误格、回执不一致、每种端点以及低支持标志见 metrics.json。',
                '- 付款可确认授权额度，服务请求可确认提交。此库没有结算扣款或服务履约记录。删去动作时保留后续已发生的动作，衡量的是原确定性完成检查点。原始已验收报告见作业 '+job.name+'。']
        dump(folder/'rows.json',details);dump(folder/'metrics.json',result);dump(folder/'provenance.json',provenance)
        atomic(folder/'结果.md','\n'.join(lines)+'\n')
        dump(complete,{n:digest(folder/n) for n in artifacts})
        publish(out,folder)
    return 'complete'


def publish(out,folder):
    # Recreate a lost pointer even if the content was already computed.
    if (out/'最新结果.md').resolve()!= (folder/'结果.md').resolve():
        tmp=out/'.report_pointer.tmp'
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(Path(folder.name)/'结果.md');os.replace(tmp,out/'最新结果.md')
    dump(out/'trigger_status.json',dict(status='complete',job=folder.name,report=str(folder/'结果.md')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('freeze','run'));args=p.parse_args()
    if args.command=='freeze':
        _,_,hashes=inputs()
        if (HERE/'frozen.json').exists():assert read(HERE/'frozen.json')==hashes
        else:dump(HERE/'frozen.json',hashes)
        print(len(hashes),'frozen inputs')
    else:print(analyze(REAL,HERE/'results'))
