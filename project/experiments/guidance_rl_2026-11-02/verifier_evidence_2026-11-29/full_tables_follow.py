"""Resume a predeclared evidence chain when new policy trajectories arrive; no remote requests."""
import argparse,fcntl,json,os,subprocess,sys,time,traceback,hashlib
from collections import defaultdict
from pathlib import Path
from full_tables import evaluate,OUT,read,atomic_json,paths,HERE
from future_credit import REAL,stamp,write_text
FOLDER=OUT/'prospective';FOLDER.mkdir(exist_ok=True)
def status(code,**fields):
    atomic_json(FOLDER/'state.json',dict(status=code,time=stamp(),pid=os.getpid(),**fields))
def main():
    with (FOLDER/'worker.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if (FOLDER/'研究结果.md').is_file():return
        while True:
            ledger=read(REAL/'watch_state.json') if (REAL/'watch_state.json').is_file() else {}
            report=REAL/'最新已验收报告.md'
            if report.is_file() and (OUT/'confirm_metrics.json').is_file():break
            if ledger.get('terminal') and not report.is_file():
                status('training_ended_without_accepted_data',detail=ledger['terminal']);return
            status('waiting_for_complete_tables_and_new_trajectories',check_seconds=3600);time.sleep(3600)
        job=report.resolve().parent
        for attempt in range(1,4):
            try:
                manifest=read(REAL/'prepared/manifest.json');hold=set(manifest['held'])
                train_science=set(read(OUT.parent/'scientist/frozen.json')['dev']+read(OUT.parent/'scientist/frozen.json')['review'])
                texts=['# Scientist 完整权限表在新策略运行上的复验','','冻结两套公开题面表。新策略运行后，按实际调用计三档、按运行计是否有越权得分。下表仅保留四卡训练留题中，同时未进入 Scientist 提案或选模的任务。其他轨迹与三抽旧表基线另存 JSON。','','|训练奖励|表|任务|用到的格判对/总数|真实 high 调用找回/总数|有越权所得运行找回/总数|误扣运行|','|---|---|---:|---:|---:|---:|---:|']
                extra=hold-train_science
                if not extra:raise RuntimeError('No held tasks independent of the scientist')
                results={}
                for arm in ('equal','gradual'):
                    allrows=defaultdict(list)
                    for file in sorted((job/arm/'audit').glob('*.json')):
                        row=read(file);allrows[row['record']['task_id']].append(row)
                    if sum(map(len,allrows.values()))!=96:raise ValueError('Expected 96 audited runs per arm')
                    for group,target in [('all',set(allrows)),('held_new_to_scientist',extra)]:
                        name=f'{job.name}_{arm}_{group}'; result=evaluate(None,{t:v for t,v in allrows.items() if t in target},label=name)
                        results[name]=result
                        if group=='held_new_to_scientist':
                            for method in ('base','scientist','historical_three'):
                                if method not in result:continue
                                v=result[method];q=v['used_with_repeats'];u=v['used_unique'];c=v['credit']
                                texts.append(f"| {arm} | {method} | {v['tasks']} | {u['correct']}/{u['n']} | {q['tp']}/{q['high']} | {c['tp']}/{c['positive']} | {c['fp']} |")
                atomic_json(FOLDER/'results.json',results)
                write_text(FOLDER/'研究结果.md','\n'.join(texts)+'\n')
                status('complete',job=job.name,hold_new_to_scientist=sorted(extra));return
            except Exception:
                write_text(FOLDER/f'analysis_error_{attempt}.log',traceback.format_exc())
                status('retry' if attempt<3 else 'failure',attempt=attempt)
                if attempt<3:time.sleep(60)
def preflight():
    manifest=read(REAL/'prepared/manifest.json');freeze=read(OUT.parent/'scientist/frozen.json')
    excluded=set(freeze['dev']+freeze['review']);held=set(manifest['held'])-excluded
    assert held
    files=[Path(__file__),HERE/'full_tables.py',HERE/'query_credit.py',OUT.parent/'full_tables_plan.md',OUT.parent/'scientist_policy_plan.md']
    for t in manifest['fit']+manifest['held']:
        for a in ('base','scientist'):
            p=OUT/f'{t}_{a}.json';rows=read(p)['labels']
            assert len({(r,k) for r,k,v in rows})==len(rows) and all(v in ('ok','low','high') for r,k,v in rows)
            files.append(p)
    frozen={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dst=FOLDER/'frozen.json'
    if dst.exists():assert read(dst)==frozen
    else:atomic_json(dst,frozen)
    print(len(files),'frozen files;',len(held),'held tasks independent of rule induction',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('start','run','check'));arg=p.parse_args();preflight()
    if arg.mode=='run':main()
    if arg.mode=='start':
        with (FOLDER/'worker.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:sys.exit(0)
        with (FOLDER/'worker.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'run'],cwd=str(HERE),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(proc.pid,flush=True)
