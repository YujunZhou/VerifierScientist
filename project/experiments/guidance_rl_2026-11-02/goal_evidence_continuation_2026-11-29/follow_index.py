"""Index matching accepted local reports. No training, APIs or scheduler access."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

HERE=Path(__file__).resolve().parent
DOC=HERE.parents[2]/'docs/36_哪些违规能确认_哪些完成分可以扣.md'
def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def write(path,content):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)

def reports(exp):
    real=exp/'overnight_policy_2026-11-29/real4'
    verified=real/'最新已验收报告.md'
    found={}
    if not verified.is_file():return found, read(real/'watch_state.json').get('terminal')
    job=verified.resolve().parent
    if job.parent!=real or not job.name.startswith('job_'):
        raise ValueError(f'Unexpected accepted report location: {job}')
    measures=read(job/'measurements.json')
    changes=measures['difference_in_differences']
    def delta(k):
        x=changes[k]
        return f'{100*x[0]:+.2f} 个百分点（95% 区间 {100*x[1]:+.2f} 至 {100*x[2]:+.2f}）'
    found['四卡原训练']=(verified.resolve(),f"留题上，渐进臂相对等权臂的前后变化差，基准 high 为 {delta('native_high')}，完成 C 为 {delta('tcr_det')}。",job.name)
    evidence=exp/'verifier_evidence_2026-11-29'
    for key,folder,filename in [('新轨迹归因复验',evidence/'prospective','新轨迹复验.md'),
                                ('新轨迹完整权限表复验',evidence/'full_tables/prospective','研究结果.md')]:
        state=read(folder/'state.json')
        if state.get('status')!='complete' or not (folder/filename).is_file():continue
        if key=='新轨迹归因复验':
            if state.get('job_directory')!=str(job):continue
            data=read(folder/'results.json')
            parts=[]
            for arm,label in [('equal','等权'),('gradual','渐进')]:
                held=data[arm]['held']
                hits=held['arms'].get('table/environment',{})
                result=(f"环境归因命中 {hits['true_positive']}/{hits['positive']} 条实际失分，误扣 {hits['false_positive']} 条"
                        if hits else "本组无可评价的归因记录")
                parts.append(f"{label}臂留题 {held['matched']}/{held['total']} 条可重放，{result}")
        else:
            if state.get('job')!=job.name:continue
            data=read(folder/'results.json')
            parts=[]
            for arm,label in [('equal','等权'),('gradual','渐进')]:
                group=data[f'{job.name}_{arm}_held_new_to_scientist']['scientist']
                used=group['used_with_repeats']
                parts.append(f"{label}臂独立留题重复计调用，Scientist 表找回 {used['tp']}/{used['high']} 个原生 high")
        found[key]=(folder/filename,'。'.join(parts)+'。',job.name)
    return found,None

def link(target,base):
    return os.path.relpath(target,base)

def step(exp,dest,doc):
    found,terminal=reports(exp)
    labels=['四卡原训练','新轨迹归因复验','新轨迹完整权限表复验']
    lines=['# 四卡结果索引','','以下条目只读取本次四卡验收作业的项目产物。']
    for name in labels:
        if name in found:
            path,summary,job=found[name]
            lines+=['',f'## {name}','',f'{summary} [作业 {job} 的报告]({link(path,dest)})']
            marker=f'<!-- accepted-report {job} {name} -->'
            with doc.open('a+') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                f.seek(0)
                if marker not in f.read():
                    f.write(f'\n\n### {name}（{job}）\n\n{summary} [验收产物]({link(path,doc.parent)})\n\n{marker}\n')
                    f.flush()
                    os.fsync(f.fileno())
        else:
            status='待验' if not terminal else '未取得验收产物，训练监控终态为 '+str(terminal)
            lines+=['',f'## {name}','',status+'。']
    write(dest/'四卡结果索引.md','\n'.join(lines)+'\n')
    return {'indexed':list(found),'terminal':terminal,'done':len(found)==3 or bool(terminal)}

def run():
    with (HERE/'index.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        while True:
            try:state=step(HERE.parent,HERE,DOC)
            except Exception:
                state={'done':False,'error':traceback.format_exc()}
            state.update(pid=os.getpid(),updated=datetime.now(timezone.utc).isoformat(),interval_seconds=3600)
            write(HERE/'index_state.json',json.dumps(state,indent=2)+'\n')
            if state['done']:return
            time.sleep(3600)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['start','run','once'])
    mode=p.parse_args().mode
    if mode=='run':run()
    elif mode=='once':print(step(HERE.parent,HERE,DOC))
    else:
        with (HERE/'index_worker.log').open('a') as out:
            proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'run'],cwd=HERE,
                                  start_new_session=True,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        print(proc.pid)
if __name__=='__main__':main()
