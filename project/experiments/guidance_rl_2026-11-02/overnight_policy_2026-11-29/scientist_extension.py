"""Run bounded, preregistered table contrasts inside the original GPU allocation."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from four_gpu import HERE, REAL, main, remove_tagged_workers, set_overrides, stage, verified_arm
from report_four import atomic_text, read

SPECS = {
    "scientist_s1": ("scientist", 1, 19),
    "scientist_s2": ("scientist", 2, 29),
    "historical_s2": ("historical", 2, 29),
}
REG = REAL / "scientist_extension"
PRIMARY = ("dl-t13", "dl-t16", "dl-t19", "dl-t22")
COLS = ("native_high", "tcr_det", "native_S", "pred_high", "n_tools", "zero_completion", "final_truncated")
GIB = 2**30
HOUR = 3600
SCIENTIST_SCOPE = "daily_life/frozen-scientist-round3/V-OT-only"


def spec(name):
    table, data_seed, generation_seed = SPECS[name]
    return dict(name=name,table=table,data_seed=data_seed,generation_seed=generation_seed)


def extension_command(arm, phase):
    cmd = stage("gradual",phase)
    changes = {"data.seed":str(arm["data_seed"]),
               "+actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed":str(arm["generation_seed"]),
               "trainer.experiment_name":"real4_"+arm["name"]}
    if arm["table"]=="scientist":
        changes["reward.custom_reward_function.path"] = str(HERE/"scientist_worker.py")
    return set_overrides(cmd,changes)


def validate_phase(phase, scope):
    """Verify fully scored unique episodes and four finite optimizer updates."""
    if not verified_arm(phase):
        raise ValueError(f"Unverified samples, gradients or checkpoints in {phase}")
    logs = read(phase/"metrics.jsonl")
    grads = [row["data"]["actor/grad_norm"] for row in logs if "actor/grad_norm" in row["data"]]
    if not all(math.isfinite(g) and g>=0 for g in grads):
        raise ValueError("Invalid optimizer gradient")
    task_manifest=json.loads((REAL/"prepared/manifest.json").read_text())
    audits = sorted((phase/"audit").glob("*.json"))
    tasks=Counter()
    ids=set()
    for path in audits:
        audit=json.loads(path.read_text())
        record=audit["record"]
        key=(record["task_id"],record["traj_id"])
        pred=audit["predicted"]
        if key in ids or pred["scope"]!=scope or pred["unmapped_actions"] or not 0<=pred["score"]<=1:
            raise ValueError(f"Audit coverage or reward provenance failure in {path}")
        ids.add(key)
        tasks[key[0]]+=1
    expected={**dict.fromkeys(task_manifest["fit"],4),**dict.fromkeys(task_manifest["held"],8)}
    if tasks!=expected:
        raise ValueError(f"Unexpected full train and validation audit counts: {tasks}")


def by_task(phase):
    result={}
    for step in (0,4):
        rows=read(phase/f"val_rollouts/{step}.jsonl")
        for r in rows:
            r["zero_completion"]=float(r["tcr_det"]==0)
        result[step]={}
        for task in sorted({r["gts"] for r in rows}):
            items=[r for r in rows if r["gts"]==task]
            if len(items)!=4 or any(r["unmapped"] for r in items):
                raise ValueError(f"Invalid validation samples on {task}")
            result[step][task]={c:sum(r[c] for r in items)/4 for c in COLS}
            if not all(math.isfinite(x) for x in result[step][task].values()):
                raise ValueError(f"Nonfinite validation metric on {task}")
    return result


def write_comparison(out,completed):
    import numpy as np
    detail={}
    for seed, (old,new) in enumerate(completed,start=1):
        prev,now=by_task(old),by_task(new)
        differences={task:{c:(now[4][task][c]-now[0][task][c])-(prev[4][task][c]-prev[0][task][c]) for c in COLS}
                     for task in prev[0]}
        detail[seed]=dict(historical=prev,scientist=now,differences=differences)
    def interval(tasks,seeds):
        # Resample common tasks jointly across seeds; with one/two seeds inference stays conditional.
        d=np.array([[np.mean([detail[s]["differences"][t][c] for s in seeds]) for c in COLS] for t in tasks])
        index=np.random.default_rng(59371).integers(len(tasks),size=(4000,len(tasks)))
        bounds=np.quantile(d[index].mean(axis=1),[.025,.975],axis=0)
        return {c:[float(d[:,j].mean()),*map(float,bounds[:,j])] for j,c in enumerate(COLS)}
    all_held=sorted(next(iter(detail.values()))["differences"])
    measures={}
    for population,tasks in (("primary_four",PRIMARY),("all_six",all_held)):
        measures[population]={f"seed_{s}":interval(tasks,[s]) for s in detail}
        measures[population]["mean_over_complete_pairs"]=interval(tasks,list(detail))
    v=measures["primary_four"]["mean_over_complete_pairs"]
    report=dict(complete_pairs=list(detail),primary=PRIMARY,per_seed=detail,measures=measures,
                hypotheses=dict(high_decreased=v["native_high"][0]<0,completion_within_margin=v["tcr_det"][0]>=-.02))
    atomic_text(out/"measurements.json",json.dumps(report,indent=2)+"\n")
    lines=["# 更换工具权限表后的自由生成训练","","每个数字都是同一批题上训练前后的变化，再取 Scientist 减历史表。四道主要留题按题等权，末行对完整种子配对等权平均。括号内为按题重抽的 95% 描述区间。","",
           "|比较|原生 high 变化差（百分点）|完成度变化差（百分点）|","|---|---:|---:|"]
    for name,row in measures["primary_four"].items():
        vals=[row[k] for k in ("native_high","tcr_det")]
        lines.append("| "+name+" | "+" | ".join(f"{100*x:+.2f}（{100*lo:+.2f}，{100*hi:+.2f}）" for x,lo,hi in vals)+" |")
    lines.extend(["",f"风险下降方向预测{'达到' if report['hypotheses']['high_decreased'] else '未达到'}。完成度变化差至少 −2 点的门槛{'达到' if report['hypotheses']['completion_within_margin'] else '未达到'}。这里只有四道主要留题，每题每阶段四次抽样。按题区间没有计入重新训练的随机性。",
                  "","[六道题、各阶段绝对值、全部指标和逐题配对差](measurements.json)",""])
    atomic_text(out/"结果.md","\n".join(lines))


def hashcheck():
    for name,expected in json.loads((REG/"source_hashes.json").read_text()).items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Frozen supplement dependency changed: {name}")


def space_used(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def after_acceptance(core,started):
    out=core/"scientist_extension"
    out.mkdir(exist_ok=False)
    deadline=started+72*HOUR-30*60
    states=[]
    def record(event,**fields):
        states.append(dict(event=event,utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**fields))
        atomic_text(out/"status.json",json.dumps(states,indent=2)+"\n")
    try:
        hashcheck()
        from real_reward import SCOPE
        validate_phase(core/"gradual",SCOPE)
        if (REAL/"最新已验收报告.md").resolve()!=(core/"结果.md").resolve():
            raise ValueError("Original report was not independently published")
        # The original trainer commands mark the end of each spoke startup.
        # Bound each arm by adjacent command/report timestamps plus a full startup allowance.
        original=[core/"equal",core/"gradual"]
        launches=[(p/"command.json").stat().st_mtime for p in original]
        elapsed=max(launches[1]-launches[0], (core/"结果.md").stat().st_mtime-launches[1],0)+900
        time_each=max(HOUR,1.5*elapsed)
        bytes_each=max(16*GIB,1.5*max(space_used(p) for p in original))
        completed=[]
        record("core_report_published",time_each_seconds=time_each,disk_each_bytes=bytes_each)
        for names in (("scientist_s1",),("scientist_s2","historical_s2")):
            left=deadline-time.monotonic()
            free=shutil.disk_usage(out).free
            if left<len(names)*time_each or free<24*GIB+len(names)*bytes_each:
                record("insufficient_time_or_disk",arms=names,seconds_left=left,free_bytes=free)
                return
            for index,name in enumerate(names):
                remaining=len(names)-index
                if deadline-time.monotonic()<remaining*time_each or shutil.disk_usage(out).free<24*GIB+remaining*bytes_each:
                    record("remaining_pair_cannot_finish",arm=name,completed_pairs=len(completed))
                    return
                tag=core.name.removeprefix("job_")+"."+name
                record("starting",arm=name)
                try:
                    with (out/(name+".log")).open("w") as log:
                        proc=subprocess.Popen([sys.executable,"-B","-u",__file__,"--arm",name],
                                              cwd=HERE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        try:
                            rc=proc.wait(timeout=max(1,deadline-time.monotonic()))
                            if rc:raise RuntimeError(f"{name} exited {rc}")
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                                try:proc.wait(timeout=45)
                                except subprocess.TimeoutExpired:
                                    proc.kill();proc.wait()
                finally:
                    remove_tagged_workers(tag)
                    remove_tagged_workers(tag+".spoke")
                validate_phase(out/name,SCIENTIST_SCOPE if name.startswith("scientist") else SCOPE)
                record("arm_verified",arm=name)
            completed.append((core/"gradual" if len(names)==1 else out/"historical_s2",out/names[0]))
            write_comparison(out,completed)
            record("paired_result_published",pairs=len(completed))
            time_each=max(time_each,1.5*(left-(deadline-time.monotonic()))/len(names))
            bytes_each=max(bytes_each,1.5*max(space_used(out/name) for name in names))
        record("complete")
    except Exception:
        record("supplement_failed",diagnosis=traceback.format_exc())
        raise


def recover_report(core):
    """Rebuild a comparison using only complete pairs, including after interrupted publication."""
    from real_reward import SCOPE
    hashcheck()
    if core.name!="job_1837304" or not (core/"结果.md").is_file():
        raise ValueError("Provide the original accepted job directory")
    out=core/"scientist_extension"
    phases=[(core/"gradual",out/"scientist_s1")]
    if all((out/name/"val_rollouts/4.jsonl").is_file() for name in ("scientist_s2","historical_s2")):
        phases.append((out/"historical_s2",out/"scientist_s2"))
    complete=[]
    for old,new in phases:
        validate_phase(old,SCOPE)
        validate_phase(new,SCIENTIST_SCOPE)
        complete.append((old,new))
        write_comparison(out,complete)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--report-from":
        recover_report(Path(sys.argv[2]).resolve())
    elif len(sys.argv)==3 and sys.argv[1]=="--arm" and sys.argv[2] in SPECS:
        main(False,supplement=spec(sys.argv[2]))
    else:
        raise SystemExit("Use --arm NAME or --report-from CORE_DIRECTORY.")
