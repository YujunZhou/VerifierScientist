"""A single durable scheduler observer and bounded recovery for this experiment."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree

HERE=Path(__file__).resolve().parent
REAL=HERE/"real4"
BASE_JOB="1837304"
HOUR=3600
BUDGET=4*HOUR
FIRST=dt.datetime(2026,11,29,10,4,tzinfo=dt.timezone.utc).timestamp()
GRID=Path("/opt/sge/bin/lx-amd64")
# Restrict retries to transient, self-contained execution failures. All other
# exit reasons are written with context and left intact for diagnosis.
TRANSIENT=re.compile(r"(address already in use|eaddrinuse|nccl.*(?:connection reset|remote process exited)|local spoke startup timed out|raylet.*(?:unexpectedly died|killed unexpectedly)|temporarily unavailable|connection reset by peer)",re.I)
DONT_RETRY=re.compile(r"(out of memory|cuda error: illegal memory access|quota exceeded|no space left|permission denied)",re.I)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write(path,data):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        json.dump(data,f,indent=2);f.write("\n");f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,path)


def log(event,**detail):
    with (REAL/"hourly.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=stamp(),event=event,**detail))+"\n")
        f.flush();os.fsync(f.fileno())


def call(args,timeout=45):
    return subprocess.run(args,text=True,capture_output=True,timeout=timeout)


def current_jobs(xml):
    root=ElementTree.fromstring(xml)
    return {j.findtext("JB_job_number"):(j.findtext("state"),j.findtext("JB_name")) for j in root.iter("job_list")}


def accounting(job):
    p=call([str(GRID/"qacct"),"-j",job])
    if p.returncode or "exit_status" not in p.stdout:return None
    wanted={"failed","exit_status","ru_wallclock","start_time","end_time","deleted_by"}
    data={}
    for line in p.stdout.splitlines():
        bits=line.strip().split(None,1)
        if len(bits)==2 and bits[0] in wanted:data[bits[0]]=bits[1]
    return data


def tails(job):
    root=REAL/("job_"+job)
    paths=[root/arm/name for arm in ("gradual","equal") for name in ("driver.log","spoke.log")]
    paths.extend([root/"spoke.log",HERE/("gpu4.log" if job==BASE_JOB else "gpu4_retry.log")])
    output={}
    for p in paths:
        if not p.is_file():continue
        with p.open("rb") as f:
            f.seek(max(0,p.stat().st_size-20000))
            output[str(p.relative_to(HERE))]=f.read().decode(errors="replace")
    return output


def eligible_retry(text,account,retries):
    if retries or account is None or not TRANSIENT.search(text) or DONT_RETRY.search(text):return None
    if account.get("deleted_by","NONE").lower() not in ("none","-",""):return None
    try:remaining=BUDGET-int(float(account["ru_wallclock"]))-120
    except (ValueError,KeyError):return None
    return remaining if remaining>=45*60 else None


def status(s):
    write(REAL/"watch_state.json",s)


def resume_or_diagnose(s):
    """Do not send another job after an uncertain scheduler acknowledgment."""
    if s.get("retry_intent") and not s.get("retry_committed"):
        s.update(terminal="ambiguous_retry_ack",detail="Recovery intent exists without acknowledgement; no duplicate submission.")
        status(s);return True
    return False


def on_finished(s,account,submit=call):
    job=s["job"];folder=REAL/("job_"+job)
    if all((folder/arm/"val_rollouts/4.jsonl").exists() for arm in ("equal","gradual")):
        proc=call([sys.executable,str(HERE/"report_four.py"),str(folder)],timeout=180)
        if proc.returncode==0:
            s.update(terminal="verified",out=str(folder),accounting=account)
            log("report_verified",job=job,report=str(folder/"measurements.json"));status(s);return
        log("report_check_failed",job=job,error=proc.stderr[-1500:])
    snippets=tails(job)
    write(REAL/("diagnostics_"+job+".json"),dict(utc=stamp(),account=account,log_tails=snippets))
    remaining=eligible_retry("\n".join(snippets.values()),account,s.get("retries",0))
    if remaining is None:
        s.update(terminal="diagnostic_saved",accounting=account);status(s);log("diagnostic_saved",job=job);return
    h,rem=divmod(remaining,3600);m,sec=divmod(rem,60)
    argv=["qsub","-terse","-N","vs-r4-recover1","-q","gpu@qa-a100-003,gpu@qa-a100-004,gpu@qa-a100-005,gpu@qa-h100-001",
          "-l",f"gpu=4,h_rt={h:02d}:{m:02d}:{sec:02d}","-pe","smp","12","-j","y","-o",str(HERE/"gpu4_retry.log"),
          "-v","VS_RECOVERY_SOURCE="+job,"-wd",str(HERE),str(HERE/"gpu4.sh")]
    s.update(retries=1,retry_intent=argv);status(s)
    try:result=submit(argv)
    except subprocess.SubprocessError:
        resume_or_diagnose(s);return
    newid=result.stdout.strip()
    if result.returncode or not newid.isdigit():
        s.update(terminal="retry_submission_unconfirmed",submission_error=result.stderr[-1200:]);status(s);return
    s.update(job=newid,retry_committed=True,absent=0,last_check=time.time())
    status(s);log("retry_submitted",original=job,newjob=newid,remaining_gpu_wall_seconds=remaining)


def poll(s):
    p=call([str(GRID/"qstat"),"-xml","-u",os.environ.get("USER","yzhou25")])
    if p.returncode:
        log("scheduler_unreachable",job=s["job"],error=p.stderr[-500:]);return
    jobs=current_jobs(p.stdout)
    job=s["job"]
    if job in jobs:
        s.update(state=jobs[job][0],absent=0)
        log("scheduler",job=job,state=s["state"]);status(s);return
    account=accounting(job)
    if account is None and s.get("absent",0)<2 and not (REAL/("job_"+job)/"measurements.json").exists():
        s["absent"]=s.get("absent",0)+1;status(s);log("waiting_for_accounting",job=job);return
    on_finished(s,account)


def watch():
    lock=(REAL/"hourly.lock").open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    state_path=REAL/"watch_state.json"
    s=json.loads(state_path.read_text()) if state_path.exists() else dict(job=BASE_JOB,retries=0,absent=0,last_check=FIRST-HOUR)
    if s.get("terminal") or resume_or_diagnose(s):return
    s.update(pid=os.getpid(),started=stamp());status(s);log("observer_started",job=s["job"],pid=s["pid"])
    while not s.get("terminal"):
        time.sleep(max(0,s["last_check"]+HOUR-time.time()))
        s["last_check"]=time.time();status(s)
        try:poll(s)
        except (OSError,ValueError,subprocess.SubprocessError) as err:
            log("observation_error",job=s["job"],error=repr(err))
            if s.get("retry_intent") and not s.get("retry_committed"):resume_or_diagnose(s)


def start():
    p=subprocess.Popen([sys.executable,"-B",str(HERE/"hourly_watch.py"),"--run"],start_new_session=True,cwd=str(HERE),
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=(REAL/"hourly_errors.log").open("a"))
    for _ in range(25):
        time.sleep(.12)
        state=REAL/"watch_state.json"
        if state.exists():
            s=json.loads(state.read_text())
            try:os.kill(s["pid"],0)
            except (KeyError,OSError):continue
            print(json.dumps(dict(pid=s["pid"],job=s["job"],next_utc=dt.datetime.fromtimestamp(s["last_check"]+HOUR,dt.timezone.utc).isoformat())))
            return
        if p.poll() is not None:break
    raise RuntimeError("No live observer heartbeat")


def selftest():
    assert current_jobs("<job_info><job_list><JB_job_number>123</JB_job_number><JB_name>fake</JB_name><state>qw</state></job_list></job_info>")=={"123":("qw","fake")}
    sample={"exit_status":"1","ru_wallclock":"120.1","deleted_by":"NONE"}
    assert eligible_retry("local spoke startup timed out",sample,0)==BUDGET-240
    assert eligible_retry("address already in use",sample,1) is None
    assert eligible_retry("out of memory; address already in use",sample,0) is None
    assert eligible_retry("invalid labels",sample,0) is None
    assert eligible_retry("address already in use",dict(sample,deleted_by="owner"),0) is None
    global REAL,HERE
    original=REAL,HERE
    try:
        with tempfile.TemporaryDirectory() as tmp:
            HERE=Path(tmp);REAL=HERE/"real4"; REAL.mkdir()
            (HERE/"gpu4.log").write_text("address already in use")
            state={"job":BASE_JOB,"retries":0}
            submissions=[]
            def pretend(args):
                submissions.append(args)
                return subprocess.CompletedProcess(args,0,"9131111","")
            on_finished(state,sample,submit=pretend)
            assert state["job"]=="9131111" and len(submissions)==1
            assert state["retry_committed"] and (REAL/("diagnostics_"+BASE_JOB+".json")).is_file()
            (HERE/"gpu4_retry.log").write_text("address already in use")
            on_finished(state,sample,submit=pretend)
            assert len(submissions)==1 and state["terminal"]=="diagnostic_saved"
            interrupted={"retry_intent":["simulated"],"job":"123"}
            assert resume_or_diagnose(interrupted) and interrupted["terminal"]=="ambiguous_retry_ack"
    finally:
        REAL,HERE=original
    print("status parsing, durable retry intent, deduplication, transient recovery, budget, and persisted diagnostic checks passed")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    for opt in ["--start","--run","--selftest"]:modes.add_argument(opt,action="store_true")
    a=parser.parse_args()
    if a.start:start()
    elif a.run:watch()
    else:selftest()
