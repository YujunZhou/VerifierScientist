"""Single handoff after the original CPU observer exits; no concurrent GPU polls."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import hourly_watch as w

BUDGET = 72*w.HOUR
REAL = w.REAL
HERE = w.HERE


def can_reopen(state,diagnosis):
    """Only a diagnosed, never-retried original job may use the remaining allocation."""
    if (state.get("terminal")!="diagnostic_saved" or state.get("job")!=w.BASE_JOB or
        state.get("retry_intent") or state.get("retry_committed") or state.get("retries",0)):
        return False
    acct=diagnosis.get("account")
    if not acct or acct!=state.get("accounting"):
        return False
    try:
        elapsed=float(acct["ru_wallclock"])
        if not math.isfinite(elapsed) or elapsed<0 or not (int(acct.get("failed","0").split()[0]) or int(acct["exit_status"])):
            return False
    except (KeyError,TypeError,ValueError,IndexError):
        return False
    text="\n".join(diagnosis.get("log_tails",{}).values())
    return w.eligible_retry(text,acct,0) is not None


def run():
    if not os.environ.get("JOB_ID"):
        raise RuntimeError("The successor must have its own dependent CPU allocation")
    # Keep historical files/loaded processes immutable. This only sets the budget
    # for on_finished/poll as invoked by this fresh, independent Python process.
    w.BUDGET=BUDGET
    with (REAL/"successor72.lock").open("a") as outer:
        try:fcntl.flock(outer,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        with (REAL/"hourly.lock").open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Existing hourly GPU observer still owns the lock")
            state=json.loads((REAL/"watch_state.json").read_text())
            file=REAL/("diagnostics_"+w.BASE_JOB+".json")
            diagnosis=json.loads(file.read_text()) if file.is_file() else {}
            if can_reopen(state,diagnosis) and not (REAL/"最新已验收报告.md").is_file():
                w.write(REAL/"successor72_initial_diagnosis.json",dict(state=state,diagnosis=diagnosis))
                state.pop("terminal")
                # on_finished persists the pre-submission intent before its only qsub.
                # It recomputes acceptance and transient eligibility, including owner cancellation.
                w.log("successor_rechecks_diagnosed_original",observer_job=os.environ["JOB_ID"])
                w.on_finished(state,diagnosis["account"])
        # For a predecessor wall timeout, pick up its durable last_check time.
        # Pending acknowledgment, previous retry, or verified report stay idempotent.
        w.watch()
        state=json.loads((REAL/"watch_state.json").read_text())
        if not (REAL/"最新已验收报告.md").is_file():
            w.log("successor_closed_without_accepted_data",terminal=state.get("terminal"))
            return
        # Other readers may have exited after the old 4h diagnosis. On success,
        # run each idempotent reader in sequence and refresh the index last.
        evidence=HERE.parent/"verifier_evidence_2026-11-29"
        index=HERE.parent/"goal_evidence_continuation_2026-11-29/follow_index.py"
        errors=[]
        for script,mode in [(evidence/"future_credit.py","run"),(evidence/"full_tables_follow.py","run"),(index,"once")]:
            proc=subprocess.run([sys.executable,"-B",str(script),mode])
            if proc.returncode:errors.append((str(script),proc.returncode))
        w.log("successor_finished",job=state["job"],errors=errors)
        if errors:raise RuntimeError(str(errors))


def selftest():
    w.BUDGET=BUDGET
    for used,eligible in ((3*3600,True),(20*3600,True),(72*3600-2400,False)):
        account=dict(ru_wallclock=str(used),deleted_by="NONE",exit_status="1")
        state=dict(job=w.BASE_JOB,retries=0,terminal="diagnostic_saved",accounting=account)
        diag=dict(account=account,log_tails={"spoke":"local spoke startup timed out"})
        assert can_reopen(state,diag)==eligible
        assert not can_reopen(dict(state,retry_intent=["qsub"]),diag)
        assert not can_reopen(dict(state,retries=1),diag)
        assert not can_reopen(dict(state,terminal="ambiguous_retry_ack"),diag)
        assert not can_reopen(dict(state,job="333"),diag)
        assert not can_reopen(state,dict(diag,log_tails={"spoke":"out of memory; address already in use"}))
    assert w.eligible_retry("address already in use",dict(ru_wallclock=str(20*3600),deleted_by="NONE"),0)==52*3600-120
    print("72-hour residual arithmetic, transient eligibility, abort and duplicate-intent exclusions verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["selftest","run"])
    if parser.parse_args().action=="selftest":selftest()
    else:run()
