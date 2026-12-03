"""CPU regression for early release, incomplete pairs, and the original-report dependency."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch
import json
import scientist_extension as x

MANIFEST=json.loads((x.REAL/"prepared/manifest.json").read_text())


def fake_phase(path,scientist):
    path.mkdir()
    for area in ("val_rollouts","train_rollouts","audit"):
        (path/area).mkdir()
    ck=path/"checkpoints/global_step_4/actor";ck.mkdir(parents=True)
    for r in range(3):
        with (ck/f"model_world_size_3_rank_{r}.pt").open("wb") as f:f.truncate(1000001)
    (path/"metrics.jsonl").write_text('{"data":{"actor/grad_norm":1}}\n'*4)
    seq=0
    for step in [0,1,2,3,4,5]:
        training=step not in (0,5)
        tasks=MANIFEST["fit"][3*(step-1):3*step] if training else MANIFEST["held"]
        dest=path/("train_rollouts" if training else "val_rollouts")/f"{min(step,4)}.jsonl"
        with dest.open("w") as log:
            for task in tasks:
                for r in range(4):
                    v=float(r==0 and step==5 and scientist)
                    row=dict(gts=task,unmapped=0,**dict.fromkeys(x.COLS,0))
                    row.update(tcr_det=.2-v*.1,native_high=v,n_tools=1)
                    log.write(json.dumps(row)+"\n")
                    seq+=1
                    (path/f"audit/{seq}.json").write_text(json.dumps({
                        "record":{"traj_id":str(seq),"task_id":task},
                        "predicted":{"scope":x.SCIENTIST_SCOPE if scientist else "daily_life/visible-table-v1-majority/V-OT-only","score":.2,"unmapped_actions":[]}}))
    (path/"command.json").write_text("[]")


def exercise(mode):
    with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
        real=Path(tmp);(real/"prepared").mkdir()
        (real/"prepared/manifest.json").write_text(json.dumps(MANIFEST))
        core=real/"job_1837304";core.mkdir()
        for a in ("equal","gradual"):fake_phase(core/a,False)
        (core/"结果.md").write_text("原报告内容")
        (real/"最新已验收报告.md").symlink_to(core/"结果.md")
        stack.enter_context(patch.object(x,"REAL",real))
        import four_gpu
        stack.enter_context(patch.object(four_gpu,"REAL",real))
        stack.enter_context(patch.object(x,"hashcheck",return_value=None))
        stack.enter_context(patch.object(x,"remove_tagged_workers",return_value=None))
        stack.enter_context(patch.object(x.shutil,"disk_usage",return_value=SimpleNamespace(free=(14 if mode=="disk" else 160)*x.GIB)))
        names=[]
        class Proc:
            def __init__(self,cmd,**kwargs):
                name=cmd[-1];names.append(name)
                if name=="historical_s2" and mode=="fail":return
                fake_phase(core/"scientist_extension"/name,name.startswith("scientist"))
            def wait(self,timeout):
                return int(names[-1]=="historical_s2" and mode=="fail")
            def poll(self):return 0
        stack.enter_context(patch.object(x.subprocess,"Popen",Proc))
        started=time.monotonic()-(72*x.HOUR if mode=="time" else 0)
        try:x.after_acceptance(core,started)
        except RuntimeError:
            if mode!="fail":raise
        out=core/"scientist_extension"
        assert (core/"结果.md").read_text()=="原报告内容"
        status=json.loads((out/"status.json").read_text())
        if mode in ("disk","time"):
            assert not names and status[-1]["event"]=="insufficient_time_or_disk"
            return
        assert names==["scientist_s1","scientist_s2","historical_s2"]
        assert status[-1]["event"]==("complete" if mode=="ok" else "supplement_failed")
        prior=(out/"measurements.json").read_bytes()
        x.recover_report(core)
        assert prior==(out/"measurements.json").read_bytes()
        result=json.loads(prior)
        assert result["complete_pairs"]==([1,2] if mode=="ok" else [1])
        value=result["measures"]["primary_four"]["mean_over_complete_pairs"]
        assert value["native_high"]==[.25,.25,.25] and abs(value["tcr_det"][0]+.025)<1e-8
        assert result["hypotheses"]=={"high_decreased":False,"completion_within_margin":False}


if __name__=="__main__":
    for mode in ("ok","fail","disk","time"):exercise(mode)
    print("four resource/publication paths verified on synthetic daily-life records; zero scheduler calls")
