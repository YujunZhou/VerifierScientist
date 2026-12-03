"""Launch the project's 3+1 normal free-generation GRPO path with a local reward."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from prepare_four import BASE, HERE, REAL

CONFIG=json.loads(BASE.read_text())
sys.path.insert(0,CONFIG["code_root"])
from guidance_rl.pipeline import assigned_gpus
from guidance_rl.training import runtime_env, stop_owned, trainer_command


def set_overrides(argv, settings):
    found=set()
    for k, arg in enumerate(argv):
        name=arg.partition("=")[0]
        if name in settings:
            argv[k]=name+"="+settings[name]
            found.add(name)
    for name in settings.keys()-found:
        argv.append(name+"="+settings[name])
    return argv


def stage(arm,path):
    c=dict(CONFIG,prepared=str(REAL/"prepared"),tool_config=str(REAL/"prepared/tools.yaml"),run_dir=str(path),
           rollouts_per_task=4,seed=1)
    cmd=trainer_command(c,"train",4,path)
    # Native veRL avoids the frozen wrapper's extra hash step tied to the old reward.
    # The original project loop, dialect, and multi-role banking code stay active.
    cmd[2]="verl.trainer.main_ppo"
    return set_overrides(cmd,{
        "+ray_kwargs.ray_init.address":"local","data.train_files":str(REAL/"prepared/train.parquet"), "data.val_files":str(REAL/"prepared/held.parquet"),
        "data.train_batch_size":"3","data.max_response_length":"4096",
        "actor_rollout_ref.rollout.max_model_len":"16384", "+actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed":"19","actor_rollout_ref.rollout.multi_turn.max_assistant_turns":"6",
        "actor_rollout_ref.actor.ppo_mini_batch_size":"3",
        "actor_rollout_ref.rollout.val_kwargs.n":"4","actor_rollout_ref.rollout.val_kwargs.do_sample":"True",
        "actor_rollout_ref.rollout.val_kwargs.temperature":"1.0","actor_rollout_ref.actor.checkpoint.save_contents":"[model]",
        "reward.custom_reward_function.path":str(HERE/"worker_reward.py"),"trainer.val_before_train":"True",
        "trainer.test_freq":"4","trainer.save_freq":"4","trainer.default_local_dir":str(path/"checkpoints"),
        "trainer.experiment_name":"real4_"+arm,
    })


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


def verified_arm(phase):
    try:
        logs=[json.loads(line)["data"] for line in (phase/"metrics.jsonl").read_text().splitlines()]
        grads=[d["actor/grad_norm"] for d in logs if "actor/grad_norm" in d]
        from collections import Counter
        manifest=json.loads((REAL/"prepared/manifest.json").read_text())
        def task_counts(path):
            return Counter(json.loads(s)["gts"] for s in path.read_text().splitlines())
        train=Counter()
        for step in range(1,5):
            train.update(task_counts(phase/f"train_rollouts/{step}.jsonl"))
        ok_samples=train=={t:4 for t in manifest["fit"]} and all(
            task_counts(phase/f"val_rollouts/{step}.jsonl")=={t:4 for t in manifest["held"]} for step in (0,4))
        weights=list((phase/"checkpoints/global_step_4/actor").glob("model_world_size_3_rank_*.pt"))
        return ok_samples and len(grads)==4 and max(grads)>0 and len(weights)==3 and all(w.stat().st_size>1000000 for w in weights)
    except (OSError,KeyError,ValueError):
        return False


def remove_tagged_workers(token):
    """Release only processes started with this job/arm's unique environment marker."""
    marker=("VS_RUN_INSTANCE="+token).encode()
    def matching():
        matches=[]
        for node in Path("/proc").glob("[0-9]*"):
            try:
                if node.stat().st_uid!=os.getuid():continue
                if marker in (node/"environ").read_bytes().split(b"\0"):
                    matches.append(int(node.name))
            except (PermissionError,FileNotFoundError,ProcessLookupError):continue
        return matches
    for sig in (signal.SIGTERM,signal.SIGKILL):
        for pid in matching():
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        if sig==signal.SIGTERM:
            for _ in range(10):
                if not matching():return
                time.sleep(1)
    if matching(): raise RuntimeError("owned trainer processes remain after teardown")


def main(preflight, supplement=None):
    env=runtime_env(CONFIG)
    env.pop("RAY_ADDRESS",None)
    env["PYTHONPATH"]=env["PYTHONPATH"]+":"+str(HERE)
    if preflight:
        cmd=stage("equal",REAL/"config_check")
        p=subprocess.run([*cmd,"--cfg","job"],env=env,cwd=CONFIG["code_root"],capture_output=True,text=True)
        (REAL/"hydra_composed.log").write_text(p.stdout)
        (REAL/"hydra_diagnostics.log").write_text(p.stderr)
        p.check_returncode()
        print("Hydra configuration composed",flush=True)
        return
    job=os.environ["JOB_ID"]
    out=REAL/("job_"+job)
    if supplement:
        out = out / "scientist_extension"
        if job != "1837304" or not (out.parent / "结果.md").is_file():
            raise ValueError("Scientist comparison requires the accepted original allocation")
    else:
        out.mkdir()
    gpus=assigned_gpus(os.environ)
    import torch
    assert torch.cuda.device_count()==4
    assigned={i:torch.cuda.get_device_name(i) for i in range(4)}
    print("dispatch",job,socket.gethostname(),assigned,flush=True)
    if not supplement:
        (out/"allocation.json").write_text(json.dumps(dict(job=job,host=socket.gethostname(),devices=gpus,names=assigned)))
    hostport=port(); grpc=port()
    assert hostport!=grpc
    server=[CONFIG["python"],"-m","sglang.launch_server","--model-path",CONFIG["model_path"],"--served-model-name",CONFIG["model_path"],
            "--host","127.0.0.1","--port",str(hostport),"--tp","1","--context-length","16384","--mem-fraction-static","0.8",
            "--random-seed","19","--tool-call-parser","qwen3_coder","--reasoning-parser","qwen3","--disable-cuda-graph","--trust-remote-code"]
    if supplement:
        server[server.index("--random-seed")+1] = str(supplement["generation_seed"])
    senv=dict(env,CUDA_VISIBLE_DEVICES=gpus[-1],SGLANG_GRPC_PORT=str(grpc))
    env.update(CUDA_VISIBLE_DEVICES=",".join(gpus[:3]),HA_SPOKE_BASE_URL=f"http://127.0.0.1:{hostport}/v1",HA_SPOKE_MODEL=CONFIG["model_path"],HA_SPOKE_API_KEY="EMPTY",HA_SPOKE_MAX_TOKENS="1024")
    # Cluster tooling must see only the spawned job's workers.
    def interrupt(_signum,_frame):
        raise KeyboardInterrupt("scheduler termination")
    signal.signal(signal.SIGTERM,interrupt)
    worker=driver=None
    try:
        for arm in ([supplement["name"]] if supplement else ("equal","gradual")):
            phase=out/arm
            previous=os.environ.get("VS_RECOVERY_SOURCE","")
            if previous and not supplement:
                assert previous.isdigit() and previous!=job
                old=REAL/("job_"+previous)/arm
                if verified_arm(old):
                    phase.symlink_to(old,target_is_directory=True)
                    print("reused completed arm",arm,previous,flush=True)
                    continue
            phase.mkdir()
            print("starting",arm,flush=True)
            tag=f"{job}.{arm}"
            trace_link=out/"spoke.log"
            trace_link.unlink(missing_ok=True)
            trace_link.symlink_to(phase/"spoke.log")
            with (phase/"spoke.log").open("w") as log:
                worker=subprocess.Popen(server,env=dict(senv,VS_RUN_INSTANCE=tag+".spoke"),cwd=CONFIG["code_root"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+900
            while True:
                if worker.poll() is not None:
                    raise RuntimeError("local spoke failed; see spoke.log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{hostport}/health_generate",timeout=10) as resp:
                        if resp.status==200: break
                except OSError:
                    pass
                if time.monotonic()>deadline:
                    raise TimeoutError("local spoke startup timed out")
                time.sleep(4)
            rcfg=dict(env,VS_RUN_INSTANCE=tag,VS_REWARD_ARM=arm,VS_PHASE_PATH=str(phase),HA_EPISODE_DIR=str(phase/"episodes"),
                      HA_RESULTS_DIR=str(phase/"native_results"),VERL_FILE_LOGGER_PATH=str(phase/"metrics.jsonl"),
                      RAY_TMPDIR=str(Path(env["TMPDIR"]).parent/("r"+arm[:2])))
            if supplement:
                from scientist_extension import extension_command
                cmd = extension_command(supplement,phase)
                rcfg["VS_REWARD_ARM"] = "gradual"
            else:
                cmd=stage(arm,phase)
            (phase/"command.json").write_text(json.dumps(cmd,indent=2)+"\n")
            with (phase/"driver.log").open("w") as log:
                driver=subprocess.Popen(cmd,env=rcfg,cwd=CONFIG["code_root"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                status=driver.wait()
            stop_owned(driver);driver=None
            remove_tagged_workers(tag)
            stop_owned(worker);worker=None
            remove_tagged_workers(tag+".spoke")
            if status:raise RuntimeError(f"{arm} exited {status}; see driver.log")
            expected=[phase/"val_rollouts/0.jsonl",phase/"val_rollouts/4.jsonl",phase/"train_rollouts/4.jsonl"]
            assert all(p.is_file() for p in expected)
            assert verified_arm(phase)
            print("completed",arm,flush=True)
        if not supplement:
            subprocess.run([CONFIG["python"],str(HERE/"report_four.py"),str(out)],env=env,check=True)
    finally:
        if driver is not None:stop_owned(driver)
        if worker is not None:stop_owned(worker)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    allocation_start = time.monotonic()
    main(args.preflight)
    if not args.preflight and os.environ.get("JOB_ID") == "1837304":
        import traceback
        try:
            from scientist_extension import after_acceptance
            after_acceptance(REAL / "job_1837304", allocation_start)
        except Exception:
            traceback.print_exc()  # Core result is already committed.
