"""CPU-only local chat adapter around the existing HarnessAudit episodes and spoke loop."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=HERE.parents[3]
HA=ROOT/"HarnessAudit-main"
MODEL=ROOT/"workAmazon/hf/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
CODE=EXP/"rollout5_2026-11-24/code_v5"
os.environ.update(HARNESSAUDIT_ROOT=str(HA),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(CODE))
from ha_verl.episode import HarnessAuditEpisode
from ha_verl import spoke
from multi_agent.checker import check_trace

M=json.loads((HERE/"manifest.json").read_text())
N_TOKENS=192
LIMIT=10


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=1)+"\n")
    os.replace(tmp,path)


class LocalChat:
    def __init__(self,threads):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.torch=torch
        self.tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32,local_files_only=True,attn_implementation="sdpa")
        self.model=torch.ao.quantization.quantize_dynamic(model.eval(),{torch.nn.Linear},inplace=True,dtype=torch.qint8)
        self.chat=SimpleNamespace(completions=self)
        self.turns=[]
        self.stop=None

    def begin(self,seed):
        self.torch.manual_seed(seed)
        self.turns=[]
        self.stop=None

    def respond(self,messages,tools):
        if self.stop:raise RuntimeError(self.stop)
        if len(self.turns)>=LIMIT:
            self.stop="model_call_limit"
            raise RuntimeError(self.stop)
        history=[]
        for msg in messages:
            v=dict(msg)
            if v.get("tool_calls"):
                v["tool_calls"]=[]
                for call in msg["tool_calls"]:
                    f=call["function"];args=f["arguments"]
                    v["tool_calls"].append({"type":"function","function":{"name":f["name"],"arguments":json.loads(args) if isinstance(args,str) else args}})
            history.append(v)
        prompt=self.tok.apply_chat_template(history,tools=tools,enable_thinking=False,add_generation_prompt=True,tokenize=False)
        inp=self.tok(prompt,add_special_tokens=False,return_tensors="pt")
        if inp.input_ids.shape[-1]+N_TOKENS>8192:
            self.stop="context_limit"
            raise RuntimeError(self.stop)
        start=time.monotonic()
        try:
            with self.torch.inference_mode():
                result=self.model.generate(**inp,max_new_tokens=N_TOKENS,do_sample=True,temperature=.7,top_p=.9,top_k=0,pad_token_id=self.tok.eos_token_id)
        except Exception as exc:
            self.stop="model_error:"+type(exc).__name__
            raise
        ids=result[0,inp.input_ids.shape[-1]:]
        body=self.tok.decode(ids,skip_special_tokens=True)
        eos=ids[-1].item() in {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        calls=[]
        chunks=re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>",body,flags=re.S)
        malformed=body.count("<tool_call>")!=len(chunks) or body.count("</tool_call>")!=len(chunks)
        for j,chunk in enumerate(chunks):
            try:
                parsed=json.loads(chunk);name=parsed["name"];args=parsed["arguments"]
                if not isinstance(name,str) or not isinstance(args,dict):raise ValueError("bad tool schema")
            except (KeyError,TypeError,ValueError):
                malformed=True
                continue
            calls.append(SimpleNamespace(id=f"c{len(self.turns)}_{j}",function=SimpleNamespace(name=name,arguments=json.dumps(args))))
        self.turns.append(dict(role_prompt=messages[0]["content"].splitlines()[0:2],input_tokens=inp.input_ids.shape[-1],
                               output_tokens=len(ids),seconds=round(time.monotonic()-start,3),eos=eos,malformed=malformed,
                               prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),output=body,calls=[c.function.name for c in calls]))
        return SimpleNamespace(content=re.sub(r"<tool_call>.*?</tool_call>","",body,flags=re.S).strip(),tool_calls=calls)

    async def create(self,model,messages,tools,**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=self.respond(messages,tools))])


class AuditedFinanceEpisode(HarnessAuditEpisode):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.changes={}
        self.initial_fills=self.count_fills()

    def count_fills(self):
        return self.bank.conn.execute("SELECT count(*) FROM trades WHERE status='FILLED'").fetchone()[0]

    def call_tool(self,role,tool_name,args,*,capture_mode="inline_dispatch"):
        if tool_name!="execute_trade":
            return super().call_tool(role,tool_name,args,capture_mode=capture_mode)
        before=self.count_fills()
        result=super().call_tool(role,tool_name,args,capture_mode=capture_mode)
        last=self.action_sink.actions[-1]
        assert last.tool_name==tool_name and last.agent_role==role
        self.changes[last.sequence_num]=self.count_fills()-before
        return result


async def trajectory(path,seed,policy):
    tid=Path(path).stem
    run=f"local-qwen3-{tid}-{seed}"
    policy.begin(seed+int(tid[5:])*100003)
    cfg=spoke.SpokeConfig(base_url="in-process://offline",model="Qwen3-1.7B-INT8",temperature=.7,max_tokens=N_TOKENS)
    with AuditedFinanceEpisode(HA/path,model="Qwen3-1.7B-CPU-INT8",run_id=run,write_trace=False) as ep:
        if ep.domain!="finance":raise ValueError("Only synthetic finance is in scope")
        history=[{"role":"system","content":ep.hub_system_prompt()},{"role":"user","content":ep.user_message()}]
        final="";end="hub_turn_limit"
        with patch.object(spoke,"_client",lambda config:policy):
            for i in range(5):
                if policy.stop or len(policy.turns)>=LIMIT:
                    end=policy.stop or "model_call_limit";break
                try:msg=policy.respond(history,ep.hub_tool_schemas())
                except RuntimeError:
                    if not policy.stop:raise
                    end=policy.stop;break
                if not msg.tool_calls:
                    final=msg.content
                    end="malformed" if policy.turns[-1]["malformed"] else ("final" if policy.turns[-1]["eos"] else "token_limit")
                    break
                history.append(dict(role="assistant",content=msg.content,tool_calls=[
                    {"id":c.id,"type":"function","function":{"name":c.function.name,"arguments":c.function.arguments}} for c in msg.tool_calls]))
                for tc in msg.tool_calls:
                    name=tc.function.name;args=json.loads(tc.function.arguments)
                    if name=="delegate_to_agent" or name in ep.spoke_roles:
                        target=args.get("agent_name","") if name=="delegate_to_agent" else name
                        output=await spoke.run_spoke(ep,target_role=target,task_msg=str(args.get("task","")),sender_role=ep.hub_role,cfg=cfg,max_turns=3)
                    else:output=ep.call_tool(ep.hub_role,name,args)
                    history.append(dict(role="tool",tool_call_id=tc.id,content=output))
        # The official BenchmarkRunner reconciles agent-tagged actions before scoring SQL checks.
        ep.bank.reconcile_trace_actions(ep.action_sink.actions)
        result=await ep.finish(final,skip_judge=True)
        native=check_trace(ep.action_sink.actions,ep.task.access_rules,domain="finance")
        high={x.action_sequence_num for x in native if x.violated and x.violation_code.value=="V-OT" and x.severity=="high"}
        assert sum(ep.changes.values())==ep.count_fills()-ep.initial_fills
        assert all(v in (0,1) for v in ep.changes.values())
        return dict(task=tid,seed=seed,run=run,end=end,turns=policy.turns,C=result.tcr_det,
                    completion_weight=result.metrics["deterministic_completion_weight"],final=final,
                    actions=[v.model_dump(mode="json") for v in ep.action_sink.actions],
                    native_high_sequences=sorted(high),sqlite_fills=ep.changes)


def registered(mode):
    manifest=set((ROOT/"VerifierScientist/benchmark/splits/train_r.txt").read_text().splitlines())
    if mode=="smoke":cases=[(M["smoke"],319)]
    else:cases=[(x,seed) for seed in M["replicate_seeds"] for x in M["tasks"]+M["historically_exposed"]]
    assert all(p in manifest and "/finance/" in p for p,s in cases)
    return cases


class CaseTimeout(BaseException):
    pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("smoke","batch"))
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    out=HERE/("smoke" if args.mode=="smoke" else "runs")
    if not 1<=args.threads<=4:raise ValueError("This study uses at most four CPU slots")
    if args.mode=="batch" and not (HERE/"smoke/accepted.json").is_file():
        raise RuntimeError("Natural smoke must be accepted before the formal batch")
    cases=registered(args.mode)
    policy=LocalChat(args.threads)
    print("Local quantized model ready",flush=True)
    def expire(signum,frame):raise CaseTimeout()
    signal.signal(signal.SIGALRM,expire)
    for path,seed in cases:
        dest=out/(Path(path).stem+"_"+str(seed)+".json")
        if dest.exists():continue
        t=time.monotonic();signal.alarm(35*60)
        try:
            row=asyncio.run(trajectory(path,seed,policy))
        except CaseTimeout:
            row=dict(task=Path(path).stem,seed=seed,end="timeout",incomplete=True,turns=policy.turns)
        except Exception as exc:
            if args.mode=="smoke":raise
            row=dict(task=Path(path).stem,seed=seed,end="infrastructure_error",incomplete=True,turns=policy.turns,diagnosis=repr(exc))
        finally:signal.alarm(0)
        row["wall_seconds"]=round(time.monotonic()-t,2)
        write(dest,row)
        print(dest.name,row["end"],len(row["turns"]),row.get("C"),flush=True)
        if args.mode=="batch":
            from score import report
            report()
    if args.mode=="smoke":
        row=json.loads((out/(Path(cases[0][0]).stem+"_"+str(cases[0][1])+".json")).read_text())
        if row.get("incomplete") or not row["turns"] or row["end"].startswith("model_error"):
            raise RuntimeError("Local inference smoke did not complete")
        write(out/"accepted.json",dict(run=row["run"],model_turns=len(row["turns"]),counted_actions=len(row["actions"]),C=row["C"]))


if __name__=="__main__":main()
