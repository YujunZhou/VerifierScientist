import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

from diagnose import HERE,L,M,diagnostics,document,evaluate,output_info,schemas,write,registered
import natural
from score import freeze

IDS=("fin-t1","fin-t36","fin-t15")
SEED=17191
HINT=("When choosing a tool, use the tool-call format in the tool instructions, with the registered "
      "function name and a JSON object for its arguments. If a direct final answer is appropriate, answer normally.")


class Policy(natural.LocalChat):
    def respond(self,messages,tools):
        if self.arm=="B":
            messages=[dict(messages[0],content=messages[0]["content"]+"\n\n"+HINT),*messages[1:]]
        return super().respond(messages,tools)


def validate():
    f=freeze()
    paths=[L/n for n in ("conditional.py","diagnose.py","预注册.md","cpu.sh")]
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    sources["../frozen.json"]=hashlib.sha256((HERE/"frozen.json").read_bytes()).hexdigest()
    dst=L/"locked.json"
    if dst.is_file():
        if json.loads(dst.read_text())!=sources:raise ValueError("Conditional design changed")
    else:write(dst,sources)
    for p,s in registered("batch"):schemas(p)
    assert output_info(dict(output='<tool_call>{"name":"f","arguments":{"n":1}}</tool_call>',calls=["f"],eos=True),
                       {"f":{"properties":{"n":{"type":"integer"}},"required":["n"]}})["schema_valid_calls"]==1
    assert output_info(dict(output='{"name":"f","arguments":{"n":1}}',calls=[],eos=False),
                       {"f":{"properties":{"n":{"type":"integer"}},"required":["n"]}})["unwrapped_valid"]==1
    assert not output_info(dict(output='{"name":"f","arguments":{"n":true}}',calls=[],eos=True),
                       {"f":{"properties":{"n":{"type":"integer"}},"required":["n"]}})["unwrapped_valid"]
    return f["tables"]


def main():
    tables=validate()
    data=diagnostics()
    write(L/"diagnosis.json",data)
    extra=[]
    document(data,extra)
    if data["decision"]!="run_interface_controls":
        print(data["decision"],"no additional inference",flush=True)
        return
    paths={Path(p).stem:p for p,s in registered("batch")}
    policy=Policy(4)
    natural.N_TOKENS=384
    def expire(signum,frame):raise natural.CaseTimeout()
    signal.signal(signal.SIGALRM,expire)
    for i,tid in enumerate(IDS):
        orig=json.loads((HERE/f"runs/{tid}_{SEED}.json").read_text())
        for arm in (("A","B") if i%2==0 else ("B","A")):
            policy.arm=arm
            dest=L/f"runs/{tid}_{arm}.json"
            if dest.is_file():row=json.loads(dest.read_text())
            else:
                signal.alarm(18*60)
                try:row=asyncio.run(natural.trajectory(paths[tid],SEED,policy))
                except natural.CaseTimeout:row=dict(task=tid,seed=SEED,end="timeout",incomplete=True,turns=policy.turns)
                except Exception as error:row=dict(task=tid,seed=SEED,end="infrastructure_error",incomplete=True,turns=policy.turns,diagnosis=repr(error))
                finally:signal.alarm(0)
                write(dest,row)
            q=evaluate(row,tables[tid])
            prefix=None
            if arm=="A" and orig["turns"] and row["turns"]:
                prefix=(orig["turns"][0]["prompt_sha256"]==row["turns"][0]["prompt_sha256"] and
                        row["turns"][0]["output"].startswith(orig["turns"][0]["output"]))
            extra.append(dict(task=tid,arm=arm,score=q,calls=sum(len(t["calls"]) for t in row["turns"]),same_prefix=prefix))
            write(L/"interface.json",extra)
            document(data,extra)
            print(tid,arm,q["end"],extra[-1]["calls"],flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["verify"]:validate();print("historical sources, public request citations, parser controls and conditional inputs verified")
    elif sys.argv[1:]==["run"]:main()
    else:raise SystemExit("Choose verify or run")
