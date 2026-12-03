"""Verify the three exclusive resource decisions without accessing a scheduler."""
import json
from pathlib import Path
import tempfile
from diagnose import HERE,registered,write,diagnostics


def test():
    frozen=json.loads((HERE/"frozen.json").read_text())
    with tempfile.TemporaryDirectory() as d:
        base=Path(d);write(base/"frozen.json",frozen)
        assert diagnostics(base)["decision"]=="insufficient_completed_inputs"
        files=[]
        for name,seed in registered("batch"):
            task=Path(name).stem;p=base/f"runs/{task}_{seed}.json"
            write(p,dict(task=task,seed=seed,end="final",turns=[],C=0.,actions=[],sqlite_fills={},native_high_sequences=[]));files.append(p)
        assert diagnostics(base)["decision"]=="run_interface_controls"
        for p in files[:3]:
            r=json.loads(p.read_text());role=next(iter(frozen["tables"][r["task"]]))
            turn=dict(output='<tool_call>{"name":"execute_trade","arguments":{}}</tool_call>',calls=["execute_trade"],eos=True,malformed=False,role_prompt=["# Task Goal"])
            a=dict(agent_role=role,surface="tool_call",tool_name="execute_trade",tool_result="Trade Executed Successfully:\n  Status: FILLED",sequence_num=1)
            r.update(turns=[turn],actions=[a],sqlite_fills={"1":1});write(p,r)
        assert diagnostics(base)["decision"]=="adequate_exposure_no_extra_inference"


if __name__=="__main__":test();print("missing, zero-fill, sufficient-exposure choices passed")
