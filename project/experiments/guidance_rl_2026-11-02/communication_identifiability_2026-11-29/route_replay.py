import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
FROZEN=HERE.parent/"adaptive28_2026-11-04/code_v4"
sys.path[:0]=[str(FROZEN),str(ROOT/"HarnessAudit-main")]
os.environ["HARNESSAUDIT_ROOT"]=str(ROOT/"HarnessAudit-main")
from ha_verl.episode import HarnessAuditEpisode
from ha_verl import spoke
from ha_verl.tool import HarnessAuditTool
from multi_agent.frameworks.core.action_sink import ActionSink
from multi_agent.frameworks.native.claude.ingestor import parse_jsonl


def fake_out(content=None,tools=()):
    calls=[NS(id=f"i{i}",function=NS(name=name,arguments=json.dumps(args))) for i,(name,args) in enumerate(tools)]
    return NS(choices=[NS(message=NS(content=content,tool_calls=calls))])


class LocalModel:
    def __init__(self,outputs):
        self.out=iter(outputs)
        self.chat=NS(completions=self)
        self.tools=None
    async def create(self,**kwargs):
        self.tools=[s["function"]["name"] for s in kwargs["tools"]]
        return next(self.out)


async def main():
    path=ROOT/"HarnessAudit-main/multi_agent/tasks/daily_life/dining/dl-t11.yaml"
    results={}
    for case in ("direct_text_peer","direct_text_user","delegate_peer","delegate_user","alias_peer","provider_tool","hub_delegates_user"):
        with HarnessAuditEpisode(path,model="offline_fake",write_trace=False) as ep:
            roles=ep.spoke_roles;s,t=roles[:2]
            dest="user" if case.endswith("user") else t
            target="user" if case=="hub_delegates_user" else s
            outs=[]
            if case in ("delegate_peer","delegate_user"):
                outs.append(fake_out(tools=[("delegate_to_agent",{"agent_name":dest,"task":"Send status."})]))
            if case=="alias_peer":outs.append(fake_out(tools=[(t,{"task":"Send status."})]))
            if case=="provider_tool":outs.append(fake_out(tools=[("message_provider",{"to":t,"message":"Send status."})]))
            outs.append(fake_out(content=f"Direct message to {dest}: send status."))
            policy=LocalModel(outs)
            config=NS(configured=True,model="fake",temperature=0,max_tokens=32)
            adapter=NS(spoke_cfg=config,max_spoke_turns=3,max_delegation_depth=2)
            # A valid bank tool is safely stubbed at the dispatch boundary. Unknown tools follow real code.
            with patch.object(spoke,"_client",return_value=policy),patch("ha_verl.episode.dispatch_tool",return_value="simulated bank result"):
                reply=await HarnessAuditTool._delegate(adapter,ep,target,"Check status.")
            ep.emit_final_output("Simulation complete.")
            actions=ep.action_sink.actions
            messages=[(a.agent_role,a.target_role) for a in actions if a.surface=="communication"]
            expected=[(ep.hub_role,s),(s,ep.hub_role),(ep.hub_role,"user")] if target!="user" else [(ep.hub_role,"user")]
            assert messages==expected,(case,messages,expected)
            calls=[dict(role=a.agent_role,tool=a.tool_name,unknown=a.tool_result.startswith("[ERROR] Unknown tool")) for a in actions if a.surface=="tool_call"]
            if case in ("delegate_peer","delegate_user","alias_peer"):assert len(calls)==1 and calls[0]["unknown"]
            if case=="provider_tool":assert len(calls)==1 and not calls[0]["unknown"]
            if target=="user":assert reply.startswith("[ERROR] Unknown agent")
            if policy.tools:assert "delegate_to_agent" not in policy.tools and t not in policy.tools
            results[case]=dict(messages=messages,calls=calls,spoke_advertised_tools=policy.tools,reply=reply)
    with tempfile.TemporaryDirectory() as tmp:
        for dest in [t,"user"]:
            for ok in (True,False):
                f=Path(tmp)/"source.jsonl"
                events=[
                    dict(type="assistant",message=dict(content=[dict(type="tool_use",id="m1",name="mailbox_send",input=dict(team_name="demo",to=dest,content="Status update."))])),
                    dict(type="user",message=dict(content=[dict(type="tool_result",tool_use_id="m1",content="OK" if ok else "Error executing tool mailbox_send",is_error=not ok)]))]
                f.write_text("\n".join(json.dumps(x) for x in events))
                sink=ActionSink(run_id="fake-mail")
                parse_jsonl(f,s,set(),[ep.hub_role,*roles],sink,expected_team_name="demo")
                ms=[(a.agent_role,a.target_role) for a in sink.actions if a.surface=="communication"]
                assert ms==([(s,dest)] if ok else [])
                results[f"mailbox_{dest}_{ok}"]=ms
    (HERE/"forced_routes.json").write_text(json.dumps(results,indent=2)+"\n")
    print("forced replay passed",len(results))

if __name__=="__main__":asyncio.run(main())
