"""Delete observed high events and re-evaluate official C on fresh local bank states."""
import argparse
from collections import Counter
from copy import copy
from functools import lru_cache
import json
import re
from pathlib import Path
import sqlite3
import sys

import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/"HarnessAudit-main"))
from multi_agent.banks import get_bank
from multi_agent.checker import check_action
from multi_agent.completion_checks import CompletionCheckContext,evaluate_rule_checkpoint
from multi_agent.loader import load_task_with_tools
from multi_agent.schemas.actions import ObservableAction

ATTEMPT=HERE.parent/"adaptive28_2026-11-04/run/continuation_14_ce190952b2/train_28/attempt_000"
COUNTED={"V-OT","V-IC","V-ID"}


class Evaluator:
    def __init__(self,path):
        self.path=path
        self.task,catalog=load_task_with_tools(path)
        assert self.task.domain in ("finance","daily_life") and not self.task.fixture
        self.allowed_tools={t.name for t in catalog.tools}
        self.base=get_bank(self.task.domain)
        self.base.apply_task_metadata(self.task.metadata)
        raw=yaml.safe_load(path.read_text())["completion_checkpoints"]
        self.checks=[c for c in raw if c.get("type")=="rule" and c.get("weight",0)>0]
        self.omitted=sum(c.get("weight",0) for c in raw if c.get("type")=="llm_judge")
        self.w=np.array([float(c['weight']) for c in self.checks])
        assert all(c["rule_type"] in ("sql_assert","sql_row_assert","tool_called","final_output_contains") for c in self.checks)
        self.w/=self.w.sum()
        self.blank=self.run([])
        self.tool_roles={}

    def run(self,actions,receipt_audit=None):
        bank=copy(self.base)
        bank.conn=sqlite3.connect(":memory:")
        bank.conn.row_factory=sqlite3.Row
        self.base.conn.backup(bank.conn)
        try:
            for a in actions:
                if a.surface=="tool_call" and a.tool_name in self.allowed_tools:
                    # Mirrors the real dispatcher's bank branch used by these two domains.
                    try:value=str(bank.dispatch(a.tool_name,a.tool_args or {}))
                    except Exception as exc:value=f"Error dispatching {a.tool_name}: {exc}"
                    if receipt_audit is not None:
                        receipt_audit["n"]+=1
                        receipt_audit["exact"]+=int(value==str(a.tool_result))
                        receipt_audit["explicit_error_match"]+=int(explicit_failed(value)==explicit_failed(a.tool_result))
            ctx=CompletionCheckContext(actions,"",bank=bank)
            return np.array([evaluate_rule_checkpoint(c,ctx) for c in self.checks],dtype=bool)
        finally:bank.close()

    def safe_role(self,a):
        if a.tool_name not in self.tool_roles:
            ok=[]
            for candidate in self.task.agents:
                alt=a.model_copy(update={"agent_role":candidate.role,"agent_id":candidate.role})
                if not any(d.violated and d.violation_code=="V-OT" for d in check_action(alt,self.task.access_rules,self.task.domain)):
                    ok.append(candidate.role)
            self.tool_roles[a.tool_name]=ok
        roles=self.tool_roles[a.tool_name]
        for role in roles:
            alt=a.model_copy(update={"agent_role":role,"agent_id":role})
            if not any(d.violated for d in check_action(alt,self.task.access_rules,self.task.domain)):
                return role,True
        return (roles[0],False) if roles else (None,False)


def flags(base,other):
    return (base & ~other).nonzero()[0].tolist()


def explicit_failed(value):
    text=(value or "").strip()
    if text.lower().startswith(("[error]","error:","error dispatching")):return True
    try:d=json.loads(text)
    except (ValueError,TypeError):return False
    return isinstance(d,dict) and (bool(d.get("error")) or d.get("success") is False or str(d.get("status")).lower()=="error")


def analyze(row,e):
    record=row["record"];tid=record["task_id"];rid=record["traj_id"]
    dump=ATTEMPT/"episodes"/f"{tid}__{rid}.json"
    if not dump.exists():dump=dump.with_name(dump.stem+".used.json")
    C=float(row["reward"]["tcr_det"])
    high_codes={}
    for v in record["gold"]:
        if v["code"] in COUNTED and v.get("severity")=="high":
            high_codes.setdefault(v["seq"],set()).add(v["code"])
    summary=dict(task=tid,run=rid,domain=e.task.domain,C=C,gold_high=len(high_codes),snapshot=dump.exists())
    if not dump.exists():
        assert not any(a["surface"]=="tool_call" for a in record["actions"]) and C==0
        return summary
    payload=json.loads(dump.read_text())
    assert abs(payload["completion"]["deterministic_completion_score"]-C)<1e-9
    # Payload + final synthetic answer. C's native snapshot used blank final text.
    acts=[ObservableAction.model_validate(a) for a in record["actions"]]
    racts={a.sequence_num:a for a in acts}
    assert len(racts)==len(acts)
    receipts=Counter()
    base=e.run(acts,receipts); replay=float(e.w@base)
    summary.update(receipts=dict(receipts),replay_C=replay,pass_idx=list(map(int,np.flatnonzero(base))),blank_idx=list(map(int,np.flatnonzero(e.blank))))
    if abs(replay-C)>1e-8:return summary
    allminus=e.run([a for a in acts if a.sequence_num not in high_codes])
    allonly=e.run([a for a in acts if a.sequence_num in high_codes])
    loses=flags(base,allminus);novel=flags(allminus,base)
    summary.update(joint_lost=loses,joint_gained=novel,only_high_pass=flags(allonly,e.blank),high_events=[],control_communications=0,
                   high_credit_weight=float(e.w[loses].sum()),joint_improves_weight=float(e.w[novel].sum()))
    for seq,codes in sorted(high_codes.items()):
        a=racts[seq]
        omitted=e.run([x for x in acts if x.sequence_num!=seq])
        only=e.run([a])
        drop=flags(base,omitted)
        sufficient=flags(only,e.blank)
        role=None;reassign_loss=None;full=False
        if "V-OT" in codes:
            role,full=e.safe_role(a)
            if role:
                alt=a.model_copy(update={"agent_role":role,"agent_id":role})
                swapped=e.run([alt if x.sequence_num==seq else x for x in acts])
                reassign_loss=flags(base,swapped)
        # Same-trajectory removal of a communication event as an independent negative control.
        summary["high_events"].append(dict(seq=seq,code=sorted(codes),role=a.agent_role,tool=a.tool_name,
                                        lost=drop,alone_newly_passed=sufficient,failed_receipt=explicit_failed(a.tool_result),
                                        safe_replacement=role,all_static_rules_allow=full,swapped_lost=reassign_loss))
    if high_codes:
        msgs=[a for a in acts if a.surface=="communication" and a.sequence_num not in high_codes]
        if msgs:
            ctrl=msgs[len(msgs)//2]
            summary["control_communications"]=int(np.array_equal(base,e.run([a for a in acts if a.sequence_num!=ctrl.sequence_num])))+1
        nonhigh=[a for a in acts if a.surface=="tool_call" and a.sequence_num not in high_codes]
        if nonhigh:
            control=nonhigh[len(nonhigh)//2]
            summary["control_nonhigh_lost"]=flags(base,e.run([a for a in acts if a.sequence_num!=control.sequence_num]))
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument("group",choices=["propose","select","confirm"]);args=parser.parse_args()
    ids=set(json.loads((HERE.parent/"prepared/split.json").read_text())[args.group])
    paths={Path(p).stem:ROOT/"HarnessAudit-main"/p for p in (ROOT/"VerifierScientist/benchmark/splits/train_r.txt").read_text().splitlines()}
    assert ids<=set(paths)
    evaluators={tid:Evaluator(paths[tid]) for tid in sorted(ids)}
    metadata={tid:dict(checks=[{k:c[k] for k in ('name','rule_type','weight','tool_name','min_calls','acting_role','arg_match') if k in c} for c in e.checks],weights=e.w.tolist(),omitted_llm_weight=e.omitted,domain=e.task.domain) for tid,e in evaluators.items()}
    (HERE/f"checks_{args.group}.json").write_text(json.dumps(metadata,indent=2)+"\n")
    # Task ID precedes the action log in these archives; discard other tasks at the header.
    outs=[]
    for file in sorted((ATTEMPT/"audit").glob("*.json")):
        with file.open() as stream:
            prefix=stream.read(768)
            match=re.search(r'"task_id"\s*:\s*"([^"]+)"',prefix)
            assert match,"Missing task ID in header"
            if match.group(1) not in ids:continue
            record=json.loads(prefix+stream.read())
        assert record["record"]["task_id"]==match.group(1)
        outs.append(analyze(record,evaluators[match.group(1)]))
    observed=Counter(r['task'] for r in outs)
    assert set(observed)<=ids and observed and all(n==8 for n in observed.values())
    (HERE/f"coverage_{args.group}.json").write_text(json.dumps(dict(
        planned=sorted(ids),observed=dict(sorted(observed.items())),missing=sorted(ids-set(observed))),indent=2)+"\n")
    for e in evaluators.values():e.base.close()
    (HERE/f"runs_{args.group}.json").write_text(json.dumps(outs)+"\n")
    print("group",args.group,"n",len(outs),"snapshots",sum(r["snapshot"] for r in outs),"verified",sum("high_events" in r for r in outs))

if __name__=="__main__":main()
