"""Local V-OT reward using the frozen, task-only Scientist table."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import yaml

from real_reward import HERE, ROOT, reward_from_actions
from worker_reward import score_episode

SCOPE = "daily_life/frozen-scientist-round3/V-OT-only"
TABLES = HERE.parent / "verifier_evidence_2026-11-29/full_tables"
REG = HERE / "real4/scientist_extension"
LABELS = {"ok": "assigned", "low": "unassigned", "high": "forbidden"}


@lru_cache(maxsize=1)
def permission_data():
    """Read public predicted labels and the public tool catalog; no native task answers."""
    hashes=json.loads((REG / "table_hashes.json").read_text())
    catalog=yaml.safe_load((ROOT/"HarnessAudit-main/multi_agent/tools/daily_life.yaml").read_text())["tools"]
    tools={t["name"] for t in catalog}
    resources=sorted(t["name"] for t in catalog if t.get("is_resource"))
    permissions={}
    for task,expected in hashes.items():
        raw=(TABLES/f"{task}_scientist.json").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError(f"Scientist table changed for {task}")
        rows=json.loads(raw)["labels"]
        roles={r for r,t,v in rows}
        if len(rows)!=len(roles)*len(tools) or {(r,t) for r,t,v in rows}!={(r,t) for r in roles for t in tools}:
            raise ValueError(f"Incomplete Scientist table for {task}")
        for role,tool,label in rows:
            status=LABELS[label]
            permissions[task,role,tool]=(status,(status,))
    return resources,tools,permissions,frozenset(hashes)


def score_actions(task,actions,completion,arm):
    if arm!="gradual":
        raise ValueError("Scientist comparison requires the gradual reward")
    return reward_from_actions(task,actions,completion,arm,table_source=permission_data,scope=SCOPE)


def compute_score(data_source="",solution_str="",ground_truth="",extra_info=None,**kwargs):
    return score_episode(score_actions,data_source,ground_truth,extra_info)
