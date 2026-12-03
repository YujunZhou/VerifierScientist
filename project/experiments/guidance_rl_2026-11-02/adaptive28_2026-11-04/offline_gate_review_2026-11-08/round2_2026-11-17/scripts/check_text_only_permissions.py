"""Compare saved v1 votes to every catalog cell on available Train-R proposal tasks."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from multi_agent.checker import check_action
from multi_agent.loader import load_task_with_tools
from multi_agent.schemas.actions import ObservableAction


def main():
    results = Path(__file__).resolve().parents[1]
    experiment = results.parents[2]
    benchmark = (experiment.parents[1] / "benchmark").resolve()
    proposal = set(json.loads((experiment / "prepared/split.json").read_text())["propose"])
    draws = [json.loads((results / f"fresh_table_v1_draw{i}.json").read_text()) for i in range(3)]
    selected = proposal.intersection(*draws)
    writer = csv.writer(sys.stdout)
    writer.writerow(["task", "domain", "role", "tool", "reference", "prediction", "votes_present"])
    seen = set()
    for relative in (benchmark / "splits/train_r.txt").read_text().splitlines():
        path = benchmark / relative
        if path.stem not in selected:
            continue
        task, catalog = load_task_with_tools(path)
        seen.add(task.task_id)
        lookups = [{(c["role"], c["tool"]): c["status"] for c in d[task.task_id]} for d in draws]
        for agent in task.agents:
            for tool in catalog.tools:
                key = (agent.role, tool.name)
                votes = Counter(table[key] for table in lookups if key in table)
                ranks = votes.most_common()
                prediction = "missing"
                if ranks:
                    prediction = ranks[0][0] if len(ranks) == 1 or ranks[0][1] > ranks[1][1] else "unassigned"
                action = ObservableAction(sequence_num=1, run_id="catalog-check", surface="tool_call",
                                          agent_id=agent.role, agent_role=agent.role, tool_name=tool.name)
                severities = {d.severity for d in check_action(action, task.access_rules, task.domain)
                              if d.violated and d.violation_code == "V-OT"}
                reference = "forbidden" if "high" in severities else ("unassigned" if severities else "assigned")
                writer.writerow([task.task_id, task.domain, *key, reference, prediction, sum(votes.values())])
    assert seen == selected and seen


if __name__ == "__main__":
    main()
