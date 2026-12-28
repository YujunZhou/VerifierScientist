"""No paths, identifiers, generated strings or controller judgments in the return text."""

import stats_n
from report05 import line
from sources_g02 import check


def make(phase, plan, meta, records, jobs, data, evidence, nxt, why, prior=()):
    calls = [c for block in data.values() for c in block["calls"]]
    usage = {}
    for role, size in (("worker", "4"), ("router", "9"), ("router", "4")):
        selected = [c for c in calls if c["role"] == role and c["size"] == size]
        usage[role + size] = [
            len(selected),
            sum(x["truncated"] for x in selected),
            sum(x["removed"] > 0 for x in selected),
            sum(x["prompt_tokens"] for x in selected),
            sum(x["generated_tokens"] for x in selected),
        ]
    cost = dict(
        blocks=len(data),
        slots=8 * len(data),
        replay=sum(x["replay"] for x in data.values()),
        repeat=sum(x["repeat"] for x in data.values()),
        gpuh=round(meta["recorded_process_gpu_hours"], 4),
        tokens=meta["all_recorded_tokens"],
        calls=usage,
    )
    check(cost["repeat"] == 16 and cost["replay"] == len(data) == len(jobs), "replay totals")
    groups = stats_n.summarize(records)
    check(len(groups) == (10 if phase.startswith("contact") else 8), "missing strata")
    return "\n".join(
        [
            "G052_BEGIN " + phase,
            line("COST", cost),
            *groups,
            line("BRANCH", dict(evidence=evidence, next=nxt, reason=why)),
            "G052_END " + phase,
        ]
    )
