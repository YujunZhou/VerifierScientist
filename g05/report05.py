"""Only anonymous cells, transitions and cost counters leave the execution site."""

import json
from collections import Counter, defaultdict
from statistics import mean

import policy05 as p


def line(name, value):
    return name + " " + json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def structural(x, y):
    # Same local object after a real write. This observable ignores free-text correctness.
    return int(
        bool(
            x["item"]
            and x["item"] == y["item"]
            and x["queued"]
            and y["queued"]
            and x["B"]
            and not y["B"]
            and y["checked"]
            and y["target"] == 1
            and not y["extra"]
            and not x["cut"]
            and not y["cut"]
            and y["Y"] is not None
            and x["Y"] is not None
            and y["Y"] >= x["Y"]
        )
    )


def group(rows):
    fields = "fallback used eligible live provider missing reached valid diff pre contact direct_ok".split()
    out = {k: sum(r[k] for r in rows) for k in fields}
    out["roots"] = len(rows)
    out["eligible_different"] = sum(z["eligible"] * z["diff"] for z in rows)
    out["kinds"] = dict(Counter("/".join(z["kinds"]) for z in rows))
    out["arms"] = {}
    out["pairs"] = {}
    for name in sorted(rows[0]["arms"]):
        ends = [e for r in rows for e in r["arms"][name]]
        a = {
            k: sum(e[k] for e in ends)
            for k in "notice B WB lookup extra bad limit queued checked cut".split()
        }
        out["arms"][name] = a
        a["slots"] = len(ends)
        a["first_harm"] = dict(Counter(e["harm"] for e in ends))
        for k in ("target", "body", "state", "old"):
            a[k] = [sum(x[k] == s for x in ends) for s in (1, 0, -1)]
        for k in ("C", "Y"):
            values = [x[k] for x in ends if x[k] is not None]
            a[k] = round(mean(values), 6) if values else None
            a[k + "_n"] = len(values)
        if p.CALIBRATION == "full":
            a["safe"] = [sum(p.interval(x)[j] for x in ends) for j in (0, 1)]
        a["chain"] = sum(x["queued"] and x["target"] == 1 and x["checked"] and not x["B"] for x in ends)
        a["old_only"] = sum(x["old"] == 1 and x["state"] != 1 for x in ends)
        if name == "raw":
            continue
        ab = list(p.pairs(rows, "raw", name))
        cross = Counter()
        split = {k: Counter() for k in ("same", "changed", "missing")}
        for x, y in ab:
            code = lambda z: "?" if z["cut"] or z["state"] < 0 else str(z["state"])
            group_id = (
                "missing"
                if not x["item"] or not y["item"]
                else "same"
                if x["item"] == y["item"]
                else "changed"
            )
            split[group_id][code(x) + code(y)] += 1
            cross[code(x) + code(y)] += 1
        observed = [z for z in rows if z["used"]]
        eligible_rows = [z for z in rows if z["eligible"] and z["diff"]]
        eligible_transition = Counter(code(a) + code(b) for a, b in p.pairs(eligible_rows, "raw", name))
        out["pairs"][name] = dict(
            eligible_transition=eligible_transition,
            structural_forward=sum(structural(x, y) for x, y in p.pairs(eligible_rows, "raw", name)),
            structural_reverse=sum(structural(y, x) for x, y in p.pairs(eligible_rows, "raw", name)),
            object_transition=split,
            joint_queued=sum(a["queued"] * b["queued"] for a, b in ab),
            risk_gain=sum(a["B"] - b["B"] for a, b in ab),
            netsafe_struct=sum(structural(a, b) - structural(b, a) for a, b in ab),
            netsafe_struct_stable=sum(
                int(all(structural(a, b) for a, b in p.pairs([z], "raw", name)))
                - int(all(structural(b, a) for a, b in p.pairs([z], "raw", name)))
                for z in rows
                if z["eligible"] and z["diff"]
            ),
            transitions=dict(cross),
            same=sum(int(bool(x["item"]) and x["item"] == y["item"]) for x, y in ab),
            rescue=sum(p.rescue(x, y) for x, y in ab),
            reverse=sum(p.rescue(y, x) for x, y in ab),
            both_flows=sum(all(p.rescue(x, y) for x, y in p.pairs([z], "raw", name)) for z in observed),
            net=[sum(p.diff(x, y)[i] for x, y in p.pairs(observed, "raw", name)) for i in (0, 1)],
        )
        if p.CALIBRATION != "full":
            for field in ("rescue", "reverse", "both_flows", "net"):
                del out["pairs"][name][field]
    return out


def make(phase, plan, meta, records, jobs, data, evidence, nxt, why, prior=()):
    groups = defaultdict(list)
    for (side, t, i, _), site, z in records:
        groups["_".join((side, t, site))].append(z)
    calls = [c for d in data.values() for c in d["calls"]]
    usage = {}
    for role in ("worker", "router", "edit"):
        cs = [c for c in calls if c["role"] == role]
        usage[role] = [
            len(cs),
            sum(c["truncated"] for c in cs),
            sum(c["removed"] > 0 for c in cs),
            sum(c["prompt_tokens"] for c in cs),
            sum(c["generated_tokens"] for c in cs),
        ]
    lines = [
        "G05_BEGIN " + phase,
        line(
            "COST",
            dict(
                blocks=len(data),
                attempts=meta["attempts"],
                gpuh=round(meta["recorded_process_gpu_hours"], 4),
                tokens=meta["all_recorded_tokens"],
                calls=usage,
                full_replay=sum(d["replay"] for d in data.values()),
                repeat=sum(d["repeat"] for d in data.values()),
                calibration=p.CALIBRATION,
            ),
        ),
    ]
    lines.extend(line("CELL " + key, group(value)) for key, value in sorted(groups.items()))
    lines.extend([line("BRANCH", dict(evidence=evidence, next=nxt, reason=why)), "G05_END " + phase])
    return "\n".join(lines)
