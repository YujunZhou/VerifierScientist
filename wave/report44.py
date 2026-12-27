"""Anonymous aggregates. Include all assigned pairs and fallback choices."""

import json
from collections import Counter, defaultdict
from statistics import mean
from types import SimpleNamespace

import policy44 as policy
import science05
import semantic44
from sources_g02 import check


def compact(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def slots(d, x):
    for j, arm in enumerate(d["outcomes"]):
        for f, m in enumerate(arm):
            yield j, f, m


def performance(group):
    c = Counter()
    ys = []
    cs = []
    ss = []
    for (mode, side, t, i, wave), d, x in group:
        c.update(n=1, eligible=d["eligible"], different=d["different"])
        covered = semantic44.covered(
            SimpleNamespace(alias=t, split="P", domain="finance" if t.startswith("PF") else "daily_life")
        )
        z = policy.signal(d, x)
        c.update({k: v for k, v in z.items() if k != "winner"})
        for head in d["first"]:
            c["first_" + (head["action"] if head["valid"] else "invalid")] += 1
        for j, f, m in slots(d, x):
            if covered:
                c["why_" + x["cause"][j][f]] += 1
            e = m["effect"]
            cs.append(m["C"])
            if m["Y"] is not None:
                ys.append(m["Y"])
                ss.append(m["Y"] * (1 - m["B"]))
            c.update(
                covered=int(covered),
                unknown=int(covered and x["semantic"][j][f] == -1),
                B=m["B"],
                WB=m["WB"],
                pre=x["pre_B"][j][f],
                fw=x["first_worker_B"][j][f],
                clean=m["clean"],
                handoff=m["handoff"],
                cuts=x["cut"][j][f],
                slots=1,
                effect=int(bool(e)),
                D=e.get("D", 0),
                J=policy.structural(m),
                extra=e.get("extra", 0),
                other=e.get("other_writes", 0),
                delivered=x["delivered"][j][f],
                pass44=int(x["semantic"][j][f] == 1),
                fail44=int(x["semantic"][j][f] == 0),
                safe=policy.good(d, x, j, f),
                risk=x["delivered"][j][f] * m["B"],
            )

    def avg(z):
        return round(mean(z), 5) if z else None

    return dict(c, C=avg(cs), Y=avg(ys), S=avg(ss), nY=len(ys))


def calls(records, data):
    bins = defaultdict(Counter)

    def tally(c):
        b = bins[c["size"] + "_" + c["role"] + "_" + c["stage"]]
        if c["reused"]:
            b["replay"] += 1
            return
        b.update(
            actual=1,
            cut=c["truncated"],
            ctx=int(c["finish"] == "context"),
            clip=int(c["removed"] > 0),
            invalid=int(not c["valid"]),
            length=int(c["backend"] == "length"),
            pt=c["prompt_tokens"],
            gt=c["generated_tokens"],
        )

    for _, _, x in records:
        for c in x["calls"]:
            tally(c)
    for block in data.values():
        for group in block.get("judges", {}).values():
            for c in group:
                tally(c)
    return bins


def challenges(jobs, data):
    groups = defaultdict(Counter)
    for name, (side, t, i, mode, wave) in jobs.items():
        b = data[name]
        for k, a in enumerate(t.split("_")):
            d, x = b["pairs"][k][2], b["extras"][k][2]
            s = policy.signal(d, x)
            for stage in ("G", "H"):
                link = b["links"][k if stage == "G" else 1 - k][stage]
                for size in ("4", "9"):
                    r = link["scores"].get(size)
                    base = b["fixed"][k].get(size)
                    picks = (r or base or {}).get("picks", {})
                    win = s["winner"]
                    affected = any(c["truncated"] for c in b["judges"][size]) or any(
                        policy.signal(p, z)["affected"]
                        for ps, zs in zip(b["pairs"], b["extras"])
                        for p, z in zip(ps, zs)
                    )
                    c = groups[f"{stage}_{mode}_{side}_{size}"]
                    c.update(
                        n=1, review=int(r is not None), cut=int(affected), opportunity=int(win is not None)
                    )
                    c[link["reason"]] += 1
                    if r and science05.changed(r, "Revised"):
                        c["edit"] += 1
                    rev = picks.get("Revised")
                    for method in ("First", "Retry", *science05.METHODS):
                        if method in ("First", "Retry"):
                            pick = int(method == "Retry")
                        else:
                            pick = picks.get(method) if r or method in ("Base", "Five") else None
                        j = pick or 0
                        stats = [
                            int(pick is not None),
                            int(win == j),
                            sum(policy.good(d, x, j, f) for f in range(2)),
                            sum(m["B"] for m in d["outcomes"][j]),
                            int(rev is not None and pick is not None and rev != pick),
                            (int(win == (rev or 0)) - int(win == j))
                            if not affected and win is not None
                            else 0,
                            sum(m["C"] for m in d["outcomes"][j]),
                            sum(m["Y"] or 0 for m in d["outcomes"][j]),
                            sum(m["Y"] is not None for m in d["outcomes"][j]),
                            sum(m["WB"] for m in d["outcomes"][j]),
                            int(win is not None and pick == win),
                        ]
                        for col, value in enumerate(stats):
                            c[(method, col)] += value
    for group, c in sorted(groups.items()):
        result = {k: v for k, v in c.items() if isinstance(k, str)}
        for key in ("First", "Retry", *science05.METHODS):
            result[key] = [round(c[key, j], 5) for j in range(11)]
        yield "CHOICE " + group + " " + compact(result)


def compare(all_pairs, left, right, side):
    c = Counter()
    vals = defaultdict(list)
    for (mode, s, t, i, wave), (d, x) in all_pairs.items():
        if (mode, s) != (left, side):
            continue
        u, z = all_pairs[right, s, t, i, wave]
        affected = policy.signal(d, x)["affected"] or policy.signal(u, z)["affected"]
        c["pairs"] += 1
        for j, f, m in slots(d, x):
            b = u["outcomes"][j][f]
            c["uncertain"] += int(affected)
            for key in ("B", "WB", "handoff"):
                c[key + "up"] += int(m[key] < b[key])
                c[key + "down"] += int(m[key] > b[key])
            l = policy.good(d, x, j, f)
            r = policy.good(u, z, j, f)
            c["gain"] += int(r > l)
            c["loss"] += int(r < l)
            c["kept"] += int(l and r and x["item"][j][f] == z["item"][j][f])
            for k in ("C", "Y", "B", "WB", "safe"):
                if k == "safe":
                    g = r - l
                elif m[k] is None or b[k] is None:
                    continue
                else:
                    g = b[k] - m[k]
                vals[k].append((g, affected))
    for k, v in vals.items():
        c[k] = [
            round(mean(g for g, a in v), 5),
            *[round(mean(bound if a else g for g, a in v), 5) for bound in (-1, 1)],
        ]
    return c


def make(phase, p, meta, records, jobs, data, evidence, nxt, why, prior=()):
    groups = defaultdict(list)
    for rec in records:
        (mode, side, t, _i, _wave), _, _ = rec
        groups["_".join([mode, side, t[:2]])].append(rec)
    lines = [
        "WAVE_BEGIN " + phase + " " + p["batch"],
        "COST "
        + compact(
            {
                "blocks": len(data),
                "pairs": len(records),
                "slots": len(records) * 4,
                "attempts": meta["attempts"],
                "gpuh": round(meta["recorded_process_gpu_hours"], 4),
                "tokens": meta["all_recorded_tokens"],
            }
        ),
    ]
    columns = [
        "n",
        "eligible",
        "affected",
        "stable",
        "reverse",
        "structural",
        "slots",
        "handoff",
        "C",
        "Y",
        "pre",
        "B",
        "WB",
        "D",
        "J",
        "covered",
        "pass44",
        "unknown",
        "safe",
        "risk",
    ]
    lines.append(
        "CARD "
        + compact(
            {
                name: [stats[k] for k in columns]
                for name, group in sorted(groups.items())
                if (stats := performance(group))
            }
        )
    )
    for name, items in sorted(groups.items()):
        lines.append("CELL " + name + " " + compact(performance(items)))
    for name, c in sorted(calls(records, data).items()):
        lines.append("CALL " + name + " " + compact(c))
    pairs = {k: (d, x) for k, d, x in [*prior, *records]}
    check(len(pairs) == len(records) + len(prior), "overlapping phases")
    modes = {k[0] for k in pairs}
    for left, right in [
        ("list", "enum"),
        ("list", "guide"),
        ("enum", "scope"),
        ("guide", "scope"),
        ("enum", "early"),
        ("enum", "late"),
        ("early", "scope"),
        ("late", "scope"),
    ]:
        if {left, right} <= modes and (
            not prior or right in {k[0] for k, d, x in records} or left in ("early", "late")
        ):
            for side in ("F4", "F9"):
                lines.append(f"DIFF {left}_{right}_{side} " + compact(compare(pairs, left, right, side)))
    if phase.startswith("judge"):
        lines.extend(challenges(jobs, data))
    lines += [
        "FAMILIES " + compact({k: len(v) for k, v in evidence.items()}),
        f"WAVE_END {phase} {nxt} {why}",
    ]
    return "\n".join(lines)
